"""Feature code shared by the notebooks and the website."""
import re

import numpy as np
from PIL import Image, ImageFilter
from scipy.sparse import csr_matrix

# --- Lyrics ---

# Stemmed, because the musiXmatch vocabulary is stemmed
OBVIOUS_STEMS = [
    "christma", "xma", "santa", "claus", "sleigh", "reindeer", "rudolph", "merri",
    "jingl", "noel", "nowel", "mistleto", "snowman", "yule", "yuletid", "tinsel",
    "bethlehem", "manger", "nativ",
]

_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_stemmer = None


def _stem(word):
    global _stemmer
    if _stemmer is None:
        from nltk.stem.porter import PorterStemmer
        _stemmer = PorterStemmer()
    return _stemmer.stem(word)


# musiXmatch splits contractions ("don't" -> "do not")
_CONTRACTIONS = [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"n't\b", " not"),
    (r"'m\b", " am"), (r"'re\b", " are"), (r"'ll\b", " will"), (r"'ve\b", " have"),
    (r"'d\b", " would"), (r"in'\B", "ing"),
]


def tokenize(text):
    text = text.lower().replace("’", "'")
    for pattern, repl in _CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    return _TOKEN_RE.findall(text)


def lyrics_to_counts(text, vocab_index):
    """Returns a 1 x len(vocab) sparse count row and the number of matched words."""
    counts = {}
    for token in tokenize(text):
        for candidate in (token, _stem(token)):
            if candidate in vocab_index:
                col = vocab_index[candidate]
                counts[col] = counts.get(col, 0) + 1
                break
    cols = list(counts.keys())
    row = csr_matrix(
        (list(counts.values()), ([0] * len(cols), cols)), shape=(1, len(vocab_index))
    )
    return row, sum(counts.values())


# --- Cover ---

_HSV_BINS = (8, 3, 3)


def image_feature_names():
    names = [f"hsv_h{h}_s{s}_v{v}" for h in range(8) for s in range(3) for v in range(3)]
    names += [
        "red", "green", "gold", "white", "dark", "red_or_green",
        "brightness_mean", "brightness_std", "saturation_mean", "saturation_std",
        "colourfulness", "edge_density",
    ]
    return names


def image_features(img):
    img = img.convert("RGB").resize((128, 128))
    hsv = np.asarray(img.convert("HSV"), dtype=float) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    hist, _ = np.histogramdd(
        np.stack([h.ravel(), s.ravel(), v.ravel()], axis=1),
        bins=_HSV_BINS, range=((0, 1), (0, 1), (0, 1.0001)),
    )
    hist = hist.ravel() / h.size

    vivid = (s > 0.35) & (v > 0.25)
    red = vivid & ((h < 15 / 360) | (h > 335 / 360))
    green = vivid & (h > 80 / 360) & (h < 160 / 360)
    gold = vivid & (h > 30 / 360) & (h < 60 / 360)
    white = (s < 0.15) & (v > 0.85)
    dark = v < 0.2

    # Hasler & Suesstrunk (2003)
    rgb = np.asarray(img, dtype=float)
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    colourfulness = (np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())) / 255

    edges = np.asarray(img.convert("L").filter(ImageFilter.FIND_EDGES), dtype=float)
    edge_density = (edges[1:-1, 1:-1] > 40).mean()

    extra = [
        red.mean(), green.mean(), gold.mean(), white.mean(), dark.mean(),
        (red | green).mean(),
        v.mean(), v.std(), s.mean(), s.std(), colourfulness, edge_density,
    ]
    return np.concatenate([hist, extra])


def image_features_from_file(path):
    with Image.open(path) as img:
        return image_features(img)


# --- Audio ---

SAMPLE_RATE = 22050
CLIP_SECONDS = 30

# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def audio_feature_names():
    names = [f"mfcc{i}_mean" for i in range(13)] + [f"mfcc{i}_std" for i in range(13)]
    names += [f"chroma_{n}" for n in ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]]
    names += ["major_vs_minor"]
    for f in ["centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms"]:
        names += [f"{f}_mean", f"{f}_std"]
    names += ["tempo", "onset_strength", "harmonic_share"]
    return names


def _key_mode(chroma_mean):
    best = {}
    for name, profile in (("major", _MAJOR), ("minor", _MINOR)):
        best[name] = max(
            np.corrcoef(chroma_mean, np.roll(profile, k))[0, 1] for k in range(12)
        )
    return best["major"] - best["minor"]


def load_clip(path, seconds=CLIP_SECONDS):
    """Middle `seconds` of the file, mono."""
    import librosa

    total = librosa.get_duration(path=path)
    offset = max(0.0, (total - seconds) / 2)
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True, offset=offset, duration=seconds)
    return y, sr


def audio_features(y, sr=SAMPLE_RATE):
    import librosa

    if len(y) < sr:
        raise ValueError("The audio clip is too short (need at least 1 second).")

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma_mean = librosa.feature.chroma_stft(y=y, sr=sr).mean(axis=1)

    frames = [
        librosa.feature.spectral_centroid(y=y, sr=sr),
        librosa.feature.spectral_bandwidth(y=y, sr=sr),
        librosa.feature.spectral_rolloff(y=y, sr=sr),
        librosa.feature.spectral_flatness(y=y),
        librosa.feature.zero_crossing_rate(y),
        librosa.feature.rms(y=y),
    ]
    spectral = []
    for f in frames:
        spectral += [f.mean(), f.std()]

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=onset_env, sr=sr))[0])

    harmonic, percussive = librosa.effects.hpss(y)
    h_energy, p_energy = np.sum(harmonic ** 2), np.sum(percussive ** 2)
    harmonic_share = h_energy / (h_energy + p_energy + 1e-12)

    return np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        chroma_mean, [_key_mode(chroma_mean)],
        spectral,
        [tempo, onset_env.mean(), harmonic_share],
    ])


def audio_features_from_file(path):
    y, sr = load_clip(path)
    return audio_features(y, sr)


# --- Combining ---

def rescale(p, threshold):
    """Map p so the model's own threshold lands on 0.5."""
    if p < threshold:
        return p / (2 * threshold)
    return 0.5 + (p - threshold) / (2 * (1 - threshold))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def combine(results, combiner):
    """results: name -> (probability, threshold). combiner: from notebook 06.

    Returns a 0..1 score where 0.5 is the decision line.
    """
    if not results:
        return None
    key = tuple(n for n in ("lyrics", "cover", "audio") if n in results)
    if len(key) == 1:
        return rescale(*results[key[0]])
    model, t = combiner[key]
    x = np.array([[logit(results[n][0]) for n in key]])
    return rescale(float(model.predict_proba(x)[0, 1]), t)
