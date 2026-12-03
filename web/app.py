import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import features as F  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

MODELS = {}
for name in ("lyrics", "cover", "audio"):
    path = ROOT / "models" / f"{name}.joblib"
    if path.exists():
        MODELS[name] = joblib.load(path)
print("Loaded models:", ", ".join(MODELS) or "none")

COMBINER_PATH = ROOT / "models" / "combiner.joblib"
COMBINER = joblib.load(COMBINER_PATH) if COMBINER_PATH.exists() else {}

if "lyrics" in MODELS:
    VOCAB_INDEX = {w: i for i, w in enumerate(MODELS["lyrics"]["vocab"])}


def probability(bundle, X):
    return float(bundle["model"].predict_proba(X)[0, 1])


def explain_lyrics(bundle, counts):
    nb = bundle["model"][-1]
    if not hasattr(nb, "feature_log_prob_"):
        return {}
    weight = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    cols = counts.indices
    push = weight[cols] * counts.data
    order = np.argsort(push)
    vocab = bundle["vocab"]
    # only words at least 2x more common in one class
    return {
        "christmas_words": [vocab[cols[i]] for i in order[::-1][:8] if weight[cols[i]] > np.log(2)],
        "other_words": [vocab[cols[i]] for i in order[:5] if weight[cols[i]] < -np.log(2)],
    }


def predict_lyrics(text):
    bundle = MODELS["lyrics"]
    counts, n_known = F.lyrics_to_counts(text, VOCAB_INDEX)
    if n_known == 0:
        raise ValueError("None of these words are in the 5,000-word lyrics vocabulary.")
    details = {"known_words": n_known, **explain_lyrics(bundle, counts.tocsr())}
    return probability(bundle, counts), details


def predict_cover(file):
    try:
        x = F.image_features(Image.open(file.stream))
    except (UnidentifiedImageError, OSError):
        raise ValueError("That file is not an image we can read (use JPG or PNG).")
    names = F.image_feature_names()
    colours = {k: round(float(x[names.index(k)]) * 100, 1) for k in ("red", "green", "gold", "white")}
    return probability(MODELS["cover"], x.reshape(1, -1)), {"colour_percent": colours}


def predict_audio(file):
    suffix = Path(file.filename or "").suffix.lower() or ".mp3"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        file.save(tmp.name)
        try:
            x = F.audio_features_from_file(tmp.name)
        except ValueError:
            raise
        except Exception:
            raise ValueError("Could not read that audio file (use MP3 or WAV).")
    names = F.audio_feature_names()
    details = {
        "sustained_sound_percent": round(float(x[names.index("harmonic_share")]) * 100, 1),
        "tempo_bpm": round(float(x[names.index("tempo")])),
        "sounds_major": bool(x[names.index("major_vs_minor")] > 0),
    }
    return probability(MODELS["audio"], x.reshape(1, -1)), details


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    inputs = {
        "lyrics": (request.form.get("lyrics", "").strip(), predict_lyrics),
        "cover": (request.files.get("cover"), predict_cover),
        "audio": (request.files.get("audio"), predict_audio),
    }
    results, errors, scores = {}, {}, {}
    for name, (value, predict_fn) in inputs.items():
        if not value or (hasattr(value, "filename") and not value.filename):
            continue
        if name not in MODELS:
            errors[name] = "This model has not been trained yet."
            continue
        try:
            p, details = predict_fn(value)
        except ValueError as e:
            errors[name] = str(e)
            continue
        t = MODELS[name]["threshold"]
        scores[name] = (p, t)
        results[name] = {
            "probability": round(p, 4),
            "threshold": round(t, 4),
            "score": round(F.rescale(p, t), 4),
            "is_christmas": p >= t,
            "details": details,
        }

    combined = F.combine(scores, COMBINER)
    return jsonify({
        "results": results,
        "errors": errors,
        "combined": None if combined is None else {
            "score": round(combined, 4), "is_christmas": combined >= 0.5},
    })


if __name__ == "__main__":
    app.run(port=8000)  # 5000 is taken by AirPlay on macOS
