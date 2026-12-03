"""Fetch a cover and a 30 s preview from Deezer for each song. Resumable.

Run from the repo root: .venv/bin/python notebooks/02_fetch_deezer.py
"""
import csv
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
OUT_CSV = DATA / "deezer.csv"
COVERS = DATA / "covers"
AUDIO = DATA / "audio"
NEGATIVES_PER_POSITIVE = 3
API = "https://api.deezer.com/search"
FIELDS = ["track_id", "found", "deezer_id", "deezer_artist", "deezer_title", "cover", "audio"]


class RateLimiter:
    # Deezer allows 50 requests per 5 seconds
    def __init__(self, per_second=8):
        self.gap = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            delay = self.next_time - now
            self.next_time = max(now, self.next_time) + self.gap
        if delay > 0:
            time.sleep(delay)


limiter = RateLimiter()
session = requests.Session()


def simplify(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", text.lower())
    text = re.split(r"\s(?:feat\.?|ft\.?|featuring)\s", text)[0]
    text = re.sub(r"\s-\s.*$", "", text)
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def search(artist, title):
    queries = [f'artist:"{simplify(artist)}" track:"{simplify(title)}"',
               f"{simplify(artist)} {simplify(title)}"]
    for q in queries:
        for _ in range(3):
            limiter.wait()
            try:
                data = session.get(API, params={"q": q, "limit": 5}, timeout=15).json()
            except (requests.RequestException, ValueError):
                time.sleep(2)
                continue
            if "error" in data:
                time.sleep(5)
                continue
            for hit in data.get("data", []):
                a, b = simplify(artist), simplify(hit["artist"]["name"])
                if a and b and (a in b or b in a) and hit.get("preview"):
                    return hit
            break
    return None


def download(url, path):
    if path.exists() and path.stat().st_size > 0:
        return True
    try:
        r = session.get(url, timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
        return True
    except requests.RequestException:
        return False


def fetch_one(song):
    hit = search(song.artist, song.title)
    row = {"track_id": song.track_id, "found": 0}
    if hit is None:
        return row
    cover_ok = download(hit["album"]["cover_medium"], COVERS / f"{song.track_id}.jpg")
    audio_ok = download(hit["preview"], AUDIO / f"{song.track_id}.mp3")
    row.update(found=1, deezer_id=hit["id"], deezer_artist=hit["artist"]["name"],
               deezer_title=hit["title"], cover=int(cover_ok), audio=int(audio_ok))
    return row


def main():
    COVERS.mkdir(parents=True, exist_ok=True)
    AUDIO.mkdir(parents=True, exist_ok=True)

    songs = pd.read_csv(DATA / "songs.csv")
    pos = songs[songs.label == 1]
    neg = songs[songs.label == 0].sample(n=len(pos) * NEGATIVES_PER_POSITIVE, random_state=42)
    todo = pd.concat([pos, neg])

    done = set(pd.read_csv(OUT_CSV).track_id) if OUT_CSV.exists() else set()
    todo = todo[~todo.track_id.isin(done)]
    print(f"{len(done)} already fetched, {len(todo)} to go")

    new_file = not OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="") as f, ThreadPoolExecutor(max_workers=24) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        found = 0
        for i, row in enumerate(pool.map(fetch_one, todo.itertuples()), 1):
            writer.writerow(row)
            found += row["found"]
            if i % 100 == 0:
                f.flush()
                print(f"{i}/{len(todo)} done, {found / i:.0%} found", flush=True)

    result = pd.read_csv(OUT_CSV).merge(songs[["track_id", "label"]], on="track_id")
    print(result.groupby("label")[["found", "cover", "audio"]].agg(["sum", "mean"]))


if __name__ == "__main__":
    main()
