# Christmas Song Classifier

Classifies songs as Christmas or not from lyrics, album cover and audio, plus a small demo site.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download into `data/`:
- http://millionsongdataset.com/sites/default/files/AdditionalFiles/mxm_dataset.db
- http://millionsongdataset.com/sites/default/files/lastfm/lastfm_tags.db
- http://millionsongdataset.com/sites/default/files/AdditionalFiles/track_metadata.db

## Run

1. `notebooks/01_dataset.ipynb`
2. `.venv/bin/python notebooks/02_fetch_deezer.py`
3. `notebooks/03_lyrics.ipynb`, `04_cover.ipynb`, `05_audio.ipynb`
4. `notebooks/06_combined.ipynb`

Demo: `.venv/bin/python web/app.py`, then open http://localhost:8000
