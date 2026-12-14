# DLC Assignment 1: ransomware detection on RanSAP

    pip install -r requirements.txt
    jupyter notebook Assignment1_RanSAP.ipynb   # Run All

* `data/windows.csv.gz`: 258,521 one-second windows from 1,495 runs (built by `src/extract.py`).
* `data/raw_audit.csv`: per-file counts of records, NaN, Inf, duplicates.
* The first run trains all models (about 10 minutes on 1 CPU core) and caches them in `cache/`.
* Dataset: https://github.com/manabu-hirano/RanSAP (CC BY-ND 4.0).
