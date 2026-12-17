# Pretrained Weights (`checkpoints/`)

Binary `.pt` checkpoints are distributed via GitHub Releases (`v7.0-weights`) rather than tracked in Git.

Download and verify SHA-256 hashes:

```bash
python -X utf8 -u scripts/download_checkpoints.py        # 3 flagship checkpoints
python -X utf8 -u scripts/download_checkpoints.py --all  # + optional 85M semantic head
python -X utf8 -u scripts/download_checkpoints.py --list
```
