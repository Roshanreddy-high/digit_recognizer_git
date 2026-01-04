# Digit Recognizer — Training & Prediction

Quick scripts to train a small CNN on `train.csv` and generate predictions for `test.csv`.

Prereqs
- Python 3.8+ (you already created a `venv`)
- Install dependencies:

```bash
pip install -r requirements.txt
```

Fetching data from Kaggle

1. Create a Kaggle API token: go to https://www.kaggle.com/, My Account -> Create API Token. This downloads `kaggle.json`.
2. Place `kaggle.json` in your home `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY` env vars).
3. Run the fetch script to download competition files into `data/`:

```bash
python scripts/fetch_kaggle.py --out data
```

This will put `data/train.csv`, `data/test.csv`, and `data/sample_submission.csv` into the project. By default the training and prediction scripts now use `data/*` paths.

Security note: never commit your `kaggle.json` or API credentials. The repository contains a `.gitignore` that excludes `.kaggle/` and `kaggle.json`.

Training

Run training (saves best model to `models/model.pth`):

```bash
python src/train.py --epochs 10 --batch-size 128 --train-csv train.csv --model-out models/model.pth
```

Prediction

After training, produce a submission CSV:

```bash
python src/predict.py --model models/model.pth --test-csv test.csv --out-csv submission.csv
```

Files
- `src/train.py`: data loading, `SimpleCNN`, training loop, model checkpointing.
- `src/predict.py`: loads `models/model.pth` and writes a Kaggle-style submission `submission.csv`.
- `requirements.txt`: Python dependencies.

Notes
- `train.csv` is expected to contain a `label` column and 784 pixel columns (28x28 flattened).
- `test.csv` is expected to contain only the pixel columns in the same order.
- Training uses a small, CPU-friendly CNN by default and will use CUDA if available.
