import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# ensure `src` directory is importable when running `python src\\predict.py` from repo root
sys.path.insert(0, os.path.dirname(__file__))
from train import DigitDataset, SimpleCNN


def predict(model_path: str, test_csv: str, out_csv: str, batch_size: int = 128):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_csv(test_csv)
    test_ds = DigitDataset(df, train=False)
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = SimpleCNN()
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()

    preds = []
    with torch.no_grad():
        for X in loader:
            X = X.to(device=device, dtype=torch.float32)
            out = model(X)
            p = out.argmax(dim=1).cpu().numpy()
            preds.append(p)
    preds = np.concatenate(preds, axis=0)

    image_ids = np.arange(1, len(preds) + 1)
    sub = pd.DataFrame({'ImageId': image_ids, 'Label': preds})
    sub.to_csv(out_csv, index=False)
    print(f"Wrote predictions to {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/model.pth')
    parser.add_argument('--test-csv', default='data/test.csv')
    parser.add_argument('--out-csv', default='submission.csv')
    args = parser.parse_args()
    predict(args.model, args.test_csv, args.out_csv)


if __name__ == '__main__':
    main()
