"""
Fetch Digit Recognizer competition files from Kaggle.

Usage:
  - Ensure you have Kaggle API credentials in ~/.kaggle/kaggle.json
    or set env vars KAGGLE_USERNAME and KAGGLE_KEY.
  - Install dependencies: `pip install -r requirements.txt`
  - Run: `python scripts/fetch_kaggle.py --out data` (creates `data/`)

This script calls the `kaggle` CLI to download the competition dataset
and extracts the CSV files into the destination folder.
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def run(cmd, cwd=None):
    print('> ' + ' '.join(cmd))
    subprocess.check_call(cmd, cwd=cwd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data', help='output directory for CSV files')
    parser.add_argument('--competition', default='digit-recognizer')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure kaggle CLI available
    try:
        run([sys.executable, '-m', 'kaggle', 'competitions', 'download', '-c', args.competition, '-p', str(out_dir), '--force'])
    except subprocess.CalledProcessError as e:
        print('kaggle download failed; ensure you have configured Kaggle credentials (see README).')
        raise

    # find zip files and extract CSVs
    for zip_path in out_dir.glob('*.zip'):
        with zipfile.ZipFile(zip_path, 'r') as z:
            for member in z.namelist():
                if member.endswith('.csv'):
                    print('extracting', member)
                    z.extract(member, path=out_dir)
    # move CSVs to out_dir root if they are inside folders
    for csv in out_dir.rglob('*.csv'):
        target = out_dir / csv.name
        if csv.resolve() != target.resolve():
            shutil.move(str(csv), str(target))

    print('Downloaded and extracted CSVs into', out_dir)


if __name__ == '__main__':
    main()
