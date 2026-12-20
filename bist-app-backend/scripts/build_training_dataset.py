"""Export the same feature table used by scripts.train_model for inspection."""
import argparse
from pathlib import Path

import pandas as pd

from package.features import training_frame

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/bist_ohlcv_10y.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/signals.csv"))
    args = parser.parse_args()
    frame = training_frame(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"{len(frame)} rows saved to {args.output}")
