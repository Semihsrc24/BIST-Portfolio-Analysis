"""Collect a date-bounded sample. RSS search is not an exhaustive archive."""
from pathlib import Path
import time
import pandas as pd
from package.headlines import ALIASES, rss
from .download_checks import events

def collect(output, codes=ALIASES, **options):
    output.parent.mkdir(parents=True, exist_ok=True)
    boundaries = ("2026-04-15", "2026-06-16", "2026-08-16", "2026-10-16", "2026-12-12")
    rows = []
    for code in codes:
        for left, right in zip(boundaries, boundaries[1:]):
            for attempt in range(2):
                try:
                    rows.extend(rss(code, f"after:{left} before:{right}", **options))
                    break
                except Exception as exc:
                    if attempt:
                        print(code, left, type(exc).__name__, flush=True)
                    else:
                        time.sleep(3)
            time.sleep(.5)
        print(code, len(rows), flush=True)
    if rows:
        frame = pd.DataFrame(rows)[["symbol","published_at","title"]].drop_duplicates()
        events("recent_headlines", frame, frame.published_at, text="title")
        frame.to_csv(output, index=False)


if __name__ == "__main__":
    collect(Path("data/processed/recent_headlines.csv"))
