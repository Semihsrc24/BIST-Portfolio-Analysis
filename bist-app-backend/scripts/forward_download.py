"""Fetch a separate snapshot of completed sessions for the forward check."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from datetime import datetime
import json
import argparse
from package.intraday import DATA
from package.symbols import ISTANBUL, active_codes
from .intraday_download import fetch
from .download_checks import quotes
from package.routers.market import BIST30_SYMBOLS

BASE = DATA / "forward"
DATES = ["2026-12-16", "2026-12-17"]


def download(partial=False):
    cutoff = datetime(2026, 12, 18, 15 if partial else 0, tzinfo=ISTANBUL)
    if datetime.now(ISTANBUL) < cutoff:
        raise ValueError("Incomplete sessions")
    folder = DATA/"partial" if partial else BASE
    folder.mkdir(exist_ok=True)
    records = json.loads((DATA / "quotes/2026-12-15/manifest.json").read_text())["results"]
    codes = active_codes(BIST30_SYMBOLS if partial else list(records))
    statuses = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(fetch, code, folder, cutoff): code for code in codes}
        for job in as_completed(jobs):
            code = jobs[job]
            statuses[code] = job.result()
            if len(statuses) % 50 == 0:
                print(len(statuses), Counter(statuses.values()), flush=True)
    quotes(folder.name, folder, statuses, cutoff)
    (folder / "manifest.json").write_text(json.dumps(statuses, sort_keys=True, indent=2))
    print(Counter(statuses.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true")
    download(parser.parse_args().partial)
