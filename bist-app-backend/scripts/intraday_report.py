"""Build the offline portfolio page from the scored holdouts only."""
import json
from pathlib import Path

from package.intraday import REPORT


def build():
    payload = {}
    calibration = json.loads((REPORT / "calibration.json").read_text())
    for key in ("matched", "minute"):
        raw = json.loads((REPORT / (key + ".json")).read_text())
        # No network or daily price data are needed in the browser.
        payload[key] = {k: v for k, v in raw.items() if k not in ("subsets", "policy")}
        payload[key]["test"] = raw["policy"]["test"]
        payload[key]["calibration"] = {k: v["test"] for k, v in calibration[key].items()
                                        if v["eligible"]}
    template = Path(__file__).with_name("intraday_template.html").read_text(encoding="utf-8")
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    assert template.count("__DATA__") == 1
    (REPORT / "portfolio.html").write_text(template.replace("__DATA__", data), encoding="utf-8")


if __name__ == "__main__":
    build()
