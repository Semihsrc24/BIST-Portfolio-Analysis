"""Offline CV case study. Only aggregate statistics leave the experiment folder."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports" / "forward"


def render():
    def read(key):
        return json.loads((ROOT / f"{key}.json").read_text())
    report = read("test_rss")
    first = read("test")
    walk = read("walk")
    sim = read("simulation")
    tcn = read("tcn")
    partial = read("partial")
    def pct(x):
        return f"{100*x:.2f}%"
    def number(x):
        return f"{x:,}"
    def row(label, m):
        al = m["classes"]["AL"]
        return ("<tr><th>" + label + "</th>" +
                "".join("<td>"+pct(v)+"</td>" for v in (m["accuracy"],al["f1"],al["recall"],al["precision"])) +
                "</tr>")
    names = {"accuracy":"Hybrid", "balanced":"Buy-focused hybrid","previous":"Previous model",
             "previous_buy":"Previous buy-focused rule", "reverse":"Reverse last move"}
    header = "<tr><th>Decision</th><th>Accuracy</th><th>Buy F1</th><th>Buy recall</th><th>Buy precision</th></tr>"
    main = header + "".join(row(n,report["scores"][k]) for k,n in names.items())
    days = "".join("<h3>"+day+"</h3><table>"+header+
                   "".join(row(names[k],report["by_day"][k][day]) for k in ("accuracy","balanced"))+
                   "</table>" for day in report["by_day"]["accuracy"])
    effects = report["news_effect"]["accuracy"]
    s = report["scores"]["balanced"]
    hit = s["confusion_matrix"][2][2]
    false = s["classes"]["AL"]["predicted"]-hit
    rows = "".join("<tr><th>"+f["start"]+" – "+f["end"]+"</th><td>"+number(f["validation"])+
                   "</td><td>"+pct(f["scores"]["full"]["accuracy"])+"</td></tr>" for f in walk["folds"])
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BIST · Hybrid direction forecast</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f5f3;color:#192f34;font:16px/1.55 'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}}
main{{width:min(970px,94%);margin:3% auto}}article,header{{padding:clamp(16px,3vw,36px);border-radius:16px;margin-bottom:14px;background:white}}
header{{background:#12353b;color:white}}header p{{color:#d3eae8}}b{{color:#086b64}}small{{letter-spacing:.12em;color:#a2e7da;font-weight:600}}
h1{{font-size:clamp(25px,4vw,43px);letter-spacing:-.04em;line-height:1.15;margin:.4em 0}}h2,h3,p{{margin:0 0 .6em}}
h2{{letter-spacing:-.025em;font-size:1.35rem}}h3{{font-size:.94rem}}p{{color:#465b61;max-width:85ch}}p:last-child{{margin-bottom:0}}
table{{width:100%;border-collapse:collapse;margin:12px 0 18px}}td,th{{border-bottom:1px solid #d9e3e1;text-align:right;padding:10px 5px}}
th{{font-weight:600}}th:first-child{{text-align:left}}tr:first-child{{font-size:.87em;color:#516669}}tr:nth-child(2),tr:nth-child(3){{background:#eef8f5}}
summary{{cursor:pointer;padding:8px 0;font-weight:600;color:#086b64}}details,article{{break-inside:avoid}}
@media(max-width:630px){{table{{font-size:clamp(10.5px,2.8vw,14px);table-layout:fixed}}th,td{{padding:7px 1px;overflow-wrap:anywhere}}th:first-child{{width:26%}}article{{padding:12px}}}}
@media print{{body{{font-size:11px;background:white}}main{{width:100%}}article,header{{margin:0;padding:12px}}header{{color:#12353b;background:white}}header p,small{{color:#365c61}}td,th{{padding:4px}}}}
</style></head>
<body><main><header><small>BIST &nbsp; / &nbsp; MACHINE LEARNING &nbsp; · &nbsp; DECEMBER 2026</small>
<h1>Predicting stock direction from news and prices</h1>
<p>The model predicts whether the next five-minute close will rise, stay flat or fall. It combines prices and volume with Turkish news sentiment, KAP disclosures and financial ratios.</p></header>
<article><h2>Two new trading sessions</h2>
<p>December 16–17, 2026 · {report["symbols"]} stocks · {number(report["rows"])} predictions. We scored every eligible signal. Buy precision measures how often a buy call was correct. Buy recall measures how many actual rises the model detected.</p>
<table>{main}</table>
<p>The buy-focused hybrid caught <b>{number(hit)} rises</b> and made {number(false)} false buy calls. Accuracy fell short of 85%. Two days cannot establish long-term performance.</p>
<details><summary>Results by day</summary>{days}</details></article>
<article><h2>How much did news change the decisions?</h2>
<p>News from the preceding three days matched {number(report["coverage"]["sentiment"])} predictions. KAP disclosures from the preceding seven days matched {number(report["coverage"]["tone"])}. Other predictions used prices and the available features.</p>
<p>Removing news changed {number(effects["changed_scores"])} buy probabilities and <b>{number(effects["changed_labels"])} class decisions</b>. Accuracy without news was {pct(effects["without"]["accuracy"])}. This sensitivity check cannot establish causality.</p>
<p>With the news archive fixed on December 15, initial accuracy was {pct(first["scores"]["accuracy"]["accuracy"])}. The table above adds later-retrieved headlines by publication time, with weights and thresholds held constant.</p></article>
<article><h2>Additional TCN + GRU experiment</h2>
<p>Causal convolutions and a GRU processed price sequences. The decision layer also received news, KAP and financial ratios. This experiment followed the first evaluation.</p>
<table>{header}{row("TCN + GRU",tcn["scores"]["direct"])}{row("With LightGBM",tcn["scores"]["accuracy"])}{row("Buy-focused",tcn["scores"]["balanced"])}</table>
<details><summary>December 18 · Partial session</summary>
<p>By 15:00, {partial["symbols"]} of the 30 tracked stocks produced {number(partial["rows"])} valid predictions. We excluded this smaller universe and partial session from the main test.</p>
<table>{header}{row("TCN + GRU",partial["scores"]["direct"])}{row("With LightGBM",partial["scores"]["accuracy"])}{row("Buy-focused",partial["scores"]["balanced"])}</table></details></article>
<article><h2>Walk-forward validation and costs</h2>
<p>We refitted LightGBM before each period using only earlier observations. This section evaluates the tree component of the hybrid.</p>
<table><tr><th>Period</th><th>Predictions</th><th>Accuracy</th></tr>{rows}</table>
<p>Over 30 sessions, simulated trades from the next open to the next close after each buy returned {pct(sim["model"][0]["net"])} before costs and {pct(sim["model"][1]["net"])} at 5 bp per side. We did not verify fills or market impact.</p>
<details><summary>Model design and limitations</summary>
<p>LightGBM, PatchTST and Temporal Fusion Transformer classifiers used 50 consecutive bars and a single horizon. We selected weights on December 2–15. The current stock list may omit delisted firms. Overlapping windows are dependent.</p>
<p>Sources include Yahoo Finance, Google News, KAP and the umarigan/stock_intraday_data archive on Hugging Face. For research use.</p></details></article>
</main></body></html>"""
    (ROOT / "portfolio.html").write_text(body,encoding="utf-8")


if __name__=="__main__":
    render()
