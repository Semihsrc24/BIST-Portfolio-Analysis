"""Build a portable case study from aggregate JSON files, without raw prices or news."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports" / "global"


def render():
    def read(file):
        return json.loads((ROOT/(file+".json")).read_text())
    def pct(n):
        return f"{n*100:.2f}%"
    def count(n):
        return f"{n:,}"
    first,second,extra,audit=map(read,["paired","fresh","micro","audit"])
    names={"up":"Rising","flat":"Flat","down":"Falling"}
    labels={"positive":"Positive","neutral":"Neutral","negative":"Negative","missing":"No news"}

    def scores(data):
        rows=[]
        for name,m in data:
            a=m["classes"]["AL"]
            cells="".join(f"<td>{pct(v)}</td>" for v in [m["accuracy"],a["f1"],a["recall"],a["precision"]])
            rows.append(f"<tr><th>{name}</th>{cells}</tr>")
        return "<table><tr><th>Model</th><th>Accuracy</th><th>Buy F1</th><th>Buy recall</th><th>Buy precision</th></tr>"+"".join(rows)+"</table>"

    main=first["scores"]
    replay=read("reference")
    old=replay["paired"]["accuracy"]["previous"]
    comparison=scores([("Previous hybrid",old),("Previous buy-focused rule",replay["paired"]["balanced"]["previous"]),
                       ("Global hybrid",main["accuracy"]),("New buy-focused rule",main["buy"]),
                       ("Additional price-transition experiment",extra["paired"]["accuracy"])])
    unseen=second["unseen"]
    follow=scores([("Previous hybrid",replay["fresh"]["accuracy"]["previous"]),
                   ("Previous buy-focused rule",replay["fresh"]["balanced"]["previous"]),
                   ("Global hybrid",unseen["scores"]["accuracy"]),("Buy-focused",unseen["scores"]["buy"])])
    groups=[]
    for trend,title in names.items():
        matches={v["tone"]:v for v in audit["trend_groups"]["paired"] if v["trend"]==trend}
        body=""
        for tone,label in labels.items():
            m=matches.get(tone)
            values=("<td>"+count(m["rows"])+"</td><td>"+pct(m["actual_up"])+"</td><td>"+pct(m["accuracy"])+"</td>"
                    if m else "<td>0</td><td>—</td><td>—</td>")
            body+=f"<tr><th>{label}</th>{values}</tr>"
        groups.append("<details"+(" open" if trend=="up" else "")+"><summary>"+title+
            "</summary><table><tr><th>Company news</th><th>Observations</th><th>Observed rise rate</th><th>Accuracy</th></tr>"+body+"</table></details>")
    effects=""
    for k,name in [("company","Company news"),("world","Global and domestic news"),
                   ("oil_gold","Gold and oil"),("regime","Historical trend")]:
        m=first["sensitivity"]["accuracy"][k]
        effects+=f'<tr><th>{name}</th><td>{count(m["changed"])}</td><td>{pct(m["accuracy"])}</td></tr>'
    html=f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BIST · News, prices and market conditions</title>
<style>
*{{box-sizing:border-box}}body{{background:#f1f4f3;color:#142f35;font:16px/1.5 'Segoe UI',sans-serif;margin:0;font-variant-numeric:tabular-nums}}
main{{width:min(950px,95%);margin:32px auto}}header,section{{border-radius:15px;padding:clamp(14px,3vw,32px);margin-bottom:14px;background:white}}
header{{background:#123740;color:white}}header p{{color:#d4e9ea}}small{{color:#83e8cc;letter-spacing:.12em;font-weight:600}}
h1{{font-size:clamp(1.7rem,4vw,2.65rem);line-height:1.1;letter-spacing:-.04em;margin:16px 0}}
h2{{font-size:1.32rem;letter-spacing:-.02em;margin:0 0 10px}}p{{color:#465e61;margin:7px 0;max-width:84ch}}
summary{{font-weight:600;color:#076c60;padding:12px 0;cursor:pointer}}details{{border-top:1px solid #dce9e7}}
table{{width:100%;border-collapse:collapse;margin:14px 0 18px}}td,th{{padding:10px 6px;text-align:right;border-bottom:1px solid #dce9e7}}
th:first-child{{text-align:left}}th{{font-weight:600}}tr:first-child{{font-size:.88em;color:#4c676c}}
tr:nth-child(even){{background:#f3f9f7}}b{{color:#046957}}footer{{color:#536569;font-size:.9em;margin:20px}}
@media(max-width:630px){{table{{table-layout:fixed;font-size:clamp(10px,2.7vw,14px)}}th,td{{padding:8px 1px;overflow-wrap:anywhere}}th:first-child{{width:27%}}}}
@media print{{body{{background:white;font-size:12px}}header,section{{padding:8px;break-inside:avoid}}header,header p,small{{background:white;color:#142f35}}th,td{{padding:5px}}}}
</style></head><body><main>
<header><small>BIST &nbsp; / &nbsp; RESEARCH &nbsp; · &nbsp; DECEMBER 2026</small>
<h1>Did global news improve price forecasts?</h1>
<p>CatBoost and TCN + GRU predict the direction of the next five-minute close using price sequences, company news, KAP disclosures and financial ratios. We compared 12 configurations with Optuna.</p></header>
<section><h2>Comparison on the same 24,350 observations</h2>
<p>December 16–17 · 418 stocks. Rises count as buys, declines as sells and flat closes as holds. News scores, 50-bar price sequences and global inputs yielded <b>{pct(main["accuracy"]["accuracy"])}</b> accuracy. The earlier hybrid reached {pct(old["accuracy"])} using the same market average.</p>
{comparison}
<p>Buy recall measures the share of rises detected. Precision measures the share of buy calls that were right. F1 is their harmonic mean. Earlier experiments used both dates. Accuracy fell short of 85%.</p>
<details><summary>Why did the earlier score change?</summary><p>The original market average included only stocks with at least one eligible test outcome. The revised average uses every stock with an observable return at that time. The earlier hybrid originally scored {pct(main["previous_accuracy"]["accuracy"])}. The weights stayed fixed.</p></details></section>
<section><h2>Previously unseen observations</h2>
<p>By 15:15 on December 18 there were {count(second["rows"])} eligible observations. We removed {second["previously_seen"]} previously evaluated rows. The remaining {count(unseen["rows"])} predictions cover one partial session.</p>
{follow}</section>
<section><h2>Stock trends and news sentiment</h2>
<p>On December 16–17, stocks with a trailing 20-day return above 5% formed the rising group and those at or below −5% the falling group. News covers the prior 72 hours. The observed rise rate is the fraction of examples where prices rose in the next five minutes.</p>
{''.join(groups)}
<p>Stocks with insufficient history were excluded. The same stock and headline may appear repeatedly. Small groups and overlapping windows limit causal interpretation.</p></section>
<section><h2>Contribution of each input group</h2>
<p>We masked one group at a time and rescored the same two days without retraining. Other derived indicators may still reflect the masked prices.</p>
<table><tr><th>Masked group</th><th>Changed decisions</th><th>New accuracy</th></tr>{effects}</table>
<p>Simulated equal allocations to buy calls on December 16–17 returned {pct(first["costs"]["accuracy"][1]["net"])} after charging 5 bp per side. Order fills were not verified.</p></section>
<footer>Yahoo Finance · Google News · KAP · 2023 minute archive · Research use only</footer>
</main></body></html>"""
    (ROOT/"portfolio.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    render()
