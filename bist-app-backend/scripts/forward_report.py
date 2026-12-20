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
        return (f"%{100*x:.2f}").replace(".", ",")
    def number(x):
        return f"{x:,}".replace(",", ".")
    def row(label, m):
        al = m["classes"]["AL"]
        return ("<tr><th>" + label + "</th>" +
                "".join("<td>"+pct(v)+"</td>" for v in (m["accuracy"],al["f1"],al["recall"],al["precision"])) +
                "</tr>")
    names = {"accuracy":"Hibrit", "balanced":"AL odaklı hibrit","previous":"Önceki model",
             "previous_buy":"Önceki AL odaklı", "reverse":"Son yönün tersi"}
    header = "<tr><th>Karar</th><th>Doğruluk</th><th>AL F1</th><th>AL recall</th><th>AL precision</th></tr>"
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
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BIST · Hibrit yön tahmini</title>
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
<body><main><header><small>BIST &nbsp; / &nbsp; MAKİNE ÖĞRENMESİ &nbsp; · &nbsp; ARALIK 2026</small>
<h1>Haberler ve fiyatlarla yön tahmini</h1>
<p>Bir sonraki beş dakikada kapanışın yükselmesini, aynı kalmasını veya düşmesini tahmin eden üç sınıflı model. Türkçe haber duygu puanları, KAP açıklamaları ve bilanço oranları fiyat ve hacimle birlikte kullanıldı.</p></header>
<article><h2>Yeni iki seanstaki performans</h2>
<p>16–17 Aralık 2026 · {report["symbols"]} hisse · {number(report["rows"])} tahmin. Sinyallerin tamamı ölçüldü. AL için precision verilen sinyallerin isabetini, recall yükselişlerin yakalanma oranını gösteriyor.</p>
<table>{main}</table>
<p>AL odaklı hibrit <b>{number(hit)} yükselişi</b> yakaladı ve {number(false)} yanlış AL sinyali verdi. %85 doğruluk hedefine ulaşılamadı. İki günlük örnek uzun dönem için yeterli kanıt sunmuyor.</p>
<details><summary>Günlere göre sonuçlar</summary>{days}</details></article>
<article><h2>Haberler kararı ne kadar değiştirdi?</h2>
<p>Hibrit modelin girdilerinde {number(report["coverage"]["sentiment"])} tahmin için son üç günden haber, {number(report["coverage"]["tone"])} tahmin için son yedi günden KAP duyurusu vardı. Eksik kaynaklarda fiyat ve mevcut diğer özellikler kullanıldı.</p>
<p>Haber puanı kaldırıldığında {number(effects["changed_scores"])} AL olasılığı ve <b>{number(effects["changed_labels"])} sınıf kararı</b> değişti. Haber puanı olmadan doğruluk {pct(effects["without"]["accuracy"])} oldu. Bu kontrol eğitimde öğrenilen ilişkinin nedensel olduğunu göstermez.</p>
<p>15 Aralık’ta sabitlenen haber arşiviyle ilk doğruluk {pct(first["scores"]["accuracy"]["accuracy"])} oldu. Üstteki tabloda dönem sonrasında alınan haberler yayın saatlerine göre eklendi. Model ağırlıkları ve eşikler aynı kaldı.</p></article>
<article><h2>TCN + GRU ile ek deney</h2>
<p>Fiyat serileri nedensel evrişim ve GRU katmanlarından geçti. Haber, KAP ve finansal oranlar doğrudan karar katmanına eklendi. Bu mimari önceki sonuçlar görüldükten sonra denendi.</p>
<table>{header}{row("TCN + GRU",tcn["scores"]["direct"])}{row("LightGBM ile",tcn["scores"]["accuracy"])}{row("AL odaklı",tcn["scores"]["balanced"])}</table>
<details><summary>18 Aralık · kısmi seans kontrolü</summary>
<p>Uygulamadaki 30 sembolün {partial["symbols"]} tanesinde saat 15.00’e kadar {number(partial["rows"])} geçerli tahmin oluştu. Daha dar hisse listesi ve kısmi seans nedeniyle bu sonuç ana teste dahil edilmedi.</p>
<table>{header}{row("TCN + GRU",partial["scores"]["direct"])}{row("LightGBM ile",partial["scores"]["accuracy"])}{row("AL odaklı",partial["scores"]["balanced"])}</table></details></article>
<article><h2>Zamana göre doğrulama ve maliyet</h2>
<p>LightGBM her dönemin öncesindeki verilerle yeniden eğitildi. Bu bölüm hibritin ağaç bileşenini ölçüyor.</p>
<table><tr><th>Dönem</th><th>Tahmin</th><th>Doğruluk</th></tr>{rows}</table>
<p>30 seansta AL sonrası bir sonraki çubuğun açılışından kapanışına kadar yapılan varsayımsal işlemlerin toplam getirisi masrafsız {pct(sim["model"][0]["net"])}, alış ve satışta ayrı ayrı 5 baz puan maliyetle {pct(sim["model"][1]["net"])} oldu. Emir gerçekleşmesi ve piyasa etkisi doğrulanmadı.</p>
<details><summary>Mimari ve sınırlar</summary>
<p>50 ardışık çubuk üzerinden LightGBM, PatchTST ve Temporal Fusion Transformer tabanlı tek ufuklu sınıflandırıcılar eğitildi. Karar ağırlıkları 2–15 Aralık döneminde seçildi. Hisse evreninde güncel kodlar kullanıldığı için geçmişte kapanan şirketler eksik kalabilir. Örtüşen pencereler bağımsız gözlem sayılmaz.</p>
<p>Veri kaynakları Yahoo Finance, Google Haberler, KAP ve Hugging Face üzerindeki umarigan/stock_intraday_data arşividir. Araştırma amaçlıdır.</p></details></article>
</main></body></html>"""
    (ROOT / "portfolio.html").write_text(body,encoding="utf-8")


if __name__=="__main__":
    render()
