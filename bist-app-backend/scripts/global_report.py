"""Build a portable case study from aggregate JSON files, without raw prices or news."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports" / "turkey"


def render():
    def read(file):
        return json.loads((ROOT/(file+".json")).read_text())
    def pct(n):
        return f"%{n*100:.2f}".replace(".",",")
    def count(n):
        return f"{n:,}".replace(",",".")
    first,second,extra,audit=map(read,["paired","fresh","micro","audit"])
    names={"up":"Yükseliş","flat":"Yatay","down":"Düşüş"}
    labels={"positive":"Olumlu","neutral":"Nötr","negative":"Olumsuz","missing":"Haber yok"}

    def scores(data):
        rows=[]
        for name,m in data:
            a=m["classes"]["AL"]
            cells="".join(f"<td>{pct(v)}</td>" for v in [m["accuracy"],a["f1"],a["recall"],a["precision"]])
            rows.append(f"<tr><th>{name}</th>{cells}</tr>")
        return "<table><tr><th>Model</th><th>Doğruluk</th><th>AL F1</th><th>AL recall</th><th>AL precision</th></tr>"+"".join(rows)+"</table>"

    main=first["scores"]
    replay=read("reference")
    old=replay["paired"]["accuracy"]["previous"]
    comparison=scores([("Önceki hibrit",old),("Önceki AL odaklı",replay["paired"]["balanced"]["previous"]),
                       ("Küresel verili hibrit",main["accuracy"]),("Yeni AL odaklı",main["buy"]),
                       ("Fiyat geçişleriyle ek deney",extra["paired"]["accuracy"])])
    unseen=second["unseen"]
    follow=scores([("Önceki hibrit",replay["fresh"]["accuracy"]["previous"]),
                   ("Önceki AL odaklı",replay["fresh"]["balanced"]["previous"]),
                   ("Küresel verili hibrit",unseen["scores"]["accuracy"]),("AL odaklı",unseen["scores"]["buy"])])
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
            "</summary><table><tr><th>Şirket haberi</th><th>Örnek</th><th>Yükselen payı</th><th>Doğruluk</th></tr>"+body+"</table></details>")
    effects=""
    for k,name in [("company","Şirket haberleri"),("world","Küresel ve yerel gündem"),
                   ("oil_gold","Altın ve petrol"),("regime","Geçmiş eğilim")]:
        m=first["sensitivity"]["accuracy"][k]
        effects+=f'<tr><th>{name}</th><td>{count(m["changed"])}</td><td>{pct(m["accuracy"])}</td></tr>'
    html=f"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BIST · Haber, fiyat ve piyasa koşulları</title>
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
<header><small>BIST &nbsp; / &nbsp; ARAŞTIRMA &nbsp; · &nbsp; ARALIK 2026</small>
<h1>Küresel haberler fiyat tahminini iyileştirdi mi?</h1>
<p>CatBoost ve TCN + GRU ile bir sonraki beş dakikalık kapanışın yönünü tahmin ettim. Şirket haberlerini, KAP duyurularını ve finansal oranları fiyat serileriyle birleştirdim. Optuna ile 12 model ayarını karşılaştırdım.</p></header>
<section><h2>Aynı 24.350 örnekte model karşılaştırması</h2>
<p>16–17 Aralık · 418 hisse. Yükseliş AL, düşüş SAT, aynı fiyat TUT olarak etiketlendi. Haber puanları, 50 çubukluk fiyat dizisi ve küresel verilerle genel doğruluk <b>{pct(main["accuracy"]["accuracy"])}</b> oldu. Önceki hibrit aynı piyasa ortalamasıyla {pct(old["accuracy"])} elde etti.</p>
{comparison}
<p>AL recall gerçek yükselişlerin yakalanan payını, precision ise AL kararlarının isabetini gösterir. F1 bu iki oranın harmonik ortalamasıdır. Bu iki gün önceki deneylerde de kullanıldı. %85 hedefine ulaşılamadı.</p>
<details><summary>Önceki sonuç neden güncellendi?</summary><p>Önceki deneyde piyasa ortalamasına girmek için bir hissenin test döneminde en az bir geçerli hedefi olması gerekiyordu. Bu koşul kaldırıldı. Artık o an getirisi gözlenebilen tüm hisseler ortalamaya giriyor. Önceki modelin arşiv puanı {pct(main["previous_accuracy"]["accuracy"])} idi. Ağırlıklar değiştirilmedi.</p></details></section>
<section><h2>Daha önce değerlendirilmemiş örnekler</h2>
<p>18 Aralık saat 15.15’e kadar {count(second["rows"])} uygun örnek oluştu. Önceki deneyde görülmüş {second["previously_seen"]} kayıt çıkarıldı. Kalan {count(unseen["rows"])} tahmin tek bir kısmi seansa ait.</p>
{follow}</section>
<section><h2>Hisse eğilimi ve haber tonu</h2>
<p>16–17 Aralık’ta, önceki 20 günlük getirisi %5’i aşan hisseler yükseliş, −%5 ve altındakiler düşüş grubunda. Son 72 saatin şirket haberleri kullanıldı. Yükselen payı, sonraki beş dakikada fiyatın gerçekten arttığı örneklerin oranıdır.</p>
{''.join(groups)}
<p>Geçmişi yetersiz hisseler bu gruplara girmedi. Aynı haber ve hisse birden fazla örnekte bulunabilir. Küçük gruplar ve örtüşen pencereler nedeniyle tablodan nedensellik çıkarılamaz.</p></section>
<section><h2>Girdi gruplarının etkisi</h2>
<p>Her grubu sırayla eksik değerle değiştirip modeli yeniden eğitmeden aynı iki günü değerlendirdim. Fiyatların türetilmiş diğer göstergeler üzerinden dolaylı etkileri sürebilir.</p>
<table><tr><th>Kapatılan grup</th><th>Değişen karar</th><th>Yeni doğruluk</th></tr>{effects}</table>
<p>16–17 Aralık’ta her AL sinyaline eşit pay ayrılan varsayımsal işlem testinde, alış ve satışta ayrı ayrı 5 baz puan maliyetle toplam getiri {pct(first["costs"]["accuracy"][1]["net"])} oldu. Emirlerin gerçekleşmesi doğrulanmadı.</p></section>
<footer>Yahoo Finance · Google Haberler · KAP · 2023 dakika arşivi · Araştırma amaçlıdır.</footer>
</main></body></html>"""
    (ROOT/"portfolio.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    render()
