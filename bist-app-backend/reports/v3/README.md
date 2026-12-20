# V3: BIST hisselerinde 60 dakikalık piyasa-üstü sıralama ve maliyet analizi

[Veri denetimi](data.json) · [Doğrulama seçimi](validation.json) · [Test ve ileri test](test.json) · [Eski AL sinyali maliyet denetimi](old_signal_costs.json) · [KAP 30–60 dk olay analizi](kap_events.json)

**Özet sonuç** — Önceki beş dakikalık yön modellerinin %50 civarında takılmasının ana nedeni hedefin büyük ölçüde fiyat adımı (tick) gürültüsü olmasıydı. V3, soruyu değiştirdi: *"Bir sonraki 60 dakikada hangi hisseler ortalama BIST hissesinden daha iyi performans gösterir?"*

- **Gerçek ve genellenen bir sıralama sinyali bulundu.** Dondurulan LightGBM Huber modeli (`huber_31`), hiç dokunulmamış 17 seanslık test döneminde tüm hisselerde **+0,0861 IC** (çubukların %80,5'inde pozitif, en üst–en alt %10 farkı +23,4 baz puan) ve likit 150 hissede **+0,0664 IC** (+23,3 baz puan) elde etti. İki seanslık ileri testte (16–17 Aralık) bu değerler **+0,1138 IC** (likit 150'de **+0,1378**) oldu. Model, tüm dönemlerde basit 15 ve 60 dakikalık geri dönüş (reversal) kurallarını belirgin biçimde geçti.
- **Maliyet öncesi güçlü alfa, maliyet sonrası hâlâ negatif.** Test döneminde likit 150 içinde saat başı en yüksek 5 hisse seçildiğinde strateji brüt **+%5,15** (+4,34 bp/saat) kazanırken eşit ağırlıklı likit endeks brüt **−%6,72** (−5,73 bp/saat) düştü (+10,1 bp/saat brüt alfa). Ancak yön başına 5 baz puan komisyon + yarım BIST fiyat adımı (ortalama 15,8 bp gidiş-dönüş) düşüldüğünde net getiri **−%12,86** (−11,45 bp/saat) oldu. Doğrulama döneminde `trade = false` kararı dondurulmuştu; test sonuçları bu ihtiyatlı kararı doğruladı.
- **Eski modelin "%80 isabetli AL" yanılsaması maliyet altında çöktü.** Eski 5 dakikalık modelde AL olasılığı en yüksek %0,1'lik dilimde yön isabeti %80,2 görünüyordu; ancak bu sinyallerin medyan hisse fiyatı **0,71 TL**, ortalama gidiş-dönüş maliyeti **160,2 bp** ve maliyet sonrası net getirisi **−135,8 bp** çıktı (kârlı işlem oranı %0,0).
- **KAP olay analizi 30–60 dakikada tutarlı pozitif net getiri vermedi.** Seans içi 339 KAP bildiriminde pozitif tonun piyasa-üstü getirisi eğitimde +11,8 bp iken doğrulamada −5,1 bp, testte −11,4 bp oldu. Tüm gruplarda net getiri negatif (−24 ila −74 bp).

Web uygulamasının varsayılan sıralaması V4'tür. V3, `/rankings/v3` üzerinden deneysel 60 dakikalık sıralamalar sunar. Her iki modelde de otomatik işlem kapalıdır.

## Neden hedef ve ölçüt değiştirildi

Önceki deneyler ([intraday](../intraday/README.md), [forward](../forward/README.md), [global](../global/reference.json)) 5 dakikalık kapanış yönünü üç sınıflı (SAT/TUT/AL) doğrulukla ölçtü. Bu kurgunun üç yapısal sınırı saptandı:

1. **Mikro yapı baskınlığı:** Son 10 çubuk sabit ise TUT, değilse son hareketin tersi diyen iki satırlık kural testte %45,4 doğruluk veriyordu. TUT sınıfı göreli fiyat adımı büyük olan düşük fiyatlı hisselerde %57, düşük olanlarda %18 oranındaydı.
2. **Piyasa geneli tavanı:** Her 5 dakikalık çubukta tüm hisselerin çoğunluk yönünü önceden kesin bilen bir kahin bile yalnızca %49,1 doğruluk elde edebiliyordu. Bu nedenle makro/küresel göstergeler 5 dakikalık yönde %50 tavanını kıramadı.
3. **Doğruluk–kârlılık kopukluğu:** Eski modelde en yüksek güvenli tahminler ya TUT sınıfına yığılıyor (en emin %5'te %84,9 doğruluk, ancak %97'si TUT) ya da 1 TL altı hisselerin kademe sıçramasına odaklanıyordu.

| Eski 5 dk model — AL olasılığı dilimi | Sinyal | Yön isabeti | Medyan fiyat | Brüt (sonraki açılış→kapanış) | Gidiş-dönüş maliyet | Net (gerçekçi) | Net (imkânsız kapanıştan) | Kârlı işlem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| En yüksek %10 | 20.640 | %55,83 | 10,48 TL | +4,60 bp | 42,29 bp | −37,69 bp | −20,57 bp | %15,3 |
| En yüksek %1 | 2.064 | %70,98 | 0,86 TL | +15,17 bp | 126,58 bp | −111,41 bp | −40,60 bp | %1,3 |
| En yüksek %0,1 | 207 | %80,19 | 0,71 TL | +24,44 bp | 160,24 bp | −135,81 bp | −38,42 bp | %0,0 |

## V3 deney tasarımı

- **Veri:** `data/intraday/forward/*.csv.gz` üzerinden 628 BIST hissesi, 59 seans (25 Eylül – 17 Aralık 2026), 3.126.889 temiz 5 dakikalık çubuk. İlk 2 seans ısınma penceresidir. Toplam 2.635.236 uygun karar noktasının 2.529.275'inde sonraki çubuk açılışı gerçekleşmiştir.
- **Hedef:** Karar çubuğu $t$'de bir sonraki çubuğun açılışından ($O_{t+1}$) alıp 60 dakika sonra ($C_{t+12}$) satarak elde edilen getiriden, aynı çubukta işlem gören tüm BIST hisselerinin eşit ağırlıklı 60 dakikalık ortalama getirisinin çıkarılması (`excess`). Seans dışına veya ertesi güne sarkma yoktur.
- **Gerçekçi maliyet modeli (`package/v3.py`):** Borsa İstanbul resmi fiyat adımı tablosu (`<20 TL: 0,01`, `<50: 0,02`, `<100: 0,05`, `<250: 0,10`, `<500: 0,25`, `<1000: 0,50`, `<2500: 1,00`, `>=2500: 2,50`) kullanılarak her yönde `5 bp komisyon + yarım kademe (0,5 × tick / fiyat)` uygulanır. Tüm veri setinde medyan gidiş-dönüş maliyeti 19,2 bp, ortalaması 30,6 bp'dir.
- **Özellikler (41 adet, tamamen nedensel):** 1/3/6/12/24/48 çubuk getirileri, oynaklık, sabitlik oranı, SMA sapmaları, göreli hacim aktivitesi, 48 çubuk aralık konumu, gün içi açılıştan bu yana getiri, önceki gün kapanışı ve 1/5/20 günlük geçmiş getiriler, önceki 5 günlük ortalama işlem hacmi (`log_turnover5`), seans içi zaman dilimi (`slot`), göreli kademe (`rel_tick`), aynı çubuktaki kesitsel piyasa getirisi/genişliği/oynaklığı ve hissenin piyasaya göre aşırılık/sıralama göstergeleri. Hiçbir özellik $t$'den sonraki çubuğu görmez (`tests/test_v3.py` ile doğrulanır).
- **Kronolojik bölünme (sıfır sızıntı):**
  - Eğitim: 29 Eylül – 30 Ekim 2026 (23 seans, 1.015.225 dolu satır)
  - Doğrulama (model, politika ve eşik seçimi): 2 – 20 Kasım 2026 (15 seans, 680.061 dolu satır; likit 150: 189.000)
  - Test (dondurulduktan sonra tek seferlik ölçüm): 23 Kasım – 15 Aralık 2026 (17 seans, 746.361 dolu satır; likit 150: 214.200)
  - İleri test: 16 – 17 Aralık 2026 (2 seans, 87.628 dolu satır; likit 150: 25.200)

## Doğrulama seçimi (2 – 20 Kasım 2026)

Dört LightGBM adayı eğitildi ve doğrulamada tüm hisselerdeki en üst–en alt %10 getiri farkına (`top_minus_bottom_bps`) göre seçildi. Politika (portföy büyüklüğü `top ∈ {5, 10, 20, 40}` ve ham skor vs maliyet düşülmüş sıralama `score − 2 × side_cost`) yalnızca doğrulama net getirisine göre donduruldu.

| Model / Baz kural | İterasyon | Tüm 628 IC | Likit 150 IC | Üst–Alt %10 (bp) | 2-sınıf doğruluk | Uç %5 doğruluk |
|---|---:|---:|---:|---:|---:|---:|
| `binary_15` (`excess > 0`) | 14 | +0,0652 | +0,0414 | +17,80 | %52,18 | %55,36 |
| `binary_63` (`excess > 0`) | 9 | +0,0607 | +0,0392 | +16,36 | %51,89 | %55,01 |
| **`huber_31` (`excess` regresyonu, seçilen)** | **34** | **+0,0635** | **+0,0340** | **+17,83** | **%51,64** | **%55,00** |
| `cost_aware_31` (`excess > cost`) | 62 | +0,0058 | −0,0009 | +4,79 | %50,13 | %51,11 |
| Baz: `reversal_60m` (−60 dk aşırılık) | — | +0,0573 | +0,0266 | +21,38 | %51,88 | %54,75 |
| Baz: `reversal_15m` (−15 dk aşırılık) | — | +0,0573 | +0,0314 | +21,22 | %51,79 | %55,84 |
| Baz: `momentum_60m` (+60 dk aşırılık) | — | −0,0573 | −0,0266 | −21,18 | %48,12 | %45,16 |

- `cost_aware_31` hedefi (`excess > cost`) doğrudan yön sinyali yerine düşük kademeli/yüksek oynaklıklı hisseleri öğrendiği için sıralama IC'si sıfıra düştü (+0,0058).
- Buna karşılık `huber_31` tahmini korunup karar anında bilinen maliyet çıkarıldığında (`net_of_cost`: `score − 2 × side_cost`), ortalama işlem maliyeti 27,5 bp'den 15,8 bp'ye düştü ve doğrulama net ortalaması −19,5 bp'den −12,35 bp'ye iyileşti.
- Dondurulan politika (`saved_models/v3/policy.json`): `model = huber_31`, `mode = net_of_cost`, `top = 5`, **`trade = false`**, SHA-256 `model.txt = 88c613b6218860783b2002c07a2b93e7add609a082c66206b9d03bbb9eca26b8`. Seçici işlem eşikleri (`q90 = -0,000966`, `q95 = -0,000596`) de doğrulamadan donduruldu.

## Test (23 Kasım – 15 Aralık) ve İleri Test (16 – 17 Aralık) sonuçları

### 1. Sıralama kalitesi (dondurulan `huber_31`)

| Dönem ve evren | Örnek | IC | IC>0 çubuk | Üst–Alt %10 (bp) | Tüm doğruluk | Uç %10 | Uç %5 | Uç %1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Test — Tüm 628 (`huber_31`) | 746.361 | **+0,0861** | **%80,5** | **+23,39** | %52,60 | %55,71 | %56,78 | %59,02 |
| Test — Tüm 628 (`reversal_15m`) | 746.361 | +0,0589 | %78,8 | +19,09 | %51,99 | %54,78 | %55,84 | %57,07 |
| Test — Tüm 628 (rastgele) | 746.361 | −0,0012 | %49,4 | −0,59 | %49,95 | %49,82 | %49,51 | %49,58 |
| **Test — Likit 150 (`huber_31`)** | 214.200 | **+0,0664** | **%63,7** | **+23,27** | %51,94 | %54,26 | %55,34 | %56,21 |
| Test — Likit 150 (`reversal_15m`) | 214.200 | +0,0342 | %60,0 | +20,48 | %51,00 | %53,54 | %54,53 | %54,76 |
| Test — Likit 150 (`reversal_60m`) | 214.200 | +0,0287 | %55,3 | +21,66 | %50,68 | %52,64 | %53,51 | %53,38 |
| İleri test — Tüm 628 (`huber_31`) | 87.628 | **+0,1138** | **%95,2** | **+37,08** | %54,15 | %59,23 | %61,06 | %63,16 |
| **İleri test — Likit 150 (`huber_31`)** | 25.200 | **+0,1378** | **%86,3** | **+55,40** | %55,63 | %61,46 | %63,55 | %66,80 |
| İleri test — Likit 150 (`reversal_15m`) | 25.200 | +0,0294 | %59,5 | +19,97 | %50,35 | %52,53 | %53,77 | %54,17 |

Modelin en yüksek kazanç payına sahip özellikleri: `sma_12` (%15,0), `log_turnover5` (%5,7), `mkt_vol_48` (%5,3), `mkt_since_open` (%5,1), `mkt_ret_48` (%5,0), `vs_prev_close` (%4,4), `range_pos_48` (%4,3), `ex_ret_3` (%4,1), `ret_1` (%3,8) ve `slot` (%3,6). Yani model salt bir geri dönüş kuralı değil; likiditeye, piyasa oynaklığına, seans içi saate ve gün içi piyasa hareketine göre koşullandırılmış bir ortalamaya dönüş ilişkisi öğrenmiştir.

### 2. Maliyet sonrası portföy testi (Likit 150, çakışmayan 60 dk işlemler, `top = 5`)

| Dönem ve strateji | İşlem | Brüt ort. (bp) | Brüt toplam | Maliyet (bp) | Net ort. (bp) | Net toplam | Maks. düşüş (net) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Test — V3 (`net_of_cost`, top 5)** | 119 | **+4,34** | **+%5,15** | 15,78 | −11,45 | −%12,86 | −%14,30 |
| Test — V3 (ham sıralama, top 5) | 119 | +6,47 | +%7,82 | 34,37 | −27,91 | −%28,42 | −%28,42 |
| Test — V3 seçici eşik (`q90`) | 91 | +4,25 | +%3,83 | 15,98 | −11,73 | −%10,23 | −%10,23 |
| Test — V3 seçici eşik (`q95`) | 73 | +0,53 | +%0,29 | 16,07 | −15,54 | −%10,82 | −%11,75 |
| Test — Likit 150 eşit ağırlıklı endeks | 119 | −5,73 | −%6,72 | 24,31 | −30,04 | −%30,19 | −%30,19 |
| Test — Baz `reversal_60m` | 119 | — | — | — | −19,66 | −%21,68 | −%22,12 |
| Test — Baz `momentum_60m` | 119 | — | — | — | −46,94 | −%43,36 | −%43,42 |
| **İleri test — V3 (`net_of_cost`, top 5)** | 14 | **+10,98** | **+%1,53** | 15,39 | −4,41 | −%0,63 | −%1,26 |
| İleri test — V3 seçici eşik (`q90`) | 13 | +28,79 | +%3,77 | 14,80 | +13,99 | +%1,80 | −%0,72 |
| İleri test — V3 seçici eşik (`q95`) | 10 | +32,53 | +%3,27 | 13,50 | +19,03 | +%1,89 | −%0,54 |
| İleri test — Likit 150 eşit ağırlıklı endeks | 14 | −14,60 | −%2,04 | 23,69 | −38,28 | −%5,24 | −%5,24 |

İleri testteki `q90`/`q95` pozitif net getirisi yalnızca 10–13 çubuğa (2 seans) dayanır ve 17 seanslık testte aynı eşikler −11,7 ve −15,5 bp kaybettiği için kârlılık kanıtı değildir.

## KAP 30–60 dakika olay analizi

`data/v2/kap/events.csv.gz` içindeki 5.825 duyuru aynı 5 dakikalık çubukta tekilleştirilip seans saatleri (10.00–17.00) ile eşleştirildi. Yayın anı $p$ iken, giriş yalnızca $p$'den kesin olarak sonraki ilk 5 dakikalık çubuğun açılışından yapıldı. (KAP arşivi 14 Aralık'ta bittiği için 16–17 Aralık'ta olay yoktur.)

| Ufuk ve ton grubu (`tone` eşiği ±0,25) | Olay | Hisse | Piyasa-üstü ort. (bp) | Piyasa-üstü isabet | Maliyet (bp) | Net ort. (bp) |
|---|---:|---:|---:|---:|---:|---:|
| 30 dk — Tümü | 339 | 53 | +0,25 | %49,9 | 26,45 | −27,29 |
| 30 dk — Pozitif (`>= 0,25`) | 162 | 36 | +0,71 | %47,5 | 19,99 | −24,29 |
| 30 dk — Negatif (`<= -0,25`) | 33 | 7 | −3,65 | %51,5 | 64,75 | −56,59 |
| 60 dk — Tümü | 311 | 51 | −1,87 | %48,2 | 26,65 | −34,43 |
| 60 dk — Pozitif (`>= 0,25`) | 149 | 35 | −0,02 | %48,3 | 20,25 | −31,95 |
| 60 dk — Negatif (`<= -0,25`) | 28 | 6 | −20,35 | %42,9 | 67,50 | −73,95 |

Dönem kırılımında 60 dakikalık pozitif KAP tonu eğitimde +11,8 bp, doğrulamada −5,1 bp, testte −11,4 bp verdi; genellenmedi. Negatif KAP tonu her üç dönemde de negatif (−24,7 / −13,1 / −22,3 bp) kalsa da yalnızca 6 hissede 28 gözlem vardır ve 5 dakikalık bar gecikmesi ile yüksek kademe maliyeti (67,5 bp) işlemi uygulanamaz kılar.

## Sınırlamalar

- 59 seanslık pencere (Yahoo Finance 5 dakikalık veri sınırı) yalnızca tek bir piyasa çeyreğini temsil eder.
- Aktif hisse listesi kullanıldığından kapanmış şirketlere ilişkin hayatta kalma yanlılığı tamamen giderilemez.
- Emir defteri, gerçek alış-satış makası, piyasa etkisi ve tavan/taban kilitleri modellenmemiştir; gerçek maliyet yarım kademe varsayımından daha yüksek olabilir.
- 60 dakikalık elde tutma süresiyle her saat portföy çevirmek yaklaşık 16 bp gidiş-dönüş maliyeti doğurur; bu kurguda brüt alfa gerçek olsa bile (testte +10,1 bp/saat) net kâra dönüşmez.

## Yeniden çalıştırma (Python 3.12)

Komutlar proje kökündeki `.venv` (Python 3.12.11) ile `bist-app-backend` altından çalıştırılır:

~~~powershell
cd bist-app-backend
..\.venv\Scripts\python.exe -m scripts.v3_prepare
..\.venv\Scripts\python.exe -m scripts.v3_train
..\.venv\Scripts\python.exe -m scripts.v3_evaluate
..\.venv\Scripts\python.exe -m scripts.v3_signal_cost
..\.venv\Scripts\python.exe -m scripts.v3_kap_events
..\.venv\Scripts\python.exe -m pytest -q tests/test_v3.py
~~~
