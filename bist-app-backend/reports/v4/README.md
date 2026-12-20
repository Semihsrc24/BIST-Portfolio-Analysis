# V4: Haftalık ve iki haftalık kesitsel sıralama + düşük devirli portföy (2000–2026)

[Veri denetimi](data.json) · [Doğrulama seçimi (2023–2024)](validation.json) · [Test sonuçları (2025–2026)](test.json)

**Özet sonuç** — V3'te 60 dakikalık kesitsel sıralamada gerçek brüt alfa (+10,1 bp/saat) çıkmış ancak saatlik ~16 bp maliyet net getiriyi negatife çekmişti. V4, aynı kesitsel sıralama fikrini 26 yıllık günlük BIST arşivine (`data/v2/prices.csv.gz`, 631 hisse, 2000–2026) taşıdı ve ufku **1–2 haftaya (`H=5`, `H=10` seans)** uzatıp **pozisyon tutma tamponu (hysteresis)** ekledi.

- **Maliyet duvarı aşıldı ve tampon gerçekten işe yaradı.** Doğrulamada dondurulan 2 haftalık model (`h10_huber_liq`, `top=10`, `keep=20`), hiç görülmemiş 2025–2026 testinde devir hızını %52,0'dan **%29,5**'e, dönem başı işlem maliyetini 15,6 bp'den **8,8 bp**'ye (gerçek BIST kademe + 5 bp komisyonla **5,7 bp**'ye) indirdi. Tampon tek başına 10 faz ortalama net getiriyi **−%23,28'den −%13,00'a (+10,3 puan)** iyileştirdi.
- **Sıralama sinyali 2 yıllık testte korundu.** 2025–2026 testinde (479 gün, 285.343 satır) tüm hisselerde günlük Spearman IC **+0,0950** (günlerin %82,7'sinde pozitif, üst–alt %10 farkı +150,9 bp), Likit-100'de **+0,0792** (günlerin %63,9'unda pozitif, üst–alt %10 farkı +102,6 bp, uç %5 doğruluk **%57,1**) oldu; tüm tek faktörlü baz kuralları IC'de geçti.
- **Ancak 2025–2026 net getirisi pasif BIST 100'ün gerisinde kaldı.** 10 başlangıç fazı ortalamasında V4 net **−%13,00 TL (−%40,0 USD)** elde ederek eşit ağırlıklı Likit-100 kıyasını (**−%22,06 TL**) **+9,06 puan** geçti (+32,7 bp/dönem aktif getiri, IR +0,32). Buna karşılık aynı dönemde piyasa değeri ağırlıklı resmi **BIST 100 (`XU100`) +%9,39 TL (−%24,5 USD)**, USD/TRY +%44,9 ve gram altın +%39,4 getirdi.
- **Sert yıl farkı, faktör rotasyonu ve faz hassasiyeti:** V4 2025'te (`phase0`) **+%37,4 net** (Sharpe +1,27, IR +1,07) ile güçlü performans gösterirken 2026'da geniş piyasa düşüşünde **−%53,9** kaybetti (maks. düşüş −%60,1). Ayrıca 453 ağaçlı LightGBM modeli ağırlıklı olarak düşük oynaklık (`rank_vol_60d`, `span_mean_20`, `vol_120d`, `vol_z_20`) öğrendiği için testte tek satırlık `low_vol_60d` kuralıyla neredeyse aynı net sonucu (−%13,0 vs −%13,9) verdi; öte yandan 2023–2024'te zayıf kalan `momentum_60d` (+%8,8) 2025–2026'da +%122,7 ile öne çıktı.
- **Uygulamadaki durum** — V4 varsayılan araştırma sıralamasıdır. Yüksek düşüş (−%53), başlangıç gününe duyarlılık (−%36,7 ile +%11,0 arası), düşük oynaklıkta yoğunlaşma ve pasif XU100'ün gerisinde kalan net performans nedeniyle otomatik işlem kapalıdır. API, sınıf olasılıkları yerine sıra ve baz puan cinsinden model puanı verir.

## Deney tasarımı ve sıfır sızıntı kuralları

- **Veri:** `data/v2/prices.csv.gz` + `data/v2/calendar.csv` — 631 BIST hissesi, 6.593 işlem günü (10 Mayıs 2000 – 15 Aralık 2026). İlk 60 gün ısınma penceresidir.
- **Gerçekçi açılıştan açılışa uygulama:** Karar günü $t$ kapanışı görüldükten sonra giriş en erken **ertesi seans açılışında (`open[t+1]`)**, çıkış $h$ seans sonraki açılışta (`open[t+1+h]`) yapılır. Bu sayede çakışmayan ardışık dönemler gece boşluğu atlamadan birbirine eklenir ve tampon nedeniyle elde tutulan hisseler için **sıfır devir maliyeti** yazılır.
- **59 nedensel özellik (`package/v4.py`):** 1/2/3/5/10/20/60/120/250 günlük getiriler, 12−1 ay momentum (`mom_12_1`), mum mikro yapısı (`gap`, `body`, `span`, `pos`), 5/20/60/120 günlük oynaklık ve aşağı yönlü risk, 60/250 gün aralık konumu, SMA 10/20/60/200, RSI-14, 20/60 gün Sharpe, 20 günlük TL işlem hacmi (`log_turnover_20`), Amihud likiditesizlik, aynı gün piyasa getirisi/genişliği/dağılımı ve enflasyona/rejime dayanıklı aynı gün kesitsel yüzdelik sıralamalar (`rank_*`, `ex_*`). Gelecek günler değiştirildiğinde özelliklerin bit düzeyinde aynı kaldığı `tests/test_v4.py` ile doğrulanır.
- **Yatırım yapılabilir evren (`LIQUID = 100`):** Her karar gününde son 20 günlük TL işlem hacmi en yüksek 100 hisse.
- **Tamponlu (hysteresis) portföy kuralı:** Her yeniden dengeleme gününde portföy `top` hisse tutar; halihazırda elde bulunan bir hisse Likit-100 içinde kaldığı ve sıralaması `keep` içine düştüğü sürece **satılmaz**. Varsayılan muhafazakâr maliyet yön başı **15 bp** (gidiş-dönüş 30 bp; ayrıca gerçek BIST kademesi + 5 bp, 10 bp ve 25 bp duyarlılıkları da ölçülür).
- **Sınır temizlikli kronolojik bölünme (V2 ile birebir aynı test dönemi):**
  - **Eğitim:** 2000–2022 (`exit_date < 2023-01-01`; `H=10`: 5.514 seans, 1.623.591 dolu satır, 548.946 likit)
  - **Doğrulama (model, ufuk, `top`, `keep` seçimi):** 2023–2024 (`date >= 2023-01-01` ve `exit_date < 2025-01-01`; `H=10`: 487 seans, 253.644 dolu satır, 48.642 likit)
  - **Test (dondurulduktan sonra tek seferlik ölçüm):** 2025–2026 (`date >= 2025-01-01`, son çıkış 15 Aralık 2026; `H=10`: 479 seans, 285.343 dolu satır, 47.810 likit)

## Doğrulama seçimi (2023–2024, 15 bp/yön maliyet, tüm başlangıç fazları ortalaması)

| Aday model | Ufuk | İterasyon | Tüm IC | Likit-100 IC | En iyi politika | Aktif (bp/dönem) | Net toplam | Kıyas net | Devir |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `h5_huber_decay` | 5g | 561 | +0,1339 | +0,1517 | `top10_keep30` | +90,6 | +%211,5 | +%28,8 | 0,34 |
| `h5_huber_unif` | 5g | 609 | +0,1369 | +0,1569 | `top10_keep20` | +105,1 | +%255,4 | +%28,8 | 0,43 |
| `h5_huber_liq` | 5g | 768 | +0,1199 | +0,1504 | `top10_keep20` | +78,2 | +%180,5 | +%28,8 | 0,35 |
| `h5_binary_decay` | 5g | 429 | +0,1156 | +0,1406 | `top10_keep30` | +100,2 | +%239,0 | +%28,8 | 0,27 |
| `h10_huber_decay` | 10g | 209 | +0,1243 | +0,1498 | `top10_keep10` | +138,7 | +%175,3 | +%40,6 | 0,67 |
| **`h10_huber_liq` (seçilen)** | **10g** | **453** | **+0,1083** | **+0,1578** | **`top10_keep20`** | **+140,3** | **+%177,4** | **+%40,6** | **0,38** |

Dondurulan model `h10_huber_liq` için `horizon=10`, `top=10` ve `keep=20` korundu. `model.txt` SHA-256 değeri `70ad48cf84f2a298059a67300093ac9f7476af518def788aef65f6583a4e0704`.

**İşlem durumu** — Arşivdeki [doğrulama](validation.json) ve [test](test.json) dosyalarında görünen `trade=true`, doğrulamada likit hisselerin sıralama korelasyonu ve kıyasa göre getirinin pozitif olduğunu kaydeden eski bayraktır. Güncel `saved_models/v4/policy.json` bu bilgiyi `validation_relative_edge=true` olarak saklar. İşlem izni `trade=false` ve tüm V4 uçlarında `trade_enabled=false` olarak ayrılmıştır. Model ağırlıkları, seçim kuralları ve geçmiş ölçümler değişmedi.

*(Adli sızıntı denetimi notu: Doğrulama IC'sinin +0,15 bandında çıkması üzerine özel kontrol yapıldı; THYAO ham fiyatları ile `open[t+1]→open[t+6]` eşleşmesi 5 ondalıkta doğrulandı, kilitli tavan/taban günleri çıkarıldığında IC +0,150, `close[t+1]→close[t+6]` ile +0,137 ve tek satırlık `-vol_60d` kuralının günlük Spearman IC'si +0,111 çıktı. Yani sinyal sızıntı değil, BIST'teki düşük oynaklık / spekülatif hacim sıçramasından kaçınma etkisidir.)*

## Test sonuçları (2025–2026, tek seferlik dondurulmuş ölçüm)

### 1. Sıralama kalitesi (479 işlem günü, `H = 10`)

| Model / Baz kural | Tüm 628 IC | Tüm Üst–Alt %10 | Likit-100 IC | Likit IC>0 gün | Likit Üst–Alt %10 | Likit doğruluk | Likit uç %5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V4 (`h10_huber_liq`)** | **+0,0950** | +150,9 bp | **+0,0792** | **%63,9** | +102,6 bp | %52,58 | %57,11 |
| Baz: `momentum_60d` | +0,0182 | +195,3 bp | +0,0692 | %68,3 | +492,9 bp | %53,22 | %60,91 |
| Baz: `low_span_1d` | +0,0612 | +2,3 bp | +0,0568 | %63,3 | −113,4 bp | %51,59 | %52,04 |
| Baz: `low_vol_60d` | +0,0642 | +91,9 bp | +0,0486 | %54,5 | −13,4 bp | %51,18 | %49,90 |
| Baz: `momentum_12_1` | +0,0275 | +13,9 bp | +0,0407 | %56,8 | −34,9 bp | %51,94 | %53,37 |
| Baz: `reversal_5d` | +0,0150 | −72,3 bp | −0,0462 | %34,9 | −426,9 bp | %47,65 | %42,50 |
| Rastgele | −0,0019 | −12,8 bp | — | — | — | %49,97 | %50,07 |

En yüksek kazanç paylı özellikler: `rank_vol_60d` (%6,3), `span_mean_20` (%5,0), `vol_120d` (%5,0), `vol_z_20` (%4,7), `mkt_vol_20d` (%4,7), `vol_20d` (%4,5), `mkt_ret_20d` (%4,5), `rank_mom_12_1` (%3,7), `log_turnover_20` (%3,6).

### 2. Portföy performansı, tampon etkisi ve kıyaslar (2025–2026, 10 faz ortalaması)

| Strateji / Kıyas (15 bp/yön varsayılan) | Net toplam (TL) | Aktif (bp/2h) | Sharpe | IR | Maks. düşüş | Devir | Maliyet (bp/2h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V4 Dondurulan (`top=10, keep=20`)** | **−%13,00** | **+32,7** | +0,04 | +0,32 | −%53,3 | 0,295 | 8,8 |
| V4 Tamponsuz (`top=10, keep=10`) | −%23,28 | +9,5 | −0,11 | +0,12 | −%56,6 | 0,520 | 15,6 |
| V4 Gerçek BIST kademe + 5 bp maliyet | −%11,66 | +34,8 | +0,06 | +0,34 | −%53,2 | 0,295 | 5,7 |
| V4 25 bp/yön (50 bp gidiş-dönüş) maliyet | −%15,51 | +29,4 | +0,00 | +0,29 | −%53,6 | 0,295 | 14,7 |
| Baz: `low_vol_60d` (`top=10, keep=20`) | −%13,87 | +28,2 | +0,00 | +0,34 | −%47,6 | 0,230 | 6,9 |
| Baz: `momentum_60d` (`top=10, keep=20`) | +%122,74 | +242,0 | +1,12 | +1,84 | −%63,2 | 0,276 | 8,3 |
| Baz: `momentum_12_1` (`top=10, keep=20`) | −%67,70 | −62,6 | −0,32 | −0,30 | −%88,9 | 0,159 | 4,8 |
| Baz: `low_span_1d` (`top=10, keep=20`) | −%65,92 | −130,0 | −0,72 | −0,89 | −%77,8 | 0,635 | 19,0 |
| Baz: `reversal_5d` (`top=10, keep=20`) | −%88,95 | −296,5 | −1,12 | −1,54 | −%93,5 | 0,750 | 22,5 |
| Eşit ağırlıklı Likit-100 kıyas | −%22,06 | 0,0 | — | — | — | — | — |
| **Resmi BIST 100 (`XU100`, pasif)** | **+%9,39** | — | — | — | — | — | — |
| **USD/TRY / Gram Altın (TL)** | **+%44,88 / +%39,43** | — | — | — | — | — | — |

- **Dolar bazlı net getiri (2025–2026):** V4 **−%40,0 USD**, Likit-100 kıyas **−%46,2 USD**, pasif `XU100` **−%24,5 USD**.
- **Yıl kırılımı (`phase0`):** 2025'te V4 **+%37,4 net** (kıyas +%20,4, Sharpe +1,27, IR +1,07); 2026'da V4 **−%53,9 net** (kıyas −%34,6, Sharpe −1,29).
- **Başlangıç günü (faz) oynaklığı:** 10 farklı başlangıç fazı arasında 2 yıllık net getiri **−%36,7** (`phase0`) ile **+%11,0** arasında değişmiştir; 10 hisseli yoğun portföyde zamanlama riski yüksektir.

### 3. Faktör rotasyonu (2023–2024 vs 2025–2026)

| Faktör (`H=10`) | 2023–2024 Doğrulama (Likit IC / Net) | 2025–2026 Test (Likit IC / Net) |
|---|---|---|
| `low_vol_60d` | +0,1092 / **+%134,7** (IR +1,50) | +0,0486 / **−%13,9** (IR +0,34) |
| `momentum_60d` | −0,0222 / **+%8,8** (IR −0,50) | +0,0692 / **+%122,7** (IR +1,84) |
| `reversal_5d` | +0,0056 / **−%8,0** (IR −1,31) | −0,0462 / **−%89,0** (IR −1,54) |
| **V4 (`h10_huber_liq`)** | +0,1578 / **+%177,4** | +0,0792 / **−%13,0** (IR +0,32) |

Doğrulama döneminde (2023–2024) düşük oynaklık aşırı baskın olduğu için model düşük oynaklık ağırlıklı kuruldu; 2025–2026'da ise piyasa dar bir momentum rejimine döndüğünde düşük oynaklık tek başına pasif `XU100`'ü geçmeye yetmedi.

## Sınırlamalar

- `data/v2/prices.csv.gz` yalnızca aktif 631 hisseyi içerdiğinden 2000–2026 arası kapanan 177 şirketin eksikliğinden doğan hayatta kalma yanlılığı tamamen giderilemez (bu nedenle mutlak getiri yerine kıyas üstü aktif getiri esas alınmıştır).
- Temettü dahil toplam getiri, tavan/taban kilitli emir gerçekleşmemesi, piyasa etkisi ve vergi/stopaj modellenmemiştir.
- Tarihsel (point-in-time) bilanço/çarpan verisi mevcut olmadığından değerleme ve kârlılık faktörleri modele girememiştir.

## Yeniden çalıştırma (Python 3.12)

Bu komutlar modeli ve sonuç dosyalarını yazar. Dondurulmuş deneyi korumak için ayrı bir çalışma kopyası kullanın. Mevcut API'yi başlatmak için yeniden eğitim veya test ölçümü gerekmez.

~~~powershell
cd bist-app-backend
..\.venv\Scripts\python.exe -m scripts.v4_prepare
..\.venv\Scripts\python.exe -m scripts.v4_train
..\.venv\Scripts\python.exe -m scripts.v4_evaluate
..\.venv\Scripts\python.exe -m pytest -q tests/test_v4.py
~~~
