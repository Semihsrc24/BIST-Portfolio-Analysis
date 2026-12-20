# AGENTS.md — Proje Durumu ve Ajan Devir Notu

Bu dosya, bu depoda çalışacak yeni yapay zekâ ajanlarının ve geliştiricilerin projeyi sıfırdan keşfetmeden, yanlış varsayımlara düşmeden ve daha önce kanıtlanmış çıkmazları tekrar etmeden devam edebilmesi için hazırlanmıştır.

## 1. Hızlı Özet: Ne Canlı, Ne Araştırma?

- **Canlı web/mobil uygulaması (FastAPI + Flutter):**
  - Backend: `bist-app-backend/package/` (FastAPI)
  - Frontend: `bist_mobile_app/` (Flutter Web/Mobile)
  - **Aktif varsayılan model:** **V4 (`h10_huber_liq`, 2 haftalık kesitsel sıralama)** — `saved_models/v4/policy.json` mevcutsa `BIST_MODEL_VARIANT="auto"` otomatik olarak `v4` seçer (`/analyze/{symbol}`, `/signals/all` ve yeni `/rankings/v4`, `/rankings/v4/{symbol}` uçları).
  - **Deneysel gün içi uç:** **V3 (`huber_31`, 60 dk sıralama)** — `/rankings/v3` üzerinden `trade_enabled=false` uyarısıyla sunulur; `/rankings/status` her iki modelin SHA-256 ve aktiflik durumunu döner.
  - **Temizlenen eski (<%50 doğruluk) yerel ağırlık ve önbellekler:** `saved_models/{v2,intraday,forward,global,turkey}` ile `data/v2/matrix` ve `data/intraday/{global,research,matrix,turkey,quotes,partial}` (~2,38 GB) yerelden temizlendi; yalnızca `saved_models/v4`, `saved_models/v3`, bunların ham veri kaynakları (`data/v2/prices.csv.gz`, `data/v2/kap/`, `data/intraday/forward/`, `data/v4/`, `data/intraday/v3/`) ve tüm `reports/` raporları korunur.
- **Araştırma arşivi (raporları `bist-app-backend/reports/` altında korunur):**
  - `v1 / expanded` (`reports/README.md`) — İlk 24–48 hisselik günlük deneyler
  - `v2` (`reports/v2.md`) — 631 hisselik günlük 5-seanslık model (XGBoost + LightGBM + 4-katmanlı LSTM + TF-IDF haber duygu)
  - `intraday` (`reports/intraday/README.md`) — 628 hisselik 5-dakikalık yön modeli (XGBoost + LightGBM + LSTM)
  - `forward` (`reports/forward/README.md`) — 5-dakikalık hibrit (LightGBM + PatchTST + TFT, ayrıca TCN+GRU, haber + KAP + finansal oran)
  - `global` (`reports/global/reference.json`) — CatBoost (Optuna) + TCN+GRU + altın, petrol, kur, saatlik makro ve Türkçe haberler
  - `v3` (`reports/v3/README.md`) — 60 dakikalık piyasa-üstü kesitsel sıralama, BIST fiyat adımı + komisyon maliyet modeli, eski AL sinyali maliyet denetimi ve KAP 30–60 dk olay analizi.
  - **`v4` (`reports/v4/README.md`) — EN GÜNCEL ARAŞTIRMA:** 2000–2026 günlük arşiv üzerinde 1–2 haftalık (`H=5`, `H=10`) piyasa-üstü kesitsel sıralama + düşük devirli pozisyon tutma tamponu (hysteresis) ve XU100 / USD / tek faktör kıyaslaması.

## 2. Ortam ve Çalıştırma Kuralları

- **Python sürümü:** Kök dizindeki `.venv` **Python 3.12.11** kullanır (`.\.venv\Scripts\python.exe`). Eğitim ve testler bununla çalıştırılır.
- **OS / Shell:** Windows PowerShell 5.1 (`&&` yerine `;` kullanın).
- **Bağımlılıklar:**
  - `requirements.txt` (core + LightGBM + XGBoost + FastAPI)
  - `requirements-dev.txt` (pytest, httpx) — GitHub Actions CI yalnızca bunu kurup `pytest -q` çalıştırır.
  - `requirements-deep.txt` (PyTorch 2.8 + safetensors)
  - `requirements-research.txt` (CatBoost + Optuna)
  - **Kural:** `package/` içindeki kod ve `tests/` altındaki birim testler `requirements-dev.txt` ile (PyTorch/CatBoost olmadan da) geçmelidir.
- **Git'e girmeyen yerel dosyalar (`.gitignore`):** `bist-app-backend/saved_models/`, `bist-app-backend/data/v2/`, `bist-app-backend/data/v4/`, `bist-app-backend/data/intraday/`, `bist-app-backend/data/forecasts/`, `*.db`, `*.zip`. Rapor JSON ve Markdown dosyaları (`bist-app-backend/reports/`) takip edilir.

## 3. Tüm Deneylerin Kronolojik Sonuç Tablosu

| Deney | Modeller | Hedef | Test sonucu | Ana bulgu |
|---|---|---|---|---|
| Günlük V2 | XGB %25 + LGBM %25 + LSTM %50 + TF-IDF haber | 5 seans (+%2 AL / −%3 SAT / TUT) | %39,80 doğruluk (279k örnek) | Sürekli AL'ın AL F1'ini (%50,2) geçemedi; haber sıfırlanınca olasılıklar 6 ondalıkta değişmedi. |
| Intraday 5 dk | XGB %37,5 + LGBM %37,5 + LSTM %25 | Sonraki 5 dk yönü (SAT/TUT/AL) | %49,56 doğruluk (206k örnek) | 2 satırlık kural ("sabitse TUT, değilse tersi") %45,4 veriyor; kazancın çoğu kademe (tick) mikro yapısı. |
| Forward hibrit | LGBM %50 + PatchTST %25 + TFT %25 (ve TCN+GRU) | Sonraki 5 dk yönü (16–17 Ara) | %50,97 (haber maskelenince %50,98) | Haber 24.350 satırın yalnızca 2.714'ünde var, 2 karar değiştirdi. 5 bp maliyetle 30 seans getiri −%16,96. |
| Global hibrit | CatBoost %50 + TCN+GRU + makro/emtia %50 | Sonraki 5 dk yönü (16–18 Ara) | %50,64 (18 Ara: %49,39) | Her 5 dk'da piyasa çoğunluk yönünü önceden kesin bilen kahinin tavanı bile %49,1; makro veri bu tavanı kıramaz. |
| **V3 Eski AL denetimi** | Intraday 5 dk dondurulan test çıktısı | En yüksek %0,1 AL olasılığı (207 sinyal) | %80,2 yön isabeti, **−135,8 bp net** | Medyan hisse fiyatı **0,71 TL**, gidiş-dönüş maliyet **160,2 bp**, kârlı işlem **%0,0**. Yüksek isabet ucuz hisse kademe sıçramasıymış. |
| **V3 60 dk sıralama** | LightGBM Huber (`huber_31`, 41 nedensel özellik) | 60 dk piyasa-üstü getiri (`excess`, ertesi bar açılış→+60 dk) | Test IC **+0,0861** (likit 150: **+0,0664**); İleri IC **+0,1138** (likit 150: **+0,1378**) | Gerçek out-of-sample brüt alfa var (test: **+%5,15 brüt** vs endeks −%6,72; +10,1 bp/saat alfa), ama 15,8 bp saatlik maliyetle net **−%12,86** (`trade=False`). |
| **V3 KAP olay analizi** | `kap/events.csv.gz` + 5 dk barlar (339 seans içi olay) | KAP yayınından sonraki ilk bar açılışı → +30/+60 dk | 60 dk pozitif ton: eğitim +11,8 bp, doğrulama −5,1 bp, test −11,4 bp | Pozitif ton genellenmedi; tüm gruplarda maliyet sonrası net −24 ila −74 bp. |
| **V4 2 haftalık sıralama + tampon** | LightGBM Huber (`h10_huber_liq`, 59 nedensel özellik, `top=10, keep=20`) | 10 seans açılıştan açılışa piyasa-üstü getiri (2025–2026 test) | Test IC **+0,0950** (likit-100: **+0,0792**); 10-faz net **−%13,0** vs likit-100 **−%22,1** (+9,1 puan, IR +0,32) | Maliyet duvarı aşıldı (tampon devri %52→%29,5, maliyeti 8,8 bp'ye çekti); fakat pasif **XU100 +%9,4**'ün gerisinde kaldı, −%53 maks. düşüş, tek faktör (düşük oynaklık) yoğunlaşması ve sert faktör rotasyonu görüldü. |

## 4. V3 ve V4 Dosya Haritası

- `bist-app-backend/package/v3.py` — Saf fonksiyonlar: BIST kademe tablosu (`tick_size`), maliyet modeli (`side_cost` = 5 bp + yarım kademe), zaman bölümü (`partition`), 41 nedensel özellik (`features`), seans içi 60 dk hedefler (`targets`), likit evren (`liquid_mask`), çakışmayan portföy testi (`backtest`), özet metrikler (`summary`).
- `bist-app-backend/scripts/v3_prepare.py` — `data/intraday/forward/*.csv.gz` → `data/intraday/v3/{x.npy, rows.npz, columns.json, codes.json}` + `reports/v3/data.json`.
- `bist-app-backend/scripts/v3_train.py` — 4 LightGBM adayı (`binary_15`, `binary_63`, `huber_31`, `cost_aware_31`), doğrulama seçimi, `net_of_cost` sıralama ve seçici eşik (`q90`, `q95`) dondurma → `saved_models/v3/{model.txt, policy.json}` + `reports/v3/validation.json`.
- `bist-app-backend/scripts/v3_evaluate.py` — SHA-256 doğrulamalı tek seferlik test (23 Kas – 15 Ara) ve ileri test (16 – 17 Ara) ölçümü → `reports/v3/test.json`.
- `bist-app-backend/scripts/v3_signal_cost.py` — Eski 5 dk modelin en yüksek AL sinyallerinin maliyet testi → `reports/v3/old_signal_costs.json`.
- `bist-app-backend/scripts/v3_kap_events.py` — KAP 30/60 dk nedensel olay çalışması → `reports/v3/kap_events.json`.
- `bist-app-backend/tests/test_v3.py` — 9 birim testi (kademe, nedensellik/sızıntı testi, seans sınırı, gerçekleşmeyen giriş, eşikli backtest, KAP zamanlaması).
- `bist-app-backend/reports/v3/README.md` — Tam V3 raporu.
- `bist-app-backend/package/v4.py` — Günlük panel, 59 nedensel/kesitsel özellik (`features`), açılıştan açılışa `H=5`/`H=10` hedefleri (`targets`), sınır temizlikli bölünme (`partition`), tamponlu portföy testi (`backtest_hysteresis`), risk/getiri özeti (`perf_summary`).
- `bist-app-backend/scripts/v4_prepare.py`, `v4_train.py`, `v4_evaluate.py` — 2000–2026 V4 veri hazırlığı, 6 aday + 5 baz kural doğrulama seçimi (2023–2024) ve SHA-256 doğrulamalı 2025–2026 tek seferlik testi (XU100/USD/maliyet/tampon kırılımıyla).
- `bist-app-backend/tests/test_v4.py` — 4 birim testi (nedensellik, açılış-açılış hedefi, sınır temizliği, tamponun devri/maliyeti sıfırlaması).
- `bist-app-backend/reports/v4/README.md` — Tam V4 raporu (`data.json`, `validation.json`, `test.json`).
- `bist-app-backend/package/services/ranking_service.py`, `package/routers/rankings.py`, `tests/test_rankings_api.py` — V4 (ana) ve V3 (deneysel 60 dk) SHA-256 doğrulamalı FastAPI servis/router katmanı ve API testleri.
- `bist-app-backend/data/forecasts/paper_2026-12-18.json` — 18 Aralık 2026 17.25 itibarıyla canlı V2, V3 ve V4 kâğıt işlem kayıt defteri.

## 5. Kesin Araştırma ve Mühendislik Kuralları (İhlal Etmeyin)

1. **Sızıntı yasağı:** Rastgele train/test bölmesi, gelecek çubuk bilgisi, tüm veriyle ölçekleme veya kapanış fiyatından o çubuğun kendi kapanışında alım varsaymak yasaktır. Giriş en erken karar çubuğundan sonraki çubuğun açılışıdır (`open[t+1]`).
2. **Testi dondurmadan görme:** Model, hiperparametre, portföy boyutu ve eşikler yalnızca `valid` döneminde seçilir, SHA-256 özetiyle `policy.json`'a yazılır ve `test` / `forward` yalnızca bir kez ölçülür. Test sonucunu görüp geri dönüp ayar değiştirmeyin.
3. **Maliyet zorunluluğu:** Herhangi bir strateji iddiasında en azından `5 bp komisyon + yarım BIST kademesi` (yön başı) düşülmeden kârlı denilemez.
4. **%85 doğruluk hedefi gerçekçi değildir:** Tüm hisse ve barlarda yön doğruluğu için %85 pratikte imkânsızdır. Kıyas ölçütü her zaman basit kurallar (`reversal`, `momentum`, eşit ağırlıklı endeks) ve maliyet sonrası net getiridir.
5. **Dürüst raporlama:** Strateji maliyet sonrası para kaybediyorsa `trade = false` olarak bırakın ve açıkça raporlayın.

## 6. Tekrar Edilmemesi Gereken Çıkmazlar ve Mantıklı Sonraki Adımlar

**Tekrar etmeyin (zaten denendi ve elendi):**
- 5 dakikalık ham yön tahmininde yeni sinir ağı / boosting mimarisi denemek (XGBoost, LightGBM, CatBoost, LSTM, PatchTST, TFT, TCN+GRU hepsi ~%50'de toplandı).
- Günlük/saatlik makro (altın, petrol, kur, RSS) verisini 5 dakikalık çubuklara yapıştırıp doğruluk artışı beklemek.
- Doğrudan `excess > cost` ikili hedefiyle sıralama eğitmek (yön sinyali yerine ucuz kademe/oynaklık seçip IC'yi 0,006'ya düşürüyor; maliyeti eğitim hedefine değil karar anındaki sıralamaya `score − 2×side_cost` olarak koymak çok daha etkili).
- Kısa vadeli (5–60 dk) saat başı tam portföy devirli piyasa emri stratejileri (saatlik ~16 bp maliyet, +10 bp brüt alfayı yutar).

**Gerçekten anlamlı olabilecek sonraki adımlar (eğer kullanıcı isterse):**
1. **Çok faktörlü portföy + piyasa/trend filtresi (V4 üzerine):** V4'te 2023–2024'te düşük oynaklık, 2025–2026'da 60 günlük momentum baskın çıktı; tek faktöre yaslanan 10 hisseli yoğun portföy yerine **20–30 hisseli**, **düşük oynaklık + orta vadeli momentum** harmanlı veya **piyasa-nötr / nakde geçiş (XU100 200-günlük trend) risk yönetimli** kurgu test edilebilir.
2. **Tarihsel (point-in-time) temel analiz verisi:** Aylık (20 seans) ufukta asıl kalıcı alfa kaynağı olan geçmiş dönem F/K, PD/DD, özkaynak kârlılığı ve nakit akışı verileri (güncel `statements.csv` yerine geçmiş bilanço arşivi) eklendiğinde aylık kesitsel sıralama anlam kazanır.
3. **Veri kaynağı yükseltme (gün içi istenirse):** Gerçek alış-satış kademesi (L1/L2 emir defteri), işlem bazlı akış (order flow) ve çok yıllık gün içi geçmiş (ücretli BIST veri sağlayıcısı) olmadan gün içi kısa vadede piyasa emriyle net pozitif getiri zordur.
4. **Web uygulaması / SPK uyumu:** V4 varsayılan API modelidir ve V3 deneysel (`/rankings/v3`, `trade_enabled=false`) olarak eklenmiştir; arayüzde "yatırım tavsiyesi / garantili AL-SAT" değil, "göreceli sıralama ve araştırma aracı" olarak konumlandırılmalıdır.
