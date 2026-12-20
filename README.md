# BIST | Portföy, haberler ve hisse sıralaması

Flutter ve FastAPI uygulamasında portföy, favoriler, fiyat alarmları ve KAP raporları izlenir. **Analiz** ekranında V4, hisseleri 10 seanslık beklenen göreceli getiriye göre sıralar. V3, 60 dakikalık deneysel sıralamadır. Her iki model araştırma amaçlıdır. Otomatik işlem kapalıdır.

## Analiz ekranı ve API

- `BIST_MODEL_VARIANT=auto`, `bist-app-backend/saved_models/v4/policy.json` varsa V4'ü, aksi halde V2'yi seçer. Seçilen modelin dosyaları eksik veya bozuksa analizler kullanılamaz. V4'ü zorunlu tutmak için `BIST_MODEL_VARIANT=v4` kullanın.
- `GET /rankings/status` ile etkin modeli ve işlem durumunu kontrol edin. `GET /rankings/v4`, `GET /rankings/v4/{symbol}` ve `GET /rankings/v3` yerel arşivlerden beslenir. Veri tarihi `as_of` alanındadır. Arşivi yeniledikten sonra sunucuyu yeniden başlatın.
- V4 ile `GET /analyze/{symbol}` ve `GET /signals/all`, `model_mode="ranking"`, `all_rank`, `all_count`, `liquid_rank`, `liquid_count`, `score_bps` ve `trade_enabled=false` döndürür. Genel sıra tüm aktif hisseler içindeki konumdur. Likit-100 dışındaki hisseler için `liquid_rank` boştur. Liste takip edilen hisseleri genel sıralarına göre gösterir.
- Puan, modelin göreceli getiri tahminidir. 100 baz puan 1 yüzde puanına karşılık gelir. V4 sınıf olasılığı, güven yüzdesi veya AL/TUT/SAT önerisi üretmez. Haber ve KAP bilgileri sıralamayı etkilemez. Eski V2 ve temel sınıflandırıcı kendi olasılık alanlarını korur.
- **Uyumluluk için API ile birlikte Flutter istemcisini de güncelleyin.** Eski web derlemeleri eksik alanları sıfır veya TUT olarak yorumlayabilir.

> Yeni geliştiriciler ve yapay zekâ ajanları için tüm deneylerin özeti, kesin kurallar ve devir notu: [AGENTS.md](AGENTS.md)

## V4: Haftalık / iki haftalık kesitsel sıralama ve düşük devirli portföy (2000–2026)

[V4 raporu ve tekrar adımları](bist-app-backend/reports/v4/README.md) · [Doğrulama (2023–2024)](bist-app-backend/reports/v4/validation.json) · [Test (2025–2026)](bist-app-backend/reports/v4/test.json)

26 yıllık günlük BIST arşivinde (631 hisse, 59 nedensel özellik) 1–2 haftalık açılıştan açılışa piyasa-üstü kesitsel sıralama ve pozisyon tutma tamponu (hysteresis) test edildi. 2023–2024 doğrulamasında dondurulan 2 haftalık model (`h10_huber_liq`, `top=10, keep=20`), 2025–2026 testinde tüm hisselerde **+0,0950 IC** (Likit-100'de **+0,0792 IC**) elde etti. Tampon devir hızını %52'den **%29,5**'e, 15 bp/yön varsayımıyla maliyeti dönem başı **8,8 bp**'ye çekerek net getiriyi −%23,3'ten **−%13,0**'a iyileştirdi ve eşit ağırlıklı Likit-100 kıyasını (−%22,1) **+9,1 puan** geçti. Ancak aynı dönemde pasif **BIST 100 (`XU100`) +%9,4** (dolar bazlı −%24,5; V4 −%40,0 USD) getirirken V4 2025'te +%37,4 kazanıp 2026'da −%53,9 düştü (sert faktör rotasyonu ve düşük oynaklık yoğunlaşması).

Yön başına 5 baz puan komisyon ve yarım BIST fiyat adımıyla V4 testinde net sonuç **−%11,66** oldu. Doğrulamadaki göreceli üstünlük işlem izni sağlamaz. Tarihsel raporlardaki `trade=true` eski doğrulama kuralının sonucudur. Serviste işlem kapalıdır.

## V3: 60 dakikalık piyasa-üstü sıralama, maliyet ve KAP olay analizi

[V3 raporu ve tekrar adımları](bist-app-backend/reports/v3/README.md) · [Test ve ileri test sonuçları](bist-app-backend/reports/v3/test.json) · [Eski AL sinyali maliyet denetimi](bist-app-backend/reports/v3/old_signal_costs.json) · [KAP olay analizi](bist-app-backend/reports/v3/kap_events.json)

5 dakikalık ham yön tahmini yerine, 628 BIST hissesinde 41 nedensel özellikle *"bir sonraki 60 dakikada ortalama BIST hissesini hangi hisseler geçer?"* sorusu LightGBM Huber (`huber_31`) ile modellendi. Doğrulamada dondurulan model hiç görülmemiş 17 seanslık testte tüm hisselerde **+0,0861 IC** (likit 150'de **+0,0664 IC**), 16–17 Aralık ileri testinde **+0,1138 IC** (likit 150'de **+0,1378 IC**) elde etti ve basit geri dönüş kurallarını geçti. Likit 150 içinde saat başı en üst 5 hisse seçildiğinde test brüt getirisi **+%5,15** olurken eşit ağırlıklı endeks brüt **−%6,72** düştü (+10,1 bp/saat brüt alfa); ancak yön başı 5 bp komisyon + yarım BIST fiyat adımı (ortalama 15,8 bp) sonrası net getiri **−%12,86** oldu (`trade = false`). Eski 5 dakikalık modelin %80,2 isabetli en güçlü %0,1 AL sinyallerinin medyan fiyatı 0,71 TL, maliyeti 160,2 bp ve net getirisi **−135,8 bp** çıktı. Seans içi 339 KAP duyurusunun 30–60 dakikalık olay analizinde pozitif ton testte genellenmedi ve tüm gruplarda net getiri negatif kaldı.

## Küresel haberler ve emtia fiyatlarıyla hibrit model

[Çevrimdışı proje özeti](bist-app-backend/reports/global/portfolio.html) · [Ortak koşullarda karşılaştırma](bist-app-backend/reports/global/reference.json)

CatBoost ve TCN + GRU birleşimi, şirket eğilimlerini haber duyarlılığı, KAP, finansal oranlar, altın, petrol, kur ve piyasa göstergeleriyle birlikte değerlendirdi. 16–17 Aralık’ta doğruluk %50,64 oldu. Önceki hibrit aynı piyasa ortalamasıyla yeniden çalıştırıldığında %51,15 elde etti. 18 Aralık’ta daha önce değerlendirilmemiş 2.940 örnekte sırasıyla %49,39 ve %48,61 ölçüldü. Tek kısmi seans kalıcı üstünlük göstermiyor. Bu modeller araştırma aşamasındadır.

## Hibrit modelin 16–17 Aralık 2026 testi (ilk arşiv)

Türkçe haber duygu puanları, KAP duyuruları, finansal oranlar ve fiyat özellikleri LightGBM ile işlendi. Bu çıktı PatchTST ve Temporal Fusion Transformer tabanlı zaman serisi modelleriyle birleştirildi. 418 hissede 24.350 tahminin tamamında sonraki beş dakikanın yönü ölçüldü. Güncel haberlerle genel doğruluk %50,97 oldu. AL odaklı ayrı kararda AL F1 %53,28 ve AL recall %75,35, genel doğruluk ise %48,64 oldu. İki seans uzun dönem performansı göstermiyor.

[Proje özeti](bist-app-backend/reports/forward/portfolio.html) · [Deney tasarımı ve sınırlamalar](bist-app-backend/reports/forward/README.md) · [Yeni seansların tüm sonuçları](bist-app-backend/reports/forward/test_rss.json)

## Beş dakikalık verinin katkısı

628 hisseden 3.184.743 temiz beş dakikalık kayıtla XGBoost, LightGBM ve dört katmanlı LSTM eğitildi. Sonraki beş dakikanın yönü 206.396 test örneğinde %49,56 doğrulukla tahmin edildi. AL F1 %49,92 ve AL recall %55,43 oldu. Son hareketin tersini tahmin eden kuralın doğruluğu %44,94 oldu.

Günlük V2 ile karşılaştırma için beş seanslık hedef ayrıca modellendi. Aynı 3.164 hisse ve tarih çiftinde günlük model %34,77, beş dakikalık model %40,80 ve birleşim %41,02 doğruluk elde etti. Bu kısa dönemde sürekli SAT kuralı %41,43 doğruluğa ulaştı. Yeni modeller araştırma aşamasında.

[Deney ve AL eşik analizi](bist-app-backend/reports/intraday/README.md) · [Tarayıcıda açılabilen çevrimdışı rapor](bist-app-backend/reports/intraday/portfolio.html) · [Veri denetimi](bist-app-backend/reports/intraday/audit.json)

## Arşivdeki V2 sınıflandırma deneyi (15 Aralık 2026)

631 hissenin 2.207.079 temiz işlem kaydından 1.979.513 doğrulanmış etiket üretildi. Getiri beş seans sonra en az %2 ise AL, en fazla −%3 ise SAT, arada kalırsa TUT. Testteki her uygun gözlem sayıldı. 2025–2026 tarihli 279.046 örnekte elde edilen sonuçlar aşağıdadır.

| Yöntem | Doğruluk | AL precision | AL recall | AL F1 |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | %39,40 | %36,83 | %48,41 | %41,83 |
| LightGBM | %39,37 | %36,59 | %50,27 | %42,35 |
| LSTM | %40,69 | %38,21 | %38,23 | %38,22 |
| Doğrulamada seçilen birleşim | %39,80 | %36,61 | %55,74 | %44,19 |
| Sürekli AL | %33,49 | %33,49 | %100 | %50,17 |

**%85 hedefi karşılanmadı.** AL sinyallerinin çoğu hedefe ulaşmadı. Bu tabloda V2 için doğrulama döneminde seçilen karar kullanıldı. Yeni kapanışlarla yeniden eğitilen sürümün ileri test puanı henüz yoktur. Bu çalışma araştırma amaçlıdır ve yatırım tavsiyesi içermez.

[Deney tasarımı ve veri denetimi](bist-app-backend/reports/v2.md) · [Tüm sınıf sonuçları](bist-app-backend/reports/v2_results.json) · [Veri kalitesi](bist-app-backend/reports/v2_data.json) · [Testler](bist-app-backend/tests)

## V4 ile yerel web uygulaması

Python 3.12 ve Flutter 3.41.5 ile test edildi. Git deposunda eğitim verileri, model ağırlıkları ve derlenmiş web dosyaları tutulmaz. V4 için backend altında `saved_models/v4/{model.txt,policy.json}` ile `data/v2/{prices.csv.gz,calendar.csv}` gerekir. V3 için `saved_models/v3/` ve `data/intraday/v3/` gerekir. Eski V2 demo ZIP'lerinde V4 yoktur.

PowerShell'de proje kökünden çalıştırın. `.venv` ve Flutter derlemesi hazırsa kurulum ve derleme adımlarını atlayabilirsiniz.

~~~powershell
if (!(Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location bist_mobile_app
flutter pub get
flutter build web --release --no-web-resources-cdn
Set-Location ..\bist-app-backend
$env:BIST_OFFLINE="1"
$env:BIST_SERVE_WEB="1"
$env:BIST_MODEL_VARIANT="v4"
..\.venv\Scripts\python.exe -m uvicorn package.main:app --host 127.0.0.1 --port 8001
~~~

[Web uygulaması](http://127.0.0.1:8001) · [API belgeleri](http://127.0.0.1:8001/docs) · [Model durumu](http://127.0.0.1:8001/rankings/status)

Çevrimdışı modda alarm taraması ve canlı fiyat istekleri kapalıdır. `BIST_OFFLINE=0` piyasa ekranında canlı veri isteklerine izin verir. V4 sıralaması her iki modda da günlük arşivin son seansını kullanır.

## Araştırma arşivi ve testler

V4 için PyTorch veya Transformers kurulumu gerekmez. Eski [BERTurk](bist-app-backend/reports/deep_learning.md) ve [PatchTST/TFT](bist-app-backend/reports/forward/README.md) deneyleri ayrı çalışır. Ağırlıkların durumunu ve yedekleme adımlarını [model arşivi notlarında](bist-app-backend/reports/model_archive.md) bulabilirsiniz.

Aşağıdaki kontrolleri proje kökünde, etkin Python ortamında çalıştırın. `check_stats.py` tarihsel V2 ölçümlerini yazdırır.

~~~powershell
python -m pip install -r requirements-dev.txt
Set-Location bist-app-backend
python -m pytest -q
python check_stats.py
Set-Location ../bist_mobile_app
flutter pub get
flutter test
flutter analyze
~~~

Backend .env.example dosyası yerel ayarlar için şablondur. Kalıcı oturumlar için JWT_SECRET gerekir. Haber servislerinde Google Haberler RSS ve isteğe bağlı NewsAPI kullanılır. SQLite dosyaları ile API anahtarları paylaşılmamalıdır. Eski Git geçmişini yayımlamadan önce önceden takibe alınmış gizli bilgileri ve veritabanlarını temizleyin. Alarm görevi tek sunucu süreci varsayar.
