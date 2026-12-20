# Model dosyaları ve yedekler

V4 ve V3 yerel LightGBM modelleriyle çalışır. Aşağıdaki Transformer deneyleri için saklanan raporlar ve kod, çalışan uygulamadan bağımsızdır.

| Model | Dosyalar | Yerel durum |
|---|---|---|
| V4 ve V3 | `saved_models/v4/` ve `saved_models/v3/` altında `model.txt`, `policy.json` | İki model de mevcut. Model dosyalarının SHA-256 değerleri ilgili politikalarla eşleşiyor. |
| PatchTST ve TFT | `saved_models/forward/patch.safetensors`, `fusion.safetensors` | Ağırlıklar eksik. Beklenen SHA-256 değerleri [Forward politikasında](forward/policy.json) saklanıyor. |
| BERTurk | `saved_models/bert/` içinde temel model ve `classifier.safetensors` | Ağırlıklar eksik. [Haber raporunda](bert.json) temel modelin sürümü var. Finans sınıflandırıcısının orijinal özeti kaydedilmemiş. |

## Yerel kontrol ve yedekleme

PowerShell'de proje kökünden çalıştırın. İlk komut dosyaları kontrol eder. İkincisi, bulunan dosyaları yeni bir ZIP'e yazar ve içeriği kaynağıyla karşılaştırır.

~~~powershell
Set-Location bist-app-backend
..\.venv\Scripts\python.exe -m scripts.model_archive
..\.venv\Scripts\python.exe -m scripts.model_archive --backup
~~~

`model_backups/` altındaki ZIP, seçilen model dosyaları ve `sha256.json` içerir. Fiyat arşivlerini, kişisel verileri ve ortam ayarlarını içermez. Geri yükleme için ZIP'i boş bir dizinde açın. Dosya özetlerini doğruladıktan sonra ihtiyaç duyduğunuz model klasörünü `saved_models/` altına alın. V4 ayrıca `data/v2/prices.csv.gz` ve `data/v2/calendar.csv` dosyalarını, V3 ise `data/intraday/v3/` matrisini kullanır.

## Önceki deneyleri yeniden oluşturma

- **BERTurk** için proje kökünde `python -m pip install -r requirements-nlp.txt` ile isteğe bağlı bağımlılıkları kurun. Backend dizininde `python -m scripts.download_bert` kayıtlı sürümün temel modelini indirir. Eğitim verisi `data/processed/headlines.csv.gz` içinden, bu dosya yoksa `data/v2/headlines.csv.gz` içinden okunur. `python -m scripts.train_bert` ayrı bir finans sınıflandırıcısı eğitir ve `reports/bert.json` yazar. Tarihsel sonuçları korumak için bu komutları ayrı bir çalışma kopyasında kullanın.
- **PatchTST ve TFT** için [Forward deneyinin](forward/README.md) orijinal ağ dosyaları veya 15 Aralık 2026'ya kadar olan `data/intraday/matrix/` eğitim verileri gerekir. Mevcut ileri test verileri bu eğitim kümesini karşılamaz. Yeni eğitim, önceki ağırlıkların birebir geri getirildiğini kanıtlamaz. Yeni bir deneyi ayrı bir dizinde ve yeni bir değerlendirme dönemiyle yürütün.

Eski demo ZIP'lerinde bulunan LSTM dosyaları bu modellerle uyumlu değildir. Arşiv kontrolü, kaynak dosyaları yüklemeden ve test dönemini yeniden ölçmeden çalışır.
