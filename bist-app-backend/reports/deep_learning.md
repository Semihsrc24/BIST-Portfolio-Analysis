# Derin öğrenme deneyi

> **Tarihsel deney.** Aşağıdaki demo ve sunucu komutları eski sürüm içindir. Güncel servis `auto`, `v4`, `v2` ve `base` seçeneklerini destekler. [V4 kurulumunu](../../README.md) ve [eski ağırlıkların durumunu](model_archive.md) ayrı inceleyin.

## Sonuçlar

Eğitimde NVIDIA RTX 4050 ve PyTorch 2.8 kullanıldı. [Haber doğrulamasında](bert.json) BERTurk 29.603 başlığın %77,81’ini doğru sınıflandırdı. Makro F1 0,704 oldu. Aynı başlıklarda önceki TF-IDF modeli %76,81 ve 0,693 elde etti.

Fiyat doğruluğu 21 Nisan – 4 Aralık 2026 arasındaki tüm tahminleri içerir. Son hedef kapanışı 11 Aralık. Sütunlarda önce takip edilen 30 hisse, sonra bunlara 12 kontrol hissesinin eklendiği toplam yer alır.

| Yöntem | 4.545 tahmin | 6.417 tahmin | Genel makro F1 |
| --- | ---: | ---: | ---: |
| Ağaçlar | %37,54 | %37,98 | 0,347 |
| Önceki hibrit | %37,32 | %37,70 | 0,340 |
| Fiyat GRU | %35,45 | %35,59 | 0,323 |
| Piyasa verili GRU | %29,50 | %29,76 | 0,242 |
| Piyasa verili TCN | %32,04 | %30,95 | 0,258 |
| Ağaçlar ve sinir ağları | %33,03 | %32,54 | 0,275 |
| Ağaçlar, sinir ağları ve BERTurk | %32,52 | %32,16 | 0,271 |
| Ağaçlar ve BERTurk | %37,54 | %37,99 | 0,347 |
| Aylık yeniden eğitim ve BERTurk | %37,16 | %37,88 | 0,352 |
| Aylık eğitim, son 90 gün düzeltmesi ve BERTurk | %37,95 | %39,86 | 0,397 |

[Sinir ağı deneyinde](deep.json) geçmiş doğrulama kaybı üç ağ için de ilk turda en düşüktü. [Karışım ağırlıkları](sequence_fit.json) ilk doğrulama dönemine göre seçildi. Ağların dahil edilmesi sonraki dönemde doğruluğu düşürdü. [İki aşamalı sınıflandırıcı](two_stage.json) fiyatla %36,78 ve piyasa verisiyle %32,16 elde etti.

[Aylık deneyde](rolling.json) her ayın ilk tahmininden önce gerçekleşmiş hedeflerle 70 hisse üzerinde yeniden eğitim yapıldı. Ek 18 hisse eğitime girmedi. 90 günlük sınıf oranları, eğitim oranları yönünde 1.000 gözlem ağırlığıyla yumuşatıldı. Olasılıklar güncel ve eğitim oranları bölümünün kareköküyle çarpılıp yeniden normalize edildi. BERTurk katsayıları geçmiş doğrulamadan alındı. Aynı deneyde haber etkisi olmadan genel doğruluk %39,75 oldu. Haber eklemenin farkı yedi doğru tahmindi. Sabit TUT kuralı 42 hissede %36,90, takip edilen 30 hissede %38,72 aldı. Bu dönemi gördükten sonra yeni yöntemler denendiği için sonuçlar keşif niteliğindedir.

## Yeni arşiv ve ileri test

[İlk arşiv](../data/raw/bist_ohlcv_10y.csv) 20 Nisan 2026'da sona ermişti. Yeni arşivde 88 hissenin her birinde 14 Aralık kapanışı var. 319.401 kaydın 6.488'inde hacim sıfırdı, 17 fiyat satırı tutarsızdı. Çift veya çelişen anahtar yoktu. [312.896 temiz fiyat kaydı](current.json) üzerinden güncel ağaç modeli [294.263 etiketli örnekle](current_fit.json) eğitildi. 14 Aralık'ta bilinen son beş seanslık hedef 7 Aralık girdisine ait. Bu sürüm önceki dönem testine sokulmadı.

14 Aralık için 30 tahmin sonuçlar bilinmeden kaydedildi. 27 tahminde uygun haber vardı. 27 SAT ve 3 TUT üretilmesi tek yönde yoğunlaşmaya işaret ediyor. Bu tek günün çıktısı başarı ölçümü değildir. İşlem maliyetleri ve getiriler değerlendirilmedi.

## Hedef ve karşılaştırma

Son gözlenen kapanıştan beş işlem seansı sonraki getiri −%3 veya daha düşükse SAT, +%2 veya daha yüksekse AL, aradaysa TUT. Her satır tek bir hisse ve tahmin tarihidir. Eşikle örnek elenmez. Haber bulunmayan günlerde yalnızca fiyat ve mevcut piyasa girdileri kullanılır. Hedef sınıf sayısı, fiyat sınırları ve tahmin ufku önceki deneyle aynıdır.

Hisse gruplarının tamamı daha önce incelendi. Bu çalışma geçmiş veride karşılaştırmadır. Gerçek ileri test için modeli sabitleyip daha sonraki tarihlerdeki tahminleri sonuçlar belli olmadan kaydetmek gerekir. Kullanılan RSS geçmişi eksik olabilir. Bugünkü şirket listesinden geriye gidildiği için seçilim yanlılığı da mümkündür.

## Yöntem

- [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased) ağırlıkları sabit tutuldu. En fazla 64 parçadan oluşan başlıkların son katman vektörleri dolgu konumları dışarıda bırakılarak ortalandı. 768 boyutlu temsilden 192 gizli birim ve üç duygu sınıfıyla finans sınıflandırıcısı eğitildi. [Türkçe finans başlıkları](https://huggingface.co/datasets/ituperceptron/turkish-financial-sentiment-256k) tekilleştirildi. Eğitim 2018–2020, doğrulama 2021 dönemine aittir.
- GRU, son 20 gözlenen seansı iki tekrarlayan katmanda işler. TCN, yalnızca sola dolgu yapan dört evrişim katmanında 1, 2, 4 ve 8 genişleme oranlarını kullanır. Ağlar son günün özelliklerini de doğrudan sınıflandırıcıya verir.
- Fiyat kolunda 38 teknik değişken kullanılır. Piyasa kolunda BIST 100, USD/TRY, altın, Brent ve VIX için 1, 5 ve 20 günlük getiriler, 20 günlük oynaklık ve hissenin BIST 100'e göre üç göreli getirisi eklenir. Toplam 61 girdi vardır. BIST 100 için aynı kapanışa, diğer seriler için yalnızca önceki tarihlere izin verilir. Yedi takvim gününden eski veri ve eksik değerler eğitim ortalamasına eşitlenir.
- Ölçekleyicinin parametreleri sadece eğitim satırlarından hesaplanır. Eğitim hedefleri 12 Haziran 2024’ten öncedir. Ağların eğitim turu, sınıf oranı düzeltmesi ve olasılıkların birleşim ağırlıkları 12 Haziran 2024 – 30 Haziran 2025 tarihli doğrulama tahminlerinde logaritmik kayıpla belirlenir. Ağırlıkların toplamı birdir.
- Son üç takvim günündeki tek şirketle eşleşen haberler kullanılır. Tahmin gününün haberleri dışarıda kalır. Bir günlük yarı ömürle ağırlıklandırılan olumlu ve olumsuz olasılıkların farkı, doğrulama tahminlerinden öğrenilen katsayılarla fiyat modelinin log olasılıklarını günceller.
- Son eğitimde 20 Nisan 2026 dahil bilinen hedeflerle ağlar tekrar eğitilir. Değerlendirmede aynı tarihli şirketler birlikte örneklenir. Örtüşen beş günlük hedeflerin etkisini hesaba katmak için 10 seanslık bloklarla 2.000 yeniden örnekleme yapılır. Aralıklar bu gözlem dönemine özgüdür.

## Yeniden üretme

Temel ve genişletilmiş modellerin eğitimini [ana belgede](../../README.md) anlatıldığı gibi tamamlayın. Haber arşivi ve iki RSS dosyası gerekir. Veri sağlayıcılarının geçmiş kayıtları değişebildiği için daha sonraki indirmeler aynı sonuçları vermeyebilir.

Depo kökünde sanal ortamı etkinleştirdikten sonra aşağıdaki adımları çalıştırın. Eğitimde kullanılan Windows CUDA sürümü için ilk komut isteğe bağlıdır. CPU ortamında bu adımı atlayın.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-nlp.txt
cd bist-app-backend
python -m scripts.download_macro
python -m scripts.prepare_sequences
python -m scripts.two_stage
python -m scripts.download_bert
python -m scripts.train_bert
python -m scripts.score_bert
python -m scripts.train_temporal
python -m scripts.evaluate_temporal
python check_stats.py
```

## Hazır modelle çalıştırma

Demo paketinde sınıflandırıcı, üç ağ ve birleşim katsayıları bulunur. BERTurk temel ağırlıkları ayrıca indirilir. PowerShell’de etkin sanal ortamla depo kökünden çalıştırın.

```powershell
python -m pip install -r requirements-nlp.txt
cd bist-app-backend
python -m scripts.download_bert
$env:BIST_MODEL_VARIANT="current"
$env:BIST_SERVE_WEB="1"
python -m uvicorn package.main:app --port 8001
```

Web arayüzü [yerel sunucuda](http://127.0.0.1:8001) açılır. `BIST_MODEL_VARIANT=expanded` ile önceki hibrit model çalışır. Değişiklikten sonra API yeniden başlatılmalıdır. Arşiv modunda haber kullanılmaz. `model_variant` kullanılan sürümü, `missing_indicators` son gözlemde eksik olan serileri gösterir.

`current` son kapanışa kadar eğitilen ağaç modelini ve BERTurk’ü kullanır. `bert` sabit fiyat modeli ile BERTurk'ü, `deep` ise GRU ve TCN içeren deneysel karışımı açar. Hafif kurulum için `expanded` yeterlidir. API gün içi verileri fiyat sinyallerinden çıkarır. İstanbul saatiyle 19.00 sonrası tarihli günlük bar sunucuda mevcutsa o günün kapanışı kullanılır. Tatillerde eksik kapanış varsa canlı sinyal verilmeyebilir.

### Arşivi yenileme ve gerçek ileri ölçüm

Aşağıdaki komutlar elle çalıştırılır. Yeni veri indirmesi ilk deneyin test dosyalarını değiştirmez. Aylık deneyi tekrarlamak için sabit 2026 veri ve haber dosyaları ile aynı arşiv sürümünü kullanın.

```powershell
python -m scripts.refresh_history
python -m scripts.rolling
python -m scripts.train_current
$env:BIST_MODEL_VARIANT="current"
python -m scripts.forward_log --record
python -m scripts.forward_log
```

`--record` yalnızca günün tamamlanmış canlı kapanışıyla kayıt yapar. Aynı tarihte var olan kaydı değiştirmez. Beş işlem seansı geçtikten sonra veriyi `scripts.refresh_history` ile yenileyip `scripts.forward_log` ile puanlayın. Eksik, tamamlanmamış ve sinyal üretilemeyen örnekler ayrı gösterilir. Demo ZIP’inde haber metinleri bulunmaz. İlk eğitim için orijinal arşiv ve RSS verileri ayrıca indirilmelidir.
