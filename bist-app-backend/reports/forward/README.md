# BIST hisselerinde hibrit yön tahmini

[Çevrimdışı proje özeti](portfolio.html) · [Karar ağırlıkları](policy.json) · [İlk test](test.json) · [RSS eklenmiş test](test_rss.json) · [Zamansal doğrulama](walk.json) · [Maliyet analizi](simulation.json)

## Araştırma sorusu

Bir sonraki beş dakikalık kapanışın mevcut kapanışa göre artması AL, aynı kalması TUT ve düşmesi SAT olarak etiketlendi. Genel doğruluk tüm sınıflardaki doğru kararların tüm uygun örneklere oranıdır. Haber sınıflandırıcısının başarısı bu hesaba katılmadı. Beş seanslık günlük V2 ayrı bir deney olarak korunuyor.

## İki seanslık ileri tarih testi

16 ve 17 Aralık 2026 için 631 sembol sorgulandı. ISATR, ISKUR ve UMPAS için veri gelmedi. 628 sembolden 418'inde kesintisiz 50 çubuk ve aynı seansta art arda gelen geçerli kapanışlar vardı. 24.350 uygun örneğin tümü değerlendirildi. Güven filtresi uygulanmadı.

| Karar | Doğru tahmin | Doğruluk | AL F1 | AL recall | AL precision |
|---|---:|---:|---:|---:|---:|
| Önceki birleşim | 12.149 | %49,89 | %49,61 | %58,50 | %43,06 |
| Önceki AL odaklı | 11.639 | %47,80 | %52,45 | %74,86 | %40,36 |
| Yeni teknik LightGBM | 12.410 | %50,97 | %45,78 | %46,00 | %45,57 |
| Hibrit | 12.411 | %50,97 | %45,54 | %45,21 | %45,87 |
| AL odaklı hibrit | 11.845 | %48,64 | %53,28 | %75,35 | %41,21 |

%85 doğruluk hedefine ulaşılamadı. AL odaklı hibrit 7.571 yükselişin 5.705'ini yakaladı. 13.844 AL kararından 8.139'u yanlış çıktı. Yeni teknik model ile hibrit arasındaki bir doğru karar farkı, haberlerden kaynaklanan güvenilir bir artış göstermiyor. Önceki birleşimin eğitim dönemi ve girdi seti de farklı.

## Haberlerin katkısı

V2 deneyinin Türkçe TF-IDF ve lojistik regresyon modelinden pozitif ve negatif olasılık farkı alındı. Hisseye ait son üç günlük haberler içinden en güncel puan ve son yedi günlük KAP duyuruları içinden en son duygu puanı kullanıldı. Aynı yayın saatindekiler ortalandı. Son 180 günde yayımlanan en güncel bilançodan özkaynak oranı, cari oran, net marj, kâr / aktif ve satış büyümesi eklendi. Her kaynağın yayın saati ilgili fiyat çubuğunun başlangıcından önce olmalı. Eksik değerleri LightGBM kendi eksik değer yollarıyla işler.

- İlk testin haber arşivi 15 Aralık'ta sona erdi. Hibrit doğruluğu %50,98 oldu. Daha sonra 29 sembolden 610 ek RSS başlığı, geçmiş yayın zamanlarına göre eklendi. Eğitim, eşikler ve test anahtarları sabit tutuldu. Geçmiş RSS sorgusu haberlerin o saniyede sistemde bulunduğunu kanıtlamaz.
- Güncel tabloda 2.714 tahminde haber, 2.866 tahminde KAP duyurusu, 7.176 tahminde özkaynak oranı vardı. Haber duygu puanı kaldırıldığında hibritin 119 AL olasılığı, 2 sınıf kararı değişti. Haber puansız doğruluğu %50,98 oldu. AL odaklı hibritte 269 AL olasılığı değişti, sınıf kararları aynı kaldı. Bu işlem haber sütununu maskeleyen bir duyarlılık kontrolüdür.
- KAP ve RSS eşleşmeleri sınırlı. Güncel hisse listesi geçmişte kapanan tüm şirketleri temsil etmiyor. Aynı günün farklı hisse hareketleri ve örtüşen 50 çubukluk pencereler bağımsız örnekler sayılamaz.

## Model seçimi

- 2026 dönemindeki 802.333 örneğin 683.317'si eğitim, son 10 işlem gününe ait 119.016'sı doğrulama için kullanıldı. 2–15 Aralık doğrulamasında ağırlıklar ve karar maliyetleri seçildi. İki yeni seansa bakılmadan önce modellerin SHA-256 değerleri ve seçimler kaydedildi.
- [2023 dakika arşivi](https://huggingface.co/datasets/umarigan/stock_intraday_data) 3.177.810 satır içeriyor. Dört tekrar, aynı sembol ve dakikada çelişen 33.513 satır, eksik dakikalı gruplar ve geçersiz fiyatlar çıkarıldı. Sembol başına gün içindeki son tam grubun fiyatı ile günlük arşiv fiyatı oranının en az beş günde %10'dan fazla değişmemesi istendi. Bu kontrol yalnızca eski eğitim dönemine uygulandı. 161 hisseden 36.192 ek etiket yalnızca genişletilmiş LightGBM eğitiminde kullanıldı. Kesintisiz çok yıllık gün içi geçmiş sağlanamadı.
- Hibrit kararda %50 genişletilmiş LightGBM, %25 PatchTST tabanlı ağ ve %25 Temporal Fusion Transformer tabanlı ağ kullanıldı. AL odaklı kararda %50 güncel dönem LightGBM ve %50 Temporal Fusion Transformer tabanlı ağ kullanıldı. İki ağ da tek tahmin ufkuna uyarlanmış küçük sınıflandırıcılardır. İkincisinde gözlenen değişkenler için seçim katmanı, LSTM, kapılı artık bağlantılar ve dikkat mekanizması bulunur.
- Karar seçiminde 2 hibrit birleşim ve her biri için 21 maliyet ayarı denendi. Bir seçim doğruluğu en yükseğe çıkarır. Diğerinde doğrulama recall sınırı AL için %60, her sınıf için %20 olup puanın %40'ı doğruluk, %40'ı AL F1, %20'si makro F1'dir. Seçilen AL odaklı kararda SAT puanı 0,85 ve AL puanı 1,20 ile çarpıldı.

## Ek TCN + GRU deneyi

İlk test sonuçları görüldükten sonra 683.317 eğitim örneğiyle ayrı bir ağ eğitildi. Dört nedensel evrişim katmanından sonra GRU ve dikkat mekanizması kullanıldı. Son karar katmanında Türkçe haber ve KAP duygu puanlarıyla beş finansal oranın yanında bunların mevcut olup olmadığı da kodlandı. [Kararlar](tcn_policy.json) on günlük doğrulama döneminden seçildi.

| Yöntem | Doğruluk | AL F1 | AL recall | AL precision |
|---|---:|---:|---:|---:|
| TCN + GRU | %50,80 | %45,29 | %45,23 | %45,34 |
| %75 TCN + GRU ve %25 LightGBM | %50,81 | %44,60 | %43,52 | %45,74 |
| AL odaklı eşit ağırlıklı birleşim | %48,90 | %53,24 | %74,71 | %41,35 |

[16–17 Aralık karşılaştırması](tcn.json) keşif amaçlıdır. [18 Aralık kısmi seans kontrolünde](partial.json) uygulamanın 30 hissesinde saat 15.00'e kadar 300 örnek oluştu. Haber arşivi 17 Aralık sonunda kesildi. %75 TCN + GRU ve %25 LightGBM birleşimi 151 doğru kararla %50,33 doğruluk verdi. AL odaklı birleşim 76 yükselişin 75'ini yakaladı, ancak 255 AL sinyalinden 180'i yanlıştı. Daha dar hisse listesi, farklı piyasa ortalaması ve kısmi gün nedeniyle bu kontrol ilk teste eklenmedi.

## İşlem maliyetleri

Üç adet on seanslık dönemde eğitim penceresi genişletilerek LightGBM yeniden eğitildi. 396.091 tahminde doğruluk %49,89 oldu. Maliyet analizi her AL kararında bir sonraki çubuğun açılışından kapanışına kadar sermayenin 1/631'ini ilgili hisseye ayırıyor. Eksik fiyatlarda işlem yok. Kalan para nakitte tutuluyor. Emir gecikmesi, likidite, fiyat limiti ve piyasa etkisi modellenmedi.

30 seansta masrafsız bileşik getiri %2,89 oldu. Her yönde 5 baz puan maliyet varsayımı altında getiri −%16,96 ve maksimum düşüş −%16,96 oldu. Sıfır risksiz getiri varsayımıyla yıllıklandırılmamış günlük Sharpe −3,35. Ayrı iki seanslık testte aynı maliyetle hibritin getirisi −%1,07, AL odaklı kararın getirisi −%2,16 çıktı. Bu iki gün için Sharpe raporlanmadı. Bunlar varsayımsal sonuçlardır.

## Yerel tekrar

PatchTST ve TFT dosyalarının orijinalliği [deneydeki SHA-256 değerleri](policy.json) ile doğrulanır. Özet ve sayısal raporlar ağırlıklar olmadan okunabilir. [Ağırlıkların durumu ve yedekleme](../model_archive.md).

Python 3.12 ortamına kökteki requirements-deep.txt ve requirements-dev.txt bağımlılıklarını kurun. Komutlar bist-app-backend altında çalışır. Paylaşılabilir özette özel dosyalar, ham veriler ve model ağırlıkları yoktur. Özet sayfasını yalnızca JSON çıktılarından yeniden üretmek için aşağıdaki komut yeterlidir.

~~~powershell
python -m scripts.forward_report
~~~

Tam deney mevcut günlük V2 arşivi, 15 Aralık beş dakikalık matrisleri, önceki modeller ve 16–17 Aralık fiyat kopyası gerektirir. Yeni bir Yahoo Finance sorgusu geçmişteki aynı pencereyi döndürmeyebilir. Yerel arşiv bulunmuyorsa fiyatlar için scripts.forward_download, haberler için scripts.forward_news kullanılır. Üretilen araştırma dosyaları yenileneceği için çalışmayı proje kopyasında yürütün.

~~~powershell
python -m scripts.forward_legacy
python -m scripts.forward_trees
python -m scripts.forward_deep
python -m scripts.forward_select
python -m scripts.forward_score
python -m scripts.forward_score --supplement
python -m scripts.forward_sim
python -m scripts.forward_tcn
python -m scripts.forward_download --partial
python -m scripts.forward_tcn_score
python -m scripts.forward_report
python -m pytest -q
~~~
