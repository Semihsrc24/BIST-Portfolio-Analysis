# Veri kalitesi ve model değerlendirmesi

[14 Aralık güncellemesi, derin öğrenme ve aylık deney](deep_learning.md)

## Genişletilmiş model ve kontrol grubu

48 sembol için en fazla 15 yıllık 160.707 fiyat kaydı indirildi. Tam kopya ve çelişkili anahtar bulunmadı. 3.053 sıfır hacimli kayıt ve 8 tutarsız fiyat kaydı elendi. ENKAI ile SAHOL önceki gruplarda olduğu için ek eğitimden çıkarıldı. 20 Nisan 2026 sonrasını ayırınca 142.723 ek fiyat kaydı kaldı. Gösterge ve hedef pencerelerinden sonra 46 şirketten 133.109 etiketli örnek, 24 şirketin 54.411 örneğine eklendi. En son eğitim hedefi 20 Nisan 2026. Tarihsel listede bugün de işlem gören şirketler ağırlıkta olduğundan seçilim yanlılığı olabilir.

Fiyat modeli aynı 34 özellik ve önceki zaman doğrulamasında seçilen ayarlarla yeniden eğitildi. Geçmiş doğrulamada haberle eşleşen 5.390 tahmin üzerinden birleşim katsayıları öğrenildi. Kaynaklar arasında değişen haber hacmine bağımlılığı azaltmak için yeni sürüm yalnızca olumlu ve olumsuz olasılıkların yaş ağırlıklı farkını kullanıyor.

| 24 hissede aynı 3.609 tahmin | Doğruluk | Makro F1 |
| --- | ---: | ---: |
| Önceki hibrit | %35,47 | 0,294 |
| Genişletilmiş eğitim, tüm haber özellikleri | %35,88 | 0,304 |
| Genişletilmiş eğitim, duygu farkı | %36,85 | 0,313 |
| Duygu farkı ve ters karekök sınıf ağırlığı | %36,27 | 0,356 |

Varsayılan hibrit sürüm olasılığı en yüksek sınıfı seçiyor. İlk grupta SAT sınıfını yalnızca 54/1.268 kez bildi. Sınıf ağırlığıyla bu sayı 299’a çıktı ancak genel doğruluk azaldı. Bu seçenek deney olarak kaldı. [Ayrıntılı çıktılar](expanded.json) ve [karar kuralları](decisions.json).

21 Nisan – 4 Aralık 2026 aralığında 24 + 6 hissede 1.696/4.545 doğru (%37,32). Model sabitlendikten sonra aynı tarihler için 12 farklı şirkette 723/1.872 doğru (%38,62). Kontrolde 260 tahminde haber vardı. Toplam 42 şirkette filtre uygulanmadan hibrit 2.419/6.417 (%37,70), yalnız fiyat 2.437/6.417 (%37,98) ve sabit TUT 2.368/6.417 (%36,90). Haber eklemenin doğruluk katkısı görülmedi. Aynı günün hisseleri ve beş günlük pencereler ilişkili olduğu için her satır bağımsız deney sayılamaz. İlk iki grupta sonuçları gördükten sonra geliştirme yapıldı. [12 hisselik kontrol](control.json) şirket çeşitliliğini sınar. Yeni bir piyasa dönemi için başarı garantisi vermez.

Aşağıdaki deneyler ilk 24 hisseyle eğitilen temel sürümün gelişimini kaydeder.

## Keşifsel veri analizi

`symbol + date` anahtarı kullanıldı. Kodlar büyük harfe çevrildi ve .IS eki standartlaştırıldı. Aynı fiyat ve hacim kaydının kopyası bir kez tutulur. Aynı anahtarda çelişen iki farklı kayıt varsa seçim yapılmaz, o anahtar eğitimden çıkarılır. Orijinal dosyalar korunur.

| Kaynak | Satır | Tekrar | Çelişkili satır | Sıfır hacim | Kalan |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 yıl | 60.469 | 0 | 0 | 972 | 59.497 |
| 3 yıl | 19.803 | 0 | 0 | 64 | 19.739 |
| Önceki eğitim tablosu | 19.133 | 0 | 0 | 17 | 19.116 |
| Ayrı ileri test için 2 yıl | 12.000 | 0 | 0 | 156 | 11.844 |

Eski eğitim tablosundaki sayılar yalnız fiyat ve hacim sütunlarının denetimidir. Etiketler sıfırdan oluşturuldu. Üç yıllık dosyadaki 19.739 temiz anahtarın tamamı on yıllık dosyada da bulundu. OHLCV farkları bağıl 10⁻⁶ ve mutlak 10⁻⁸ toleransı içinde. Dosyalar birbirine eklenmedi.

On yıllık veri 20 Nisan 2016 – 20 Nisan 2026 aralığını kapsıyor. Geçersiz tarih, eksik veya sonsuz OHLCV, negatif hacim ve tutarsız fiyat aralığı bulunmadı. Sıfır hacimlilerin 63’ünde en yüksek ve en düşük fiyat farklıydı. İleri test dosyasındaki 156 sıfır hacimli satırın tamamı SASA’ya ait. Sıfır hacim tek başına kalıcı kapanış gerekçesi sayılmadı.

| Ardışık geçerli kapanışlar arasındaki değişim | %1 | %25 | Medyan | %75 | %99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 yıl | −%6,74 | −%1,21 | %0 | +%1,42 | +%7,76 |
| 3 yıl | −%6,82 | −%1,44 | %0 | +%1,59 | +%8,06 |

10 yıllık dosyada mutlak değişimi %20’yi aşan 14 gözlem işaretlendi. AYGAZ 1 Eylül 2022 (+%72,53) ve HEKTS 9 Eylül 2024 (−%64,85) ayrıca incelenmeli. Kurumsal işlemler ve veri boşlukları kontrol edilmeden uç fiyatlar otomatik silinmedi. Hesaplar kapanış fiyatını kullanır, temettü dahil toplam getiriyi ölçmez.

### Kapanan şirketler ve değişen kodlar

[Borsa İstanbul’un pay piyasası verilerinden](https://borsaistanbul.com/veriler/pay-piyasasi-verileri) 14 Aralık 2026’da 183 kapanmış kod ve 168 kod değişikliği okundu. [Yerel tablo](../data/symbol_events.json) ve [güncelleme betiği](../scripts/update_symbols.py) depoda. [KOZAL değişikliği](https://www.kap.org.tr/tr/Bildirim/1519372) 24 Kasım 2025’ten itibaren TRALT olarak uygulanır.

- Bilinen kalıcı kapanışlar güncel sorgulardan elenir. Tarihli kapanıştan önceki geçerli gözlemler eğitimde korunur. Tarihi boş kayıtlarda geriye dönük kapanış günü uydurulmaz.
- Geçici duruş ve ağ hataları kalıcı kapanış olarak kaydedilmez. Canlı sinyal için İstanbul saatinde önceki hafta içi gününün kapanışı aranır. Tatil sonrasında bu ihtiyatlı kontrol geçerli sinyali de atlayabilir. Güncel işlem durdurma bültenlerinin tamamı izlenmez.
- Eğitim sepetindeki 24 kodda kalıcı kapanış eşleşmesi yoktu. Tarihsel endeks üyelikleri, aynı kodun yeni şirketçe kullanımı ve kottan çıkan bütün şirketlerin geçmiş verileri kapsam dışı. Hayatta kalma yanlılığı sürebilir.

## Fiyat modeli ve deney tasarımı

Her hisse için o gün ve öncesinden 34 özellik hesaplanır. En uzun ortalama 200 geçerli kapanış gerektirir. Hedef beşinci seans sonundaki değişimdir. En az %2 artış AL, en az %3 düşüş SAT, aradaki sonuç TUT olarak etiketlenir. Beşinci seansa kadar paneldeki ortak işlem tarihlerinden biri eksikse o örnek atılır. Tüm hisselerde eksik bir gün bu yolla tespit edilemez.

54.411 etiketli gözlemin son %20’si işlem tarihine göre ayrıldı. Sınırı aşan 120 hedef elendi. Geliştirmede 43.353, ilk testte 10.938 örnek kaldı. Genişleyen üç doğrulama penceresinde her eğitimin son hedef tarihi bir sonraki pencerenin başlangıcından önceydi.

- Önceki sürüm 20 özellikle SAT, TUT ve AL kararlarına 1,7 / 1,0 / 1,1 ağırlık veriyordu. Yeni sürümde doğruluk için en yüksek olasılık seçiliyor. Random Forest karşılaştırması önceki 20 özelliği kullanıyor.
- Altı XGBoost ve LightGBM ayarı geçmişte karşılaştırıldı. 34 özellikli çiftin ortalaması doğrulamada %42,95 aldı. 180 kapanışın gerçekleşmiş beş seanslık sınıf oranlarına göre olasılık düzeltmesi ile %45,02’ye çıktı. Düzeltme gücü 0,75 ve sıcaklık 1,25 seçildi. Bunlar seçim için kullanılan sonuçlardır.
- BIST 100 ve gecikmeli dolar/TL verileriyle denenen üç ek ayarın en iyisi doğrulamada %40,65 aldı. Bu veriler servise eklenmedi. [Endeks deneyi](market_experiment.json).
- 12 Haziran 2024 – 13 Nisan 2026 aralığında eski modelin doğruluğu %35,93, yeni fiyat modelinin %38,14 ve sabit TUT kuralının %39,20 oldu. Ardından 20 Nisan 2026’ya kadar sonuçları bilinen örneklerle nihai fiyat modeli eğitildi.

## Haberlerden hibrit tahmine

[İTÜ Perceptron Türkçe finans duygu veri seti](https://huggingface.co/datasets/ituperceptron/turkish-financial-sentiment-256k) 255.849 tarihli satır içerir. Veri sağlayıcısının etiketleri duygu sınıfı olarak kullanıldı. Her başlık standartlaştırıldı ve tekrar edenler eğitimden ayrıldı.

| Duygu modeli | Değer |
| --- | ---: |
| 2018–2020 eğitim başlığı | 84.294 |
| 2021 değerlendirme başlığı | 29.603 |
| TF-IDF tekli ve ikili kelime öbekleri | 50.000 |
| En sık etiketi seçen kural | %68,21 |
| Lojistik regresyon doğruluğu | %76,81 |
| Makro F1 | 0,693 |

Haber tonu sınıflandırması fiyat hareketinden ayrı ölçülür. Sadece başlık metni kullanılır. Şirket adı veya kodu birden fazla hisseyle eşleşen başlık tahmine katılmaz. İstanbul saatinde fiyat tarihinin başlangıcından geriye doğru 72 saat taranır. Aynı başlık pencere içinde bir kez sayılır. Aynı gün ve gelecek gün haberleri dışarıda kalır. Haberlerin ağırlığı 24 saatte yarıya iner.

Hisse başına ortalama pozitif ve negatif olasılık farkı, nötr olasılığı, logaritmik haber adedi ve haber bulunma göstergesi hesaplanır. 5.390 haberli gözlemde, geçmiş doğrulama tahminlerinin log olasılıklarına eklenecek katsayılar L2 düzenlemeli çok sınıflı log loss ile öğrenildi. Birleştirme eğitiminin son hedefi 11 Haziran 2024. Habersiz satırlarda fiyat modeli aynen korunur. Arşiv testinde 12 Haziran 2024 – 1 Temmuz 2025 aralığındaki 6.264 örneğin 1.601’inde haber vardı. Doğruluk %37,13’ten %37,34’e çıktı.

## 2026 sonuçları

21 Nisan – 4 Aralık 2026 tarihli tahminlerin son hedefi 11 Aralık. Google Haberler RSS üzerinden 30 hisse için eşleşen 6.897 başlık değerlendirildi. RSS aramasının geçmişe dönük kapsamı sınırlıdır. Bazı zaman damgaları yaklaşık olabilir. Sonradan düzeltilen haberler ve arama sıralaması nedeniyle bu deney canlı işlem simülasyonu sayılamaz. Geliştirme sırasında bu tarih aralığı daha önce de incelendi. Altı ek hisse eğitim dışında tutuldu ancak aynı piyasa günlerini paylaşıyor.

| 24 hissede 3.609 örnek | Doğruluk | Makro F1 | Makro ROC-AUC | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Sabit sınıf oranları, karar TUT | %38,38 | 0,185 | 0,500 | 1,140 |
| Random Forest | %33,47 | 0,334 | 0,530 | 1,104 |
| Önceki model | %32,89 | 0,328 | 0,529 | 1,127 |
| Güncel fiyat modeli | %36,71 | 0,308 | 0,546 | 1,108 |
| Hibrit | %35,47 | 0,294 | 0,537 | 1,117 |

Haber bulunan 2.312 örnekte 255 karar değişti. Bu alt grupta fiyat modeli %36,63, hibrit %34,69 doğruluk verdi. Tüm grupta 1.268 gerçek düşüşten yalnızca 23’ü hibrit model tarafından SAT olarak sınıflandı. İlk altı ek hissede 936 örneğin 587’sinde haber vardı. Doğruluk fiyat modelinde %38,25, hibritte %38,78 ve sabit TUT kuralında %40,06 oldu.

| Hibrit sınıf olasılığı eşiği | Kalan örnek | Doğru | Doğruluk |
| --- | ---: | ---: | ---: |
| %40 | 2.326 | 824 | %35,43 |
| %45 | 654 | 232 | %35,47 |
| %50 | 92 | 40 | %43,48 |
| %55 | 12 | 8 | %66,67 |
| %60, %65 veya %70 | 0 | 0 | Hesaplanamaz |

%55 eşiği yalnızca 3.609 örneğin %0,33’ünü kapsıyor. Bu sonuç genel başarı olarak kullanılamaz. Beş seanslık pencereler örtüşüyor. İşlem maliyeti, kayma ve strateji getirisi ölçülmedi. Daha güçlü bir değerlendirme için tarihli haberlerin yayımlandığı anda arşivlenmesi ve yeni bir dönemde model sabit tutularak tekrar test edilmesi gerekir.

[Veri kontrolü](data_quality.json) · [Doğrulama](evaluation.json) · [Fiyat karşılaştırması](forward.json) · [Haber tonu](sentiment.json) · [Hibrit deney](hybrid.json). Karışıklık matrislerinde satırlar gerçek, sütunlar tahmin edilen sınıftır. Sıralama SAT, TUT, AL.
