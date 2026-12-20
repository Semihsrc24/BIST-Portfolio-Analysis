# KAP verileri ve tahmin doğruluğu

15 Aralık 2026 · [Veri denetimi](kap_data.json) · [Bilanço ve açıklama deneyleri](kap.json) · [Kalibrasyon](calibration.json) · [Piyasa geneli](breadth.json)

**Kalibrasyon ve KAP ile 2.576/6.417 doğru tahmin, %40,14 doğruluk.** Ayrı kalibrasyon modeli 2.594/6.417 ile %40,42 elde etti. Kalibrasyona KAP bilgilerinin eklenmesiyle doğru sayısı 18 azaldı. Aynı 42 hissede önceki sonuç %39,86. Takip listesindeki 30 hissede 1.761/4.545 doğru tahmin elde edildi. %60 hedefine ulaşılamadı.

| Model veya aylık hibrit modele eklenen bileşen | Toplam doğru | Genel doğruluk | 30 hissede doğruluk | Makro F1 | Log kaybı |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aylık fiyat modeli ve BERTurk | 2.558 | %39,86 | %37,95 | 0,397 | 1,0844 |
| Yalnız bilanço oranları eklenince | 2.523 | %39,32 | %36,68 | 0,389 | 1,0861 |
| Yalnız özel durum açıklamaları eklenince | 2.512 | %39,15 | %36,96 | 0,389 | 1,0871 |
| İki KAP kaynağı birlikte, doğrusal düzeltme | 2.490 | %38,80 | %36,08 | 0,383 | 1,0886 |
| Piyasa geneli ve Extra Trees | 2.445 | %38,10 | %35,09 | 0,375 | 1,0923 |
| Kalibrasyon | 2.594 | %40,42 | %39,36 | 0,373 | 1,0906 |
| Yayın haftasını dikkate alan KAP modeli | 2.569 | %40,03 | %38,13 | 0,389 | 1,0832 |
| Kalibrasyon ve KAP modeli | 2.576 | %40,14 | %38,75 | 0,36 | 1,0875 |

21 Nisan – 4 Aralık 2026 arasında 156 işlem günü değerlendirildi. Hedef, beşinci seans kapanışına kadar en az %2 artışta AL, %3 veya daha fazla düşüşte SAT ve diğer durumlarda TUT. Tahminler güven eşiğine, haber varlığına veya bilanço bulunmasına göre elenmedi. 6.417 tahminin o gün kullanılabilir bir bilançosu vardı. 5.751 tahmin için önceki 30 günde en az bir özel durum açıklaması vardı. Daima TUT kuralı genelde %36,90, takip listesinde %38,72 doğru sonuç verdi.

## Sonuç nasıl yorumlanmalı?

Aynı tarihteki hisseler ortak piyasa hareketlerinden etkileniyor ve beş seanslık hedefler örtüşüyor. Tüm hisseleri aynı gün içinde bir arada tutarak ardışık 10 işlem günlük blokları 4.000 kere yeniden örnekledik. Birleşik modelin yaklaşık %95 aralığı %36,74 ile %43,46. Önceki modele göre fark +0,28 yüzde puan. Farkın aralığı -3,10 ile +3,45 yüzde puan arasında ve sıfırı kapsıyor. İyileşmenin yeni bir döneme taşınacağı belirsiz. Bu aralık model seçimi etkisini düzeltmez.

Birleşik model daha fazla TUT tahmini yapıyor. Makro F1 0,397 değerinden 0,36 değerine düşüyor. Aşağıdaki tabloda satırlar gerçekleşen, sütunlar tahmin edilen sınıfı gösterir.

| Gerçek sınıf | SAT | TUT | AL |
| --- | ---: | ---: | ---: |
| SAT | 548 | 1.419 | 415 |
| TUT | 305 | 1.669 | 394 |
| AL | 392 | 916 | 359 |

| Tahminin yapıldığı koşul | Örnek | Önceki hibrit | Kalibrasyon ve KAP |
| --- | ---: | ---: | ---: |
| Raporun ardından ilk 7 gün | 696 | %37,50 | %35,92 |
| Diğer günler | 5.721 | %40,15 | %40,66 |
| Son 7 günde özel durum açıklaması var | 3.001 | %40,45 | %40,79 |
| Son 7 günde özel durum açıklaması yok | 3.416 | %39,34 | %39,58 |

İlk iki satır bilanço tarihine, son ikisi özel durum açıklamasına göre ayrı gruplamalar. Dört satırın toplamı iki kez aynı örnekleri içerir.

## Verinin kaynağı ve doğrulama

- [KAP şirket listesi](https://www.kap.org.tr/tr/bist-sirketler) ile 88 şirket eşleştirildi. Yerel arşivde 15 Aralık 2025 – 14 Aralık 2026 arasında 9.447 bildirim, 5.825 özel durum açıklaması var. Şirket ve bildirim numarası çiftinde 0 tekrar bulundu. Arşiv tüm geçmiş KAP duyurularını kapsamaz.
- 410 finansal rapor kaydından 410 rapor işlendi. Eksik dosya sayısı 0, biçim veya tutar kontrolünü geçemeyen rapor sayısı 0. Aynı çeyreğin konsolide ve solo raporları ile düzeltmeleri ayrı kayıtlardır. 87 şirket için son dönem 2026 üçüncü çeyrek, KONTR için arşivdeki son dönem 2026 ikinci çeyrektir.
- [THYAO örnek raporu](https://www.kap.org.tr/tr/Bildirim/1691983) ve [AKBNK konsolide raporu](https://www.kap.org.tr/tr/Bildirim/1688323) üzerinden API tutarları kontrol edildi. TL, bin TL ve milyon TL birimleri korunuyor. Bankalarda yerli ve yabancı para sütunlarının toplamı okunuyor. Varlıklar ile kaynaklar uyuşmalıdır.
- Gelir ve kâr, yılbaşından rapor dönemine kadar birikimlidir. Raporun karşılaştırmalı hasılatı ile yıllık büyüme, önceki bilanço tarihiyle aktif değişimi hesaplanır. On oran ayrıca özkaynak payını, yükümlülük/özkaynak, cari ve nakit oranlarını, net ve brüt marjları, dönem kârı/varlıkları ve kâr değişimi/varlıkları içerir. Eksik alan veya sıfır/negatif payda varsa oran hesaplanmaz. Net marj 309, cari oran 338 raporda hesaplanabildi. Bankalarda hasılat ve cari oran gibi bazı kalemler bulunmayabilir.
- BERTurk özel durum özetlerini, özet yoksa başlığı puanlar. Duygu, olumlu olasılıktan olumsuz olasılığın çıkarılmasıyla hesaplanır. 7 ve 30 günlük sayılar, ortalama duygu ve son 30 günde temettü, geri alım, sözleşme veya sermaye işlemi gibi başlıkların görülmesi modele girer. Haber başlıklarındaki duygu doğruluğu KAP duyuruları için ayrıca doğrulanmadı.

## Geleceğe ait bilgi nasıl önleniyor?

1. İstanbul takviminde tahmin gününden önce yayımlanmış en yeni dönem seçilir. Aynı dönemde konsolide rapor, ardından o tarihte ulaşılabilen son sürüm tercih edilir. Sonradan gelen düzeltmeler eski tarihlere taşınmaz. 185 günden eski tablolar devreden çıkar.
2. Aylık eğitimde yalnızca hedef kapanışı ilk tahmin gününden önce gerçekleşen satırlar yer alır. 70 eğitim hissesinin dışında kalan 18 sembol eğitimden çıkarılmıştır. 2023 başından itibaren 48 ay boyunca üretilen 67.892 dönem dışı fiyat tahmini kalibrasyon için kullanılır. Her ayın deneyi yalnızca o ay öncesinde sonuçlanmış tahminlerle çalışır. KAP eğitimi için ilk açıklamadan itibaren 30 takvim günü beklenir.
3. İkinci aşama, sınıf olasılıklarının logaritmasına düzenlileştirilmiş çok sınıflı lojistik regresyon ile düzeltme ekler. İlk katman teknik modelin geçmiş hatalarını, ikinci katman finansal oranları, açıklamaları ve ilk yedi günlük rapor etkisini öğrenir. Her katmanda düzeltme ±0,25 ile sınırlandırılır. Canlı model için katsayılar değerlendirmeden sonra yeniden hesaplanır.
4. Sonuçlar daha önce incelenen bir geliştirme dönemine ait. Erken yıllara uygulanan teknik model ayarları da daha önce seçildi. Bu nedenle 2023–2025 kalibrasyon geçmişi bağımsız bir test olarak kullanılmıyor. Bugünkü şirket listesi, eksik tarihsel üyelikler ve sonradan güncellenmiş fiyat geçmişi yanlılık yaratabilir. 14 Aralık kapanışından sonra oluşturulan sürümün bağımsız ileri test sonucu henüz yoktur. Önceki günlüğe yazılmış tahminler korunur.

## Çalıştırma

Demo ZIP’inde işlenmiş tablolar ve katsayılar yer alır. Hisse detayında bilanço, oranlar ve son üç özel durum bildiriminin kaynak bağlantıları vardır. Hafif kurulum da bunları gösterir. **Çevrimdışı demo** için kökteki requirements.txt ile kurulum yeterlidir. Önceden hesaplanmış KAP duygu puanları, işlem günleri ve yerel model kullanılır. BERTurk temel ağırlıkları gerekmez. Backend dizininde PowerShell ile çalıştırın.

~~~powershell
$env:BIST_OFFLINE="1"
$env:BIST_MODEL_VARIANT="current"
$env:BIST_KAP_MODEL="1"
$env:BIST_SERVE_WEB="1"
python -m uvicorn package.main:app --port 8001
~~~

[Demoyu açın](http://127.0.0.1:8001/) ve bir yerel test hesabı oluşturun. Arşiv tarihleri ekranda görünür. Bir günlük grafikte son iki seansın kapanışları gösterilir. Haber ekranında KAP arşiv kayıtları vardır. Bağlantıları açmak için internet gerekir. Fiyat alarmı taraması durur.

**Canlı haberler** için [BERTurk kurulumunu](deep_learning.md) tamamlayın, BIST_OFFLINE=0 yapın ve sunucuyu yeniden başlatın. BIST_KAP_MODEL=0 önceki modeli kullanır. BIST_KAP_MODEL=calibration seçeneği yalnızca kalibrasyonu ekler. BIST_KAP_MODEL=1 ile kalibrasyon ve KAP düzeltmesi birlikte çalışır. API yanıtında calibrated ve kap.applied alanları etkin bileşenleri gösterir. BIST_OFFLINE=1 modunda arşiv fiyatları ve yerel KAP dosyaları kullanılabilir. Harici haberler bu modda devre dışıdır. Bu sürümde KAP katsayıları 2026-12-14 ile 2026-12-21 tarihleri arasında kullanılabilir. Arşiv eskidiğinde arayüz uyarır. Geçerlilik süresi bitince önceki modele dönülür.

Demo dosyalarıyla internet bağlantısı olmadan sonuçları yeniden ölçmek için aşağıdaki komutlar yeterlidir.

~~~powershell
python -m scripts.train_kap
python -m scripts.breadth
python -m scripts.calibrate
python check_stats.py
~~~

Veri yenilemesi için önce fiyatları ve temel modeli [güncelleyin](deep_learning.md). Sabit deney panelini sıfırdan üretmek için orijinal haber ve fiyat arşivleriyle scripts.rolling çalıştırılır. KAP sayfaları ve ham haber metinleri demo paketinde yoktur. İlk indirme ağ ve BERTurk gerektirir.

~~~powershell
python -m scripts.collect_kap
python -m scripts.kap_sentiment
python -m scripts.parse_kap
python -m scripts.rolling_calibration
python -m scripts.train_kap
python -m scripts.calibrate
~~~

İndirme yarıda kalırsa bildirim listesi oluşturulduktan sonra python -m scripts.collect_kap --resume komutu mevcut dosyaları korur. Veri veya ağırlık yenilendiğinde sunucuyu yeniden başlatın.
