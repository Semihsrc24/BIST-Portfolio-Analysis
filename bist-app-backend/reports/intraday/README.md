# BIST hisselerinde beş dakikalık verinin katkısı

[Çevrimdışı raporu aç](portfolio.html) · [5 dakika](minute.json) · [5 seans](matched.json) · [Ek AL deneyi](calibration.json) · [Veri denetimi](audit.json)

**Sonuç** — %85 doğruluk hedefine ulaşılamadı. Yakın vadeli yön modelinde AL ağırlığı duyarlılığı artırdı. Beş seanslık karşılaştırmada hiçbir yöntem bu dönemin en yaygın sınıfını sürekli tahmin etmenin doğruluğunu geçemedi. Bu çalışmada günlük V2 ve web uygulaması korunuyor.

## Aynı hisse ve tarihte beş seanslık hedef

23 Kasım–8 Aralık 2026 arasında 12 seans, 464 hisse ve 3.164 ortak örnek var. Gerçek sınıf beş seans sonraki resmi kapanışın bugünkü kapanışa göre değişiminden hesaplandı. En az %2 artış AL, en az %3 düşüş SAT, arası TUT. Son sonuç tarihi 15 Aralık. Testte hiçbir tahmin güven eşiğiyle elenmedi.

| Girdi ve karar | Doğruluk | AL precision | AL recall | AL F1 | Makro F1 |
|---|---:|---:|---:|---:|---:|
| Günlük V2 | %34,77 | %26,13 | %60,28 | %36,46 | %34,56 |
| Beş dakikalık LSTM | %40,80 | %32,08 | %2,19 | %4,09 | %26,21 |
| %75 V2 + %25 LSTM | %41,02 | %29,03 | %34,96 | %31,72 | %38,55 |
| Sürekli SAT | %41,43 | %0 | %0 | %0 | %19,53 |
| Sürekli AL | %24,59 | %24,59 | %100 | %39,47 | %13,16 |
| Birleşik, ek AL deneyi | %34,01 | %27,64 | %61,95 | %38,22 | %32,60 |

Her iki modelde tarih ve sembol anahtarları tekil olarak eşleştirildi. Günlük modelin 7.242 tahmininden 4.078'i için uygun beş dakikalık pencere bulunamadı. Karşılaştırma yalnızca %43,69 kapsamı olan bu alt kümeyi temsil eder. LSTM toplam 2.748 kez SAT dedi ve 778 gerçek AL örneğinin 17'sini yakaladı. Birleşim ilk deneyde 272, günlük model 469 tanesini yakaladı.

V2 için [günlük test arşivindeki](../v2.md) sabit kararlar ve olasılıklar kullanıldı. Daha sonra tüm veriyle eğitilmiş canlı sürüm kıyasa girmedi. Beş dakikalık modelin son girdisi 17.55–18.00 çubuğu. Günlük model resmi kapanışı ve mevcut haber özelliklerini içeriyor. Birleşik tahmin için günlük girdilerin hazır olması gerekir. Eğitim geçmişleri ve bilgi zamanları farklı olduğundan tek başına veri sıklığının etkisi ölçülmüş sayılmaz.

## Bir sonraki beş dakikanın yönü

23 Kasım–15 Aralık 2026 arasında 17 seans, 526 hisse ve 206.396 örnekte kapanış yükseldiyse AL, aynıysa TUT, düştüyse SAT. Küçük bir fiyat hareketi de sınıfı değiştirir. Bu hedefi beş seanslık modelin puanıyla doğrudan kıyaslamak yanıltıcı olur.

| Yöntem | Doğruluk | AL precision | AL recall | AL F1 |
|---|---:|---:|---:|---:|
| Son hareketin tersi | %44,94 | %44,41 | %49,08 | %46,63 |
| XGBoost | %49,81 | %48,00 | %40,40 | %43,87 |
| LightGBM | %49,71 | %47,31 | %42,29 | %44,66 |
| LSTM | %49,86 | %47,76 | %41,24 | %44,26 |
| Üçlü birleşim, standart karar | %49,88 | %47,69 | %41,52 | %44,39 |
| Doğrulamada seçilen karar | %49,56 | %45,41 | %55,43 | %49,92 |
| Ek AL deneyi | %47,88 | %42,96 | %74,85 | %54,59 |
| Sürekli AL | %34,33 | %34,33 | %100 | %51,11 |

Seçilen model XGBoost ve LightGBM'e ayrı ayrı %37,5, LSTM'e %25 ağırlık verdi. AL karar puanı 1,15 ile çarpıldı. Gerçek 70.848 AL örneğinin 39.268'i yakalandı. Ek deneyde 53.027 tanesi yakalandı, 123.422 AL tahmininin 70.395'i yanlış oldu. AL precision verilen AL sinyallerinin doğru payını, recall ise gerçek AL örneklerinin yakalanan payını ölçer. F1 bu ikisinin harmonik ortalamasıdır. İşlem maliyetleri, kayma ve portföy getirisi ölçülmedi.

[İZÜ çalışmasından](https://openaccess.izu.edu.tr/server/api/core/bitstreams/53c85038-7ea0-44a0-ba72-ba675956876f/content) beş dakikalık aralık, 50 çubukluk pencere ve dört katmanlı LSTM yaklaşımı uyarlandı. Burada doğrudan beş dakikalık veri, her katmanda 50 birim, %2 dropout, üç sınıflı çıktı ve ek getiri regresyonu kullanılıyor. Sonraki fiyat için LSTM'in ortalama mutlak yüzde hatası %0,22490, son fiyatı taşımanın hatası %0,22463 oldu. Düşük fiyat hatasından yön doğruluğu çıkarılamaz.

## Deney tasarımı

- Yahoo Finance üzerinden yfinance ile 22 Eylül–15 Aralık 2026 arasındaki 60 seans indirildi. 631 sembolden ISATR, ISKUR ve UMPAS için veri yoktu. 628 sembolde 3.222.324 satır alındı. [BIST işlem saatleri](https://www.borsaistanbul.com/piyasalar/pay-piyasasi/islem-saatleri) esas alınarak İstanbul saatinde 10.00–17.55 başlangıçlı beş dakikalık aralıklar kullanıldı. Bu pencerenin dışındaki 37.436 kayıt ve pozitif hacmi bulunmayan 145 kayıt çıkarıldı.
- Tekrar eden veya çelişen zaman, hatalı fiyat ve hacim, sembol değişimi, kapanmış şirket ve etiket kontrolleri uygulandı. Bu indirmede mükerrer kayıt saptanmadı. Ardışık fiyatlarda %8 üzerindeki 301 değişim inceleme için sayıldı. Bunlar yalnızca büyüklükleri nedeniyle silinmedi. Bugünün aktif listesi kullanıldığı için geçmişte kapanan firmaların eksikliğinden kaynaklanan yanlılık sürebilir.
- Gün içi boşluklar doldurulmadı. Bir sonraki aralığı eksik olan 4.811 pencereye etiket verilmedi. Özellikler aynı günün 50 kesintisiz çubuğundan üretildi. Bu kısıt erken saatleri, yarım günleri ve düşük likiditeli hisseleri etkiler. Çubukların başlangıç saatleri kaydedildi ve sinyaller çubuk tamamlandıktan sonra hesaplandı.
- Zaman sırası korundu. Eğitim etiketleri 2 Kasım'dan önce, doğrulama etiketleri 23 Kasım'dan önce gerçekleşti. Beş seanslık hedefte sınırları aşan 2.454 satır çıkarıldı. Eğitim, doğrulama ve test sayıları beş seans için 7.128 / 3.136 / 3.164, beş dakika için 375.877 / 220.060 / 206.396 oldu. Örtüşen pencereler ve aynı günün hisse hareketleri bağımsız gözlemler sayılmaz.
- Başlangıçta doğrulamadaki seçim puanı %50 doğruluk, %20 makro F1, %30 AL F1 olarak belirlendi. Varsa AL recall değeri en az %40 olan adaylara öncelik verildi. Beş seanslık ilk taramada bu sınırı geçen aday olmadı. [Beş dakikalık](minute_validation.json) ve [beş seanslık](matched_validation.json) bütün ilk denemeler saklandı.
- **Ek deney keşif amaçlıdır.** İlk test sonuçları incelendikten sonra karar maliyetleri doğrulama döneminde yeniden seçildi. Doğrulamada AL recall en az %60, TUT ve SAT recall ayrı ayrı en az %15 olmalıydı. Seçim puanı %50 AL F1, %25 makro F1 ve %25 doğruluktan oluştu. Beş seanslık tek başına LSTM için uygun ayar bulunamadı. Birleşik modelde SAT recall testte %12,66'ya düştü. Bu ek deneyi yeni ve görülmemiş günlerde sınamak gerekir.

## Yeniden çalıştırma

Yerel demo ZIP'i eğitim için gereken beş dakikalık anlık kopyayı, günlük V2 tahmin arşivini, model dosyalarını ve sonuçları içerir. Kök klasörde Python 3.12 sanal ortamına bağımlılıkları kurun. Git kaynaklarında ham veriler ve model dosyaları bulunmaz. Veri içeren ZIP kişisel çalışma içindir. CV'de kaynak kodunu ve toplu sonuçları paylaşın.

~~~powershell
python -m pip install -r requirements-deep.txt -r requirements-dev.txt
cd bist-app-backend
python -m scripts.intraday_replay
python -m scripts.intraday_replay --task minute
python -m scripts.intraday_report
python -m pytest -q tests/test_intraday.py
~~~

İlk iki komut THYAO için 1 Aralık 2026 kararlarını CPU üzerinde yeniden hesaplar ve kayıtlı tahminlerle karşılaştırır. Model dosyalarının SHA-256 değerleri kontrol edilir. Tam eğitimi tekrarlamak için arşivin bir çalışma kopyasında aşağıdaki komutları çalıştırın. Bu işlem gün içi deney dosyalarını yeniler. Eğitimde CUDA kullanıldı. Donanım farkları küçük sayısal değişimlere neden olabilir.

~~~powershell
python -m scripts.intraday_prepare --snapshot 2026-12-15
python -m scripts.intraday_train
python -m scripts.intraday_evaluate
python -m scripts.intraday_calibrate
python -m scripts.intraday_report
~~~

Yeni veri indirmek için İstanbul saatiyle 19.00'dan sonra `python -m scripts.intraday_download` çalıştırılabilir. Kaynak son dönemi döndürdüğü için ileride aynı tarih aralığı elde edilemeyebilir. Yeni dönemle karşılaştırma yapmak için günlük takvim, fiyat ve test tahminlerini de aynı tarihe kadar güncelleyin ve dönem sınırlarını yeni testten önce belirleyin.
