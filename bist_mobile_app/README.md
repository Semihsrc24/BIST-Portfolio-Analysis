# BIST mobil uygulaması

[Sunucu kurulumu ve model eğitimi](../README.md) tamamlandıktan sonra bu dizinde çalıştırın.

```sh
flutter pub get
flutter analyze
flutter test
flutter run
```

Test ortamı Flutter 3.41.5. Android emülatörü sunucuyu 10.0.2.2 adresinde, diğer yerel hedefler localhost üzerinde 8001 portunda arar. Gerçek cihaz için `--dart-define=API_BASE_URL=https://api.example.org` ile erişilebilir bir adres tanımlayın.

Analiz ekranı V4 için arşiv tarihini, 10 seanslık tahmin ufkunu, genel sırayı, Likit-100 sırasını ve model puanını baz puanla gösterir. V4 araştırma amaçlıdır ve otomatik işlem kapalıdır. AL/TUT/SAT filtreleri ve sınıf olasılıkları yalnızca eski sınıflandırıcılarda görünür. API güncellendiğinde web sürümünü de yeniden derleyin.
