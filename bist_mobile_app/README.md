# BIST Portfolio Analysis for Flutter

Complete the [backend and model setup](../README.md) first. Run the following commands from this directory with Flutter 3.41.5.

```sh
flutter pub get
flutter analyze
flutter test
flutter run
```

The Android emulator connects to `10.0.2.2:8001`. Other local targets use `localhost:8001`. On a physical device, supply a reachable server address with `flutter run --dart-define=API_BASE_URL=https://api.example.org`.

The analysis screen shows the archive date, ten-session horizon, overall rank, Liquid-100 rank and model score in basis points. V4 is a research model with automated trading disabled. Only legacy classifiers show buy, hold and sell filters and class probabilities.

Rebuild the web client after updating the API.
