import 'package:flutter/foundation.dart';

String get baseUrl {
  const custom = String.fromEnvironment('API_BASE_URL');
  if (custom.isNotEmpty) return custom;
  if (kIsWeb && Uri.base.port == 8001) return Uri.base.origin;
  if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) {
    return 'http://10.0.2.2:8001';
  }
  return 'http://localhost:8001';
}
