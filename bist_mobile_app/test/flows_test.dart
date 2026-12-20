import 'dart:async';
import 'dart:convert';
import 'package:bist_mobile_app/main.dart';
import 'package:bist_mobile_app/screens/signals_screen.dart';
import 'package:bist_mobile_app/screens/stock_detail_screen.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

const stock = {
  'symbol': 'THYAO',
  'price': 302,
  'change_percent': 1.2,
  'name': 'Türk Hava Yolları',
  'chart': [
    {'date': '2026-04-15', 'open': 300, 'close': 302, 'high': 304, 'low': 298},
    {'date': '2026-04-16', 'open': 302, 'close': 302, 'high': 302, 'low': 302},
  ],
};
const ranking = {
  'symbol': 'THYAO.IS',
  'source': 'archive',
  'as_of': '2026-12-15',
  'horizon_days': 10,
  'model_variant': 'v4',
  'model_mode': 'ranking',
  'trade_enabled': false,
  'current_price': 302,
  'change_percent': 1.2,
  'score_bps': -19.57,
  'all_rank': 124,
  'all_count': 615,
  'liquid_rank': 12,
  'liquid_count': 100,
};
const signal = {
  'symbol': 'THYAO',
  'recommendation': 'TUT',
  'current_price': 302,
  'confidence': .5,
  'buy_probability': .3,
  'sell_probability': .2,
  'hold_probability': .5,
  'model_mode': 'hybrid',
  'model_variant': 'deep',
  'missing_indicators': ['usd'],
  'news_count': 3,
  'kap_applied': true,
  'up_probability': .3,
  'before_kap_up_probability': .29,
  'kap': {
    'as_of': '2026-12-14',
    'applied': true,
    'count_30d': 1,
    'tone_30d': .2,
    'report': {
      'year': 2026,
      'quarter': 3,
      'id': 1691983,
      'consolidated': true,
      'assets': 2583379,
      'unit': '1000000TL',
      'published': '2026-11-04',
      'net_margin': .0818,
    },
    'releases': [
      {
        'id': 1,
        'tone': .2,
        'published': '2026-12-01',
        'title': 'Yeni İş İlişkisi ve Sözleşme Hakkında Özel Durum Açıklaması',
      },
    ],
  },
};
const routes = <String, dynamic>{
  '/auth/login': {'access_token': 'test'},
  '/auth/me': {'first_name': 'Deniz', 'last_name': 'Demir', 'email': 'long.name.for.testing@example.com'},
  '/market/bist30': [stock],
  '/portfolio/summary': {'positions': []},
  '/favorites/': [
    {'symbol': 'THYAO'},
  ],
  '/market/stock/THYAO': stock,
  '/signals/all': {
    'signals': [signal],
  },
  '/analyze/THYAO': signal,
  '/news/bist30': [
    {'title': 'Bir şirket haberi', 'source': 'Yerel', 'url': '', 'published_at': '2026-04-13'},
  ],
};

void compact(WidgetTester tester) {
  tester.view.devicePixelRatio = 1;
  tester.view.physicalSize = const Size(320, 640);
  addTearDown(tester.view.reset);
}

http.Response response(http.Request r) => http.Response.bytes(
  utf8.encode(jsonEncode(routes[r.url.path] ?? [])),
  200,
  headers: {'content-type': 'application/json; charset=utf-8'},
);

Future<void> tick(WidgetTester tester) async {
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 450));
  await tester.pump();
}

const detail = MaterialApp(
  home: StockDetailScreen(symbol: 'THYAO', token: 'test'),
);

void main() {
  testWidgets('V4 list uses archive ranks and has no action filters', (tester) async {
    compact(tester);
    await http.runWithClient(
      () async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(body: SignalsScreen(token: 'test')),
          ),
        );
        await tick(tester);
        expect(find.textContaining('Otomatik işlem kapalı'), findsOneWidget);
        expect(find.text('Genel 124 / 615'), findsOneWidget);
        expect(find.text('Likit-100 12 / 100'), findsOneWidget);
        expect(find.text('Puan -19,57 bp'), findsOneWidget);
        expect(find.text('Likit-100 dışında'), findsOneWidget);
        expect(find.byType(ChoiceChip), findsNothing);
        expect(find.textContaining('Sınıf olasılığı'), findsNothing);
      },
      () => MockClient(
        (_) async => http.Response(
          jsonEncode({
            'signals': [
              ranking,
              {...ranking, 'symbol': 'TEST', 'all_rank': 125, 'liquid_rank': null, 'score_bps': -20.0},
            ],
          }),
          200,
        ),
      ),
    );
  });

  testWidgets('V4 detail never falls back to a TUT prediction', (tester) async {
    compact(tester);
    await http.runWithClient(
      () async {
        await tester.pumpWidget(detail);
        await tick(tester);
        expect(find.text('Göreceli sıralama'), findsOneWidget);
        expect(find.text('Genel 124 / 615'), findsOneWidget);
        expect(find.text('Puan -19,57 bp'), findsOneWidget);
        expect(find.textContaining('Arşiv 2026-12-15'), findsOneWidget);
        expect(find.text('TUT'), findsNothing);
        expect(find.text('Sınıf olasılığı'), findsNothing);
      },
      () => MockClient(
        (r) async => r.url.path == '/analyze/THYAO' ? http.Response(jsonEncode(ranking), 200) : response(r),
      ),
    );
  });

  testWidgets('Registration catches mismatched passwords on small displays', (tester) async {
    compact(tester);
    await tester.pumpWidget(const BistMobileApp());
    await tester.ensureVisible(find.byType(TextButton));
    await tester.tap(find.byType(TextButton));
    await tester.pumpAndSettle();
    final inputs = ['Ada', 'Test', 'ada@example.com', 'sample1', 'sample2'];
    for (var i = 0; i < inputs.length; i++) {
      await tester.enterText(find.byType(TextField).at(i), inputs[i]);
    }
    await tester.ensureVisible(find.byType(ElevatedButton));
    await tester.pumpAndSettle();
    await tester.tap(find.byType(ElevatedButton));
    await tester.pump();
    expect(find.text('Şifreler eşleşmiyor.'), findsOneWidget);
  });

  testWidgets('Login stays accessible above the keyboard', (tester) async {
    compact(tester);
    await tester.pumpWidget(const BistMobileApp());
    tester.view.viewInsets = const FakeViewPadding(bottom: 300);
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.byType(ElevatedButton));
    await tester.pumpAndSettle();
    expect(find.byType(ElevatedButton).hitTestable(), findsOneWidget);
  });

  testWidgets('Login and visit all six destinations on compact screen', (tester) async {
    compact(tester);
    await http.runWithClient(() async {
      await tester.pumpWidget(const BistMobileApp());
      await tester.enterText(find.byType(TextField).first, 'test@example.com');
      await tester.enterText(find.byType(TextField).last, 'example');
      await tester.tap(find.byType(ElevatedButton));
      await tick(tester);
      expect(find.byType(NavigationDestination), findsNWidgets(6));
      for (final index in [1, 2, 3, 4, 5, 0]) {
        await tester.tap(find.byType(NavigationDestination).at(index));
        await tick(tester);
        expect(tester.widget<NavigationBar>(find.byType(NavigationBar)).selectedIndex, index);
      }
      final all = find.text('Tümü');
      await tester.ensureVisible(all);
      await tick(tester);
      await tester.tap(all);
      await tick(tester);
      expect(tester.widget<NavigationBar>(find.byType(NavigationBar)).selectedIndex, 5);
      expect(tester.widget<TabBar>(find.byType(TabBar)).controller!.index, 2);
      await tester.tap(find.byIcon(Icons.settings));
      await tick(tester);
      await tester.tap(find.text('Çıkış Yap'));
      await tick(tester);
      await tester.tap(find.widgetWithText(TextButton, 'Çıkış Yap'));
      await tick(tester);
      expect(find.byType(MaterialApp), findsOneWidget);
      expect(find.byType(ElevatedButton), findsOneWidget);
      await tester.pumpWidget(const SizedBox.shrink());
    }, () => MockClient((r) async => response(r)));
  });

  testWidgets('Detail shows monthly period and can change chart interval', (tester) async {
    compact(tester);
    await http.runWithClient(() async {
      await tester.pumpWidget(detail);
      await tick(tester);
      expect(find.textContaining('BERTurk'), findsOneWidget);
      expect(find.text('Bilanço ve KAP'), findsOneWidget);
      expect(find.text('2.583.379'), findsOneWidget);
      expect(find.text('%8,18'), findsOneWidget);
      expect(find.textContaining('KAP etkisi'), findsOneWidget);
      expect(find.textContaining('usd'), findsOneWidget);
      expect(find.text('1A'), findsNWidgets(2));
      await tester.tap(find.text('6A'));
      await tick(tester);
      expect(find.text('6A'), findsNWidgets(2));
    }, () => MockClient((r) async => response(r)));
  });

  testWidgets('Missing or old statements never display fictitious numbers', (tester) async {
    compact(tester);
    await http.runWithClient(
      () async {
        await tester.pumpWidget(detail);
        await tick(tester);
        expect(find.textContaining('güncel bilanço bulunamadı'), findsOneWidget);
        expect(find.textContaining('Son açıklamalar eksik'), findsOneWidget);
        expect(find.text('Net marj'), findsNothing);
        expect(find.textContaining('KAP etkisi'), findsNothing);
        expect(find.textContaining('dahil edilmedi'), findsOneWidget);
      },
      () => MockClient((r) async {
        if (r.url.path != '/analyze/THYAO') return response(r);
        return http.Response.bytes(
          utf8.encode(
            jsonEncode({
              ...signal,
              'kap': {
                'as_of': '2026-12-14',
                'stale': true,
                'count_30d': 0,
                'applied': false,
                'report': null,
                'releases': [],
              },
            }),
          ),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }),
    );
  });

  testWidgets('Archived prices show their date and no active alarms', (tester) async {
    compact(tester);
    await http.runWithClient(
      () async {
        await tester.pumpWidget(detail);
        await tick(tester);
        expect(find.text('Arşiv · 2026-04-16 kapanışı'), findsOneWidget);
        expect(find.text('Arşiv fiyatı'), findsOneWidget);
        expect(find.textContaining('alarmları devre dışı'), findsOneWidget);
        await tester.tap(find.text('1G'));
        await tick(tester);
        expect(find.textContaining('Son iki seansın'), findsOneWidget);
      },
      () => MockClient((r) async {
        if (r.url.path != '/market/stock/THYAO') return response(r);
        return http.Response.bytes(
          utf8.encode(jsonEncode({...stock, 'source': 'archive', 'as_of': '2026-04-16'})),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }),
    );
  });

  testWidgets('Missing quote offers retry and recovers', (tester) async {
    var failed = true;
    await http.runWithClient(
      () async {
        await tester.pumpWidget(detail);
        await tick(tester);
        await tester.tap(find.text('Tekrar dene'));
        await tick(tester);
        expect(find.text('1A'), findsNWidgets(2));
      },
      () => MockClient((r) async {
        if (failed && r.url.path.startsWith('/market/')) {
          failed = false;
          return http.Response('{}', 404);
        }
        return response(r);
      }),
    );
  });

  testWidgets('Leaving detail before HTTP completes is safe', (tester) async {
    final pending = Completer<void>();
    await http.runWithClient(
      () async {
        await tester.pumpWidget(detail);
        await tester.pumpWidget(const SizedBox.shrink());
        pending.complete();
        await tick(tester);
      },
      () => MockClient((r) async {
        await pending.future;
        return response(r);
      }),
    );
  });
}
