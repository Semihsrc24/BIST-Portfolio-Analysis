import 'package:flutter/material.dart';

/// Shared by the watchlist and the stock detail view. Ranks always refer to
/// the full universe, even when only a subset of symbols is on screen.
class RankingCard extends StatelessWidget {
  const RankingCard({super.key, required this.data, this.detail = false});

  final Map<String, dynamic> data;
  final bool detail;

  static String _number(num value, {bool signed = false}) {
    final sign = signed && value > 0 ? '+' : '';
    return '$sign${value.toStringAsFixed(2).replaceAll('.', ',')}';
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final text = theme.textTheme;
    final score = data['score_bps'] as num?;
    final liquidRank = data['liquid_rank'];
    final price = data['current_price'] as num?;
    final change = data['change_percent'] as num?;
    final symbol = (data['symbol'] as String).replaceFirst(RegExp(r'\.IS$'), '');
    if (score == null || data['all_rank'] == null || data['all_count'] == null) {
      return Card(
        child: ListTile(title: Text(symbol), subtitle: const Text('Sıralama verisi yok.')),
      );
    }
    return Card(
      margin: const EdgeInsets.only(bottom: 10),
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (detail) ...[
              Text('V4 · ${data['horizon_days']} seans · Arşiv ${data['as_of']}', style: text.labelMedium),
              const SizedBox(height: 8),
            ],
            Wrap(
              alignment: WrapAlignment.spaceBetween,
              crossAxisAlignment: WrapCrossAlignment.center,
              spacing: 8,
              runSpacing: 4,
              children: [
                Text(symbol, style: text.titleMedium?.copyWith(fontWeight: FontWeight.bold)),
                Text(
                  'Puan ${_number(score, signed: true)} bp',
                  style: text.titleSmall?.copyWith(color: theme.colorScheme.primary),
                ),
              ],
            ),
            if (price != null)
              Text(
                '${_number(price)} TL${change == null ? '' : '  ·  Günlük ${_number(change, signed: true)}%'}',
                style: text.bodySmall,
              ),
            const Divider(height: 20),
            Wrap(
              alignment: WrapAlignment.spaceBetween,
              spacing: 12,
              runSpacing: 6,
              children: [
                Text('Genel ${data['all_rank']} / ${data['all_count']}', style: text.labelLarge),
                Text(
                  liquidRank == null
                      ? 'Likit-100 dışında'
                      : 'Likit-100 $liquidRank / ${data['liquid_count']}',
                  style: text.labelLarge,
                ),
              ],
            ),
            if (detail) ...[
              const SizedBox(height: 12),
              Text(
                'Model, hisseleri beklenen göreceli getirilerine göre sıralar. '
                'Puan baz puan (bp) cinsindendir. Yükseliş olasılığı göstermez.',
                style: text.bodySmall,
              ),
              const SizedBox(height: 6),
              Text('Araştırma amaçlıdır. Otomatik işlem kapalı.', style: text.labelMedium),
            ],
          ],
        ),
      ),
    );
  }
}
