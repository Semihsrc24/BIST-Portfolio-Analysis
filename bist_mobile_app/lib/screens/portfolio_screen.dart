import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'dart:convert';
import '../constants.dart';
import 'login_screen.dart';
import '../theme.dart';
import 'stock_detail_screen.dart';
import 'market_screen.dart';
import 'news_screen.dart';
import 'transactions_screen.dart';
import 'dashboard_screen.dart';
import 'signals_screen.dart';

class PortfolioScreen extends StatefulWidget {
  final String token;

  const PortfolioScreen({super.key, required this.token});

  @override
  State<PortfolioScreen> createState() => _PortfolioScreenState();
}

class _PortfolioScreenState extends State<PortfolioScreen> with SingleTickerProviderStateMixin {
  final _marketKey = GlobalKey<MarketScreenState>();
  final _newsKey = GlobalKey<NewsScreenState>();
  final _signalsKey = GlobalKey<SignalsScreenState>();
  late final TabController _profileTabs;

  @override
  void dispose() {
    _profileTabs.dispose();
    super.dispose();
  }

  void _showFavorites() {
    _profileTabs.index = 2;
    setState(() => _currentIndex = 5);
    fetchFavorites();
  }

  void _refreshTab() {
    switch (_currentIndex) {
      case 1:
        _marketKey.currentState?.fetchMarketData();
      case 2:
        _transactionsKey.currentState?.reload();
      case 3:
        _newsKey.currentState?.fetchNews();
      case 4:
        _signalsKey.currentState?.reload();
    }
  }

  bool isLoading = true;
  Map<String, dynamic>? summaryData;
  String? errorMessage;
  int _currentIndex = 0;
  List<dynamic> favorites = [];
  bool favoritesLoading = true;
  Map<String, double> favoritePrices = {};
  Map<String, double> favoriteChanges = {};
  Map<String, String> favoriteLogos = {};
  Map<String, dynamic>? userInfo;
  bool userInfoLoading = true;
  final GlobalKey<TransactionsScreenState> _transactionsKey = GlobalKey<TransactionsScreenState>();
  final GlobalKey<DashboardScreenState> _dashboardKey = GlobalKey<DashboardScreenState>();

  @override
  void initState() {
    super.initState();
    _profileTabs = TabController(length: 3, vsync: this);
    fetchPortfolioSummary();
    fetchFavorites();
    fetchUserInfo();
  }

  Future<void> fetchUserInfo() async {
    try {
      final url = Uri.parse('$baseUrl/auth/me');
      final response = await http.get(url, headers: {'Authorization': 'Bearer ${widget.token}'});
      if (!mounted) return;
      if (response.statusCode == 200) {
        setState(() {
          userInfo = jsonDecode(response.body);
          userInfoLoading = false;
        });
      } else {
        setState(() => userInfoLoading = false);
      }
    } catch (e) {
      if (!mounted) return;
      setState(() => userInfoLoading = false);
    }
  }

  Future<void> fetchFavorites() async {
    setState(() {
      favoritesLoading = true;
    });

    try {
      final url = Uri.parse('$baseUrl/favorites/');

      final response = await http.get(url, headers: {'Authorization': 'Bearer ${widget.token}'});
      if (!mounted) return;
      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        setState(() {
          favorites = data;
          favoritesLoading = false;
        });
        fetchFavoritePrices();
      } else {
        setState(() {
          favoritesLoading = false;
        });
      }
    } catch (e) {
      if (!mounted) return;
      setState(() {
        favoritesLoading = false;
      });
    }
  }

  Future<void> fetchFavoritePrices() async {
    if (favorites.isEmpty) return;
    try {
      final url = Uri.parse('$baseUrl/market/bist30');
      final response = await http.get(url, headers: {'Authorization': 'Bearer ${widget.token}'});
      if (!mounted) return;
      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        if (data is List) {
          final Map<String, double> prices = {};
          final Map<String, double> changes = {};
          final Map<String, String> logos = {};
          for (final item in data) {
            final sym = item['symbol']?.toString() ?? '';
            prices[sym] = (item['price'] as num?)?.toDouble() ?? 0.0;
            changes[sym] = (item['change_percent'] as num?)?.toDouble() ?? 0.0;
            logos[sym] = item['logo_url']?.toString() ?? '';
          }
          setState(() {
            favoritePrices = prices;
            favoriteChanges = changes;
            favoriteLogos = logos;
          });
        }
      }
    } catch (e) {
      debugPrint('Favori fiyat hatası: $e');
    }
  }

  Future<void> removeFavorite(String symbol) async {
    try {
      final url = Uri.parse('$baseUrl/favorites/$symbol');

      final response = await http.delete(url, headers: {'Authorization': 'Bearer ${widget.token}'});
      if (!mounted) return;
      if (response.statusCode == 200) {
        setState(() {
          favorites.removeWhere((f) => f['symbol'] == symbol);
        });
        if (mounted) {
          ScaffoldMessenger.of(
            context,
          ).showSnackBar(SnackBar(content: Text('$symbol favorilerden çıkarıldı')));
        }
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Hata: $e')));
      }
    }
  }

  Future<void> fetchPortfolioSummary() async {
    setState(() {
      isLoading = true;
      errorMessage = null;
    });

    try {
      final url = Uri.parse('$baseUrl/portfolio/summary');

      final response = await http.get(
        url,
        headers: {if (widget.token.isNotEmpty) 'Authorization': 'Bearer ${widget.token}'},
      );
      if (!mounted) return;
      if (response.statusCode == 200) {
        final data = jsonDecode(response.body);
        if (!mounted) return;
        setState(() {
          summaryData = data;
          isLoading = false;
        });
      } else {
        setState(() {
          errorMessage = 'Portföy verisi alınamadı. Kod: ${response.statusCode}';
          isLoading = false;
        });
      }
    } catch (e) {
      if (!mounted) return;
      setState(() {
        errorMessage = 'Bir hata oluştu: $e';
        isLoading = false;
      });
    }
  }

  String formatValue(dynamic value) {
    if (value == null) return '0.00';
    if (value is num) return value.toStringAsFixed(2);
    return value.toString();
  }

  List<dynamic> extractPositions(Map<String, dynamic> data) {
    if (data['positions'] is List) return data['positions'];
    if (data['holdings'] is List) return data['holdings'];
    if (data['portfolio'] is List) return data['portfolio'];
    return [];
  }

  @override
  Widget build(BuildContext context) {
    const titles = ['Özet', 'Piyasa', 'İşlemler', 'Haberler', 'Analiz', 'Profil'];
    final title = titles[_currentIndex];

    return Scaffold(
      appBar: AppBar(
        title: Text(title),
        centerTitle: true,
        actions: [
          if (_currentIndex == 5)
            PopupMenuButton<String>(
              icon: const Icon(Icons.settings),
              onSelected: (value) {
                if (value == 'logout') {
                  showDialog(
                    context: context,
                    builder: (context) => AlertDialog(
                      title: const Text('Çıkış Yap'),
                      content: const Text('Çıkış yapmak istediğinize emin misiniz?'),
                      actions: [
                        TextButton(onPressed: () => Navigator.pop(context), child: const Text('İptal')),
                        TextButton(
                          onPressed: () {
                            Navigator.pop(context);
                            Navigator.pushReplacement(
                              context,
                              MaterialPageRoute(builder: (context) => const LoginScreen()),
                            );
                          },
                          child: const Text('Çıkış Yap'),
                        ),
                      ],
                    ),
                  );
                }
              },
              itemBuilder: (context) => [
                const PopupMenuItem(
                  value: 'logout',
                  child: Row(
                    children: [
                      Icon(Icons.logout, color: Colors.red),
                      SizedBox(width: 8),
                      Text('Çıkış Yap', style: TextStyle(color: Colors.red)),
                    ],
                  ),
                ),
              ],
            )
          else if (_currentIndex != 0)
            IconButton(onPressed: _refreshTab, icon: const Icon(Icons.refresh)),
        ],
      ),
      floatingActionButton: _currentIndex == 2
          ? FloatingActionButton(
              onPressed: () {
                _transactionsKey.currentState?.showAddDialog();
              },
              child: const Icon(Icons.add),
            )
          : null,
      body: IndexedStack(
        index: _currentIndex,
        children: [
          DashboardScreen(
            key: _dashboardKey,
            token: widget.token,
            firstName: (userInfo?['first_name'] ?? '').toString(),
            onSeeAllFavorites: _showFavorites,
          ),
          MarketScreen(key: _marketKey, token: widget.token),
          TransactionsScreen(key: _transactionsKey, token: widget.token),
          NewsScreen(key: _newsKey, token: widget.token),
          SignalsScreen(key: _signalsKey, token: widget.token),
          Column(
            children: [
              TabBar(
                controller: _profileTabs,
                tabs: const [
                  Tab(text: 'Profil'),
                  Tab(text: 'Portföy'),
                  Tab(text: 'Favoriler'),
                ],
              ),
              Expanded(
                child: TabBarView(
                  controller: _profileTabs,
                  children: [_buildProfileBody(), _buildPortfolioBody(), _buildFavoritesBody()],
                ),
              ),
            ],
          ),
        ],
      ),
      bottomNavigationBar: NavigationBar(
        labelBehavior: MediaQuery.sizeOf(context).width < 420
            ? NavigationDestinationLabelBehavior.alwaysHide
            : NavigationDestinationLabelBehavior.alwaysShow,
        selectedIndex: _currentIndex,
        onDestinationSelected: (index) {
          setState(() {
            _currentIndex = index;
          });
          // Özet sekmesine geçişte favoriler/verileri tazele
          if (index == 5) {
            fetchFavorites();
            fetchPortfolioSummary();
          }
          if (index == 0) {
            _dashboardKey.currentState?.reload();
          }
        },
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.dashboard_outlined),
            selectedIcon: Icon(Icons.dashboard),
            label: 'Özet',
          ),
          NavigationDestination(
            icon: Icon(Icons.show_chart_outlined),
            selectedIcon: Icon(Icons.show_chart),
            label: 'Piyasa',
          ),
          NavigationDestination(
            icon: Icon(Icons.swap_horiz_outlined),
            selectedIcon: Icon(Icons.swap_horiz),
            label: 'İşlem',
          ),
          NavigationDestination(
            icon: Icon(Icons.newspaper_outlined),
            selectedIcon: Icon(Icons.newspaper),
            label: 'Haberler',
          ),
          NavigationDestination(
            icon: Icon(Icons.auto_graph_outlined),
            selectedIcon: Icon(Icons.auto_graph),
            label: 'Analiz',
          ),
          NavigationDestination(
            icon: Icon(Icons.person_outline),
            selectedIcon: Icon(Icons.person),
            label: 'Profil',
          ),
        ],
      ),
    );
  }

  Widget _buildFavoritesBody() {
    if (favoritesLoading) {
      return const Center(child: CircularProgressIndicator());
    }

    if (favorites.isEmpty) {
      return RefreshIndicator(
        onRefresh: () async {
          await fetchFavorites();
        },
        child: ListView(
          physics: const AlwaysScrollableScrollPhysics(),
          children: [
            SizedBox(
              height: 400,
              child: Center(
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      Icon(Icons.star_border, size: 64, color: Colors.grey[400]),
                      const SizedBox(height: 16),
                      const Text(
                        'Henüz favori hissen yok',
                        style: TextStyle(fontSize: 18, color: Colors.grey),
                      ),
                      const SizedBox(height: 8),
                      const Text(
                        'Piyasa sekmesinden hisse ekleyebilirsin',
                        style: TextStyle(fontSize: 14, color: Colors.grey),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        ),
      );
    }

    return RefreshIndicator(
      onRefresh: () async {
        await fetchFavorites();
      },
      child: ListView.builder(
        padding: const EdgeInsets.all(16),
        itemCount: favorites.length,
        itemBuilder: (context, index) {
          final fav = favorites[index];
          final symbol = fav['symbol'] ?? '';
          final price = favoritePrices[symbol];
          final change = favoriteChanges[symbol];
          final logoUrl = favoriteLogos[symbol] ?? '';
          final hasPrice = price != null && price > 0;
          final isPositive = (change ?? 0) >= 0;

          return Card(
            margin: const EdgeInsets.only(bottom: 12),
            child: ListTile(
              leading: _buildFavLogo(logoUrl, symbol),
              onTap: () {
                Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (context) => StockDetailScreen(symbol: symbol, token: widget.token),
                  ),
                );
              },
              title: Text(symbol, style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold)),
              subtitle: Text(
                'Eklendi: ${fav['added_at']?.toString().substring(0, 10) ?? ''}',
                style: TextStyle(fontSize: 12, color: Colors.grey[600]),
              ),
              trailing: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (hasPrice)
                    Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      crossAxisAlignment: CrossAxisAlignment.end,
                      children: [
                        Text(
                          '₺${price.toStringAsFixed(2)}',
                          style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 15),
                        ),
                        Text(
                          '${isPositive ? '+' : ''}${change!.toStringAsFixed(2)}%',
                          style: TextStyle(
                            color: isPositive ? Colors.green : Colors.red,
                            fontSize: 13,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ],
                    )
                  else
                    const SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    ),
                  const SizedBox(width: 4),
                  IconButton(
                    icon: const Icon(Icons.delete_outline, color: Colors.red),
                    onPressed: () => removeFavorite(symbol),
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildProfileBody() {
    if (userInfoLoading) {
      return const Center(child: CircularProgressIndicator());
    }

    final firstName = userInfo?['first_name'] ?? '';
    final lastName = userInfo?['last_name'] ?? '';
    final email = userInfo?['email'] ?? '';
    final fullName = '$firstName $lastName'.trim();

    return RefreshIndicator(
      onRefresh: fetchUserInfo,
      child: SingleChildScrollView(
        physics: const AlwaysScrollableScrollPhysics(),
        padding: const EdgeInsets.all(24),
        child: Column(
          children: [
            const SizedBox(height: 24),
            CircleAvatar(
              radius: 50,
              backgroundColor: Colors.green.shade100,
              child: Text(
                firstName.isNotEmpty ? firstName[0].toUpperCase() : '?',
                style: const TextStyle(fontSize: 40, fontWeight: FontWeight.bold, color: Colors.green),
              ),
            ),
            const SizedBox(height: 16),
            Text(
              fullName.isNotEmpty ? fullName : 'Kullanıcı',
              style: const TextStyle(fontSize: 24, fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 32),
            Card(
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
              child: Column(
                children: [
                  _buildProfileTile(
                    Icons.person_outline,
                    'İsim',
                    firstName.isNotEmpty ? firstName : '-',
                  ),
                  const Divider(height: 1),
                  _buildProfileTile(
                    Icons.badge_outlined,
                    'Soyisim',
                    lastName.isNotEmpty ? lastName : '-',
                  ),
                  const Divider(height: 1),
                  _buildProfileTile(Icons.email_outlined, 'E-posta', email.isNotEmpty ? email : '-'),
                ],
              ),
            ),
            const SizedBox(height: 16),
            // Tema ayarı
            Card(
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 6),
                child: AnimatedBuilder(
                  animation: themeController,
                  builder: (context, _) {
                    final isDark = themeController.isDark;
                    return Row(
                      children: [
                        Icon(
                          isDark ? Icons.dark_mode : Icons.light_mode,
                          color: AppColors.primary,
                          size: 24,
                        ),
                        const SizedBox(width: 16),
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text('Tema', style: TextStyle(fontSize: 12, color: Colors.grey[600])),
                              const SizedBox(height: 2),
                              Text(
                                isDark ? 'Koyu' : 'Açık',
                                style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w500),
                              ),
                            ],
                          ),
                        ),
                        Switch(
                          value: isDark,
                          activeThumbColor: AppColors.primary,
                          onChanged: (_) => themeController.toggle(),
                        ),
                      ],
                    );
                  },
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildFavLogo(String logoUrl, String symbol) {
    return Container(
      width: 42,
      height: 42,
      decoration: BoxDecoration(
        color: Colors.grey[100],
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: Colors.grey[200]!),
      ),
      child: logoUrl.isNotEmpty
          ? ClipRRect(
              borderRadius: BorderRadius.circular(10),
              child: Image.network(
                logoUrl,
                width: 42,
                height: 42,
                fit: BoxFit.contain,
                errorBuilder: (_, _, _) => _buildFavFallback(symbol),
              ),
            )
          : _buildFavFallback(symbol),
    );
  }

  Widget _buildFavFallback(String symbol) {
    return Center(
      child: Text(
        symbol.isNotEmpty ? symbol[0] : '?',
        style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 18, color: Colors.green),
      ),
    );
  }

  Widget _buildProfileTile(IconData icon, String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      child: Row(
        children: [
          Icon(icon, color: Colors.green, size: 24),
          const SizedBox(width: 16),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(label, style: TextStyle(fontSize: 12, color: Colors.grey[600])),
                const SizedBox(height: 2),
                Text(value, style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w500)),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPortfolioBody() {
    final positions = summaryData != null ? extractPositions(summaryData!) : <dynamic>[];

    return isLoading
        ? const Center(child: CircularProgressIndicator())
        : errorMessage != null
        ? Center(
            child: Padding(
              padding: const EdgeInsets.all(24),
              child: Text(
                errorMessage!,
                textAlign: TextAlign.center,
                style: const TextStyle(color: Colors.red, fontSize: 16),
              ),
            ),
          )
        : summaryData == null
        ? const Center(child: Text('Portföy verisi bulunamadı.'))
        : RefreshIndicator(
            onRefresh: fetchPortfolioSummary,
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                _buildInfoCard(
                  'Toplam maliyet',
                  '${formatValue(positions.fold<double>(0, (sum, p) => sum + (p['total_cost'] as num).toDouble()))} TL',
                ),
                const SizedBox(height: 24),
                const Text('Pozisyonlar', style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold)),
                const SizedBox(height: 12),
                if (positions.isEmpty)
                  const Card(
                    child: Padding(
                      padding: EdgeInsets.all(16),
                      child: Text('Henüz pozisyon bulunmuyor.'),
                    ),
                  )
                else
                  ...positions.map((position) {
                    return _buildPositionCard(
                      symbol: position['symbol'],
                      quantity: position['qty'],
                      avgPrice: position['avg_cost'],
                      totalCost: position['total_cost'],
                    );
                  }),
              ],
            ),
          );
  }

  Widget _buildPositionCard({
    required String symbol,
    required dynamic quantity,
    required dynamic avgPrice,
    required dynamic totalCost,
  }) {
    return Card(
      margin: const EdgeInsets.only(bottom: 12),
      child: InkWell(
        onTap: () {
          Navigator.push(
            context,
            MaterialPageRoute(
              builder: (context) => StockDetailScreen(symbol: symbol, token: widget.token),
            ),
          );
        },
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(symbol, style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
              const SizedBox(height: 8),
              Text('Adet: $quantity'),
              Text('Ortalama Fiyat: ${formatValue(avgPrice)}'),
              Text('Toplam maliyet: ${formatValue(totalCost)} TL'),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildInfoCard(String title, String value) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Text(title, style: const TextStyle(fontSize: 16)),
            Text(value, style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
          ],
        ),
      ),
    );
  }
}
