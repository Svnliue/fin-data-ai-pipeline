# Fin-Data AI Pipeline (Alpha Engine v5.2)

Çok varlıklı (**STOCK**, **COMMODITY**, **SECTOR_ETF**, **LEVERAGED**) kantitatif karar destek, portföy yönetim, finansal NLP duygu analizi, rejim doğrulama ve **Alpaca Paper Trading (sanal borsa)** boru hattı. ABD piyasaları için **riski kontrollü sinyal ve sanal işlem aracıdır**; gerçek para emri varsayılan olarak kod seviyesinde kilitlidir, yatırım tavsiyesi değildir.

Yerel çalışan FastAPI REST API, 4 sekmeli koyu/açık web kontrol masası ve NYSE takvimine duyarlı otonom zamanlayıcı içerir.

## Mimari Akış

```text
+-------------------+     +-----------------------+     +-------------------------+
|  Yahoo Finance    |     |  Polars ETL & Kalite  |     |  PostgreSQL + pgvector  |
|  (5Y OHLCV + News)| --> |  (Bar/Başlık Dedupe)  | --> |  (market_prices, news,  |
+-------------------+     +-----------------------+     |   watchlist, portfolio, |
                                                        |   trades, signals,      |
                                                        |   broker_orders)        |
                                                        +------------+------------+
                                                                     |
+-------------------+     +-----------------------+                  v
|  Alpaca Paper API | <-- |  Alpha Engine v5.2    | <-- +-------------------------+
|  (OTO + GTC Stop, |     |  (Risk, Trailing SL,  |     |  ProsusAI/finbert       |
|   Canlı Senkron)  |     |   Hafıza, ForwardTest)|     |  (DB Skor Önbelleği)    |
+-------------------+     +-----------+-----------+     +-------------------------+
                                      |
          +---------------------------+---------------------------+
          |                           |                           |
+---------v---------+       +---------v---------+       +---------v---------+
|  Zamanlayıcı      |       |  FastAPI + Panel  |       |  Telegram Bot     |
|  (NYSE 16:30 ET,  |       |  /api/v1, /       |       |  (Aksiyon Özetli, |
|   açılışta telafi)|       |  (4 Sekmeli Masa) |       |   Opsiyonel)      |
+-------------------+       +-------------------+       +-------------------+
```

## v5.2 ile Gelen Başlıca Yenilikler

- **Alpaca Paper Trading Entegrasyonu (`src/broker.py`, `migrations/007_broker_orders.sql`):**
  - Varsayılan olarak yalnızca `https://paper-api.alpaca.markets` kabul edilir; canlı (gerçek para) URL kod seviyesinde engellidir.
  - Tam adetli alımlarda **OTO (One-Triggers-Other)** ile anında saniye-saniye **GTC Stop-Loss** emri bağlanır; bilgisayar kapalıyken bile Alpaca sunucusunda stop çalışır.
  - Dolar tutarlı (`notional`, örn. `$100` NVDA/GLD) parçalı emirler desteklenir; açık pozisyonlarda yükselen trailing stop otomatik yukarı taşınır, gün içi stop-out’lar `trades` tablosuna senkronize edilir ve çift-emir koruması (`client_order_id`) uygulanır.
- **Sinyal Kalitesi ve Strateji Düzeltmeleri (`src/signal_engine.py`, `src/backtest.py`):**
  - **Parçalı hisse (fractional) desteği** ve gerçek kilit sebebi ayrımı (`Risk Limiti Yetersiz` vs `Nakit Yetersiz`).
  - **TP-1 breakeven koruması:** Kullanıcı kısmi satışı kaydedene kadar aktif stop DB’de erken yükseltilmez; satış sonrası önerilen seviye ayrı dönülür.
  - **`+DI / -DI` yön filtresi**, **aşırı uzama koruması** (`MAX_EXTENSION_ATR = 3.0`), **%1 makro histerezis bandı** (`QQQ` SMA200, canlı + backtest uyumlu), fail-safe makro varsayılanı ve teknik onay olmadan yalnızca haberle `AL` kilidi (`FINBERT_SCORE_WEIGHT = 0.75`).
  - **Testere çıkış azaltma:** `SMA20` altına yüzeysel sarkmalarda (`SMA50` üstündeyken) panik çıkış yerine izleme notu; gün içi stop teması uyarısı ve makro ayı rejiminde stop sıkılaştırması.
- **Sinyal Hafızası, Haber Şeffaflığı ve İleri Test (`migrations/005_v52_improvements.sql`):**
  - `signal_context` (`RADAR` / `PORTFOLIO`) ayrımı sayesinde aynı gün alım yapıldığında `RADAR BUY` ileri-test kaydı ezilmez.
  - Her sinyal önceki seanslarla kıyaslanır (`YENİ AL`, `DEVAM EDEN AL (X. gün)`, skor trendi) ve en etkili FinBERT haber başlıkları sinyal detayına eklenir.
  - İleri test artık 5g/10g getirinin yanında **QQQ üzeri göreceli getiriyi (`alpha`)** ve **önce `TP1` mi `SL` mi** vurulduğunu ölçer.
  - Farklı URL’lerden gelen kopya haber başlıkları elenir; `QQQ` makro haberleri de FinBERT ile skorlanıp makro duyarlılık (`macro.sentiment`) olarak rapora eklenir.
- **Çeşitlendirilmiş İzleme Listesi (`migrations/006_diversified_watchlist.sql`):**
  - Teknoloji ağırlığını dengelemek için finans (`JPM`, `XLF`), sağlık (`LLY`, `XLV`), sanayi (`CAT`, `XLI`), temel tüketim (`COST`, `XLP`), ABD devlet tahvili (`IEF`) ve gümüş (`SLV`) eklendi.
- **Ortak NYSE Takvimi, Portföy Uyumu ve 4 Sekmeli Web Kontrol Masası:**
  - `src/market_calendar.py` tatil ve erken kapanış (`13:15 ET`) kontrolünü zamanlayıcı, fiyat çekici ve API veri sağlığı arasında paylaşır.
  - `portfolio_cli.py` artık canlı motorla aynı **Wilder RMA ATR** hesabını, grup limitini ve çift yönlü komisyon kesintisini kullanır.
  - Web paneli (`src/api/static/index.html`) 4 sekmeye (**Sinyaller**, **Portföy & Alpaca**, **İzleme Listesi & RAG**, **Performans & Defter**) ayrıldı; 90 günlük SVG fiyat/SMA/SL/TP grafiği, TR saat gösterimi, koyu/açık tema geçişi, hızlı Alpaca sanal emir formu ve deterministik Türkçe RAG özetleyici eklendi.
  - `Dockerfile` sadece **CPU-only PyTorch** kurar; gereksiz CUDA/GPU katmanları olmadan hafif ve hızlı imaj üretir.

## Temel Mimari Katmanlar

1. **Veri Katmanı (`src/fetch_prices.py`, `src/fetch_news.py`, `src/news_relevance.py`):** 5 yıllık günlük OHLCV, seans içi yarım/bozuk/0-hacimli bar temizliği, bölünme (split) anomali uyarısı, hisse bazlı haber alaka ve kopya başlık filtresi.
2. **Veritabanı ve Migration (`docker/init.sql`, `migrations/001..007`, `src/migrate.py`):** PostgreSQL 16 + `pgvector` HNSW indeksi; tekrarlanabilir `schema_migrations` takibi.
3. **Karar, Risk ve Portföy Motoru (`src/signal_engine.py`, `src/indicators.py`, `src/portfolio_cli.py`):** Varlık profiline göre dinamik ATR stop/hedef (`SL 3.0 / TP-1 2.0 / TP-2 5.0`, `LEVERAGED` 15 gün kuralı), yükselen trailing stop ve 60 günlük yuvarlanan devre kesici.
4. **Backtest ve Araştırma (`src/backtest.py`, `scripts/walk_forward_and_exits.py`, `scripts/regime_research.py`):** Canlı karar motorunu doğrudan çağıran next-open + slippage + komisyon portföy simülasyonu ve ortak tarih kesimli 70/30 doğrulama.
5. **Broker, Zamanlayıcı ve Bildirim (`src/broker.py`, `src/scheduler.py`, `src/notifier.py`):** Alpaca Paper OTO/GTC stop-loss, gün içi kapanış senkronizasyonu, NYSE `16:30 ET` zamanlayıcı (açılışta telafili) ve parçalama destekli aksiyon öncelikli Telegram bildirimi.

## Konumlandırma ve Sınırlar

- Bu proje **"garanti kazandıran sistem" değil, riski kontrollü bir karar destek ve sanal borsa laboratuvarıdır.**
- Backtest’e FinBERT haber skoru, bilanço koruması ve devre kesici dahil değildir; asıl doğrulama canlı ileri test (`signal_history`) ve Alpaca Paper sonuçlarıdır.
- İleri testte dolu sinyal sayısı 20’nin altındayken istatistikler erkendir; karar vermeden önce birkaç hafta/ay veri birikmesi gerekir.
- Zamanlayıcı yerel Docker üzerinde çalışır; bilgisayar kapalıyken Alpaca sunucusundaki GTC stop-loss emirleri çalışmaya devam eder, kaçırılan günlük analiz ise bilgisayar açıldığında otomatik telafi edilir.
- Veri kaynağı `yfinance` resmi bir kurumsal akış değildir. Bu yazılım yatırım tavsiyesi değildir.

## Proje Dizin Yapısı

```text
fin-data-ai-pipeline/
├── docker/
│   └── init.sql
├── migrations/
│   ├── 001_portfolio_and_trades.sql
│   ├── 002_news_score_and_outcomes.sql
│   ├── 003_v5_readiness.sql
│   ├── 004_app_state.sql
│   ├── 005_v52_improvements.sql
│   ├── 006_diversified_watchlist.sql
│   └── 007_broker_orders.sql
├── scripts/
│   ├── regime_research.py
│   ├── signal_report.py
│   └── walk_forward_and_exits.py
├── src/
│   ├── api/
│   │   ├── static/
│   │   │   └── index.html      # 4 sekmeli web kontrol masası
│   │   ├── app.py
│   │   ├── jobs.py
│   │   ├── routes.py
│   │   ├── schemas.py
│   │   ├── security.py
│   │   ├── services.py
│   │   └── settings.py
│   ├── app_state.py
│   ├── backtest.py
│   ├── broker.py               # Alpaca Paper Trading + OTO/GTC stop + senkronizasyon
│   ├── config.py
│   ├── db.py
│   ├── fetch_news.py
│   ├── fetch_prices.py
│   ├── indicators.py
│   ├── logger.py
│   ├── market_calendar.py      # Ortak NYSE tatil & erken kapanış takvimi
│   ├── migrate.py
│   ├── news_relevance.py
│   ├── notifier.py
│   ├── pipeline_lock.py
│   ├── pipeline_runner.py
│   ├── portfolio_cli.py
│   ├── rag_query.py
│   ├── scheduler.py
│   ├── signal_engine.py
│   └── watchlist_cli.py
├── tests/
│   ├── test_api_routes.py
│   ├── test_api_services.py
│   ├── test_broker.py
│   ├── test_engine.py
│   ├── test_news_relevance.py
│   ├── test_regime_research.py
│   └── test_v52_improvements.py
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── LICENSE
├── README.md
├── docker-compose.yml
├── requirements-dev.txt
├── requirements.lock.txt
└── requirements.txt
```

## Kurulum ve Hızlı Başlangıç

```bash
# 1. Ortam değişkenlerini oluştur (.env içine en az 16 karakterlik API_KEY ekle)
cp .env.example .env

# 2. Docker ile tüm sistemi ayağa kaldır (PostgreSQL + API/Web Paneli + Zamanlayıcı)
docker compose --profile app up -d --build

# 3. İlk veri çekimi ve analizi çalıştır (veya panelden "Boru Hattını Çalıştır" butonuna bas)
docker compose --profile app exec api python src/pipeline_runner.py

# 4. Backtest raporunu al
python src/backtest.py
```

Web paneli: `http://127.0.0.1:8000/` · API dokümantasyonu: `http://127.0.0.1:8000/docs` · Sağlık kontrolü: `http://127.0.0.1:8000/health`

### Alpaca Paper Trading (Opsiyonel Sanal Borsa)
Ücretsiz Alpaca Paper hesabından aldığın anahtarları `.env` dosyasına ekle:

```env
BROKER_MODE=alpaca
AUTO_TRADE_ENABLED=true
ALPACA_API_KEY=your_paper_key
ALPACA_SECRET_KEY=your_paper_secret
ALPACA_BASE_URL=https://paper-api.alpaca.markets
PORTFOLIO_CAPITAL=100000.0
```

Ardından `docker compose --profile app up -d` ile konteynerleri yenile.

## REST API Uçları (`/api/v1/*` — `X-API-Key` gerekli)

- **Durum & Rapor:** `GET /status`, `GET /report/latest`
- **Sinyaller & Grafik:** `GET /signals/latest`, `GET /signals/{sym}/history`, `GET /symbols/{sym}/chart`, `GET /news/{sym}`, `GET /forward-test`
- **Portföy & Defter:** `GET /portfolio`, `POST /portfolio/positions`, `POST /portfolio/positions/{sym}/sell`, `GET /equity`, `GET /trades`
- **Sanal Borsa (Alpaca Paper):** `GET /broker/status`, `GET /broker/orders`, `POST /broker/sync`, `POST /broker/order`
- **İzleme Listesi & RAG:** `GET/POST/PATCH/DELETE /watchlist`, `POST /rag/query`
- **Arka Plan İşleri:** `POST /pipeline/run`, `GET /pipeline/status`, `POST /backtest/run`, `GET /backtest/summary`

## Doğrulama ve Testler

```bash
pytest -v
```

Toplam **154 birim, API ve broker testi** (tamamen çevrimdışı mock’lu) tüm strateji kilitlerini, ileri test matematiğini, Alpaca güvenlik/emir kurallarını ve API uçlarını doğrular.
