# Fin-Data AI Pipeline (Alpha Engine v5.1)

Çok varlıklı (**STOCK**, **COMMODITY**, **SECTOR_ETF**, **LEVERAGED**) kantitatif karar destek, portföy yönetim, finansal NLP duygu analizi ve rejim doğrulama boru hattı. ABD hisseleri için **riski kontrollü sinyal aracıdır**; emir göndermez, yatırım tavsiyesi değildir.

Yerel çalışan REST API, web paneli ve otomatik günlük zamanlayıcı içerir.

## Mimari Akış

    +-------------------+     +-----------------------+     +-------------------------+
    |  Yahoo Finance    |     |  Polars ETL & Kalite  |     |  PostgreSQL + pgvector  |
    |  (5Y OHLCV + News)| --> |  Kontrol (Dedupe)     | --> |  (market_prices, news,  |
    +-------------------+     +-----------------------+     |   watchlist, portfolio, |
                                                            |   trades, signals)      |
                                                            +------------+------------+
                                                                         |
    +-------------------+     +-----------------------+                  v
    |  Telegram Bot     | <-- |  Alpha Engine v5.1    | <-- +-------------------------+
    |  & CLI Raporu     |     |  (Risk, Trailing SL,  |     |  ProsusAI/finbert       |
    +-------------------+     |   Forward-Test)       |     |  (DB Skor Önbelleği)    |
                              +-----------+-----------+     +-------------------------+
                                          |
              +---------------------------+---------------------------+
              |                                                       |
    +---------v---------+                                   +---------v---------+
    |  Zamanlayıcı      |                                   |  FastAPI + Panel  |
    |  (NYSE günlük,    |                                   |  /api/v1, /       |
    |   açılışta telafi)|                                   |  (X-API-Key)      |
    +-------------------+                                   +-------------------+

## Temel Yetenekler ve Mimari Katmanlar

### 1. Veri Katmanı ve Kalite Koruması (`src/fetch_prices.py`, `src/fetch_news.py`)
* `yfinance` ve `Polars` ile **5 yıllık (`5y`)** günlük OHLCV fiyat verileri çekilir; ağ hatalarında üstel geri çekilme (exponential backoff) uygulanır.
* NYSE seansı açıkken oluşan yarım günlük barlar filtrelenir; tüm sembollerin başarısız olması (`total_records == 0`) durumunda boru hattı hata fırlatarak durur ve 5 günden eski bayat fiyat barları loglanır.
* Haberler vektörleştirilmeden (`sentence-transformers/all-MiniLM-L6-v2`) önce mevcut URL kontrolüyle filtrelenir; yinelenen haberler modeli gereksiz yere çalıştırmaz.

### 2. Veritabanı ve Numaralı Migration Sistemi (`docker/init.sql`, `migrations/`, `src/migrate.py`)
* PostgreSQL 16 + `pgvector` HNSW indeksi üzerinde çalışır; port yerel arayüzle (`127.0.0.1:5433:5432`) sınırlandırılmıştır ve hassas dosyalar `.dockerignore` ile imaj dışında tutulur.
* `migrations/001_portfolio_and_trades.sql` ve `migrations/002_news_score_and_outcomes.sql` dosyaları `schema_migrations` tablosu üzerinden izlenerek güvenli ve tekrarlanabilir şekilde uygulanır.

### 3. FinBERT Duygu Önbelleği (`ProsusAI/finbert`)
* Son 7 günün haberleri analiz edilirken yalnızca `market_news.finbert_score IS NULL` olan yeni haberler FinBERT modelinden geçirilir ve net skor veritabanına kaydedilir; önceden skorlanmış haberler önbellekten okunur.

### 4. Varlık Sınıfına Duyarlı Karar ve Risk Motoru (`src/signal_engine.py`, `src/indicators.py`)
* **STOCK:** Makro rejim filtresi (`QQQ >= SMA-200`), `Fiyat >= SMA-200`, 3 günlük bilanço koruması, haber ve hacim/fiyat (`price_diff`) şok kilitleri ve dinamik ATR risk planı (`SL: 3.0x ATR`, `TP-1: 2.0x ATR`, `TP-2: 5.0x ATR`).
* **COMMODITY / SECTOR_ETF:** Makro hisse ayı rejiminden bağımsız değerlendirilir (`GLD`, `XLE` vb.; `SL: 3.0x ATR`, `TP-1: 2.0x ATR`, `TP-2: 5.0x ATR`).
* **LEVERAGED:** Sıkı stop (`1.5x ATR`), hedefler (`1.5x / 2.5x ATR`) ve 15 takvim günü maksimum elde tutma koruması (`TQQQ` vb.). Bölünme/ters bölünme gibi aşırı oynak enstrümanlar için `MAX_ATR_PCT` koruması aşağıdadır.

### 5. Portföy Yönetimi, Trailing Stop ve İşlem Defteri (`src/portfolio_cli.py`)
* Açık pozisyonlarda yükselen **Trailing Stop** uygulanır (stop seviyesi asla aşağı çekilmez).
* `TP-1` hedefine ulaşıldığında `%50` kısmi kâr alımı önerilir ve stop maliyete (breakeven) çekilir.
* Kapanan işlemler `trades` tablosuna işlenir; gerçekleşmiş PnL (`Realized PnL`), serbest nakit ve maksimum açık pozisyon limiti (`MAX_OPEN_POSITIONS`) canlı takip edilir.

### 6. İki Dönemli Rejim Doğrulama Backtesti (`src/backtest.py`)
* 200-bar teknik gösterge ısınma (warm-up) süresinin ardından sinyalin üretildiği günün ertesi iş günü açılışından (**next-open**) slippage ve komisyon dahil işlem açar.
* **Win Rate, Profit Factor, Sharpe Ratio, Expectancy ($)** ve **Max Drawdown** metriklerini ortak kasalı portföy ve iki ayrı piyasa döneminde raporlar.

### 7. Forward-Test Sonuç Takibi, Telegram Uyarısı ve NYSE Zamanlayıcı (`src/notifier.py`, `src/scheduler.py`)
* `signal_history` tablosuna gerçek fiyat barı tarihi (`bar_date`) yazılır ve geçmiş sinyallerin 5 ve 10 işlem günü sonraki gerçek getirileri (`outcome_5d_pct`, `outcome_10d_pct`) otomatik güncellenir.
* `.env` içerisinde `TELEGRAM_BOT_TOKEN` ve `TELEGRAM_CHAT_ID` tanımlıysa aksiyon gerektiren sinyaller ve zamanlayıcı boru hattı hataları Telegram üzerinden iletilir.
* `scheduler.py` hafta sonlarını ve ABD NYSE resmi tatillerini atlayarak `SCHEDULE_TIME` (`America/New_York`, varsayılan `16:15`) saatinde tam boru hattını çalıştırır.
* **Açılışta telafi:** Zamanlayıcı başlarken son tamamlanan seans için sinyal yoksa (bilgisayar kapalıydı, Docker durmuştu vb.) boru hattını bir kez otomatik çalıştırır.
* **Bölünme-güvenli ileri test:** Getiri, giriş fiyatı gelecek barlarla aynı (düzeltilmiş) seriden alınarak hesaplanır; böylece hisse bölünmesi/ters bölünmesi sahte getiri üretmez.

### 8. Giriş Filtreleri ve Devre Kesici (Güncel Davranış)
* **Giriş eşiği:** `AL` için skor `>= BUY_SCORE_THRESHOLD` (varsayılan `1.5`), `GÜÇLÜ AL` için `>= STRONG_BUY_SCORE_THRESHOLD` (`2.25`).
* **ADX kilidi:** `ADX(14) < ADX_MIN_TREND` (varsayılan `20`) ise yatay piyasa nedeniyle giriş kilitlenir.
* **Yöne duyarlı hacim:** `STRONG_VOL_RATIO` üstü hacimde alıcı gün `+0.5`, satıcı gün `-0.5` puan verir. Düşüş trendinde RSI aşırı satım puanı verilmez (düşen bıçak kilidi).
* **Devre kesici tepesi yuvarlanan penceredir:** son `CB_PEAK_LOOKBACK_DAYS` (`60`) gündeki en yüksek MTM özsermaye referans alınır. Tüm zamanların tepesi kullanılmaz; böylece bir kez `MAX_DRAWDOWN_PCT` aşıldığında bot sonsuza dek kilitli kalmaz, eski tepe pencereden çıkınca kilit kendiliğinden açılır.
* **Backtest raporu** çıkış nedeni kırılımını (stop, TP-2, trend bozulması, max süre...) ve aynı dönemin QQQ ile evren al-tut kıyasını (alpha) içerir.
* `scripts/walk_forward_and_exits.py` tüm semboller için ortak kesim tarihiyle train/test ayırır ve ADX/eşik filtrelerini gerçekten kapatarak ablation yapar.

### 9. Haber Gürültüsü, Şok Kilidi ve Veri Sağlığı
* **Haber alaka filtresi (yalnızca STOCK):** Habere sembol (tam kelime) veya şirket adı takma adı geçmiyorsa atlanır (`src/news_relevance.py`). 2 harfli semboller için `$` işareti gerekir.
* **Haber şok kilidi:** Son `SHOCK_WINDOW_DAYS` (`3`) günde en az `SHOCK_MIN_HEADLINES` (`3`) başlık `-0.75` altında **ve** ağırlıklı ortalama `SHOCK_AVG_MAX` (`-0.30`) altındaysa yeni giriş kilitlenir. Rutin "sektör güncellemesi" başlıkları şok sayılmaz. Tek bir kötü başlık kilit üretmez.
* **Yetersiz haber:** `NEWS_MIN_HEADLINES` (`3`) altında başlık varsa duygu skoru nötr (`0`) kabul edilir.
* **Aşırı oynaklık koruması:** `ATR %` değeri `MAX_ATR_PCT` (`15`) üstündeyse yeni giriş `GİRİŞ UYGUN DEĞİL (AŞIRI OYNAK)` olur.
* **Veri sağlığı:** Fiyat verisi `ok / warning / stale` olarak panelde gösterilir; sembol bazlı çekme hataları ve haber hataları rapora uyarı olarak yazılır, boru hattı yarıda kalmaz. (NYSE tatil takvimini bilmez; tatil sonrası kısa süreli uyarı normaldir.)

## Konumlandırma ve Sınırlar

Bu proje **"kazandıran sistem" değil, riski kontrollü bir sinyal / karar destek aracıdır.** Emir göndermez; sinyal, risk planı ve portföy takibi üretir.

* Backtest (2022-09 → 2026-11, canlı karar motoruyla, next-open + slippage + komisyon): strateji **QQQ al-tut getirisini geçmez**; amaç getiri maksimizasyonu değil, düşük drawdown ve disiplinli çıkıştır. Güncel rakamlar için `python src/backtest.py` çıktısındaki KIYAS satırlarına bakın.
* Backtest'e FinBERT haber skoru, bilanço koruması ve devre kesici dahil değildir; canlı sonuçlar farklı olabilir. Evren bugünün bilinen hisselerinden oluştuğu için hayatta kalma yanlılığı içerir.
* Çıkış ayarları (`SL 3.0 / TP-1 2.0 / TP-2 5.0 x ATR`) dondurulmuştur. Parametre seçimi için test dönemini tekrar kullanmayın; asıl doğrulama ileri testtir (`signal_history` 5g/10g sonuçları, `scripts/signal_report.py`).
* `RUNNER_AFTER_TP1` (TP-1 sonrası yalnızca trailing stop) bir hipotez bayrağıdır ve varsayılan olarak kapalıdır.
* **İleri test erkendir:** Dolu sonuç sayısı 20'nin altındayken ortalamalar istatistiksel olarak anlamsızdır; panel de bunu belirtir. Birkaç hafta/ay birikmesini bekleyin.
* **Bilgisayara bağımlılık:** Zamanlayıcı yerel Docker üzerinde çalışır. Bilgisayar kapalıysa analiz o anda yapılmaz; açıldığında telafi edilir. Kesintisiz çalışma için bir sunucu gerekir.
* Veri kaynağı `yfinance` resmi bir kaynak değildir; kesinti ve düzeltme (split vb.) riski vardır.
* Bu yazılım yatırım tavsiyesi değildir.

## Proje Dizin Yapısı

```text
fin-data-ai-pipeline/
├── docker/
│   └── init.sql
├── migrations/
│   ├── 001_portfolio_and_trades.sql
│   ├── 002_news_score_and_outcomes.sql
│   ├── 003_v5_readiness.sql
│   └── 004_app_state.sql
├── scripts/
│   ├── ablation.py
│   ├── e2e_portfolio_check.py
│   ├── regime_research.py
│   ├── signal_report.py
│   └── walk_forward_and_exits.py
├── src/
│   ├── api/
│   │   ├── static/
│   │   │   └── index.html      # web paneli
│   │   ├── app.py
│   │   ├── jobs.py
│   │   ├── routes.py
│   │   ├── schemas.py
│   │   ├── security.py
│   │   ├── settings.py
│   │   └── services.py
│   ├── app_state.py
│   ├── backtest.py
│   ├── config.py
│   ├── db.py
│   ├── fetch_news.py
│   ├── fetch_prices.py
│   ├── indicators.py
│   ├── logger.py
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
│   ├── test_engine.py
│   ├── test_news_relevance.py
│   └── test_regime_research.py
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

    # 1. PostgreSQL + pgvector konteynerini başlat (API + zamanlayıcı için: docker compose --profile app up -d --build)
    docker compose up -d

    # 2. Ortam değişkenlerini oluştur
    cp .env.example .env

    # 3. Python bağımlılıklarını kur ve şema migration dosyalarını uygula
    pip install -r requirements.txt
    python src/migrate.py

    # 4. Uçtan uca veri çekme, FinBERT skorlama ve sinyal üretimini çalıştır
    python src/pipeline_runner.py

    # 5. İki dönemli rejim doğrulama backtest raporunu al
    python src/backtest.py

## Portföy ve İzleme Listesi Komutları

    # Portföy durumunu görüntüle
    python src/portfolio_cli.py list

    # Yeni pozisyon ekle (opsiyonel giriş tarihi ile)
    python src/portfolio_cli.py buy NVDA 5 150.00 2026-11-28

    # Pozisyon sat / kapat (kısmi veya tam)
    python src/portfolio_cli.py sell NVDA 2 168.50

    # İzleme listesini yönet
    python src/watchlist_cli.py list
    python src/watchlist_cli.py add AMD
    python src/watchlist_cli.py add IREX LEVERAGED

## Doğrulama ve Testler

    pytest -v

## REST API (FastAPI)

```bash
# 1) .env içine API_KEY ekle (en az 16 karakter):
python -c "import secrets; print(secrets.token_urlsafe(32))"

# 2) Yerelde çalıştır
pip install -r requirements-dev.txt
cd src && uvicorn api.app:app --port 8000          # veya: PYTHONPATH=src uvicorn api.app:app

# 3) Docker ile (db + api + scheduler)
docker compose --profile app up -d --build
```

Tüm `/api/v1/*` uçları `X-API-Key` başlığı ister. Dokümantasyon: `http://127.0.0.1:8000/docs`. `/health` anahtarsızdır.

```bash
curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/api/v1/status
curl -H "X-API-Key: $API_KEY" "http://127.0.0.1:8000/api/v1/signals/latest?decision_code=BUY"
curl -X POST -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/api/v1/pipeline/run
curl -X POST -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
     -d '{"symbol":"NFLX"}' http://127.0.0.1:8000/api/v1/watchlist
```

Uçlar: `status`, `report/latest`, `signals/latest`, `signals/{sym}/history`, `forward-test`, `equity`, `trades`, `portfolio` (+ `positions` alım, `positions/{sym}/sell`), `watchlist` (GET/POST/PATCH/DELETE), `rag/query`, `pipeline/run|status`, `backtest/run|summary`.
Bu araç karar desteğidir, yatırım tavsiyesi değildir.

## Web paneli

API çalışırken tarayıcıda `http://127.0.0.1:8000/` (veya `/dashboard/`) adresini aç, `API_KEY` değerini gir.
Panel: piyasa rejimi, sermaye, sinyal tablosu (satıra tıklayınca gerekçe/risk planı), portföy, ileri test ve sermaye eğrisi.
Anahtar yalnızca o tarayıcının localStorage'ında tutulur; ortak bir bilgisayarda "Çıkış"a bas.
