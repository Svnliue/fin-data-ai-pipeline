-- Sektor ve varlik sinifi cesitliligi: teknoloji agirligini dengelemek icin
-- finans, saglik, sanayi, temel tuketim, ABD tahvili ve gumus eklenir.
-- Mevcut sembollerin kullanici ayarlari (is_active / asset_type) kesinlikle ezilmez.
INSERT INTO watchlist (symbol, asset_type, is_active) VALUES
    ('JPM', 'STOCK', TRUE),
    ('LLY', 'STOCK', TRUE),
    ('COST', 'STOCK', TRUE),
    ('CAT', 'STOCK', TRUE),
    ('XLF', 'SECTOR_ETF', TRUE),
    ('XLV', 'SECTOR_ETF', TRUE),
    ('XLI', 'SECTOR_ETF', TRUE),
    ('XLP', 'SECTOR_ETF', TRUE),
    ('IEF', 'SECTOR_ETF', TRUE),
    ('SLV', 'COMMODITY', TRUE)
ON CONFLICT (symbol) DO NOTHING;
