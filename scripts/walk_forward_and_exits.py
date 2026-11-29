"""
70/30 dönem ayrımlı doğrulama (ORTAK tarih kesimi) + giriş filtresi ablation + çıkış parametresi taraması.

Önemli notlar:
  - Tüm semboller için TEK bir kesim tarihi kullanılır (sembol bazlı satır indeksi kullanılmaz).
  - Her sonuç satırının yanında aynı dönemin QQQ al-tut getirisi gösterilir.
  - "Mevcut" çıkış ayarı config.py'deki canlı profillerdir; ızgara kombinasyonları onun yanında sınanır.
  - Test dönemi bir kez görüldükten sonra parametre seçmek için kullanılırsa OOS olmaktan çıkar.
    Bu script KARAR vermek için değil, mevcut ayarın dayanıklılığını görmek içindir.

Çalıştırma:
    python scripts/walk_forward_and_exits.py
    python scripts/walk_forward_and_exits.py --symbols AAPL MSFT NVDA GLD XLE
"""
import argparse
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import polars as pl
import backtest
import signal_engine
from config import ASSET_PROFILES, BENCHMARK_SYMBOL, get_active_asset_map
from signal_engine import load_prices_df

LINE = "=" * 134


def _patch_entry_rules(
    disable_vol: bool = False,
    min_rs_pct: float | None = None,
    adx_min: float | None = None,
    buy_threshold: float | None = None,
    runner: bool | None = None,
):
    """Giriş kurallarını geçici olarak değiştirir. adx_min / buy_threshold motorun GERÇEK sabitlerini ezer."""
    orig_score_factors = signal_engine._score_factors
    orig_adx = signal_engine.ADX_MIN_TREND
    orig_buy = signal_engine.BUY_SCORE_THRESHOLD
    orig_runner = signal_engine.RUNNER_AFTER_TP1

    def patched_score_factors(row: dict, asset_type: str, sentiment: float):
        modified = dict(row)
        if min_rs_pct is not None:
            rs = float(modified.get("rs_vs_qqq_pct") or 0.0)
            if 0.0 < rs < min_rs_pct:
                modified["rs_vs_qqq_pct"] = 0.0
        if disable_vol:
            modified["vol_ratio"] = 1.0
        return orig_score_factors(modified, asset_type, sentiment)

    signal_engine._score_factors = patched_score_factors
    if adx_min is not None:
        signal_engine.ADX_MIN_TREND = adx_min
    if buy_threshold is not None:
        signal_engine.BUY_SCORE_THRESHOLD = buy_threshold
    if runner is not None:
        signal_engine.RUNNER_AFTER_TP1 = runner

    def restore():
        signal_engine._score_factors = orig_score_factors
        signal_engine.ADX_MIN_TREND = orig_adx
        signal_engine.BUY_SCORE_THRESHOLD = orig_buy
        signal_engine.RUNNER_AFTER_TP1 = orig_runner

    return restore


def _patch_exit_profiles(sl_mult: float, tp1_mult: float, tp2_mult: float, lev_max_hold: int):
    snapshots = {k: dict(v) for k, v in ASSET_PROFILES.items()}
    for k, prof in ASSET_PROFILES.items():
        if k == "LEVERAGED":
            prof["sl_atr"] = min(sl_mult, 1.5)
            prof["tp1_atr"] = min(tp1_mult, 1.5)
            prof["tp2_atr"] = max(tp2_mult, 2.0)
            prof["max_hold_days"] = lev_max_hold
        else:
            prof["sl_atr"] = sl_mult
            prof["tp1_atr"] = tp1_mult
            prof["tp2_atr"] = tp2_mult

    def restore():
        for k, snap in snapshots.items():
            ASSET_PROFILES[k].clear()
            ASSET_PROFILES[k].update(snap)

    return restore


def _print_header(title: str) -> None:
    print("\n" + LINE)
    print(title)
    print(LINE)
    print(f"{'KURAL / DÖNEM':<44} | {'GETIRI':>8} | {'QQQ A&T':>8} | {'PF':>5} | {'SHARPE':>6} | {'MAX_DD':>8} | {'ISLEM':>5} | {'WIN%':>6} | {'YATIRIM':>7}")
    print("-" * 134)


def _print_row(label: str, res: dict, raw_df: pl.DataFrame) -> None:
    bench = backtest.benchmark_buy_hold(raw_df, BENCHMARK_SYMBOL, res.get("start_date"), res.get("end_date"))
    qqq = f"{bench['return_pct']:+7.2f}%" if bench else "    n/a"
    print(
        f"{label:<44} | "
        f"{res['total_return_pct']:+7.2f}% | {qqq} | "
        f"{res['profit_factor']:5.2f} | "
        f"{res['sharpe']:6.2f} | "
        f"{res['max_dd_pct']:7.2f}% | "
        f"{res['total_trades']:5d} | "
        f"{res['win_rate']:5.1f}% | "
        f"{res.get('avg_exposure_pct', 0.0):6.1f}%"
    )


def _run_pair(train_map: dict, test_map: dict, asset_map: dict) -> tuple[dict, dict]:
    return (
        backtest.run_portfolio_simulation(train_map, asset_map),
        backtest.run_portfolio_simulation(test_map, asset_map),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ortak tarih kesimli 70/30 doğrulama ve çıkış taraması")
    parser.add_argument("--symbols", nargs="*", default=None, help="Özel sembol listesi (varsayılan: DB izleme listesi)")
    args = parser.parse_args()

    active_map = get_active_asset_map()
    if args.symbols:
        asset_map = {s.strip().upper(): active_map.get(s.strip().upper(), "STOCK") for s in args.symbols}
    else:
        asset_map = active_map

    raw_df = load_prices_df()
    available = set(raw_df["symbol"].unique().to_list()) if not raw_df.is_empty() else set()
    missing = sorted(set(asset_map) - available)
    if missing:
        print(f"[UYARI] DB'de fiyat verisi olmayan semboller atlandı: {', '.join(missing)}")
        asset_map = {k: v for k, v in asset_map.items() if k in available}

    prepared, _ = backtest._prepare_all_symbols(raw_df, asset_map)
    train_map, test_map, cut = backtest.split_prepared_by_date(prepared, ratio=0.70)
    if cut is None:
        print("Yeterli veri yok (ortak tarih sayısı < 50).")
        return

    print(f"\nSembol sayısı: {len(prepared)} ({', '.join(sorted(prepared))})")
    print(f"Ortak kesim tarihi: {cut} | TRAIN: < {cut} | TEST (OOS): >= {cut}")

    # 1) Giriş kuralları — gerçek ablation (mevcut motor sabitlerini ezerek)
    entry_candidates = [
        ("Mevcut motor (baseline)", {}),
        ("ADX kilidi KAPALI", {"adx_min": 0.0}),
        ("Eski AL eşiği 0.75 (ADX açık)", {"buy_threshold": 0.75}),
        ("ADX KAPALI + eski eşik 0.75", {"adx_min": 0.0, "buy_threshold": 0.75}),
        ("Hacim skoru kapalı", {"disable_vol": True}),
        ("Sıkı RS >= 4.0%", {"min_rs_pct": 4.0}),
    ]
    _print_header("1) GİRİŞ KURALLARI (ABLATION) — TRAIN vs TEST (OOS)")
    for name, opts in entry_candidates:
        restore = _patch_entry_rules(**opts)
        try:
            tr, te = _run_pair(train_map, test_map, asset_map)
        finally:
            restore()
        _print_row(f"{name} [Train]", tr, raw_df)
        _print_row(f"{name} [Test ]", te, raw_df)
        print("-" * 134)

    # 2) Çıkış parametreleri
    snapshot = {k: dict(v) for k, v in ASSET_PROFILES.items()}
    cur = snapshot.get("STOCK", {})
    cur_label = f"MEVCUT (SL {cur.get('sl_atr')} / TP {cur.get('tp1_atr')}-{cur.get('tp2_atr')})"

    _print_header("2) ÇIKIŞ PARAMETRE TARAMASI — TRAIN / TEST / TÜMÜ")
    tr, te = _run_pair(train_map, test_map, asset_map)
    full = backtest.run_portfolio_simulation(prepared, asset_map)
    _print_row(f"{cur_label} [Train]", tr, raw_df)
    _print_row(f"{cur_label} [Test ]", te, raw_df)
    _print_row(f"{cur_label} [Tümü]", full, raw_df)
    print("-" * 134)

    exit_grid = [
        (2.0, 1.5, 3.5, 10),
        (2.5, 2.0, 4.0, 10),
        (2.5, 2.0, 4.5, 15),
        (3.0, 2.0, 5.0, 15),
        (1.8, 1.2, 3.0, 7),
    ]
    for sl_m, tp1_m, tp2_m, hold_d in exit_grid:
        restore = _patch_exit_profiles(sl_m, tp1_m, tp2_m, hold_d)
        try:
            tr, te = _run_pair(train_map, test_map, asset_map)
            full = backtest.run_portfolio_simulation(prepared, asset_map)
        finally:
            restore()
        label = f"SL {sl_m} / TP {tp1_m}-{tp2_m} / {hold_d}g"
        _print_row(f"{label} [Train]", tr, raw_df)
        _print_row(f"{label} [Test ]", te, raw_df)
        _print_row(f"{label} [Tümü]", full, raw_df)
        print("-" * 134)

    # 3) RUNNER hipotezi: TP-1 sonrasi kalan yarim pozisyonda TP-2 yok, sadece trailing stop (TEK hipotez)
    _print_header("3) RUNNER HIPOTEZI — MEVCUT CONFIG ILE (TP-2 sabit vs TP-1 sonrasi sadece trailing)")
    for name, opts in [("Mevcut (TP-2 ile kapat)", {"runner": False}), ("RUNNER (TP-1 sonrasi sadece trailing)", {"runner": True})]:
        restore = _patch_entry_rules(**opts)
        try:
            tr, te = _run_pair(train_map, test_map, asset_map)
            full = backtest.run_portfolio_simulation(prepared, asset_map)
        finally:
            restore()
        _print_row(f"{name} [Train]", tr, raw_df)
        _print_row(f"{name} [Test ]", te, raw_df)
        _print_row(f"{name} [Tümü]", full, raw_df)
        print("-" * 134)
    print(LINE)


if __name__ == "__main__":
    main()