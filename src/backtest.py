import math
from datetime import date, timedelta

import polars as pl

from config import (
    get_active_asset_map,
    ASSET_PROFILES,
    BENCHMARK_SYMBOL,
    BREAKEVEN_BUFFER,
    PORTFOLIO_CAPITAL,
    RISK_PER_TRADE,
    MAX_POSITION_PCT,
    MAX_OPEN_POSITIONS,
    MAX_SAME_GROUP_POSITIONS,
    COMMISSION_RATE,
    SLIPPAGE_RATE,
    MACRO_HYSTERESIS_PCT,
)
from indicators import add_technical_indicators
from signal_engine import load_prices_df, generate_signal, evaluate_held_position

# Bu backtest CANLI karar motorunu (generate_signal / evaluate_held_position) dogrudan cagirir.
# Canli motorla ayni olmayan tek yerler: FinBERT haber skoru (0 kabul edilir), bilanco korumasi ve
# devre kesiciler (geçmis haber/bilanco verisi yok) ile gercek emir yurutme varsayimlari:
#   - Karar bar KAPANISINDA verilir, islem ERTESI BAR ACILISINDA slippage + komisyonla yapilir.
#   - Acik pozisyonda onceki kapanista kalici hale gelen trailing stop gun ici (gap dahil) izlenir.

ENTRY_DECISIONS = ("AL", "GÜÇLÜ AL")
PARTIAL_FRACTION = 0.5


def _exit_reason_from_decision(decision: str) -> str:
    """Canli motorun kapanis kararini rapor icin kisa bir cikis nedenine cevirir."""
    if "TRAILING STOP" in decision:
        return "Trailing stop (kapanis)"
    if "MAX SÜRE" in decision:
        return "Kaldirac max sure"
    if "TREND / MOMENTUM" in decision:
        return "Trend/momentum bozulmasi"
    if "TP-2" in decision:
        return "TP-2 hedefi"
    return "Diger"


def _is_full_exit(decision: str) -> bool:
    return decision.startswith("POZİSYONU KAPAT") or decision.startswith("KÂR AL VE KAPAT")


def _is_partial_exit(decision: str) -> bool:
    return decision.startswith("KISMİ KÂR AL")


def _bar_date(r: dict, idx: int) -> date:
    return r.get("price_date") or (date(2025, 1, 1) + timedelta(days=idx))


def _macro_bull(r: dict) -> bool:
    return bool(r.get("macro_bull", r.get("qqq_bull", False)))


def _open_position(r: dict, dt: date, atr: float, asset_type: str, cash: float, equity: float):
    """Bekleyen girisi bugunun acilisinda slippage + komisyonla uygular. Alinamazsa (None, 0.0) doner."""
    profile = ASSET_PROFILES.get(asset_type, ASSET_PROFILES["STOCK"])
    exec_px = float(r["open"]) * (1.0 + SLIPPAGE_RATE)
    sl = max(0.01, exec_px - (profile["sl_atr"] * atr))
    risk_per_share = max(exec_px - sl, 0.01)
    shares = math.floor(
        min(
            (equity * RISK_PER_TRADE) / risk_per_share,
            (equity * MAX_POSITION_PCT) / exec_px,
            cash / (exec_px * (1.0 + COMMISSION_RATE)),
        )
    )
    if shares <= 0:
        return None, 0.0

    fee = shares * exec_px * COMMISSION_RATE
    pos = {
        "shares": float(shares),
        "entry_price": exec_px,
        "entry_date": dt,
        "initial_atr": atr,
        "stop_loss": sl,
        "tp1": exec_px + (profile["tp1_atr"] * atr),
        "tp2": exec_px + (profile["tp2_atr"] * atr),
        "scaled_out": False,
        "realized_partial": 0.0,
        "entry_fee": fee,
        "pending": None,
    }
    return pos, (shares * exec_px) + fee


def _close_position(pos: dict, exit_px: float) -> tuple[float, float]:
    """Kalan adedi kapatir. Donus: (nakit_girisi, tum_islemin_toplam_pnl'i)."""
    proceeds = pos["shares"] * exit_px * (1.0 - COMMISSION_RATE)
    pnl = pos["realized_partial"] + (proceeds - (pos["shares"] * pos["entry_price"])) - pos["entry_fee"]
    return proceeds, pnl


def _advance_position(pos: dict, r: dict, dt: date, asset_type: str):
    """
    Bir bar boyunca acik pozisyonu yonetir.
    Donus: (pozisyon | None, nakit_degisimi, kapanan_islem_pnl | None)
    """
    open_px = float(r["open"])
    low_px = float(r["low"])
    cash_delta = 0.0

    # 1. Onceki kapanista verilen karari bugunun acilisinda uygula
    pending = pos.get("pending")
    pos["pending"] = None
    if pending == "FULL":
        pos["exit_reason"] = pos.get("pending_reason") or "Diger"
        proceeds, pnl = _close_position(pos, open_px * (1.0 - SLIPPAGE_RATE))
        return None, proceeds, pnl
    if pending == "PARTIAL" and not pos["scaled_out"]:
        sell_shares = pos["shares"] * PARTIAL_FRACTION
        exec_px = open_px * (1.0 - SLIPPAGE_RATE)
        proceeds = sell_shares * exec_px * (1.0 - COMMISSION_RATE)
        pos["realized_partial"] += proceeds - (sell_shares * pos["entry_price"])
        pos["shares"] -= sell_shares
        pos["scaled_out"] = True
        pos["stop_loss"] = max(pos["stop_loss"], pos["entry_price"] * BREAKEVEN_BUFFER)
        cash_delta += proceeds

    # 2. Gun ici koruyucu stop (onceki kapanista kalici hale gelen trailing stop)
    stop = pos["stop_loss"]
    exit_px = None
    if open_px <= stop:
        exit_px = open_px * (1.0 - SLIPPAGE_RATE)
    elif low_px <= stop:
        exit_px = stop * (1.0 - SLIPPAGE_RATE)
    if exit_px is not None:
        pos["exit_reason"] = "Stop (TP-1 sonrasi breakeven/trailing)" if pos["scaled_out"] else "Stop-loss (gun ici/gap)"
        proceeds, pnl = _close_position(pos, exit_px)
        return None, cash_delta + proceeds, pnl

    # 3. Kapanista CANLI pozisyon karar motorunu calistir
    held_macro_bull = bool(r.get("macro_bull", r.get("qqq_bull", True)))
    decision, _, _, risk = evaluate_held_position(
        r, pos, asset_type, 0.0, min_news_score=0.0, days_to_earnings=None, as_of_date=dt, is_macro_bull=held_macro_bull
    )
    pos["stop_loss"] = max(pos["stop_loss"], risk["stop_loss"])  # canli: GREATEST(stop_loss, yeni_stop)
    if _is_full_exit(decision):
        pos["pending"] = "FULL"
        pos["pending_reason"] = _exit_reason_from_decision(decision)
    elif _is_partial_exit(decision) and not pos["scaled_out"]:
        pos["pending"] = "PARTIAL"
    return pos, cash_delta, None


def _compute_metrics(closed_pnls: list[float], equity_curve: list[float]) -> dict:
    wins = [p for p in closed_pnls if p > 0]
    losses = [abs(p) for p in closed_pnls if p <= 0]
    profit_factor = (sum(wins) / sum(losses)) if losses else (99.0 if wins else 0.0)
    win_rate = (len(wins) / len(closed_pnls) * 100.0) if closed_pnls else 0.0
    expectancy = (sum(closed_pnls) / len(closed_pnls)) if closed_pnls else 0.0

    rets = [
        (equity_curve[i] - equity_curve[i - 1]) / equity_curve[i - 1]
        for i in range(1, len(equity_curve))
        if equity_curve[i - 1] > 0
    ]
    sharpe = 0.0
    if len(rets) > 1:
        mean_r = sum(rets) / len(rets)
        std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rets) / (len(rets) - 1))
        sharpe = (mean_r / std_r) * math.sqrt(252) if std_r > 0 else 0.0

    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = ((eq - peak) / peak) * 100.0 if peak > 0 else 0.0
        if dd < max_dd:
            max_dd = dd

    return {
        "trades": len(closed_pnls),
        "win_rate": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "sharpe": round(sharpe, 2),
        "expectancy_usd": round(expectancy, 2),
        "max_dd_pct": round(max_dd, 2),
    }


def _simulate_slice(rows: list[dict], asset_type: str) -> dict:
    """Tek varlik icin simulasyon: canli karar motoru + next-open + slippage + komisyon."""
    cash = PORTFOLIO_CAPITAL
    pos = None
    pending_entry = None
    closed_pnls: list[float] = []
    equity_curve = [PORTFOLIO_CAPITAL]

    for idx, r in enumerate(rows):
        if r.get("atr_14") is None:
            continue
        dt = _bar_date(r, idx)

        # 1. Bekleyen girisi bugunun acilisinda uygula
        if pending_entry is not None and pos is None:
            pos, cost = _open_position(r, dt, pending_entry["atr"], asset_type, cash, cash)
            if pos is not None:
                cash -= cost
            pending_entry = None

        # 2. Acik pozisyonu yonet
        if pos is not None:
            pos, cash_delta, pnl = _advance_position(pos, r, dt, asset_type)
            cash += cash_delta
            if pnl is not None:
                closed_pnls.append(pnl)

        # 3. Pozisyon yoksa kapanista canli giris motoruna sor
        if pos is None and pending_entry is None:
            decision, _, _, _ = generate_signal(
                r, asset_type, 0.0, _macro_bull(r),
                min_news_score=0.0,
                days_to_earnings=None,
                available_cash=cash,
                open_positions_count=0,
                effective_capital=cash,
            )
            if decision in ENTRY_DECISIONS:
                pending_entry = {"atr": float(r["atr_14"])}

        equity_curve.append(cash + (pos["shares"] * float(r["close"]) if pos is not None else 0.0))

    if pos is not None:
        last_px = float(rows[-1]["close"]) * (1.0 - SLIPPAGE_RATE)
        proceeds, pnl = _close_position(pos, last_px)
        cash += proceeds
        closed_pnls.append(pnl)
        equity_curve[-1] = cash

    total_ret = ((cash - PORTFOLIO_CAPITAL) / PORTFOLIO_CAPITAL) * 100.0
    bh_ret = ((float(rows[-1]["close"]) - float(rows[0]["close"])) / float(rows[0]["close"])) * 100.0

    result = _compute_metrics(closed_pnls, equity_curve)
    result["return_pct"] = round(total_ret, 2)
    result["bh_pct"] = round(bh_ret, 2)
    return result


def buy_hold_stats(closes: list[float]) -> dict:
    """Kapanis serisi icin al-tut getirisi ve max drawdown (yuzde)."""
    closes = [float(c) for c in closes if c is not None]
    if len(closes) < 2 or closes[0] <= 0:
        return {"return_pct": 0.0, "max_dd_pct": 0.0}
    peak = closes[0]
    max_dd = 0.0
    for c in closes:
        peak = max(peak, c)
        dd = ((c - peak) / peak) * 100.0
        max_dd = min(max_dd, dd)
    return {
        "return_pct": round(((closes[-1] - closes[0]) / closes[0]) * 100.0, 2),
        "max_dd_pct": round(max_dd, 2),
    }


def benchmark_buy_hold(raw_df: pl.DataFrame, symbol: str, start: date | None, end: date | None) -> dict | None:
    if start is None or end is None:
        return None
    sub = raw_df.filter(
        (pl.col("symbol") == symbol) & (pl.col("price_date") >= start) & (pl.col("price_date") <= end)
    ).sort("price_date")
    if sub.height < 2:
        return None
    return buy_hold_stats(sub["close"].to_list())


def equal_weight_buy_hold(prepared: dict[str, list[dict]], start: date | None, end: date | None) -> dict | None:
    """Evrendeki her sembolu esit agirlikla al-tut (yeniden dengeleme yok): ortalama getiri."""
    rets = []
    for rows in prepared.values():
        closes = [float(r["close"]) for r in rows if start is not None and end is not None and start <= r["price_date"] <= end]
        if len(closes) >= 2 and closes[0] > 0:
            rets.append((closes[-1] - closes[0]) / closes[0] * 100.0)
    if not rets:
        return None
    return {"return_pct": round(sum(rets) / len(rets), 2), "symbols": len(rets)}


def split_prepared_by_date(prepared: dict[str, list[dict]], ratio: float = 0.70) -> tuple[dict, dict, date | None]:
    """
    Tum semboller icin ORTAK bir kesim tarihiyle egitim/test ayrimi.
    (Sembol bazli satir indeksiyle bolmek kisa gecmisli sembollerde farkli takvim donemleri uretir.)
    """
    all_dates = sorted({r["price_date"] for rows in prepared.values() for r in rows})
    if len(all_dates) < 50:
        return {}, {}, None
    cut = all_dates[int(len(all_dates) * ratio)]
    train = {s: [r for r in rows if r["price_date"] < cut] for s, rows in prepared.items()}
    test = {s: [r for r in rows if r["price_date"] >= cut] for s, rows in prepared.items()}
    train = {s: rows for s, rows in train.items() if len(rows) >= 30}
    test = {s: rows for s, rows in test.items() if len(rows) >= 20}
    return train, test, cut


def _summarize_exit_reasons(records: list[tuple[str, float]]) -> dict[str, dict]:
    by_reason: dict[str, list[float]] = {}
    for reason, pnl in records:
        by_reason.setdefault(reason, []).append(pnl)
    summary = {}
    for reason, pnls in by_reason.items():
        wins = sum(1 for p in pnls if p > 0)
        summary[reason] = {
            "trades": len(pnls),
            "total_pnl": round(sum(pnls), 2),
            "avg_pnl": round(sum(pnls) / len(pnls), 2),
            "win_rate": round(wins / len(pnls) * 100.0, 1),
        }
    return summary


def _prepare_all_symbols(raw_df: pl.DataFrame, asset_map: dict[str, str]) -> tuple[dict[str, list[dict]], dict]:
    qqq_df = raw_df.filter(pl.col("symbol") == BENCHMARK_SYMBOL).sort("price_date")
    qqq_ind = add_technical_indicators(qqq_df)
    qqq_ret_df = qqq_ind.select(["price_date", pl.col("ret_20d").alias("qqq_ret_20d")])
    band = max(0.0, float(MACRO_HYSTERESIS_PCT))
    qqq_bull_map: dict = {}
    is_bull: bool | None = None
    for dt_val, c, s in zip(qqq_ind["price_date"].to_list(), qqq_ind["close"].to_list(), qqq_ind["sma_200"].to_list()):
        if s is None or c is None:
            qqq_bull_map[dt_val] = False
            continue
        if is_bull is None:
            is_bull = c >= s
        elif not is_bull and c > s * (1.0 + band):
            is_bull = True
        elif is_bull and c < s * (1.0 - band):
            is_bull = False
        qqq_bull_map[dt_val] = bool(is_bull)

    prepared = {}
    for sym in asset_map.keys():
        sub = raw_df.filter(pl.col("symbol") == sym).sort("price_date")
        if sub.height < 220:
            continue
        ind_df = add_technical_indicators(sub, qqq_ret_df)
        rows = ind_df.to_dicts()
        for r in rows:
            r["macro_bull"] = bool(qqq_bull_map.get(r["price_date"], False))
        prepared[sym] = rows[200:]
    return prepared, qqq_bull_map


def run_portfolio_simulation(prepared: dict[str, list[dict]], asset_map: dict[str, str]) -> dict:
    """
    Ortak kasali coklu-sembol simulasyon. Canli run_analysis ile ayni kurallar:
    MAX_OPEN_POSITIONS, grup limiti, en yuksek guven skoruna gore oncelik, serbest nakit dusulerek ilerler.
    """
    date_lookup = {sym: {r["price_date"]: r for r in rows} for sym, rows in prepared.items()}
    all_dates = sorted({d for m in date_lookup.values() for d in m})
    symbols = sorted(prepared.keys())

    cash = PORTFOLIO_CAPITAL
    positions: dict[str, dict] = {}
    pending_entries: dict[str, dict] = {}
    last_close: dict[str, float] = {}
    closed_pnls: list[float] = []
    exit_records: list[tuple[str, float]] = []
    equity_curve = [PORTFOLIO_CAPITAL]
    exposure_samples: list[float] = []
    max_concurrent = 0

    def _equity() -> float:
        return cash + sum(p["shares"] * last_close.get(s, p["entry_price"]) for s, p in positions.items())

    for dt in all_dates:
        # 1. Dunku kapanista verilen giris kararlarini bugunun acilisinda uygula
        for sym in sorted(pending_entries):
            r = date_lookup[sym].get(dt)
            atype = asset_map.get(sym, "STOCK")
            group = sum(1 for p_sym in positions if asset_map.get(p_sym, "STOCK") == atype)
            if (
                r is not None
                and sym not in positions
                and len(positions) < MAX_OPEN_POSITIONS
                and group < MAX_SAME_GROUP_POSITIONS
            ):
                pos, cost = _open_position(r, dt, pending_entries[sym]["atr"], atype, cash, _equity())
                if pos is not None:
                    cash -= cost
                    positions[sym] = pos
        pending_entries.clear()
        max_concurrent = max(max_concurrent, len(positions))

        # 2. Acik pozisyonlari canli motorla yonet
        for sym in sorted(positions):
            r = date_lookup[sym].get(dt)
            if r is None:
                continue
            held = positions[sym]
            new_pos, cash_delta, pnl = _advance_position(held, r, dt, asset_map.get(sym, "STOCK"))
            cash += cash_delta
            if pnl is not None:
                closed_pnls.append(pnl)
                exit_records.append((held.get("exit_reason", "Diger"), pnl))
            if new_pos is None:
                del positions[sym]

        for sym, m in date_lookup.items():
            r = m.get(dt)
            if r is not None:
                last_close[sym] = float(r["close"])

        # 3. Kapanista yeni giris sinyalleri (canli radar mantigi: yuksek skora oncelik)
        equity = _equity()
        exposure_samples.append(((equity - cash) / equity) if equity > 0 else 0.0)
        open_count = len(positions)
        group_counts: dict[str, int] = {}
        for p_sym in positions:
            g = asset_map.get(p_sym, "STOCK")
            group_counts[g] = group_counts.get(g, 0) + 1
        avail = cash

        candidates = []
        for sym in symbols:
            if sym in positions:
                continue
            r = date_lookup[sym].get(dt)
            if r is None or r.get("atr_14") is None:
                continue
            atype = asset_map.get(sym, "STOCK")
            decision, score, _, _ = generate_signal(
                r, atype, 0.0, _macro_bull(r),
                min_news_score=0.0,
                days_to_earnings=None,
                available_cash=avail,
                open_positions_count=open_count,
                effective_capital=equity,
            )
            if decision in ENTRY_DECISIONS:
                candidates.append((score, sym, atype, r))

        candidates.sort(key=lambda item: (-item[0], item[1]))
        for _, sym, atype, r in candidates:
            if open_count >= MAX_OPEN_POSITIONS or group_counts.get(atype, 0) >= MAX_SAME_GROUP_POSITIONS:
                continue
            decision, _, _, risk = generate_signal(
                r, atype, 0.0, _macro_bull(r),
                min_news_score=0.0,
                days_to_earnings=None,
                available_cash=avail,
                open_positions_count=open_count,
                effective_capital=equity,
            )
            if decision in ENTRY_DECISIONS:
                pending_entries[sym] = {"atr": float(r["atr_14"])}
                avail = max(0.0, avail - risk["position_usd"])
                open_count += 1
                group_counts[atype] = group_counts.get(atype, 0) + 1

        equity_curve.append(equity)

    # Donem sonunda acik kalanlari son kapanista kapat
    for sym, pos in list(positions.items()):
        exit_px = last_close.get(sym, pos["entry_price"]) * (1.0 - SLIPPAGE_RATE)
        proceeds, pnl = _close_position(pos, exit_px)
        cash += proceeds
        closed_pnls.append(pnl)
        exit_records.append(("Donem sonu (acik pozisyon)", pnl))
    if len(equity_curve) > 1:
        equity_curve[-1] = cash

    result = _compute_metrics(closed_pnls, equity_curve)
    result["final_equity"] = round(cash, 2)
    result["total_return_pct"] = round(((cash - PORTFOLIO_CAPITAL) / PORTFOLIO_CAPITAL) * 100.0, 2)
    result["total_trades"] = result["trades"]
    result["max_concurrent_positions"] = max_concurrent
    result["start_date"] = all_dates[0] if all_dates else None
    result["end_date"] = all_dates[-1] if all_dates else None
    result["exit_reasons"] = _summarize_exit_reasons(exit_records)
    result["avg_exposure_pct"] = round(sum(exposure_samples) / len(exposure_samples) * 100.0, 1) if exposure_samples else 0.0
    result["days_in_market_pct"] = round(sum(1 for x in exposure_samples if x > 0.001) / len(exposure_samples) * 100.0, 1) if exposure_samples else 0.0
    return result


def run_backtest() -> tuple[list[dict], dict]:
    asset_map = get_active_asset_map()
    raw_df = load_prices_df()
    prepared, _ = _prepare_all_symbols(raw_df, asset_map)

    results = []
    for sym, valid_rows in prepared.items():
        atype = asset_map.get(sym, "STOCK")
        split_idx = int(len(valid_rows) * 0.70)
        if split_idx < 30 or (len(valid_rows) - split_idx) < 20:
            continue
        regime_a = _simulate_slice(valid_rows[:split_idx], atype)
        regime_b = _simulate_slice(valid_rows[split_idx:], atype)
        results.append({
            "symbol": sym,
            "asset_type": atype,
            "bars": len(valid_rows),
            "regime_a": regime_a,
            "regime_b": regime_b,
        })

    portfolio_summary = run_portfolio_simulation(prepared, asset_map)
    start, end = portfolio_summary.get("start_date"), portfolio_summary.get("end_date")
    portfolio_summary["benchmark"] = {
        BENCHMARK_SYMBOL: benchmark_buy_hold(raw_df, BENCHMARK_SYMBOL, start, end),
        "equal_weight": equal_weight_buy_hold(prepared, start, end),
    }
    return results, portfolio_summary


def main():
    results, pf_sim = run_backtest()
    print("\n" + "=" * 112)
    print("İKİ DÖNEMLİ REJİM DOĞRULAMA RAPORU (CANLI KARAR MOTORU | NEXT-OPEN + SLIPPAGE | FinBERT/BİLANÇO/DEVRE KESİCİ HARİÇ)")
    print("=" * 112)
    for r in results:
        p1 = r["regime_a"]
        p2 = r["regime_b"]
        print(
            f"[{r['symbol']:<6} | {r['asset_type']:<10}] Bar: {r['bars']:<4} | "
            f"Dönem-1: {p1['return_pct']:+6.2f}% (PF: {p1['profit_factor']:.2f}) | "
            f"Dönem-2: {p2['return_pct']:+6.2f}% (B&H: {p2['bh_pct']:+6.2f}%) | "
            f"İşlem: {p2['trades']:<2} | Win: %{p2['win_rate']:4.1f} | PF: {p2['profit_factor']:.2f} | "
            f"Sharpe: {p2['sharpe']:5.2f} | Exp: ${p2['expectancy_usd']:+6.2f} | MaxDD: {p2['max_dd_pct']:6.2f}%"
        )
    print("=" * 112)
    print(
        f"ORTAK KASALI PORTFÖY SİMÜLASYONU (Max {MAX_OPEN_POSITIONS} Pozisyon | Grup Limiti {MAX_SAME_GROUP_POSITIONS}): "
        f"Bitiş: ${pf_sim['final_equity']:,.2f} | Getiri: {pf_sim['total_return_pct']:+.2f}% | "
        f"İşlem: {pf_sim['total_trades']} | Win: %{pf_sim['win_rate']:.1f} | "
        f"PF: {pf_sim['profit_factor']:.2f} | Sharpe: {pf_sim['sharpe']:.2f} | MaxDD: {pf_sim['max_dd_pct']:.2f}%"
    )
    print(f"YATIRIM ORANI | Ortalama: %{pf_sim['avg_exposure_pct']:.1f} | Piyasada geçirilen gün: %{pf_sim['days_in_market_pct']:.1f}")
    print("=" * 112)

    print(f"DÖNEM: {pf_sim.get('start_date')} -> {pf_sim.get('end_date')}")
    bench = pf_sim.get("benchmark") or {}
    qqq = bench.get(BENCHMARK_SYMBOL)
    eqw = bench.get("equal_weight")
    if qqq:
        alpha = pf_sim["total_return_pct"] - qqq["return_pct"]
        print(f"KIYAS | {BENCHMARK_SYMBOL} al-tut: {qqq['return_pct']:+.2f}% (MaxDD {qqq['max_dd_pct']:.2f}%) | "
              f"Strateji - {BENCHMARK_SYMBOL} (alpha): {alpha:+.2f} puan")
    if eqw:
        alpha_ew = pf_sim["total_return_pct"] - eqw["return_pct"]
        print(f"KIYAS | Evren esit agirlik al-tut ({eqw['symbols']} sembol): {eqw['return_pct']:+.2f}% | "
              f"Strateji - evren al-tut: {alpha_ew:+.2f} puan")
    print("-" * 112)
    print(f"{'CIKIS NEDENI':<40} | {'ISLEM':>5} | {'TOPLAM PNL':>11} | {'ORT. PNL':>9} | {'WIN%':>6}")
    for reason, st in sorted(pf_sim.get("exit_reasons", {}).items(), key=lambda kv: kv[1]["total_pnl"], reverse=True):
        print(f"{reason:<40} | {st['trades']:>5} | ${st['total_pnl']:>+10.2f} | ${st['avg_pnl']:>+8.2f} | {st['win_rate']:>5.1f}%")
    print("=" * 112)


if __name__ == "__main__":
    main()