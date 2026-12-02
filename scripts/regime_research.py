"""
Rejim araştırması: QQQ al-tut vs "QQQ + SMA rejim filtresi" (nakit veya savunmacı sepet).

SORU: QQQ'nun kendi trendine göre pozisyon almak (kötü rejimde nakde / savunmaya geçmek),
      QQQ al-tut'a göre risk ayarlı bir değer katıyor mu? 1999'dan bugüne, ayı piyasaları dahil.

TASARIM (sonuca bakarak değiştirilmez):
  - Sinyal gün sonu kapanışında hesaplanır, ERTESİ gün getirisine uygulanır (ileriye bakma yok).
  - Histerezis bandı (varsayılan %1) gidip gelmeyi azaltır.
  - İşlem maliyeti: işlem yapılan her 1.0 birim varlık için --cost (varsayılan 0.001 = %0.10).
  - Nakit getirisi: ^IRX (13 haftalık T-bill faizi).
  - Varyantlar: sinyal (QQQ / SPY / İKİSİ: ikisi de bozuksa çık) x pencere (150/200) x kötü rejimde (NAKİT / SAVUNMA).
  - Başarı ölçütleri ÖNCEDEN tanımlıdır: CAGR >= QQQ'nun %75'i, MaxDD <= QQQ'nun yarısı, Sharpe >= QQQ.
  - Bu script SEÇİM yapmaz; tabloyu gösterir. En iyi satırı seçip parametreyi dondurmak OOS'u bozar.

Çalıştırma:
    python scripts/regime_research.py
    python scripts/regime_research.py --start 1999-01-01 --cost 0.001 --band 0.01
    python scripts/regime_research.py --prices-csv prices.csv     # çevrimdışı (sütunlar: QQQ,SPY,GLD,...,IRX)
"""
import argparse
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFENSIVE = ["GLD", "XLP", "XLU", "XLV", "IEF"]
CORE = "QQQ"
BROAD = "SPY"
CASH = "CASH"

SUBPERIODS = {
    "2000-2002 Dot-com çöküşü": ("2000-01-01", "2002-12-31"),
    "2007-2009 Finans krizi": ("2007-10-01", "2009-12-31"),
    "2010-2019 Uzun boğa": ("2010-01-01", "2019-12-31"),
    "2020 Covid": ("2020-01-01", "2020-12-31"),
    "2022 Ayı": ("2022-01-01", "2022-12-31"),
    "2023-bugün": ("2023-01-01", "2100-01-01"),
}


# ----------------------------------------------------------------------------------------------
# Veri
# ----------------------------------------------------------------------------------------------
def download_prices(start: str) -> pd.DataFrame:
    import yfinance as yf

    tickers = [CORE, BROAD] + DEFENSIVE
    px = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    irx = yf.download("^IRX", start=start, auto_adjust=False, progress=False)["Close"]
    if isinstance(irx, pd.DataFrame):
        irx = irx.iloc[:, 0]
    px = px.copy()
    px["IRX"] = irx.reindex(px.index).ffill()
    return px.sort_index()


def load_prices(prices_csv: str | None, start: str) -> pd.DataFrame:
    if prices_csv:
        df = pd.read_csv(prices_csv, index_col=0, parse_dates=True).sort_index()
        return df
    return download_prices(start)


def cash_daily_returns(irx: pd.Series | None, index: pd.Index) -> pd.Series:
    """^IRX yüzde cinsinden yıllık faiz. Önceki günün faizi bugünün nakit getirisidir."""
    if irx is None or irx.dropna().empty:
        return pd.Series(0.0, index=index)
    return (irx.reindex(index).ffill().shift(1).fillna(0.0) / 100.0) / TRADING_DAYS


# ----------------------------------------------------------------------------------------------
# Sinyal ve strateji
# ----------------------------------------------------------------------------------------------
def trend_state(close: pd.Series, window: int, band: float) -> pd.Series:
    """
    Histerezisli trend durumu: kapanış SMA*(1+band) üstüne çıkınca AÇIK, SMA*(1-band) altına inince KAPALI.
    SMA henüz hesaplanamıyorsa KAPALI.
    """
    sma = close.rolling(window).mean()
    out = []
    cur = False
    for c, s in zip(close.to_numpy(dtype=float), sma.to_numpy(dtype=float)):
        if math.isnan(s) or math.isnan(c):
            cur = False
        elif not cur and c > s * (1.0 + band):
            cur = True
        elif cur and c < s * (1.0 - band):
            cur = False
        out.append(cur)
    return pd.Series(out, index=close.index, dtype=bool)


@dataclass(frozen=True)
class Variant:
    signal: str      # "QQQ" | "SPY" | "IKISI"
    window: int      # 150 | 200
    off_mode: str    # "NAKIT" | "SAVUNMA"
    band: float

    @property
    def name(self) -> str:
        return f"{self.signal} SMA{self.window} band{self.band*100:.0f}% | kötü rejimde {self.off_mode}"


def regime_on(prices: pd.DataFrame, variant: Variant) -> pd.Series:
    q = trend_state(prices[CORE], variant.window, variant.band)
    if variant.signal == "QQQ":
        return q
    s = trend_state(prices[BROAD], variant.window, variant.band)
    if variant.signal == "SPY":
        return s
    return q | s  # "ikisi de bozuksa çık"


def target_weights(prices: pd.DataFrame, variant: Variant) -> pd.DataFrame:
    """Gün sonu kararı (ertesi güne uygulanacak) hedef ağırlıkları."""
    cols = [CORE] + DEFENSIVE + [CASH]
    w = pd.DataFrame(0.0, index=prices.index, columns=cols)
    on = regime_on(prices, variant)
    w.loc[on, CORE] = 1.0
    off = ~on
    if variant.off_mode == "NAKIT":
        w.loc[off, CASH] = 1.0
    else:
        n = len(DEFENSIVE)
        used = pd.Series(0.0, index=prices.index)
        for t in DEFENSIVE:
            if t not in prices.columns:
                continue
            st = trend_state(prices[t].ffill(), variant.window, variant.band) & prices[t].notna()
            alloc = (off & st).astype(float) / n
            w[t] = alloc
            used += alloc
        w.loc[off, CASH] = 1.0 - used[off]
    return w


def run_strategy(prices: pd.DataFrame, variant: Variant, cash_ret: pd.Series, cost: float) -> dict:
    asset_cols = [CORE] + [t for t in DEFENSIVE if t in prices.columns]
    rets = prices[asset_cols].pct_change().fillna(0.0)
    rets[CASH] = cash_ret
    w = target_weights(prices, variant)
    for t in DEFENSIVE:
        if t not in rets.columns:
            rets[t] = 0.0
    w_applied = w.shift(1).fillna(0.0)  # kararlar ertesi gün uygulanır
    w_applied.loc[w_applied.sum(axis=1) == 0.0, CASH] = 1.0  # henüz sinyal yokken nakit
    port = (w_applied * rets[w_applied.columns]).sum(axis=1)
    turnover = w_applied.drop(columns=[CASH]).diff().abs().sum(axis=1).fillna(0.0)
    port = port - turnover * cost
    on = regime_on(prices, variant)
    switches = int((on.astype(int).diff().abs().fillna(0) > 0).sum())
    return {"returns": port, "weights": w_applied, "switches": switches}


# ----------------------------------------------------------------------------------------------
# Metrikler
# ----------------------------------------------------------------------------------------------
def equity_curve(r: pd.Series) -> pd.Series:
    return (1.0 + r).cumprod()


def max_drawdown(r: pd.Series) -> float:
    eq = equity_curve(r)
    if eq.empty:
        return 0.0
    return float(((eq / eq.cummax()) - 1.0).min())


def compute_metrics(r: pd.Series, cash_ret: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 30:
        return {"cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "max_dd": 0.0, "calmar": 0.0, "total": 0.0}
    eq = equity_curve(r)
    years = len(r) / TRADING_DAYS
    total = float(eq.iloc[-1] - 1.0)
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0)
    vol = float(r.std() * math.sqrt(TRADING_DAYS))
    excess = r - cash_ret.reindex(r.index).fillna(0.0)
    sd = float(excess.std())
    sharpe = float(excess.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    mdd = max_drawdown(r)
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "max_dd": mdd, "calmar": calmar, "total": total}


def rolling_12m_stats(strat: pd.Series, bench: pd.Series) -> dict:
    window = TRADING_DAYS
    ls = np.log1p(strat).rolling(window).sum()
    lb = np.log1p(bench).rolling(window).sum()
    rs = np.expm1(ls).dropna()
    rb = np.expm1(lb).reindex(rs.index)
    if rs.empty:
        return {"p_pos": 0.0, "p_beat": 0.0, "worst": 0.0, "median": 0.0}
    return {
        "p_pos": float((rs > 0).mean()),
        "p_beat": float((rs > rb).mean()),
        "worst": float(rs.min()),
        "median": float(rs.median()),
    }


def meets_criteria(m: dict, bench: dict) -> dict:
    return {
        "cagr": m["cagr"] >= 0.75 * bench["cagr"],
        "maxdd": abs(m["max_dd"]) <= 0.5 * abs(bench["max_dd"]),
        "sharpe": m["sharpe"] >= bench["sharpe"],
    }


# ----------------------------------------------------------------------------------------------
# Rapor
# ----------------------------------------------------------------------------------------------
def build_variants(band: float) -> list[Variant]:
    out = []
    for signal in ("QQQ", "SPY", "IKISI"):
        for window in (200, 150):
            for off_mode in ("NAKIT", "SAVUNMA"):
                out.append(Variant(signal, window, off_mode, band))
    out.append(Variant("QQQ", 200, "NAKIT", 0.0))  # histerezissiz referans
    return out


def _pct(x: float) -> str:
    return f"{x*100:+6.1f}%"


def evaluate(prices: pd.DataFrame, cost: float, band: float) -> dict:
    cash_ret = cash_daily_returns(prices["IRX"] if "IRX" in prices.columns else None, prices.index)
    start_idx = 200  # tüm varyantlar için ORTAK başlangıç (SMA200 hazır olduktan sonra)
    eval_index = prices.index[start_idx:]

    bench_ret = prices[CORE].pct_change().fillna(0.0).reindex(eval_index)
    spy_ret = prices[BROAD].pct_change().fillna(0.0).reindex(eval_index) if BROAD in prices.columns else None
    bench_m = compute_metrics(bench_ret, cash_ret)

    results = []
    for v in build_variants(band):
        run = run_strategy(prices, v, cash_ret, cost)
        r = run["returns"].reindex(eval_index)
        m = compute_metrics(r, cash_ret)
        eq_weight = float(1.0 - run["weights"][CASH].reindex(eval_index).mean())
        years = len(eval_index) / TRADING_DAYS
        results.append({
            "variant": v, "returns": r, "metrics": m, "criteria": meets_criteria(m, bench_m),
            "invested": eq_weight, "switches_per_year": run["switches"] / years if years > 0 else 0.0,
            "rolling": rolling_12m_stats(r, bench_ret),
        })
    return {
        "bench_ret": bench_ret, "bench": bench_m, "spy_ret": spy_ret, "cash_ret": cash_ret,
        "results": results, "eval_index": eval_index,
    }


def print_report(ev: dict) -> None:
    line = "=" * 150
    idx = ev["eval_index"]
    bench = ev["bench"]
    print("\n" + line)
    print(f"REJİM ARAŞTIRMASI | {idx[0].date()} -> {idx[-1].date()} ({len(idx)/TRADING_DAYS:.1f} yıl) | işlem maliyeti ve nakit faizi dahil")
    print(line)
    print(f"{'VARYANT':<62} | {'CAGR':>7} | {'VOL':>6} | {'SHARPE':>6} | {'MAXDD':>8} | {'CALMAR':>6} | {'YATIRIM':>7} | {'GEÇİŞ/YIL':>9} | ÖLÇÜTLER (CAGR/DD/SHARPE)")
    print("-" * 150)
    b = bench
    print(f"{'QQQ AL-TUT (kıyas)':<62} | {_pct(b['cagr'])} | {b['vol']*100:5.1f}% | {b['sharpe']:6.2f} | {_pct(b['max_dd'])} | {b['calmar']:6.2f} | {'100.0%':>7} | {'-':>9} |")
    if ev["spy_ret"] is not None:
        s = compute_metrics(ev["spy_ret"], ev["cash_ret"])
        print(f"{'SPY AL-TUT (bilgi)':<62} | {_pct(s['cagr'])} | {s['vol']*100:5.1f}% | {s['sharpe']:6.2f} | {_pct(s['max_dd'])} | {s['calmar']:6.2f} | {'100.0%':>7} | {'-':>9} |")
    print("-" * 150)
    for res in ev["results"]:
        m, c = res["metrics"], res["criteria"]
        flags = "/".join("OK" if c[k] else "--" for k in ("cagr", "maxdd", "sharpe"))
        all_ok = " <== 3/3" if all(c.values()) else ""
        print(
            f"{res['variant'].name:<62} | {_pct(m['cagr'])} | {m['vol']*100:5.1f}% | {m['sharpe']:6.2f} | "
            f"{_pct(m['max_dd'])} | {m['calmar']:6.2f} | {res['invested']*100:6.1f}% | {res['switches_per_year']:9.2f} | {flags}{all_ok}"
        )
    print(line)

    print("\nALT DÖNEM KARNESİ (toplam getiri / MaxDD) — QQQ al-tut ile karşılaştırma")
    print("-" * 150)
    focus = [r for r in ev["results"] if r["variant"].band > 0 and r["variant"].window == 200]
    header = f"{'DÖNEM':<28} | {'QQQ A&T':>18}"
    for res in focus:
        header += f" | {res['variant'].signal + '/' + res['variant'].off_mode:>18}"
    print(header)
    for label, (a, z) in SUBPERIODS.items():
        sl = slice(pd.Timestamp(a), pd.Timestamp(z))
        qb = ev["bench_ret"].loc[sl]
        if len(qb) < 20:
            continue
        row = f"{label:<28} | {_pct(float(equity_curve(qb).iloc[-1]-1)):>9} {max_drawdown(qb)*100:6.1f}% "
        for res in focus:
            rr = res["returns"].loc[sl]
            row += f"| {_pct(float(equity_curve(rr).iloc[-1]-1)):>9} {max_drawdown(rr)*100:6.1f}% "
        print(row)
    print("-" * 150)

    print("\nROLLING 12 AYLIK PENCERELER (yatırımcı deneyimi)")
    print("-" * 150)
    bro = rolling_12m_stats(ev["bench_ret"], ev["bench_ret"])
    print(f"{'QQQ AL-TUT':<62} | pozitif: {bro['p_pos']*100:5.1f}% | en kötü 12 ay: {_pct(bro['worst'])} | medyan: {_pct(bro['median'])}")
    for res in ev["results"]:
        if res["variant"].band == 0:
            continue
        rl = res["rolling"]
        print(
            f"{res['variant'].name:<62} | pozitif: {rl['p_pos']*100:5.1f}% | en kötü 12 ay: {_pct(rl['worst'])} | "
            f"medyan: {_pct(rl['median'])} | QQQ'yu geçme: {rl['p_beat']*100:5.1f}%"
        )
    print(line)

    print("\nTUTARLILIK (ilk yarı / ikinci yarı) — sonuç tek bir döneme mi bağlı?")
    print("-" * 150)
    mid = idx[len(idx) // 2]
    for res in ev["results"]:
        if res["variant"].band == 0:
            continue
        halves = []
        for name, sl in (("ilk", slice(idx[0], mid)), ("son", slice(mid, idx[-1]))):
            mm = compute_metrics(res["returns"].loc[sl], ev["cash_ret"])
            bb = compute_metrics(ev["bench_ret"].loc[sl], ev["cash_ret"])
            ratio = mm["cagr"] / bb["cagr"] if bb["cagr"] != 0 else 0.0
            halves.append(f"{name}: CAGR/QQQ {ratio*100:5.0f}% DD {mm['max_dd']*100:6.1f}% (QQQ {bb['max_dd']*100:6.1f}%)")
        print(f"{res['variant'].name:<62} | " + " | ".join(halves))
    print(line)
    print("NOT: Bu tablo karar vermek içindir, parametre seçmek için değil. En iyi satırı seçip dondurmak aşırı uyum yaratır.")
    print("     Ölçütleri tutarlı biçimde (ilk ve son yarıda) geçen basit bir yapı varsa o güvenilirdir; tek satırlık zafer değil.")
    print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description="QQQ rejim filtresi araştırması")
    ap.add_argument("--start", default="1998-01-01")
    ap.add_argument("--cost", type=float, default=0.001, help="işlem yapılan 1.0 birim için maliyet (0.001 = %%0.10)")
    ap.add_argument("--band", type=float, default=0.01, help="histerezis bandı (0.01 = %%1)")
    ap.add_argument("--prices-csv", default=None, help="çevrimdışı fiyat dosyası (sütunlar: QQQ,SPY,GLD,XLP,XLU,XLV,IEF,IRX)")
    args = ap.parse_args()

    prices = load_prices(args.prices_csv, args.start)
    needed = {CORE, BROAD}
    missing = needed - set(prices.columns)
    if missing:
        raise SystemExit(f"Eksik sütun(lar): {', '.join(sorted(missing))}")
    prices = prices.dropna(subset=[CORE]).copy()
    if len(prices) < 400:
        raise SystemExit("Yeterli veri yok (en az ~400 işlem günü gerekir).")
    print_report(evaluate(prices, args.cost, args.band))


if __name__ == "__main__":
    main()