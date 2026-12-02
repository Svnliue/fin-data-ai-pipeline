import os
import sys

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import regime_research as rr  # noqa: E402


def _synthetic_prices(n_up: int = 400, n_crash: int = 120, n_recover: int = 300) -> pd.DataFrame:
    idx = pd.bdate_range("2010-01-01", periods=n_up + n_crash + n_recover)
    up = 100.0 * np.cumprod(np.full(n_up, 1.0008))
    crash = up[-1] * np.cumprod(np.full(n_crash, 0.993))
    rec = crash[-1] * np.cumprod(np.full(n_recover, 1.0009))
    qqq = np.concatenate([up, crash, rec])
    df = pd.DataFrame({"QQQ": qqq, "SPY": qqq * 0.9}, index=idx)
    for t in rr.DEFENSIVE:
        df[t] = 50.0 * np.cumprod(np.full(len(idx), 1.0002))
    df["IRX"] = 2.0
    return df


def test_trend_state_hysteresis_reduces_flips():
    idx = pd.bdate_range("2020-01-01", periods=300)
    base = np.linspace(100, 120, 300)
    wiggle = base * (1 + 0.004 * np.sin(np.arange(300)))
    s = pd.Series(wiggle, index=idx)
    flips_no_band = int((rr.trend_state(s, 50, 0.0).astype(int).diff().abs() > 0).sum())
    flips_band = int((rr.trend_state(s, 50, 0.01).astype(int).diff().abs() > 0).sum())
    assert flips_band <= flips_no_band


def test_trend_state_off_before_sma_available():
    s = pd.Series(np.linspace(100, 110, 30), index=pd.bdate_range("2020-01-01", periods=30))
    assert not rr.trend_state(s, 200, 0.0).any()


def test_regime_filter_reduces_drawdown_in_crash():
    prices = _synthetic_prices()
    cash = rr.cash_daily_returns(prices["IRX"], prices.index)
    v = rr.Variant("QQQ", 200, "NAKIT", 0.01)
    run = rr.run_strategy(prices, v, cash, cost=0.001)
    bench = prices["QQQ"].pct_change().fillna(0.0)
    sl = slice(prices.index[200], None)
    assert rr.max_drawdown(run["returns"].loc[sl]) > rr.max_drawdown(bench.loc[sl])


def test_no_lookahead_first_effect_is_next_day():
    prices = _synthetic_prices()
    v = rr.Variant("QQQ", 200, "NAKIT", 0.0)
    w_target = rr.target_weights(prices, v)
    cash = rr.cash_daily_returns(prices["IRX"], prices.index)
    run = rr.run_strategy(prices, v, cash, cost=0.0)
    first_on = w_target.index[w_target["QQQ"] > 0][0]
    pos = prices.index.get_loc(first_on)
    assert run["weights"]["QQQ"].iloc[pos] == 0.0          # karar günü pozisyon yok
    assert run["weights"]["QQQ"].iloc[pos + 1] == 1.0      # ertesi gün uygulanır


def test_defensive_mode_weights_sum_to_one():
    prices = _synthetic_prices()
    v = rr.Variant("QQQ", 200, "SAVUNMA", 0.01)
    w = rr.target_weights(prices, v)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert (w >= -1e-12).all().all()


def test_metrics_and_criteria_helpers():
    r = pd.Series([0.01, -0.02, 0.015, 0.0] * 20, index=pd.bdate_range("2020-01-01", periods=80))
    m = rr.compute_metrics(r, pd.Series(0.0, index=r.index))
    assert m["max_dd"] < 0
    bench = {"cagr": 0.2, "max_dd": -0.5, "sharpe": 0.6}
    ok = rr.meets_criteria({"cagr": 0.16, "max_dd": -0.2, "sharpe": 0.7}, bench)
    assert all(ok.values())
    bad = rr.meets_criteria({"cagr": 0.10, "max_dd": -0.4, "sharpe": 0.5}, bench)
    assert not any(bad.values())


def test_full_report_runs_on_synthetic_data(capsys):
    prices = _synthetic_prices()
    ev = rr.evaluate(prices, cost=0.001, band=0.01)
    assert len(ev["results"]) == 13
    rr.print_report(ev)
    out = capsys.readouterr().out
    assert "QQQ AL-TUT" in out and "ALT DÖNEM KARNESİ" in out