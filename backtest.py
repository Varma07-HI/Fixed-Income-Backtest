"""Systematic fixed-income ETF strategy: momentum + yield-curve duration tilt on an inverse-vol base.
Pipeline: data -> signals -> portfolio construction -> backtest (with costs) -> metrics.
Usage: python backtest.py [--synthetic]"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

TICKERS = ["SHY", "IEI", "IEF", "TLT", "LQD", "HYG", "TIP"]
DURATION_BUCKET = {"SHY": -1, "IEI": -0.5, "IEF": 0.5, "TLT": 1, "LQD": 0.5, "HYG": 0, "TIP": 0.5}  # long-duration = +
COST_BPS, TILT, VOL_WIN = 5, 0.5, 63

def load_data(synthetic=False):
    if synthetic:
        rng = np.random.default_rng(1); idx = pd.bdate_range("2008-01-02", periods=4000)
        px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.006, (4000, len(TICKERS))), 0)), index=idx, columns=TICKERS)
        slope = pd.Series(np.cumsum(rng.normal(0, 0.02, 4000)), index=idx)
        return px, slope
    import yfinance as yf
    px = yf.download(TICKERS, start="2007-06-01", auto_adjust=True, progress=False)["Close"].dropna()
    fred = lambda s: pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", index_col=0, parse_dates=True).iloc[:, 0].replace(".", np.nan).astype(float)
    slope = (fred("DGS10") - fred("DGS2")).reindex(px.index).ffill()      # 10y-2y term spread (FRED)
    return px, slope

def zscore(df): return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)

def signals(px, slope):
    mom = zscore(px.shift(21) / px.shift(252) - 1)                        # 12-1 momentum, cross-sectional
    d = pd.Series(DURATION_BUCKET)[px.columns]
    steep = (slope - slope.shift(63)).clip(-1, 1)                          # curve steepening/flattening over 3m
    tilt = pd.DataFrame(np.outer(-steep.fillna(0), d), index=px.index, columns=px.columns)  # hypothesis: flattening favours duration
    return 0.5 * mom.fillna(0) + 0.5 * tilt

def target_weights(px, sig):
    rets = px.pct_change()
    inv_vol = 1 / rets.rolling(VOL_WIN).std()
    base = inv_vol.div(inv_vol.sum(axis=1), axis=0)
    w = (base * (1 + TILT * sig)).clip(lower=0)
    return w.div(w.sum(axis=1), axis=0), base

def backtest(px, w_target, rebal="ME"):
    rets = px.pct_change()
    dates = w_target.dropna().index
    reb = pd.Series(dates, index=dates).groupby(pd.Grouper(freq=rebal)).last().dropna().values
    w = w_target.loc[reb].reindex(px.index).ffill().shift(1)              # trade next day: no look-ahead
    w = w.loc[w.first_valid_index():]
    turnover = w.diff().abs().sum(axis=1).fillna(0)
    net = (w * rets.loc[w.index]).sum(axis=1) - turnover * COST_BPS / 1e4
    return net, turnover

def metrics(r, turnover=None):
    ann = r.mean() * 252; vol = r.std() * np.sqrt(252); eq = (1 + r).cumprod()
    m = {"AnnReturn": ann, "AnnVol": vol, "Sharpe": ann / vol, "MaxDrawdown": (eq / eq.cummax() - 1).min()}
    if turnover is not None: m["AnnTurnover"] = turnover.sum() / len(r) * 252
    return m

if __name__ == "__main__":
    px, slope = load_data("--synthetic" in sys.argv)
    sig = signals(px, slope); wt, base = target_weights(px, sig)
    strat, to = backtest(px, wt); bench, to_b = backtest(px, base.div(base.sum(axis=1), axis=0).dropna(how="all"))
    ew = px.pct_change().mean(axis=1).loc[strat.index]
    res = pd.DataFrame({"Strategy": metrics(strat, to), "InvVol benchmark": metrics(bench.loc[strat.index], to_b), "EqualWeight": metrics(ew)}).T
    print(res.round(3)); res.to_csv("results.csv")
    pd.concat({"Strategy": (1 + strat).cumprod(), "InvVol": (1 + bench.loc[strat.index]).cumprod(), "EqualWeight": (1 + ew).cumprod()}, axis=1).plot(figsize=(10, 4), title="Growth of 1 (net of 5bp costs)")
    plt.tight_layout(); plt.savefig("equity_curve.png", dpi=120)
