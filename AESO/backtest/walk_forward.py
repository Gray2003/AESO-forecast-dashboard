"""
backtest/walk_forward.py — AESO Pure Financial Trader (v5)

You are a financial trader on ICE NGX. No physical assets.
Only tradeable instruments: ICE NGX AESO daily-settled contracts.

Available contracts:
  - Flat: settles at avg of ALL 24 hourly pool prices
  - Peak: settles at avg of peak hours (HE8-HE23, Mon-Sat)
  - Off-Peak: settles at avg of off-peak hours
  - Super Peak: settles at avg of HE17-HE22 (Mon-Sat)

Trading timeline:
  - Prompt-day contracts trade day-before (close ~4PM MPT)
  - Monthly forwards trade up to 12 months ahead
  - All cash-settled against AESO pool price

Strategies:
  S1. DAILY DIRECTIONAL — buy/sell prompt-day flat contract
  S2. PEAK/OFF-PEAK SPREAD — buy peak, sell off-peak (or reverse)
  S3. MONTHLY BASIS — buy/sell monthly forward vs expected spot

All decisions use D-1 information only.
Bid-ask spreads modelled explicitly.

Usage:
    python backtest/walk_forward.py --config config/aeso_current.yaml --run
"""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from scipy import stats as sp_stats

DB_PATH = Path("data/sqlite/cache.db")
INTERVALS_PER_YEAR = 365
ANNUALISATION = np.sqrt(INTERVALS_PER_YEAR)  # daily returns → annual

# AESO peak hours: HE8-HE23 = hours 7-22 (0-indexed), Mon-Sat
PEAK_HOURS = set(range(7, 23))
# Super peak: HE17-HE22 = hours 16-21
SUPER_PEAK_HOURS = set(range(16, 22))


def load_data(conn, start_date="2021-01-01"):
    df = pd.read_sql(
        f"""SELECT f.interval_ts, f.pool_price, f.is_spike, f.spike_threshold,
                   e.ensemble_spike_prob,
                   r.current_regime
            FROM features f
            JOIN ensemble_output e ON f.interval_ts = e.interval_ts
            JOIN regime_output r ON f.interval_ts = r.interval_ts
            WHERE f.interval_ts >= '{start_date}'
            ORDER BY f.interval_ts""",
        conn, index_col="interval_ts", parse_dates=["interval_ts"]
    )
    df = df.dropna()
    df["date"] = df.index.date
    df["hour"] = df.index.hour
    df["dow"] = df.index.dayofweek  # 0=Mon, 6=Sun
    df["is_peak"] = (df["hour"].isin(PEAK_HOURS)) & (df["dow"] < 6)
    df["is_super_peak"] = (df["hour"].isin(SUPER_PEAK_HOURS)) & (df["dow"] < 6)

    logger.info(f"Loaded {len(df)} hourly rows ({df.index.min().date()} to {df.index.max().date()})")
    return df


def build_daily(df):
    """Aggregate hourly to daily — matching NGX settlement structure."""
    daily = df.groupby("date").agg(
        flat_price=("pool_price", "mean"),                                    # NGX Flat
        peak_price=("pool_price", lambda x: x[df.loc[x.index, "is_peak"]].mean() if df.loc[x.index, "is_peak"].any() else np.nan),
        offpeak_price=("pool_price", lambda x: x[~df.loc[x.index, "is_peak"]].mean() if (~df.loc[x.index, "is_peak"]).any() else np.nan),
        super_peak_price=("pool_price", lambda x: x[df.loc[x.index, "is_super_peak"]].mean() if df.loc[x.index, "is_super_peak"].any() else np.nan),
        max_price=("pool_price", "max"),
        min_price=("pool_price", "min"),
        spike_hours=("is_spike", "sum"),
        max_spike_prob=("ensemble_spike_prob", "max"),
        mean_spike_prob=("ensemble_spike_prob", "mean"),
        dominant_regime=("current_regime", lambda x: x.mode().iloc[0] if len(x) > 0 else 0),
        n_hours=("pool_price", "count"),
    ).dropna()

    daily.index = pd.to_datetime(daily.index)
    logger.info(f"Daily data: {len(daily)} days")
    return daily


def build_daily_simple(df):
    """Simpler aggregation avoiding lambda issues."""
    dates = sorted(df["date"].unique())
    records = []

    for d in dates:
        day_df = df[df["date"] == d]
        if len(day_df) < 20:
            continue

        peak_mask = day_df["is_peak"]
        super_mask = day_df["is_super_peak"]

        records.append({
            "date": d,
            "flat_price": day_df["pool_price"].mean(),
            "peak_price": day_df.loc[peak_mask, "pool_price"].mean() if peak_mask.any() else np.nan,
            "offpeak_price": day_df.loc[~peak_mask, "pool_price"].mean() if (~peak_mask).any() else np.nan,
            "super_peak_price": day_df.loc[super_mask, "pool_price"].mean() if super_mask.any() else np.nan,
            "max_price": day_df["pool_price"].max(),
            "spike_hours": int(day_df["is_spike"].sum()),
            "max_spike_prob": day_df["ensemble_spike_prob"].max(),
            "mean_spike_prob": day_df["ensemble_spike_prob"].mean(),
            "dominant_regime": int(day_df["current_regime"].mode().iloc[0]),
            "n_hours": len(day_df),
        })

    daily = pd.DataFrame(records)
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.set_index("date").sort_index().dropna(subset=["flat_price"])
    logger.info(f"Daily data: {len(daily)} days")
    return daily


def strategy_daily_directional(daily, cfg):
    """
    Buy/sell ICE NGX prompt-day flat contract.

    Decision by ~4PM day-before using D-1 model signals.
    You take a VIEW on whether tomorrow's avg pool price
    will be above or below the forward price.

    Forward price proxy: rolling 7-day avg flat price.
    This is more realistic than yesterday's price — NGX forward
    reflects market consensus, which tracks recent history.

    BUY flat: you pay forward, receive settlement (avg pool).
      Profit if pool > forward.
    SELL flat: you receive forward, pay settlement.
      Profit if pool < forward.

    Bid-ask spread: $3/MWh normal, $8/MWh when vol elevated.
    Position: sized in MW, P&L per day = direction × (settlement - forward) × MW × 24h - spread_cost
    """
    position_mw = float(cfg.get("ngx_mw", 10))
    spread_normal = float(cfg.get("ngx_spread_normal", 3.0))
    spread_vol = float(cfg.get("ngx_spread_vol", 8.0))

    # Forward proxy: 7-day rolling avg
    daily = daily.copy()
    daily["forward_proxy"] = daily["flat_price"].rolling(7, min_periods=3).mean().shift(1)
    # D-1 signals
    daily["d1_max_prob"] = daily["max_spike_prob"].shift(1)
    daily["d1_regime"] = daily["dominant_regime"].shift(1)
    daily["d1_flat"] = daily["flat_price"].shift(1)

    pnl = []
    trades = []

    for i in range(len(daily)):
        row = daily.iloc[i]
        if pd.isna(row["forward_proxy"]) or pd.isna(row.get("d1_max_prob", np.nan)):
            pnl.append(0.0)
            continue

        forward = row["forward_proxy"]
        settlement = row["flat_price"]
        prob = row["d1_max_prob"]
        d1_regime = row.get("d1_regime", 0)
        d1_price = row.get("d1_flat", forward)

        # Spread depends on volatility
        spread = spread_vol if prob > 0.05 or d1_regime == 2 else spread_normal

        # Trading logic
        if prob > 0.05 and d1_regime >= 1:
            # High spike risk tomorrow → BUY flat (expect pool > forward)
            direction = 1
        elif prob < 0.01 and d1_regime == 0 and d1_price < forward * 0.95:
            # Very low risk, yesterday cheap → SELL flat (expect pool < forward)
            direction = -1
        elif d1_regime == 2:
            # Yesterday was spike regime → SELL flat (mean reversion expected)
            direction = -1
        else:
            direction = 0
            pnl.append(0.0)
            continue

        # P&L = direction × (settlement - forward) × MW × 24h
        daily_pnl = direction * (settlement - forward) * position_mw * 24
        # Deduct spread cost
        spread_cost = spread * position_mw * 24
        net_pnl = daily_pnl - spread_cost

        pnl.append(net_pnl)
        trades.append({"date": daily.index[i], "dir": direction, "pnl": net_pnl})

    return _package("S1: Daily Flat Directional", np.array(pnl), trades)


def strategy_daily_benchmark_always_buy(daily, cfg):
    """Benchmark: always buy flat (always long pool price)."""
    position_mw = float(cfg.get("ngx_mw", 10))
    spread = float(cfg.get("ngx_spread_normal", 3.0))

    daily = daily.copy()
    daily["forward_proxy"] = daily["flat_price"].rolling(7, min_periods=3).mean().shift(1)

    pnl = []
    for i in range(len(daily)):
        row = daily.iloc[i]
        if pd.isna(row["forward_proxy"]):
            pnl.append(0.0)
            continue
        daily_pnl = (row["flat_price"] - row["forward_proxy"]) * position_mw * 24
        pnl.append(daily_pnl - spread * position_mw * 24)

    return _package("S1 Bench: Always Buy Flat", np.array(pnl), [])


def strategy_peak_offpeak_spread(daily, cfg):
    """
    Trade the peak vs off-peak spread.

    BUY SPREAD = buy peak, sell off-peak → profit if peak-offpeak widens
    SELL SPREAD = sell peak, buy off-peak → profit if spread narrows

    Model signal: if spike risk high → buy spread (spikes hit peak hours)
    If calm → sell spread (spread compresses in low-vol environments)

    Settlement: peak_price - offpeak_price
    Forward spread proxy: 7-day rolling avg of (peak - offpeak)

    Bid-ask: $2/MWh per leg = $4 total spread cost
    """
    position_mw = float(cfg.get("ngx_mw", 10))
    spread_cost = float(cfg.get("ngx_spread_cost_per_leg", 2.0)) * 2

    daily = daily.copy()
    daily["pk_opk_spread"] = daily["peak_price"] - daily["offpeak_price"]
    daily["spread_fwd"] = daily["pk_opk_spread"].rolling(7, min_periods=3).mean().shift(1)
    daily["d1_max_prob"] = daily["max_spike_prob"].shift(1)
    daily["d1_regime"] = daily["dominant_regime"].shift(1)

    # Peak hours per day (for MW×hours calc)
    peak_hours = 16  # HE8-HE23
    offpeak_hours = 8

    pnl = []
    trades = []

    for i in range(len(daily)):
        row = daily.iloc[i]
        if pd.isna(row["spread_fwd"]) or pd.isna(row.get("d1_max_prob", np.nan)):
            pnl.append(0.0)
            continue

        actual_spread = row["pk_opk_spread"]
        fwd_spread = row["spread_fwd"]
        prob = row["d1_max_prob"]
        regime = row.get("d1_regime", 0)

        if prob > 0.04 and regime >= 1:
            direction = 1   # BUY spread — expect spikes in peak
        elif prob < 0.01 and regime == 0:
            direction = -1  # SELL spread — expect compression
        else:
            direction = 0
            pnl.append(0.0)
            continue

        # P&L on spread position
        # Long spread: profit = (actual_spread - fwd_spread) × MW × peak_hours
        daily_pnl = direction * (actual_spread - fwd_spread) * position_mw * peak_hours
        net = daily_pnl - spread_cost * position_mw * peak_hours

        pnl.append(net)
        trades.append({"date": daily.index[i], "dir": direction, "pnl": net})

    return _package("S2: Peak/Off-Peak Spread", np.array(pnl), trades)


def strategy_monthly_basis(daily, cfg):
    """
    Trade monthly forward vs realised spot.

    At start of each month, take a view:
    SELL monthly forward if model predicts lower prices than forward implies
    BUY monthly forward if model predicts higher prices

    Forward proxy: previous month's average flat price
    Settlement: current month's average flat price

    This is one trade per month — low frequency, lower TC impact.
    Spread: $5/MWh (monthly contracts have wider spreads)
    """
    position_mw = float(cfg.get("ngx_monthly_mw", 10))
    spread = float(cfg.get("ngx_monthly_spread", 5.0))

    daily = daily.copy()
    daily["year_month"] = daily.index.to_period("M")
    months = daily["year_month"].unique()

    pnl = []
    for m_idx in range(1, len(months)):
        current = months[m_idx]
        previous = months[m_idx - 1]

        curr_mask = daily["year_month"] == current
        prev_mask = daily["year_month"] == previous

        curr_df = daily[curr_mask]
        prev_df = daily[prev_mask]

        if len(curr_df) < 20 or len(prev_df) < 20:
            continue

        # Forward proxy: previous month avg
        forward = prev_df["flat_price"].mean()
        settlement = curr_df["flat_price"].mean()

        # Signal: avg spike prob in last week of previous month
        last_week = prev_df.iloc[-7:]
        signal_prob = last_week["max_spike_prob"].mean()
        signal_regime = last_week["dominant_regime"].mode().iloc[0] if len(last_week) > 0 else 0

        if signal_prob > 0.04:
            direction = 1   # Expect elevated prices → buy forward
        elif signal_prob < 0.015 and signal_regime == 0:
            direction = -1  # Expect calm → sell forward (expect lower)
        else:
            continue  # No trade

        hours_in_month = len(curr_df) * 24 / len(curr_df)  # ~24
        n_days = len(curr_df)
        monthly_pnl = direction * (settlement - forward) * position_mw * n_days * 24
        cost = spread * position_mw * n_days * 24
        net = monthly_pnl - cost

        # Assign to each day in month for reporting
        per_day = net / n_days
        pnl.extend([per_day] * n_days)

    # Pad to match daily length
    while len(pnl) < len(daily):
        pnl.append(0.0)
    pnl = pnl[:len(daily)]

    return _package("S3: Monthly Forward vs Spot", np.array(pnl), [])


def _package(label, pnl, trades):
    active = pnl != 0
    n_active = int(np.sum(active))
    return {
        "label": label,
        "total_pnl": float(np.sum(pnl)),
        "n_trades": n_active,
        "avg_pnl_per_trade": float(np.mean(pnl[active])) if n_active > 0 else 0,
        "win_rate": float(np.mean(pnl[active] > 0) * 100) if n_active > 0 else 0,
        "sharpe": round(naive_sharpe(pnl[pnl != 0]) if n_active > 30 else 0, 4),
        "sharpe_lo": round(lo_adj(pnl[pnl != 0]) if n_active > 30 else 0, 4),
        "sortino": round(sortino(pnl[pnl != 0]) if n_active > 30 else 0, 4),
        "max_dd": round(max_dd(pnl), 2),
        "pnl_series": pnl,
        "trades": trades,
    }


def naive_sharpe(pnl):
    if len(pnl) == 0 or np.std(pnl) == 0: return 0.0
    return (np.mean(pnl) / np.std(pnl)) * ANNUALISATION


def lo_adj(pnl, nlags=10):
    from statsmodels.tsa.stattools import acf
    sr = naive_sharpe(pnl)
    if sr == 0 or len(pnl) < nlags + 5: return sr
    q = INTERVALS_PER_YEAR
    rho = acf(pnl, nlags=min(nlags, len(pnl) // 3), fft=True)
    v_q = q + sum(2 * (q - k) * rho[k] for k in range(1, len(rho)) if k < q)
    return sr * np.sqrt(q / v_q) if v_q > 0 else sr


def sortino(pnl):
    if len(pnl) == 0: return 0.0
    down = pnl[pnl < 0]
    if len(down) == 0 or np.std(down) == 0:
        return float("inf") if np.mean(pnl) > 0 else 0.0
    return (np.mean(pnl) / np.std(down)) * ANNUALISATION


def max_dd(pnl):
    cum = np.cumsum(pnl)
    return float(np.min(cum - np.maximum.accumulate(cum))) if len(pnl) > 0 else 0.0


def diebold_mariano(a, b):
    mn = min(len(a), len(b))
    d = a[:mn] - b[:mn]
    d = d[~np.isnan(d)]
    if len(d) < 20: return {"dm": 0.0, "p": 1.0, "sig": False}
    t, p = sp_stats.ttest_1samp(d, 0)
    return {"dm": round(float(t), 4), "p": round(float(p), 6), "sig": p < 0.05}


def print_report(results):
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel
        console = Console()
    except ImportError:
        for name, r in results.items():
            print(f"{r['label']}: ${r['total_pnl']:,.0f}")
        return

    console.print(Panel.fit(
        "[bold cyan]AESO Financial Trader — ICE NGX Contracts[/bold cyan]\n"
        "Daily cash-settled contracts | Decision by ~4PM D-1\n"
        "Bid-ask spread deducted | No physical assets",
        border_style="cyan"
    ))

    t = Table(title="Strategy Comparison", show_lines=True)
    t.add_column("Strategy", style="bold", max_width=30)
    t.add_column("Total P&L", justify="right")
    t.add_column("Trades", justify="right")
    t.add_column("Avg $/trade", justify="right")
    t.add_column("Win%", justify="right")
    t.add_column("Sharpe", justify="right")
    t.add_column("Lo-Adj", justify="right")
    t.add_column("Sortino", justify="right")
    t.add_column("Max DD", justify="right")

    for name, r in results.items():
        c = "green" if r["total_pnl"] > 0 else "red"
        sc = "green" if r["sharpe"] > 0 else "red"
        t.add_row(
            r["label"],
            f"[{c}]${r['total_pnl']:,.0f}[/{c}]",
            str(r["n_trades"]),
            f"${r['avg_pnl_per_trade']:,.0f}",
            f"{r['win_rate']:.1f}%",
            f"[{sc}]{r['sharpe']:.2f}[/{sc}]",
            f"{r['sharpe_lo']:.2f}",
            f"{r['sortino']:.2f}",
            f"${r['max_dd']:,.0f}",
        )
    console.print(t)

    console.print(Panel.fit(
        "[bold]Trading Assumptions[/bold]\n"
        "• Forward proxy: 7-day rolling avg (S1/S2) or prev month avg (S3)\n"
        "• Bid-ask: $3 normal / $8 stressed (S1), $4 (S2), $5 (S3)\n"
        "• Position: 10 MW per contract\n"
        "• All signals use D-1 info only (no look-ahead)\n"
        "• Settlement: actual AESO pool price averages per NGX rules",
        border_style="dim"
    ))


def store_results(conn, results):
    conn.execute("DROP TABLE IF EXISTS backtest_results")
    conn.execute("""
        CREATE TABLE backtest_results (
            strategy TEXT PRIMARY KEY, total_pnl REAL,
            n_trades INTEGER, win_rate REAL,
            sharpe REAL, sharpe_lo REAL, sortino REAL, max_dd REAL
        )
    """)
    for name, r in results.items():
        conn.execute("INSERT INTO backtest_results VALUES (?,?,?,?,?,?,?,?)",
                     (r["label"], r["total_pnl"], r["n_trades"], r["win_rate"],
                      r["sharpe"], r["sharpe_lo"], r["sortino"], r["max_dd"]))
    conn.commit()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--start-date", default="2021-01-01")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.unsafe_load(f)

    conn = sqlite3.connect(str(DB_PATH))

    if args.run:
        df = load_data(conn, args.start_date)
        daily = build_daily_simple(df)

        results = {
            "s1_model": strategy_daily_directional(daily, cfg),
            "s1_bench": strategy_daily_benchmark_always_buy(daily, cfg),
            "s2_spread": strategy_peak_offpeak_spread(daily, cfg),
            "s3_monthly": strategy_monthly_basis(daily, cfg),
        }

        # DM test: S1 model vs benchmark
        dm = diebold_mariano(
            results["s1_model"]["pnl_series"],
            results["s1_bench"]["pnl_series"]
        )
        logger.info(f"DM test (S1 model vs always-buy): DM={dm['dm']}, p={dm['p']}, sig={dm['sig']}")

        store_results(conn, results)
        print_report(results)

    conn.close()


if __name__ == "__main__":
    main()
