"""
OOS Backtest Analysis Module - Comprehensive
Text tables, charts, and statistical validation all in one
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from typing import Dict, List
import scipy.stats as stats
from io import StringIO

# Output directory for charts
OUTPUT_DIR = Path("analysis_output")


def next_output_dir(base: str) -> Path:
    """Return base if it doesn't exist, otherwise base_1, base_2, … (first free slot)."""
    p = Path(base)
    if not p.exists():
        return p
    i = 1
    while True:
        candidate = Path(f"{base}_{i}")
        if not candidate.exists():
            return candidate
        i += 1


def _tdd(pnl: np.ndarray, target: float = 0.0) -> float:
    """Target downside deviation: RMS of shortfalls below target over all periods."""
    if len(pnl) == 0:
        return 0.0
    shortfalls = np.minimum(pnl - target, 0.0)
    return float(np.sqrt(np.mean(shortfalls ** 2)))


def _cv(pnl: np.ndarray) -> float:
    """Coefficient of variation: std/mean. Returns nan if mean is zero."""
    if len(pnl) < 2:
        return float("nan")
    mu = np.mean(pnl)
    if mu == 0:
        return float("nan")
    return float(np.std(pnl, ddof=1) / mu)


def analyze_strategies(fold_results: List[Dict], folds: List[Dict]) -> Dict:
    """
    Comprehensive analysis of OOS backtest results.

    Returns dict with:
    - strategy_summary: aggregate metrics per strategy
    - monthly_breakdown: performance by month
    """
    if not fold_results:
        return {}

    strategy_names = [k for k in fold_results[0].keys() if not k.startswith("_")]

    summary = {}
    for strategy in strategy_names:
        total_pnl    = 0
        n_trades     = 0
        total_wins   = 0   # for trade-weighted win rate
        all_pnl      = []

        for fold_result in fold_results:
            if strategy not in fold_result:
                continue
            r = fold_result[strategy]
            total_pnl += r.get("total_pnl", 0)
            fold_n     = r.get("n_trades", 0)
            n_trades  += fold_n

            if fold_n > 0:
                total_wins += r.get("win_rate", 0) / 100.0 * fold_n  # trade-weighted

            if "pnl_series" in r:
                pnl_arr = r["pnl_series"]
                all_pnl.extend(pnl_arr.tolist() if isinstance(pnl_arr, np.ndarray) else list(pnl_arr))

        avg_win_rate = (total_wins / n_trades * 100) if n_trades > 0 else 0

        if len(all_pnl) > 0:
            pnl_array    = np.array(all_pnl)
            active_pnl   = pnl_array[pnl_array != 0]
            trading_days = len(pnl_array)

            sharpe = sortino = calmar = profit_factor = avg_trade_pnl = max_dd = 0
            tdd_val = _tdd(active_pnl) if len(active_pnl) > 0 else 0.0
            cv_val  = _cv(active_pnl)  if len(active_pnl) > 1 else float("nan")

            if len(active_pnl) > 30:
                # Annualisation: use actual trade frequency, not hardcoded 252
                actual_tpy = n_trades / (trading_days / 365.0) if trading_days > 0 else 252
                ann_factor = np.sqrt(max(actual_tpy, 1))

                mean_pnl = np.mean(active_pnl)
                std_pnl  = np.std(active_pnl, ddof=1)
                sharpe   = (mean_pnl / std_pnl) * ann_factor if std_pnl > 0 else 0

                downside = active_pnl[active_pnl < 0]
                if len(downside) > 0:
                    ds_std  = np.std(downside, ddof=1)
                    sortino = (mean_pnl / ds_std) * ann_factor if ds_std > 0 else 0

            cum_pnl     = np.cumsum(pnl_array)
            running_max = np.maximum.accumulate(cum_pnl)
            drawdown    = cum_pnl - running_max
            max_dd      = float(np.min(drawdown)) if len(drawdown) > 0 else 0

            if trading_days > 0 and max_dd < 0:
                ann_pnl = total_pnl * (365 / trading_days)   # 365 consistent with _package
                calmar  = ann_pnl / abs(max_dd)

            wins   = active_pnl[active_pnl > 0]
            losses = active_pnl[active_pnl < 0]
            if len(losses) > 0 and len(wins) > 0:
                profit_factor = np.sum(wins) / abs(np.sum(losses))

            avg_trade_pnl = np.mean(active_pnl) if len(active_pnl) > 0 else 0
        else:
            sharpe = sortino = max_dd = calmar = profit_factor = avg_trade_pnl = 0
            tdd_val = 0.0
            cv_val  = float("nan")

        summary[strategy] = {
            "total_pnl":     total_pnl,
            "n_trades":      n_trades,
            "win_rate":      avg_win_rate,
            "sharpe":        sharpe,
            "sortino":       sortino,
            "max_dd":        max_dd,
            "calmar":        calmar,
            "profit_factor": profit_factor,
            "avg_trade_pnl": avg_trade_pnl,
            "tdd":           tdd_val,
            "cv":            cv_val,
        }

    monthly_breakdown = analyze_by_month(fold_results, folds, strategy_names)

    return {
        "strategy_summary":  summary,
        "monthly_breakdown": monthly_breakdown,
    }


def analyze_by_month(fold_results: List[Dict], folds: List[Dict], strategy_names: List[str]) -> Dict:
    """Performance breakdown by month"""
    monthly = {s: {} for s in strategy_names}

    for i, fold_result in enumerate(fold_results):
        if i >= len(folds):
            continue
        month_key = folds[i]["eval_start"][:7]  # YYYY-MM

        for strategy in strategy_names:
            if strategy not in fold_result:
                continue
            r = fold_result[strategy]
            if month_key not in monthly[strategy]:
                monthly[strategy][month_key] = {"pnl": 0, "trades": 0}
            monthly[strategy][month_key]["pnl"]    += r.get("total_pnl", 0)
            monthly[strategy][month_key]["trades"]  += r.get("n_trades", 0)

    return monthly


def format_rich_summary(analysis: Dict, n_folds: int, date_range: str,
                        data: Dict = None) -> str:
    """
    Format analysis results as rich text tables.
    Includes: strategy table, monthly breakdown, top trades, regime breakdown.
    """
    output = StringIO()
    summary = analysis.get("strategy_summary", {})
    if not summary:
        return "No results to display"

    sorted_strategies = sorted(summary.items(), key=lambda x: x[1]["total_pnl"], reverse=True)

    output.write("\n" + "═" * 130 + "\n")
    output.write(f"OOS BACKTEST RESULTS ({n_folds} folds | {date_range})\n")
    output.write("═" * 130 + "\n\n")

    output.write(f"{'Strategy':<25} {'P&L':>12} {'Trades':>8} {'Win%':>7} "
                 f"{'Sharpe':>8} {'Sortino':>8} {'Max DD':>12} {'CalMar':>8} "
                 f"{'ProfFactor':>11} {'CV':>8} {'TDD':>9}\n")
    output.write("─" * 130 + "\n")

    for strategy, st in sorted_strategies:
        pnl_str     = f"${st['total_pnl']:>10,.0f}"
        sharpe_str  = f"{st['sharpe']:>7.2f}"   if st["sharpe"]  != 0          else "    N/A"
        sortino_str = f"{st['sortino']:>7.2f}"  if st["sortino"] != 0          else "    N/A"
        dd_str      = f"${st['max_dd']:>10,.0f}" if st["max_dd"] != 0          else "        $0"
        calmar_str  = f"{st['calmar']:>7.2f}"   if st["calmar"]  != 0          else "    N/A"
        pf          = st["profit_factor"]
        pf_str      = f"{pf:>10.2f}"            if 0 < pf < 1e6                else "       N/A"
        tdd         = st.get("tdd", 0.0)
        tdd_str     = f"{tdd:>8.2f}"            if tdd != 0.0                  else "     N/A"
        cv          = st.get("cv", float("nan"))
        cv_str      = f"{cv:>7.2f}"             if np.isfinite(cv)             else "    N/A"

        output.write(f"{strategy:<25} {pnl_str} {st['n_trades']:>8} "
                     f"{st['win_rate']:>6.1f}% {sharpe_str} {sortino_str} "
                     f"{dd_str} {calmar_str} {pf_str} {cv_str} {tdd_str}\n")

    output.write("\n" + "─" * 130 + "\n")
    output.write("ADDITIONAL METRICS\n")
    output.write("─" * 130 + "\n")
    output.write(f"{'Strategy':<25} {'Avg$/Trade':>12} {'CalMar':>10} {'TDD':>10} {'CV':>10}\n")

    for strategy, st in sorted_strategies[:5]:
        avg_t    = st.get("avg_trade_pnl", 0)
        avg_str  = f"${avg_t:>10,.0f}"
        calmar_s = f"{st['calmar']:>9.2f}"   if st["calmar"] != 0          else "      N/A"
        tdd      = st.get("tdd", 0.0)
        tdd_s    = f"{tdd:>9.2f}"            if tdd != 0.0                 else "      N/A"
        cv       = st.get("cv", float("nan"))
        cv_s     = f"{cv:>9.2f}"             if np.isfinite(cv)            else "      N/A"
        output.write(f"{strategy:<25} {avg_str} {calmar_s} {tdd_s} {cv_s}\n")

    output.write("\n" + "─" * 130 + "\n")
    output.write(f"TOP TRADES ({sorted_strategies[0][0]})\n")
    output.write("─" * 130 + "\n")

    if data and "trade_logs" in data:
        top_strategy = sorted_strategies[0][0]
        trade_log = data["trade_logs"].get(top_strategy, [])
        output.write(_format_top_trades(trade_log))
    else:
        output.write("(Requires trade_log data from walk_forward_retail_v2)\n")

    output.write("\n" + "─" * 130 + "\n")
    output.write("PERFORMANCE BY REGIME (Top 3 Strategies)\n")
    output.write("─" * 130 + "\n")

    if data and "trade_logs" in data:
        top_3 = [s[0] for s in sorted_strategies[:3]]
        output.write(_format_regime_breakdown(data["trade_logs"], top_3))
    else:
        output.write("(Requires trade_log data from walk_forward_retail_v2)\n")

    monthly = analysis.get("monthly_breakdown", {})
    if monthly:
        top_3 = [s[0] for s in sorted_strategies[:3]]
        output.write("\n" + "─" * 130 + "\n")
        output.write("MONTHLY P&L (Top 3 Strategies)\n")
        output.write("─" * 130 + "\n\n")

        all_months = sorted(set(m for s in top_3 if s in monthly
                                for m in monthly[s].keys()))
        if all_months:
            output.write(f"{'Month':<10}")
            for s in top_3:
                output.write(f" {s[:20]:>20}")
            output.write("\n")
            for month in all_months:
                output.write(f"{month:<10}")
                for s in top_3:
                    pnl = monthly.get(s, {}).get(month, {}).get("pnl", 0)
                    output.write(f" {'${:>18,.0f}'.format(pnl)}")
                output.write("\n")

    output.write("\n" + "═" * 130 + "\n")
    return output.getvalue()


def _format_top_trades(trade_log: list, n_top: int = 15) -> str:
    if not trade_log:
        return "(No trades recorded)\n"

    positive_trades = [t for t in trade_log if t["pnl"] > 0]
    sorted_trades = sorted(positive_trades, key=lambda t: t["pnl"], reverse=True)[:n_top]
    regime_names  = {0: "Base", 1: "Pre-Spike", 2: "Spike"}

    lines = [f"{'Date':<12} {'Direction':>9} {'Product':>12} {'Regime':>10} {'P&L':>12}",
             "─" * 60]
    for t in sorted_trades:
        dir_str    = "LONG"  if t["direction"] > 0 else "SHORT"
        regime_str = regime_names.get(t.get("regime", 0), str(t.get("regime", 0)))
        lines.append(f"{t['date']:<12} {dir_str:>9} {t['product']:>12} "
                     f"{regime_str:>10} ${t['pnl']:>10,.0f}")
    return "\n".join(lines) + "\n"


def _format_regime_breakdown(trade_logs: dict, strategies: list) -> str:
    regime_names = {0: "Base      ", 1: "Pre-Spike ", 2: "Spike     "}
    lines = []
    for strategy in strategies:
        trades = trade_logs.get(strategy, [])
        if not trades:
            lines.append(f"\n{strategy}: (no trade data)")
            continue

        by_regime: dict = {}
        for t in trades:
            r = t.get("regime", 0)
            by_regime.setdefault(r, []).append(t["pnl"])

        lines.append(f"\n{strategy}:")
        lines.append(f"  {'Regime':<12} {'Trades':>7} {'Total P&L':>12} {'Avg/Trade':>12} {'Win%':>7}")
        lines.append("  " + "─" * 55)
        for r in sorted(regime_names.keys()):
            pnls = by_regime.get(r, [])
            if not pnls:
                continue
            win_pct = np.mean([p > 0 for p in pnls]) * 100
            lines.append(f"  {regime_names[r]} {len(pnls):>7} "
                         f"${sum(pnls):>10,.0f} ${np.mean(pnls):>10,.0f} {win_pct:>6.1f}%")

    return "\n".join(lines) + "\n"


def generate_all_analyses(fold_results: List[Dict], folds: List[Dict]) -> Dict:
    """
    Generate all charts and statistical tests.
    Returns dict with file paths and test results.
    """
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    print("\n" + "=" * 80)
    print("GENERATING COMPREHENSIVE ANALYSIS")
    print("=" * 80)

    results = {}
    data    = _prepare_data(fold_results, folds)

    # Date range for summary
    if folds:
        date_range = f"{folds[0]['eval_start']} to {folds[-1]['eval_end']}"
    else:
        date_range = "Unknown"

    print("\n[1/11] Generating equity curves...")
    results["equity_curve"] = plot_equity_curves(data)

    print("[2/11] Generating drawdown chart...")
    results["drawdown"] = plot_drawdowns(data)

    print("[3/11] Generating monthly heatmap...")
    results["heatmap"] = plot_monthly_heatmap(data)

    print("[4/11] Generating strategy comparison...")
    results["comparison"] = plot_strategy_comparison(data)

    print("[5/11] Generating trade count timeline...")
    results["trade_count"] = plot_trade_count_timeline(data)

    print("[6/11] Generating trade volume timeline...")
    results["trade_volume"] = plot_trade_volume_timeline(data)

    print("[7/11] Generating return distribution chart...")
    results["return_distribution"] = plot_return_distribution(data)

    print("[8/11] Generating forecast calibration chart...")
    results["forecast_calibration"] = plot_forecast_calibration(data)

    print("[9/11] Running Diebold-Mariano tests...")
    results["dm_tests"] = diebold_mariano_tests(data)

    print("[10/11] Running Monte Carlo Sharpe permutation test...")
    results["monte_carlo"] = monte_carlo_sharpe_test(data)

    print("[11/11] Running Monte Carlo CV permutation test...")
    results["monte_carlo_cv"] = monte_carlo_cv_test(data)

    # Build and save full summary
    analysis     = analyze_strategies(fold_results, folds)
    rich_output  = format_rich_summary(analysis, len(fold_results), date_range, data)
    print(rich_output)
    _save_summary_report(results, data, rich_output)

    print(f"\n✓ All analyses complete! Files saved to: {OUTPUT_DIR.absolute()}")
    return results


def _prepare_data(fold_results: List[Dict], folds: List[Dict]) -> Dict:
    """Extract and organise data — now includes dates and trade logs."""
    strategies = [k for k in fold_results[0].keys() if not k.startswith("_")]

    monthly_pnl      = {s: {} for s in strategies}
    daily_pnl_series = {s: [] for s in strategies}
    daily_dates      = {s: [] for s in strategies}
    trade_logs       = {s: [] for s in strategies}

    for fold_result, fold in zip(fold_results, folds):
        month = fold["eval_start"][:7]  # YYYY-MM

        for strategy in strategies:
            if strategy not in fold_result:
                continue
            r = fold_result[strategy]

            # Monthly P&L
            monthly_pnl[strategy][month] = (
                monthly_pnl[strategy].get(month, 0) + r.get("total_pnl", 0)
            )

            # Daily P&L series + dates
            if "pnl_series" in r:
                pnl_arr  = r["pnl_series"]
                pnl_list = pnl_arr.tolist() if isinstance(pnl_arr, np.ndarray) else list(pnl_arr)
                daily_pnl_series[strategy].extend(pnl_list)

                if r.get("dates"):
                    daily_dates[strategy].extend(r["dates"])
                else:
                    # Fallback: business-day range from eval_start
                    n      = len(pnl_list)
                    start  = pd.to_datetime(fold["eval_start"])
                    dates  = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d").tolist()
                    daily_dates[strategy].extend(dates)

            # Trade log
            trade_logs[strategy].extend(r.get("trade_log", []))

    for s in strategies:
        daily_pnl_series[s] = np.array(daily_pnl_series[s])

    # Collect forecast calibration records from folds that have them
    forecast_records = []
    for fold_result in fold_results:
        recs = fold_result.get("_forecast_data", [])
        forecast_records.extend(recs)

    return {
        "strategies":       strategies,
        "monthly_pnl":      monthly_pnl,
        "daily_pnl":        daily_pnl_series,
        "daily_dates":      daily_dates,
        "trade_logs":       trade_logs,
        "folds":            folds,
        "forecast_records": forecast_records,
    }


_COLORS = {
    "fair_value":        "#00AA00",
    "quantile_width":    "#0066CC",
    "flat_directional":  "#FF6600",
    "spread":            "#9933CC",
    "superpeak":         "#CC0066",
    "fundamental_gated": "#00CCCC",
    "regime_multi":      "#996633",
    "flat_benchmark":    "#CC0000",
    "spread_benchmark":  "#FF3333",
}


def _date_axis(data: Dict, strategy: str):
    """Return (x_values, use_dates) for a strategy."""
    dates = data["daily_dates"].get(strategy, [])
    pnl   = data["daily_pnl"][strategy]
    if dates and len(dates) == len(pnl):
        return pd.to_datetime(dates), True
    return np.arange(len(pnl)), False


def plot_equity_curves(data: Dict) -> str:
    """Plot cumulative P&L with actual calendar dates on x-axis."""
    fig, ax = plt.subplots(figsize=(14, 7))

    strategies    = data["strategies"]
    sorted_strats = sorted(strategies, key=lambda s: np.sum(data["daily_pnl"][s]), reverse=True)

    to_plot = []
    for s in sorted_strats:
        if "benchmark" in s or len(to_plot) < 5:
            to_plot.append(s)
        if len(to_plot) >= 7:
            break

    use_dates_global = False
    for strategy in to_plot:
        pnl     = data["daily_pnl"][strategy]
        cum_pnl = np.cumsum(pnl)
        x, use_dates = _date_axis(data, strategy)
        if use_dates:
            use_dates_global = True

        color     = _COLORS.get(strategy, "#666666")
        is_bench  = "benchmark" in strategy
        lw        = 2.0 if is_bench else (3.5 if strategy == "fair_value" else 2.5)
        ls        = "--" if is_bench else "-"
        alpha     = 0.7 if is_bench else 1.0

        if use_dates and hasattr(x, "to_pydatetime"):
            ax.plot(x, cum_pnl, label=strategy, linestyle=ls,
                    alpha=alpha, linewidth=lw, color=color)
        else:
            ax.plot(cum_pnl, label=strategy, linestyle=ls,
                    alpha=alpha, linewidth=lw, color=color)

    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")

    if use_dates_global:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        fig.autofmt_xdate()
        ax.set_xlabel("Date", fontsize=12, fontweight="bold")
    else:
        ax.set_xlabel("Trading Days", fontsize=12, fontweight="bold")

    ax.set_ylabel("Cumulative P&L ($)", fontsize=12, fontweight="bold")
    ax.set_title("Equity Curves (OOS Walk-Forward)", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.95)
    ax.minorticks_on()
    ax.grid(True, which="both", alpha=0.3, linewidth=0.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    filepath = OUTPUT_DIR / "equity_curves.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return str(filepath)


def plot_drawdowns(data: Dict) -> str:
    """Drawdown curves for top 3 strategies. TDD reported numerically in summary table."""
    strategies    = data["strategies"]
    sorted_strats = sorted(strategies, key=lambda s: np.sum(data["daily_pnl"][s]), reverse=True)

    fig, ax_dd = plt.subplots(figsize=(14, 7))

    use_dates_global = False
    for strategy in sorted_strats[:3]:
        pnl         = data["daily_pnl"][strategy]
        cum_pnl     = np.cumsum(pnl)
        running_max = np.maximum.accumulate(cum_pnl)
        drawdown    = cum_pnl - running_max
        x, use_dates = _date_axis(data, strategy)
        if use_dates:
            use_dates_global = True
        color = _COLORS.get(strategy, "#666666")

        if use_dates and hasattr(x, "to_pydatetime"):
            ax_dd.fill_between(x, drawdown, 0, alpha=0.25, color=color)
            ax_dd.plot(x, drawdown, linewidth=2.5, label=strategy, color=color)
        else:
            ax_dd.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.25, color=color)
            ax_dd.plot(drawdown, linewidth=2.5, label=strategy, color=color)

    if use_dates_global:
        ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax_dd.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        fig.autofmt_xdate()
        ax_dd.set_xlabel("Date", fontsize=12, fontweight="bold")
    else:
        ax_dd.set_xlabel("Trading Days", fontsize=12, fontweight="bold")

    ax_dd.set_ylabel("Drawdown ($)", fontsize=12, fontweight="bold")
    ax_dd.set_title("Drawdown — Top 3 Strategies", fontsize=13, fontweight="bold")
    ax_dd.legend(loc="lower left", fontsize=10, framealpha=0.95)
    ax_dd.minorticks_on()
    ax_dd.grid(True, which="both", alpha=0.3, linewidth=0.5)
    ax_dd.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    filepath = OUTPUT_DIR / "drawdowns.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return str(filepath)


def plot_monthly_heatmap(data: Dict) -> str:
    """Monthly P&L heatmap: green = profit, red = loss, darker = larger magnitude."""
    monthly_pnl   = data["monthly_pnl"]
    strategies    = data["strategies"]
    sorted_strats = sorted(strategies,
                           key=lambda s: sum(monthly_pnl[s].values()),
                           reverse=True)[:3]

    all_months = sorted(set(m for s in sorted_strats for m in monthly_pnl[s].keys()))

    matrix = np.array([
        [monthly_pnl[s].get(m, 0) for m in all_months]
        for s in sorted_strats
    ], dtype=float)

    fig, ax = plt.subplots(figsize=(max(18, len(all_months) * 0.9), 5))

    # Symmetric diverging colormap: dark red → white → dark green
    cmap = LinearSegmentedColormap.from_list(
        "RdGn",
        ["#8B0000", "#CC3333", "#FF9999", "#FFFFFF", "#99FF99", "#33AA33", "#006600"],
        N=256,
    )

    # Symmetric limits centred at zero so white = breakeven
    max_abs = max(float(np.abs(matrix).max()), 1.0)
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=-max_abs, vmax=max_abs)

    ax.set_xticks(range(len(all_months)))
    ax.set_xticklabels(all_months, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(sorted_strats)))
    ax.set_yticklabels(sorted_strats, fontsize=11, fontweight="bold")

    # Annotations
    for i in range(len(sorted_strats)):
        for j in range(len(all_months)):
            val = matrix[i, j]
            # White text when background is very dark
            text_color = "white" if abs(val) > max_abs * 0.65 else "black"
            ax.text(j, i, f"${val/1000:.0f}K",
                    ha="center", va="center", color=text_color,
                    fontsize=8, fontweight="bold")

    ax.set_title("Monthly P&L Heatmap (Top 3 Strategies) — Green=Profit, Red=Loss",
                 fontsize=13, fontweight="bold", pad=15)

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Monthly P&L ($)", fontsize=10, fontweight="bold")
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x/1000:.0f}K"))

    filepath = OUTPUT_DIR / "monthly_heatmap.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return str(filepath)


def plot_strategy_comparison(data: Dict) -> str:
    """Bar chart comparing total P&L, Sharpe ratio, and CV."""
    strategies = data["strategies"]
    total_pnl, sharpe_ratios, cv_vals, labels = [], [], [], []

    for s in strategies:
        pnl    = data["daily_pnl"][s]
        total  = float(np.sum(pnl))
        active = pnl[pnl != 0]
        n_active = len(active)
        sharpe = 0.0
        cv     = float("nan")
        if n_active > 30:
            trading_days = len(pnl)
            actual_tpy   = n_active / (trading_days / 365.0) if trading_days > 0 else 252
            ann_factor   = np.sqrt(max(actual_tpy, 1))
            std = np.std(active, ddof=1)
            if std > 0:
                sharpe = (np.mean(active) / std) * ann_factor
        if n_active >= 2:
            cv = _cv(active)
        total_pnl.append(total)
        sharpe_ratios.append(sharpe)
        cv_vals.append(cv)
        labels.append(s)

    order = np.argsort(total_pnl)[::-1]

    def _pnl_color(p):
        if p > 100_000: return "#006600"
        if p > 50_000:  return "#00AA00"
        if p > 0:       return "#66CC66"
        if p > -50_000: return "#FF9966"
        return "#CC0000"

    def _sharpe_color(s):
        if s > 3:  return "#006600"
        if s > 2:  return "#00AA00"
        if s > 1:  return "#66CC66"
        if s > 0:  return "#FFCC66"
        if s > -1: return "#FF9966"
        return "#CC0000"

    def _cv_color(c):
        """Lower CV = more consistent = greener."""
        if not np.isfinite(c) or c < 0: return "#AAAAAA"
        if c < 1:   return "#006600"
        if c < 2:   return "#00AA00"
        if c < 3:   return "#66CC66"
        if c < 5:   return "#FFCC66"
        return "#CC0000"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))

    ax1.barh(range(len(labels)),
             [total_pnl[i] for i in order],
             color=[_pnl_color(total_pnl[i]) for i in order],
             edgecolor="black", linewidth=0.5)
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels([labels[i] for i in order], fontsize=10)
    ax1.set_xlabel("Total P&L ($)", fontsize=11, fontweight="bold")
    ax1.set_title("Total P&L by Strategy", fontsize=12, fontweight="bold")
    ax1.axvline(0, color="black", linewidth=1)
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x/1000:.0f}K"))
    ax1.minorticks_on()
    ax1.grid(True, which="both", alpha=0.3, linewidth=0.5, axis="x")

    ax2.barh(range(len(labels)),
             [sharpe_ratios[i] for i in order],
             color=[_sharpe_color(sharpe_ratios[i]) for i in order],
             edgecolor="black", linewidth=0.5)
    ax2.set_yticks(range(len(labels)))
    ax2.set_yticklabels([labels[i] for i in order], fontsize=10)
    ax2.set_xlabel("Sharpe Ratio", fontsize=11, fontweight="bold")
    ax2.set_title("Sharpe Ratio by Strategy", fontsize=12, fontweight="bold")
    ax2.axvline(0, color="black", linewidth=1)
    ax2.axvline(1, color="blue",   linewidth=1, linestyle="--", alpha=0.5, label="Target (1.0)")
    ax2.axvline(2, color="purple", linewidth=1, linestyle="--", alpha=0.5, label="Excellent (2.0)")
    ax2.minorticks_on()
    ax2.grid(True, which="both", alpha=0.3, linewidth=0.5, axis="x")
    ax2.legend(loc="lower right", fontsize=9)

    cv_plot = [cv_vals[i] if np.isfinite(cv_vals[i]) else 0.0 for i in order]
    ax3.barh(range(len(labels)),
             cv_plot,
             color=[_cv_color(cv_vals[i]) for i in order],
             edgecolor="black", linewidth=0.5)
    ax3.set_yticks(range(len(labels)))
    ax3.set_yticklabels([labels[i] for i in order], fontsize=10)
    ax3.set_xlabel("Coefficient of Variation (std/mean)", fontsize=11, fontweight="bold")
    ax3.set_title("CV by Strategy\n(lower = more consistent returns)", fontsize=12, fontweight="bold")
    ax3.axvline(1, color="blue",   linewidth=1, linestyle="--", alpha=0.5, label="CV=1")
    ax3.axvline(2, color="orange", linewidth=1, linestyle="--", alpha=0.5, label="CV=2")
    ax3.minorticks_on()
    ax3.grid(True, which="both", alpha=0.3, linewidth=0.5, axis="x")
    ax3.legend(loc="lower right", fontsize=9)
    # Label N/A bars
    for idx_bar, i in enumerate(order):
        if not np.isfinite(cv_vals[i]):
            ax3.text(0.05, idx_bar, "N/A", va="center", fontsize=9, color="#666666")

    filepath = OUTPUT_DIR / "strategy_comparison.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return str(filepath)


def plot_trade_count_timeline(data: Dict) -> str:
    """
    Two panels:
      Top:    Cumulative trade count over time (top 3 strategies).
      Bottom: Trade size per MW scatter — P&L/MW per trade for top strategy,
              coloured green (long) / red (short).
    """
    strategies    = data["strategies"]
    sorted_strats = sorted(strategies, key=lambda s: np.sum(data["daily_pnl"][s]), reverse=True)
    top_3         = sorted_strats[:3]
    top_strategy  = sorted_strats[0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=False)
    plotted = False

    for strategy in top_3:
        trade_log = data["trade_logs"].get(strategy, [])
        if not trade_log:
            continue
        df        = pd.DataFrame(trade_log)
        df["date"] = pd.to_datetime(df["date"])
        df_sorted = df.sort_values("date")
        cum_count = np.arange(1, len(df_sorted) + 1)

        color = _COLORS.get(strategy, "#666666")
        ax1.step(df_sorted["date"].values, cum_count, label=strategy,
                 where="post", linewidth=2.5, color=color)
        plotted = True

    if not plotted:
        plt.close()
        return ""

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax1.set_ylabel("Cumulative Trade Count", fontsize=11, fontweight="bold")
    ax1.set_title("Cumulative Trade Count & Trade Size per MW (Top 3 Strategies)",
                  fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=10, framealpha=0.95)
    ax1.minorticks_on()
    ax1.grid(True, which="both", alpha=0.3, linewidth=0.5)

    tl = data["trade_logs"].get(top_strategy, [])
    if tl:
        tl_df          = pd.DataFrame(tl)
        tl_df["date"]  = pd.to_datetime(tl_df["date"])
        tl_df          = tl_df.sort_values("date")
        size_mw_vals   = tl_df.get("size_mw", pd.Series([1.0] * len(tl_df))).fillna(1.0)
        pnl_per_mw     = tl_df["pnl"] / size_mw_vals.values
        colors_scatter = ["#00AA00" if d > 0 else "#CC0000"
                          for d in tl_df["direction"].values]

        ax2.scatter(tl_df["date"].values, pnl_per_mw.values,
                    c=colors_scatter, alpha=0.55, s=18, linewidths=0)
        ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")

        # rolling 20-trade mean
        rolling_mean = pnl_per_mw.rolling(20, min_periods=5).mean()
        ax2.plot(tl_df["date"].values, rolling_mean.values,
                 color="#FF6600", linewidth=2, label="20-trade avg", zorder=5)
        ax2.legend(fontsize=9, loc="upper left",
                   handles=[
                       plt.Line2D([0], [0], color="#FF6600", linewidth=2, label="20-trade avg"),
                       plt.scatter([], [], c="#00AA00", s=18, label="Long"),
                       plt.scatter([], [], c="#CC0000", s=18, label="Short"),
                   ])

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.set_ylabel("P&L per MW ($)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Date", fontsize=12, fontweight="bold")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax2.minorticks_on()
    ax2.grid(True, which="both", alpha=0.3, linewidth=0.5)

    fig.autofmt_xdate()
    filepath = OUTPUT_DIR / "trade_count_timeline.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return str(filepath)


def plot_return_distribution(data: Dict) -> str:
    """
    Return distribution for top 3 strategies — histogram + KDE + normal fit.
    Annotates mean, std, skewness, excess kurtosis, and win rate per strategy.
    Uses trade-level P&L (not daily) to show the true distribution shape.
    """
    strategies    = data["strategies"]
    sorted_strats = sorted(strategies, key=lambda s: np.sum(data["daily_pnl"][s]), reverse=True)
    top_3         = [s for s in sorted_strats if data["trade_logs"].get(s)][:3]

    if not top_3:
        return ""

    fig, axes = plt.subplots(1, len(top_3), figsize=(7 * len(top_3), 7))
    if len(top_3) == 1:
        axes = [axes]

    for ax, strategy in zip(axes, top_3):
        trade_log = data["trade_logs"].get(strategy, [])
        if not trade_log:
            continue

        pnl_vals = np.array([t["pnl"] for t in trade_log], dtype=float)
        n        = len(pnl_vals)
        mean     = float(np.mean(pnl_vals))
        std      = float(np.std(pnl_vals, ddof=1))
        skewness = float(stats.skew(pnl_vals))
        kurt     = float(stats.kurtosis(pnl_vals))   # excess kurtosis
        median   = float(np.median(pnl_vals))
        win_rate = float(np.mean(pnl_vals > 0) * 100)

        color = _COLORS.get(strategy, "#1f77b4")

        # Histogram
        n_bins = min(50, max(20, n // 10))
        ax.hist(pnl_vals, bins=n_bins, density=True, alpha=0.35, color=color,
                edgecolor="white", linewidth=0.3)

        # KDE
        if n >= 10 and std > 0:
            kde     = stats.gaussian_kde(pnl_vals)
            x_range = np.linspace(pnl_vals.min(), pnl_vals.max(), 400)
            ax.plot(x_range, kde(x_range), color=color, linewidth=2.5, label="KDE")

        # Normal fit for comparison
        if std > 0:
            x_norm   = np.linspace(pnl_vals.min(), pnl_vals.max(), 400)
            norm_pdf = stats.norm.pdf(x_norm, mean, std)
            ax.plot(x_norm, norm_pdf, color="black", linewidth=1.5,
                    linestyle="--", alpha=0.6, label="Normal fit")

        # Reference lines
        ax.axvline(mean,   color=color,   linewidth=1.8, linestyle="-",  alpha=0.9,
                   label=f"Mean ${mean:,.0f}")
        ax.axvline(median, color="gray",  linewidth=1.5, linestyle=":",  alpha=0.8,
                   label=f"Median ${median:,.0f}")
        ax.axvline(0,      color="black", linewidth=0.8, linestyle="-",  alpha=0.35)

        # Stats annotation
        stats_text = (
            f"N      = {n}\n"
            f"Mean   = ${mean:,.0f}\n"
            f"Std    = ${std:,.0f}\n"
            f"Median = ${median:,.0f}\n"
            f"Win%   = {win_rate:.1f}%\n"
            f"Skew   = {skewness:+.3f}\n"
            f"Kurt   = {kurt:+.3f}"
        )
        ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
                fontsize=9, verticalalignment="top", horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          alpha=0.88, edgecolor="#cccccc"))

        ax.set_title(strategy, fontsize=12, fontweight="bold")
        ax.set_xlabel("Trade P&L ($)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Density", fontsize=10, fontweight="bold")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:.2e}"))
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
        ax.minorticks_on()
        ax.grid(True, which="both", alpha=0.3, linewidth=0.5)

    fig.suptitle("Return Distribution — Top 3 Strategies  (Histogram · KDE · Normal Fit)",
                 fontsize=13, fontweight="bold")

    filepath = OUTPUT_DIR / "return_distribution.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return str(filepath)


def plot_trade_volume_timeline(data: Dict) -> str:
    """
    Weekly trade count (volume) for the top strategy — bar chart.
    Lets you see busy vs quiet periods at a glance.
    """
    strategies    = data["strategies"]
    sorted_strats = sorted(strategies, key=lambda s: np.sum(data["daily_pnl"][s]), reverse=True)
    top_strategy  = sorted_strats[0]

    trade_log = data["trade_logs"].get(top_strategy, [])
    if not trade_log:
        return ""

    df          = pd.DataFrame(trade_log)
    df["date"]  = pd.to_datetime(df["date"])
    daily_count = df.groupby("date").size()
    weekly      = daily_count.resample("W-FRI").sum()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    bar_colors = ["#0066CC"] * len(weekly)
    ax1.bar(weekly.index, weekly.values, width=5, color=bar_colors, alpha=0.8,
            edgecolor="white", linewidth=0.3)
    ax1.set_ylabel("Trades per Week", fontsize=11, fontweight="bold")
    ax1.set_title(f"Trade Volume Timeline — {top_strategy}",
                  fontsize=13, fontweight="bold")
    ax1.minorticks_on()
    ax1.grid(True, which="both", alpha=0.3, linewidth=0.5, axis="y")

    # rolling 4-week average
    rolling = weekly.rolling(4, min_periods=1).mean()
    ax1.plot(rolling.index, rolling.values, color="#FF6600", linewidth=2,
             label="4-week avg", zorder=5)
    ax1.legend(fontsize=10)

    tl_with_pnl = [t for t in trade_log if "pnl" in t]
    if tl_with_pnl:
        pnl_df = pd.DataFrame(tl_with_pnl)
        pnl_df["date"] = pd.to_datetime(pnl_df["date"])
        weekly_pnl = pnl_df.groupby("date")["pnl"].sum().resample("W-FRI").sum()

        bar_colors_pnl = ["#00AA00" if v >= 0 else "#CC0000" for v in weekly_pnl.values]
        ax2.bar(weekly_pnl.index, weekly_pnl.values, width=5,
                color=bar_colors_pnl, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax2.axhline(0, color="black", linewidth=0.8)
        ax2.set_ylabel("Weekly P&L ($)", fontsize=11, fontweight="bold")
        ax2.minorticks_on()
        ax2.grid(True, which="both", alpha=0.3, linewidth=0.5, axis="y")
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    fig.autofmt_xdate()
    ax2.set_xlabel("Date", fontsize=12, fontweight="bold")

    filepath = OUTPUT_DIR / "trade_volume_timeline.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return str(filepath)


def plot_forecast_calibration(data: Dict) -> str:
    """
    Two-panel forecast calibration chart for the quantile price model.

    Top panel: Daily actual flat_settlement vs P50 forecast, P10-P90 shaded band.
               Spike regime days highlighted in red background.
    Bottom panel: Monthly coverage rate (% of actuals inside P10-P90 band).
                  Dashed horizontal line at expected 80%.
    """
    records = data.get("forecast_records", [])
    if not records:
        return ""

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").set_index("date")

    required = {"signal_fc_p10", "signal_fc_p50", "signal_fc_p90", "flat_settlement"}
    if not required.issubset(df.columns):
        return ""

    df = df.dropna(subset=list(required))
    if len(df) < 10:
        return ""

    # Coverage: 1 if actual inside [p10, p90], else 0
    df["covered"] = (
        (df["flat_settlement"] >= df["signal_fc_p10"]) &
        (df["flat_settlement"] <= df["signal_fc_p90"])
    ).astype(float)

    overall_coverage = df["covered"].mean() * 100

    # Monthly coverage rate
    monthly_cov = df["covered"].resample("MS").mean() * 100

    # Regime mask (Spike days)
    has_regime = "regime" in df.columns
    if has_regime:
        spike_mask = df["regime"].str.lower().str.contains("spike", na=False)
    else:
        spike_mask = pd.Series(False, index=df.index)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10),
                                   gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(
        f"Price Forecast Calibration — P10/P50/P90 vs Actual Settlement\n"
        f"Overall P10–P90 Coverage: {overall_coverage:.1f}%  (expected ≈80%)",
        fontsize=13, fontweight="bold"
    )

    ax1.fill_between(df.index, df["signal_fc_p10"], df["signal_fc_p90"],
                     alpha=0.20, color="#0066CC", label="P10–P90 forecast band")
    ax1.plot(df.index, df["signal_fc_p50"], color="#0066CC", linewidth=1.2,
             label="P50 forecast", zorder=3)
    ax1.plot(df.index, df["flat_settlement"], color="#CC0000", linewidth=0.9,
             alpha=0.85, label="Actual settlement", zorder=4)

    # Shade spike regime days in the background
    if has_regime and spike_mask.any():
        spike_dates = df.index[spike_mask]
        for sd in spike_dates:
            ax1.axvspan(sd - pd.Timedelta(hours=12), sd + pd.Timedelta(hours=12),
                        color="#FF9900", alpha=0.12, linewidth=0, zorder=1)
        from matplotlib.patches import Patch
        legend_handles = [
            plt.Line2D([0], [0], color="#0066CC", linewidth=1.5, label="P50 forecast"),
            Patch(facecolor="#0066CC", alpha=0.25, label="P10–P90 band"),
            plt.Line2D([0], [0], color="#CC0000", linewidth=1.2, label="Actual settlement"),
            Patch(facecolor="#FF9900", alpha=0.35, label="Spike regime day"),
        ]
        ax1.legend(handles=legend_handles, fontsize=9, loc="upper left", framealpha=0.9)
    else:
        ax1.legend(fontsize=9, loc="upper left", framealpha=0.9)

    ax1.set_ylabel("Price ($/MWh)", fontsize=11, fontweight="bold")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax1.minorticks_on()
    ax1.grid(True, which="both", alpha=0.3, linewidth=0.5)

    bar_colors = ["#00AA00" if v >= 70 else "#FF6600" if v >= 50 else "#CC0000"
                  for v in monthly_cov.values]
    ax2.bar(monthly_cov.index, monthly_cov.values, width=25,
            color=bar_colors, alpha=0.85, edgecolor="white", linewidth=0.3)
    ax2.axhline(80, color="#0066CC", linewidth=1.5, linestyle="--",
                label="Expected 80% (P10–P90)")
    ax2.axhline(overall_coverage, color="#333333", linewidth=1.0, linestyle=":",
                label=f"Actual avg {overall_coverage:.1f}%")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Coverage %", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Month", fontsize=11, fontweight="bold")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.legend(fontsize=9, loc="lower left", framealpha=0.9)
    ax2.minorticks_on()
    ax2.grid(True, which="both", alpha=0.3, linewidth=0.5, axis="y")

    fig.autofmt_xdate()
    filepath = OUTPUT_DIR / "forecast_calibration.png"
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    return str(filepath)


def diebold_mariano_tests(data: Dict) -> Dict:
    """
    Run Diebold-Mariano tests comparing the top strategy (by total P&L) to others.
    H0: Equal performance | H1: top strategy outperforms
    """
    results = {}
    top = max(data["strategies"], key=lambda s: np.sum(data["daily_pnl"][s]))
    results["_reference_strategy"] = top   # store so report header can use it

    ref_pnl = data["daily_pnl"][top]

    for strategy in data["strategies"]:
        if strategy == top:
            continue

        other_pnl = data["daily_pnl"][strategy]
        n = min(len(ref_pnl), len(other_pnl))
        d = ref_pnl[:n] - other_pnl[:n]

        if len(d) < 30:
            results[strategy] = {"t_stat": 0, "p_value": 1.0, "significant": False, "mean_diff": 0}
            continue

        t_stat, p_two = stats.ttest_1samp(d, 0)
        p_one = p_two / 2 if t_stat > 0 else 1.0 - p_two / 2

        results[strategy] = {
            "t_stat":      round(float(t_stat), 4),
            "p_value":     round(float(p_one), 6),
            "significant": p_one < 0.05,
            "mean_diff":   round(float(np.mean(d)), 2),
        }

    return results


def monte_carlo_sharpe_test(data: Dict, n_simulations: int = 10_000) -> Dict:
    """Monte Carlo permutation test for top strategy Sharpe ratio."""
    ref = max(data["strategies"], key=lambda s: np.sum(data["daily_pnl"][s]))

    pnl        = data["daily_pnl"][ref]
    active_pnl = pnl[pnl != 0]

    if len(active_pnl) < 30:
        return {"error": "Insufficient data"}

    # Annualisation: actual trade frequency, consistent with analyze_strategies
    trading_days = len(pnl)
    actual_tpy   = len(active_pnl) / (trading_days / 365.0) if trading_days > 0 else 252
    ann_factor   = np.sqrt(max(actual_tpy, 1))

    mean_pnl = np.mean(active_pnl)
    std_pnl  = np.std(active_pnl, ddof=1)
    observed_sharpe = (mean_pnl / std_pnl) * ann_factor

    # Stationary block bootstrap (block_size=10 ≈ median regime duration).
    # Preserves within-regime autocorrelation under the null; sign-flip does not.
    block_size = 10
    n          = len(active_pnl)
    n_blocks   = int(np.ceil(n / block_size))
    rng        = np.random.default_rng(42)
    sim_sharpes = []
    for _ in range(n_simulations):
        starts = rng.integers(0, n, size=n_blocks)
        blocks = [active_pnl[s: s + block_size] for s in starts]
        sim    = np.concatenate(blocks)[:n]
        sim_std = np.std(sim, ddof=1)
        sim_sharpes.append((np.mean(sim) / sim_std) * ann_factor if sim_std > 0 else 0)

    sim_sharpes = np.array(sim_sharpes)
    p_value     = float(np.mean(sim_sharpes >= observed_sharpe))

    return {
        "observed_sharpe":       round(observed_sharpe, 4),
        "p_value":               round(p_value, 6),
        "significant":           p_value < 0.05,
        "n_simulations":         n_simulations,
        "sharpe_5th_percentile": round(float(np.percentile(sim_sharpes, 5)),  4),
        "sharpe_95th_percentile": round(float(np.percentile(sim_sharpes, 95)), 4),
        "strategy":              ref,
    }


def monte_carlo_cv_test(data: Dict, n_simulations: int = 10_000) -> Dict:
    """Monte Carlo sign-permutation test for CV.
    Tests whether the observed CV is unusually LOW (unusually consistent returns)
    vs the null of randomly signed trades with the same magnitudes.
    Under H0 (random signs) the mean → 0, so null CVs → large.
    p-value = fraction of null |CV| values ≤ observed |CV|.
    """
    ref = max(data["strategies"], key=lambda s: np.sum(data["daily_pnl"][s]))

    pnl        = data["daily_pnl"][ref]
    active_pnl = pnl[pnl != 0]

    if len(active_pnl) < 30:
        return {"error": "Insufficient data"}

    observed_cv = _cv(active_pnl)
    if not np.isfinite(observed_cv):
        return {"error": "CV undefined (mean is zero or negative)"}

    rng     = np.random.default_rng(42)
    sim_cvs = []
    for _ in range(n_simulations):
        signs = rng.choice([-1, 1], size=len(active_pnl))
        sim   = active_pnl * signs
        mu    = np.mean(sim)
        if abs(mu) > 1e-10:
            sim_cvs.append(np.std(sim, ddof=1) / abs(mu))

    if len(sim_cvs) < 100:
        return {"error": "Insufficient valid simulations"}

    sim_cvs = np.array(sim_cvs)
    # Lower CV = more consistent. p = fraction of null CVs as low as observed.
    p_value = float(np.mean(sim_cvs <= abs(observed_cv)))

    return {
        "observed_cv":        round(observed_cv, 4),
        "p_value":            round(p_value, 6),
        "significant":        p_value < 0.05,
        "n_simulations":      n_simulations,
        "cv_5th_percentile":  round(float(np.percentile(sim_cvs,  5)), 4),
        "cv_95th_percentile": round(float(np.percentile(sim_cvs, 95)), 4),
        "strategy":           ref,
    }


def _save_summary_report(results: Dict, data: Dict, rich_output: str = "") -> None:
    """Save complete text summary — strategy table, DM tests, Monte Carlo."""
    filepath = OUTPUT_DIR / "analysis_summary.txt"

    with open(filepath, "w", encoding="utf-8") as f:

        if rich_output:
            f.write(rich_output)
            f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("GENERATED CHARTS\n")
        f.write("=" * 80 + "\n")
        for name, path in results.items():
            if isinstance(path, str) and path:
                f.write(f"  {name}: {path}\n")

        dm_tests = results.get("dm_tests", {})
        dm_ref   = dm_tests.pop("_reference_strategy", "top strategy")
        f.write(f"\n\nDIEBOLD-MARIANO TESTS ({dm_ref} vs others):\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Strategy':<25} {'Mean Diff':>12} {'t-stat':>10} {'p-value':>10} {'Sig?':>8}\n")
        f.write("-" * 80 + "\n")
        for strategy, r in sorted(dm_tests.items(),
                                  key=lambda x: x[1].get("mean_diff", 0), reverse=True):
            sig = "YES***" if r.get("significant") else "No"
            f.write(f"{strategy:<25} ${r.get('mean_diff', 0):>10,.2f} "
                    f"{r.get('t_stat', 0):>10.2f} {r.get('p_value', 1.0):>10.6f} {sig:>8}\n")

        f.write("\n\nMONTE CARLO SHARPE TEST:\n")
        f.write("-" * 80 + "\n")
        mc = results.get("monte_carlo", {})
        if "error" not in mc:
            ref_strat = mc.get("strategy", "fair_value")
            f.write(f"Strategy tested:       {ref_strat}\n")
            f.write(f"Observed Sharpe:       {mc['observed_sharpe']}\n")
            f.write(f"P-value:               {mc['p_value']} {'***' if mc['significant'] else ''}\n")
            f.write(f"Simulations:           {mc['n_simulations']:,}\n")
            f.write(f"Null 5th percentile:   {mc['sharpe_5th_percentile']}\n")
            f.write(f"Null 95th percentile:  {mc['sharpe_95th_percentile']}\n")
            f.write("\nInterpretation: ")
            if mc["significant"]:
                f.write("Sharpe ratio is statistically significant (p<0.05).\n")
                f.write("Performance is likely due to SKILL, not luck.\n")
            else:
                f.write("Sharpe ratio is NOT statistically significant (p>=0.05).\n")

        f.write("\n\nMONTE CARLO CV TEST:\n")
        f.write("-" * 80 + "\n")
        mc_cv = results.get("monte_carlo_cv", {})
        if "error" in mc_cv:
            f.write(f"Error: {mc_cv['error']}\n")
        else:
            ref_strat = mc_cv.get("strategy", "fair_value")
            f.write(f"Strategy tested:       {ref_strat}\n")
            f.write(f"Observed CV:           {mc_cv['observed_cv']}\n")
            f.write(f"P-value:               {mc_cv['p_value']} {'***' if mc_cv['significant'] else ''}\n")
            f.write(f"Simulations:           {mc_cv['n_simulations']:,}\n")
            f.write(f"Null 5th percentile:   {mc_cv['cv_5th_percentile']}\n")
            f.write(f"Null 95th percentile:  {mc_cv['cv_95th_percentile']}\n")
            f.write("\nInterpretation: ")
            if mc_cv["significant"]:
                f.write("CV is statistically unusually low (p<0.05).\n")
                f.write("Returns are more consistent than random — evidence of skill.\n")
            else:
                f.write("CV is NOT significantly lower than random (p>=0.05).\n")
                f.write("Return consistency is within chance variation.\n")

        f.write("\n" + "=" * 80 + "\n")

    print(f"\n✓ Summary report saved: {filepath}")
