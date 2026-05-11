"""
S7/S8 Diagnostic Test
Tests why fair_value and quantile_width strategies generate 0 trades
"""
import sqlite3
import pandas as pd
import numpy as np
import sys
from datetime import datetime

# Add backtest directory to path
sys.path.insert(0, "backtest")

try:
    import walk_forward_retail_v2 as wf
except ImportError:
    print("ERROR: Cannot import walk_forward_retail_v2")
    print("Make sure you're running from the project root directory:")
    print("  python diagnose_s7_s8.py")
    sys.exit(1)

import yaml

print("=" * 70)
print("S7/S8 FAIR VALUE STRATEGY DIAGNOSTIC")
print("=" * 70)

conn = sqlite3.connect("data/sqlite/cache.db")

with open("config/aeso_current.yaml") as f:
    cfg = yaml.unsafe_load(f)

# Use same date range as fold 1
history_start = "2022-08-04"
eval_start = "2023-01-01"
eval_end = "2023-02-01"

print(f"\nLoading data: {history_start} to {eval_end}")
df, ctx = wf.load_data(conn, start_date=history_start)
print(f"  Hourly rows: {len(df)}")
print(f"  has_forecast: {ctx.get('has_forecast')}")

# Build daily
daily = wf.build_daily_data(df, ctx)
print(f"\n1. Daily data: {len(daily)} days")

# Compute thresholds
daily = wf.compute_dynamic_thresholds(daily, cfg)
daily = wf.apply_risk_premium(daily, cfg)

# Filter to OOS window
eval_start_date = datetime.strptime(eval_start, '%Y-%m-%d').date()
eval_end_date = datetime.strptime(eval_end, '%Y-%m-%d').date()
oos = daily[(daily.index >= eval_start_date) & 
            (daily.index < eval_end_date)].copy()
print(f"\n2. OOS window: {len(oos)} days ({eval_start} to {eval_end})")

# Check S7/S8 columns
print("\n" + "=" * 70)
print("3. COLUMN AVAILABILITY")
print("=" * 70)

required_cols = ['fair_value_spread', 'thresh_fv_buy', 'thresh_fv_sell', 
                 'fc_p50', 'fc_width_ratio', 'signal_regime']

for col in required_cols:
    exists = col in oos.columns
    if exists:
        non_null = oos[col].notna().sum()
        print(f"  {col:25s}: EXISTS | {non_null}/{len(oos)} non-null")
    else:
        print(f"  {col:25s}: MISSING")

# Check fair_value_spread distribution
print("\n" + "=" * 70)
print("4. FAIR VALUE SPREAD ANALYSIS")
print("=" * 70)

if 'fair_value_spread' in oos.columns:
    fv = oos['fair_value_spread'].dropna()
    print(f"  Non-null values: {len(fv)}/{len(oos)}")
    
    if len(fv) > 0:
        print(f"\n  Distribution:")
        print(f"    Min:    ${fv.min():>8.2f}")
        print(f"    P25:    ${fv.quantile(0.25):>8.2f}")
        print(f"    Median: ${fv.quantile(0.50):>8.2f}")
        print(f"    P75:    ${fv.quantile(0.75):>8.2f}")
        print(f"    Max:    ${fv.max():>8.2f}")
        print(f"    Mean:   ${fv.mean():>8.2f}")
        print(f"    Std:    ${fv.std():>8.2f}")
else:
    print("  fair_value_spread column MISSING!")

# Check thresholds
print("\n" + "=" * 70)
print("5. THRESHOLD ANALYSIS")
print("=" * 70)

if 'thresh_fv_buy' in oos.columns and 'thresh_fv_sell' in oos.columns:
    buy_t = oos['thresh_fv_buy'].dropna()
    sell_t = oos['thresh_fv_sell'].dropna()
    
    print(f"  Buy threshold (60th pct):")
    print(f"    Non-null: {len(buy_t)}/{len(oos)}")
    if len(buy_t) > 0:
        print(f"    Range: ${buy_t.min():.2f} to ${buy_t.max():.2f}")
        print(f"    Mean: ${buy_t.mean():.2f}")
    
    print(f"\n  Sell threshold (40th pct):")
    print(f"    Non-null: {len(sell_t)}/{len(oos)}")
    if len(sell_t) > 0:
        print(f"    Range: ${sell_t.min():.2f} to ${sell_t.max():.2f}")
        print(f"    Mean: ${sell_t.mean():.2f}")
else:
    print("  Thresholds MISSING!")

# Check signal conditions
print("\n" + "=" * 70)
print("6. SIGNAL CONDITION CHECK (Why no trades?)")
print("=" * 70)

if all(col in oos.columns for col in ['fair_value_spread', 'thresh_fv_buy', 'thresh_fv_sell']):
    # Check how many days meet each condition
    valid = oos[['fair_value_spread', 'thresh_fv_buy', 'thresh_fv_sell']].notna().all(axis=1)
    print(f"  Days with all data: {valid.sum()}/{len(oos)}")
    
    if valid.sum() > 0:
        valid_oos = oos[valid].copy()
        
        # Buy signals (spread > buy_thresh)
        buy_signals = (valid_oos['fair_value_spread'] > valid_oos['thresh_fv_buy']).sum()
        print(f"\n  Buy signals (spread > buy_thresh): {buy_signals}/{len(valid_oos)}")
        
        # Sell signals (spread < sell_thresh)
        sell_signals = (valid_oos['fair_value_spread'] < valid_oos['thresh_fv_sell']).sum()
        print(f"  Sell signals (spread < sell_thresh): {sell_signals}/{len(valid_oos)}")
        
        # Show sample comparisons
        print(f"\n  Sample days (first 5 valid):")
        sample = valid_oos[['fair_value_spread', 'thresh_fv_buy', 'thresh_fv_sell']].head()
        for idx, row in sample.iterrows():
            spread = row['fair_value_spread']
            buy_t = row['thresh_fv_buy']
            sell_t = row['thresh_fv_sell']
            signal = "BUY" if spread > buy_t else ("SELL" if spread < sell_t else "HOLD")
            print(f"    {idx}: spread=${spread:>7.2f} | buy_t=${buy_t:>7.2f} | sell_t=${sell_t:>7.2f} | {signal}")
        
        # Gap analysis
        print(f"\n  Spread vs Threshold Gap:")
        gap_to_buy = (valid_oos['thresh_fv_buy'] - valid_oos['fair_value_spread']).mean()
        gap_to_sell = (valid_oos['fair_value_spread'] - valid_oos['thresh_fv_sell']).mean()
        print(f"    Avg distance to buy:  ${gap_to_buy:>7.2f} (positive = too low to trigger)")
        print(f"    Avg distance to sell: ${gap_to_sell:>7.2f} (positive = too high to trigger)")
else:
    print("  Cannot check - missing columns!")

# Actually run S7 to see what happens
print("\n" + "=" * 70)
print("7. RUNNING S7 STRATEGY")
print("=" * 70)

if ctx.get('has_forecast'):
    try:
        result = wf.strategy_fair_value(daily, cfg)
        print(f"  Status: SUCCESS")
        print(f"  P&L: ${result['total_pnl']:,.0f}")
        print(f"  Trades: {result['n_trades']}")
        if result['n_trades'] == 0:
            print(f"\n  ⚠️  ZERO TRADES CONFIRMED")
            print(f"  Likely causes:")
            print(f"    1. Thresholds too wide (spread never crosses them)")
            print(f"    2. fair_value_spread always near zero")
            print(f"    3. Missing data in OOS window")
    except Exception as e:
        print(f"  Status: FAILED")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print("  Skipped - has_forecast=False")

print("\n" + "=" * 70)
print("DIAGNOSIS COMPLETE")
print("=" * 70)

conn.close()