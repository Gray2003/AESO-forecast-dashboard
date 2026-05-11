import sqlite3
import pandas as pd
import sys
sys.path.insert(0, 'backtest')
import walk_forward_retail_v2 as wf
import yaml

conn = sqlite3.connect('data/sqlite/cache.db')
with open('config/aeso_current.yaml') as f:
    cfg = yaml.unsafe_load(f)

eval_start = '2023-01-01'

# Test 1: Load WITH history (120 days)
print("=" * 60)
print("TEST 1: Loading WITH 120-day history")
print("=" * 60)
history_start = (pd.to_datetime(eval_start) - pd.Timedelta(days=120)).strftime('%Y-%m-%d')
print(f'history_start: {history_start}')
print(f'eval_start: {eval_start}')

df, ctx = wf.load_data(conn, start_date=history_start)
print(f'\nLoaded {len(df)} hourly rows')
print(f'Date range: {df.index.min()} to {df.index.max()}')

daily = wf.build_daily_data(df, ctx)
print(f'Built {len(daily)} daily rows')

daily = wf.compute_dynamic_thresholds(daily, cfg)
daily = wf.apply_risk_premium(daily, cfg)

# Filter to OOS
eval_start_dt = pd.to_datetime(eval_start).date()
eval_end_dt = (pd.to_datetime(eval_start) + pd.Timedelta(days=31)).date()
daily_oos = daily[(daily.index >= eval_start_dt) & (daily.index < eval_end_dt)]

print(f'\nOOS window: {len(daily_oos)} days')
print(f'\nThreshold column check:')
for col in ['thresh_prob_buy_mid', 'thresh_prob_sell']:
    if col in daily_oos.columns:
        non_null = daily_oos[col].notna().sum()
        print(f'  {col}: {non_null}/{len(daily_oos)} non-null')
        if non_null > 0:
            print(f'    Sample values: {daily_oos[col].head(5).tolist()}')
    else:
        print(f'  {col}: MISSING')

# Test signal generation
print(f'\n' + '=' * 60)
print('SIGNAL GENERATION TEST')
print('=' * 60)
from walk_forward_retail_v2 import _signal_flat_directional
trades = _signal_flat_directional(daily_oos, cfg)
print(f'Trades generated: {len(trades)}')
if len(trades) > 0:
    print(f'Sample trade: {trades[0]}')
else:
    print('\nWHY NO TRADES?')
    print(f'  Max signal_max_prob: {daily_oos["signal_max_prob"].max():.3f}')
    if 'thresh_prob_buy_mid' in daily_oos.columns:
        print(f'  Min thresh_prob_buy_mid: {daily_oos["thresh_prob_buy_mid"].min():.3f}')
        prob_above = (daily_oos['signal_max_prob'] > daily_oos['thresh_prob_buy_mid']).sum()
        print(f'  Days where prob > buy_threshold: {prob_above}/{len(daily_oos)}')

conn.close()
