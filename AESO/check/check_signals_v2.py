import sqlite3
import pandas as pd
import sys
sys.path.insert(0, 'backtest')
import walk_forward_retail_v2 as wf
import yaml

conn = sqlite3.connect('data/sqlite/cache.db')
with open('config/aeso_current.yaml') as f:
    cfg = yaml.unsafe_load(f)

# Load and process Fold 1
df, ctx = wf.load_data(conn, start_date='2025-01-14')
daily = wf.build_daily_data(df, ctx)
daily = wf.compute_dynamic_thresholds(daily, cfg)
daily = wf.apply_risk_premium(daily, cfg)

# Filter to OOS
daily_oos = daily[(daily.index >= pd.to_datetime('2025-01-14').date()) & (daily.index < pd.to_datetime('2025-02-14').date())]

print(f'OOS window: {len(daily_oos)} days')
print(f'\n_adj columns check:')
for col in ['flat_forward_adj', 'peak_forward_adj', 'offpeak_forward_adj', 'spread_forward_adj']:
    if col in daily_oos.columns:
        print(f'  ? {col}: {daily_oos[col].notna().sum()}/{len(daily_oos)} non-null')
        print(f'    Range: [{daily_oos[col].min():.2f}, {daily_oos[col].max():.2f}]')
    else:
        print(f'  ? {col}: MISSING')

print(f'\nSignal columns:')
for col in ['signal_max_prob', 'signal_fc_p50']:
    if col in daily_oos.columns:
        print(f'  {col}: {daily_oos[col].notna().sum()}/{len(daily_oos)} non-null')

# Try to manually generate flat signal
print(f'\n=== MANUAL SIGNAL TEST ===')
from walk_forward_retail_v2 import _signal_flat_directional
trades = _signal_flat_directional(daily_oos, cfg)
for t in trades:
    print(t)

print(f'\nTotal signals generated: {len(trades)}')

if len(trades) == 0:
    print('\nNO TRADES - Checking why:')
    print(f'  signal_max_prob > threshold?')
    thresh = float(cfg.get('flat_spike_prob_threshold', 0.3))
    above_thresh = (daily_oos['signal_max_prob'] > thresh).sum()
    print(f'    Days with prob > {thresh}: {above_thresh}/{len(daily_oos)}')
    print(f'    Max prob: {daily_oos["signal_max_prob"].max():.3f}')

conn.close()
