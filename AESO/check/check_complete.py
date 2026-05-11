import sqlite3
import pandas as pd
import sys
sys.path.insert(0, 'backtest')
import walk_forward_retail_v2 as wf
import yaml

conn = sqlite3.connect('data/sqlite/cache.db')
with open('config/aeso_current.yaml') as f:
    cfg = yaml.unsafe_load(f)

print(f'Config check:')
print(f'  ngx_mw: {cfg.get("ngx_mw", "MISSING")}')

# Load Fold 1
df, ctx = wf.load_data(conn, start_date='2025-01-14')
daily = wf.build_daily_data(df, ctx)
daily = wf.compute_dynamic_thresholds(daily, cfg)

# Filter to OOS
daily_oos = daily[(daily.index >= pd.to_datetime('2025-01-14').date()) & (daily.index < pd.to_datetime('2025-02-14').date())]

print(f'\nOOS window: {len(daily_oos)} days')
print(f'\nThreshold columns:')
for col in ['thresh_prob_buy_mid', 'thresh_prob_sell', 'signal_max_prob', 'signal_regime']:
    if col in daily_oos.columns:
        non_null = daily_oos[col].notna().sum()
        print(f'  {col}: {non_null}/{len(daily_oos)} non-null')
        if non_null > 0:
            print(f'    Range: [{daily_oos[col].min():.3f}, {daily_oos[col].max():.3f}]')
    else:
        print(f'  {col}: MISSING')

conn.close()
