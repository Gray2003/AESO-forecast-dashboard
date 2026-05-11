"""
Check regime model output against actual features data.
Helps determine if the regime assignments are justified.
"""
import sqlite3
import pandas as pd
import numpy as np

conn = sqlite3.connect("data/sqlite/cache.db")

print("=" * 60)
print("ACTUAL DATA (features table)")
print("=" * 60)
df = pd.read_sql(
    "SELECT interval_ts, pool_price, is_spike, spike_threshold FROM features "
    "ORDER BY interval_ts",
    conn, index_col="interval_ts", parse_dates=["interval_ts"]
)
print(f"Total hours:        {len(df):,}")
print(f"Date range:         {df.index.min().date()} --> {df.index.max().date()}")
print(f"Mean pool price:    ${df['pool_price'].mean():.2f}/MWh")
print(f"Median pool price:  ${df['pool_price'].median():.2f}/MWh")
print(f"Spike hours (>p98): {df['is_spike'].sum():,} ({df['is_spike'].mean()*100:.1f}%)")
print(f"Hours > $100/MWh:   {(df['pool_price']>100).sum():,} ({(df['pool_price']>100).mean()*100:.1f}%)")
print(f"Hours > $200/MWh:   {(df['pool_price']>200).sum():,} ({(df['pool_price']>200).mean()*100:.1f}%)")
print(f"Hours > $500/MWh:   {(df['pool_price']>500).sum():,} ({(df['pool_price']>500).mean()*100:.1f}%)")
print(f"Spike threshold:    ${df['spike_threshold'].mean():.2f}/MWh (rolling 98th pct avg)")

print()
print("=" * 60)
print("REGIME MODEL OUTPUT")
print("=" * 60)
reg = pd.read_sql(
    "SELECT interval_ts, current_regime FROM regime_output ORDER BY interval_ts",
    conn, index_col="interval_ts", parse_dates=["interval_ts"]
)
print(f"Regime rows:        {len(reg):,}")
print(f"Date range:         {reg.index.min().date()} --> {reg.index.max().date()}")
print()
for r in sorted(reg['current_regime'].unique()):
    n = (reg['current_regime'] == r).sum()
    print(f"  Regime {r}: {n:,} hours ({n/len(reg)*100:.1f}%)")

print()
print("=" * 60)
print("REGIME vs ACTUAL PRICE (cross-validation)")
print("=" * 60)
joined = df[['pool_price', 'is_spike']].join(reg['current_regime'], how='inner')
print(f"Joined rows: {len(joined):,}")
print()
for r in sorted(joined['current_regime'].unique()):
    mask = joined['current_regime'] == r
    sub  = joined.loc[mask, 'pool_price']
    spk  = joined.loc[mask, 'is_spike'].mean() * 100
    print(f"Regime {r} ({mask.sum():,} hrs):")
    print(f"  Mean price:   ${sub.mean():.2f}/MWh")
    print(f"  Median price: ${sub.median():.2f}/MWh")
    print(f"  P95 price:    ${sub.quantile(0.95):.2f}/MWh")
    print(f"  Spike rate:   {spk:.1f}% of hours")
    print(f"  >$100/MWh:    {(sub>100).mean()*100:.1f}%")
    print()

print("=" * 60)
print("REGIME PERSISTENCE (consecutive runs)")
print("=" * 60)
reg_sorted = reg.sort_index()
runs = (reg_sorted['current_regime'] != reg_sorted['current_regime'].shift()).cumsum()
run_lengths = reg_sorted.groupby(runs)['current_regime'].agg(['first', 'count'])
for r in sorted(reg['current_regime'].unique()):
    lengths = run_lengths[run_lengths['first'] == r]['count']
    if len(lengths) > 0:
        print(f"Regime {r}: {len(lengths)} episodes | "
              f"mean={lengths.mean():.1f}h | "
              f"median={lengths.median():.0f}h | "
              f"max={lengths.max()}h")

conn.close()
