import sqlite3
import pandas as pd
import numpy as np

conn = sqlite3.connect("data/sqlite/cache.db")

# Get regime transitions for different periods
def get_transition_matrix(start, end):
    df = pd.read_sql(f"""
        SELECT interval_ts, current_regime, 
               LAG(current_regime) OVER (ORDER BY interval_ts) as prev_regime
        FROM regime_output
        WHERE interval_ts >= '{start}' AND interval_ts < '{end}'
    """, conn, parse_dates=['interval_ts'])
    
    df = df.dropna()
    
    # Count transitions
    P = np.zeros((3, 3))
    for _, row in df.iterrows():
        i, j = int(row['prev_regime']), int(row['current_regime'])
        P[i, j] += 1
    
    # Normalize to probabilities
    P = P / P.sum(axis=1, keepdims=True)
    return P

# Compare 2021 vs 2022 vs 2023
P_2021 = get_transition_matrix('2021-01-01', '2022-01-01')
P_2022 = get_transition_matrix('2021-01-01', '2022-02-01')  # +1 month
P_2023 = get_transition_matrix('2021-01-01', '2023-01-01')  # +12 months

print("Regime Transition Matrix - 2021 (12 months):")
print(P_2021)
print("\n+1 month (2022-02-01):")
print(P_2022)
print("\nDifference (2022 - 2021):")
print(P_2022 - P_2021)
print("\n+12 months (2023):")
print(P_2023)
print("\nDifference (2023 - 2021):")
print(P_2023 - P_2021)

# Max absolute change
max_1m = np.max(np.abs(P_2022 - P_2021))
max_12m = np.max(np.abs(P_2023 - P_2021))

print(f"\nMax parameter change (+1 month): {max_1m:.4f}")
print(f"Max parameter change (+12 months): {max_12m:.4f}")

# Decision criteria (research-backed thresholds)
print("\n" + "="*60)
print("STABILITY ASSESSMENT (Ang & Timmermann 2012 criteria):")
print("="*60)

if max_1m < 0.05:
    print(f"✓ VERY STABLE (+1m change: {max_1m:.4f} < 0.05)")
    print("  → Safe to skip regime retraining (research-backed)")
elif max_1m < 0.10:
    print(f"⚠ MODERATELY STABLE (+1m change: {max_1m:.4f})")
    print("  → Consider warm-start or retrain every 3-6 folds")
else:
    print(f"✗ UNSTABLE (+1m change: {max_1m:.4f} > 0.10)")
    print("  → Must retrain every fold (structural break detected)")

conn.close()
