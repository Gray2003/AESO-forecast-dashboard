import sqlite3, pickle
from pathlib import Path
from datetime import datetime

db = Path('data/sqlite/cache.db')
conn = sqlite3.connect(str(db))

# Check features_st range
row = conn.execute('SELECT COUNT(*), MIN(interval_ts), MAX(interval_ts) FROM features_st').fetchone()
print(f'features_st: {row[0]:,} rows  {row[1]} to {row[2]}')

# Check forecast_st_output
rows = conn.execute('SELECT interval_ts, horizon_h, p10, p50, p90, predicted_at FROM forecast_st_output ORDER BY predicted_at DESC LIMIT 6').fetchall()
print('Latest forecast_st_output rows:')
for r in rows:
    print(f'  base={r[0]}  h={r[1]}  P10={r[2]:.1f}  P50={r[3]:.1f}  P90={r[4]:.1f}  pred_at={r[5]}')

# Check model pickle mtime + bias terms
pkl = Path('ST_Forecast/models/saved/st_forecast_models.pkl')
if pkl.exists():
    mtime = datetime.fromtimestamp(pkl.stat().st_mtime)
    print(f'\nModel pickle modified: {mtime}')
    bundle = pickle.load(open(pkl, 'rb'))
    print(f'  bias_terms: {bundle.get("bias_terms")}')
    print(f'  naive_blend_weight: {bundle.get("naive_blend_weight")}')
    print(f'  feature_cols count: {len(bundle.get("feature_cols", []))}')
else:
    print('Model pickle not found')

conn.close()
