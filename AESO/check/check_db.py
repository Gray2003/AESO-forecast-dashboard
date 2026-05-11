import sqlite3

conn = sqlite3.connect("data/sqlite/cache.db")
tables = conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
).fetchall()

for (t,) in tables:
    try:
        n  = conn.execute(f"SELECT COUNT(*) FROM [{t}]").fetchone()[0]
        try:
            mn = conn.execute(f"SELECT MIN(interval_ts) FROM [{t}]").fetchone()[0]
            mx = conn.execute(f"SELECT MAX(interval_ts) FROM [{t}]").fetchone()[0]
            print(f"{t:35s} {n:>10,} rows | {mn} --> {mx}")
        except:
            print(f"{t:35s} {n:>10,} rows | (no interval_ts column)")
    except Exception as e:
        print(f"{t:35s} ERROR: {e}")

conn.close()
