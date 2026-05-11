import sqlite3, json
conn = sqlite3.connect("data/sqlite/cache.db")

print("=== features table (last 10 rows) ===")
rows = conn.execute("SELECT interval_ts, pool_price FROM features ORDER BY interval_ts DESC LIMIT 10").fetchall()
for r in rows:
    print(r)

print()
print("=== pool_price_hist (May 7-8) ===")
rows = conn.execute(
    "SELECT interval_ts, payload FROM raw_api WHERE source='pool_price_hist' "
    "AND interval_ts >= '2026-05-07 17:00' ORDER BY interval_ts"
).fetchall()
for ts, ps in rows:
    d = json.loads(ps)
    print(ts, "| pool_price:", d.get("pool_price"),
          "| forecast:", d.get("forecast_pool_price"),
          "| begin:", d.get("begin_datetime_mpt"))

print()
print("=== pool_price blob (latest, last 14 records) ===")
row = conn.execute(
    "SELECT interval_ts, payload FROM raw_api WHERE source='pool_price' "
    "ORDER BY interval_ts DESC LIMIT 1"
).fetchone()
if row:
    ts, ps = row
    d = json.loads(ps)
    raw = d.get("return", d)
    records = raw.get("Pool Price Report", []) if isinstance(raw, dict) else []
    print(f"Blob ts: {ts}, record count: {len(records)}")
    for rec in records[-14:]:
        print(" ", rec.get("begin_datetime_mpt"),
              "| pool_price:", rec.get("pool_price"),
              "| forecast:", rec.get("forecast_pool_price"))

conn.close()
