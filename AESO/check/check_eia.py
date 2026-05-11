import sqlite3, json

conn = sqlite3.connect("data/sqlite/cache.db")

# Check EIA data
row = conn.execute(
    "SELECT COUNT(1), MIN(interval_ts), MAX(interval_ts) "
    "FROM raw_api WHERE source='eia_henry_hub'"
).fetchone()
print(f"EIA Henry Hub rows: {row[0]:,} | {row[1]} --> {row[2]}")

# Show a sample payload to see structure
sample = conn.execute(
    "SELECT payload FROM raw_api WHERE source='eia_henry_hub' "
    "ORDER BY fetched_at DESC LIMIT 1"
).fetchone()
if sample:
    data = json.loads(sample[0])
    print("Sample payload keys:", list(data.keys())[:5])
    # Try to find the price data
    resp = data.get("response", data)
    items = resp.get("data", []) if isinstance(resp, dict) else []
    if items:
        print("Recent prices:")
        for item in items[:5]:
            print(f"  {item}")
else:
    print("No EIA data found in raw_api")

conn.close()
