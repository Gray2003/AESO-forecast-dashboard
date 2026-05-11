import sys
import sqlite3
import pandas as pd

# Test 1: What arguments are being passed
print("=== TEST 1: Command line args ===")
print(f"sys.argv: {sys.argv}")

# Simulate what classifier.py receives
start_date = "2021-01-01"
end_date = "2022-01-01"

conn = sqlite3.connect('data/sqlite/cache.db')

# Test 2: Direct SQL (no pandas)
print("\n=== TEST 2: Raw SQL queries ===")
query1 = f"SELECT COUNT(*) FROM features WHERE interval_ts >= '{start_date}' AND interval_ts < '{end_date}'"
print(f"Query 1: {query1}")
result1 = conn.execute(query1).fetchone()[0]
print(f"Result: {result1} rows")

query2 = f"SELECT COUNT(*) FROM features WHERE interval_ts >= '{start_date}' AND DATE(interval_ts) < DATE('{end_date}')"
print(f"Query 2: {query2}")
result2 = conn.execute(query2).fetchone()[0]
print(f"Result: {result2} rows")

# Test 3: Pandas with parse_dates
print("\n=== TEST 3: Pandas with parse_dates ===")
where = f"interval_ts >= '{start_date}' AND interval_ts < '{end_date}'"
query3 = f"SELECT * FROM features WHERE {where} ORDER BY interval_ts"
print(f"Query: {query3}")
df = pd.read_sql(query3, conn, index_col='interval_ts', parse_dates=['interval_ts'])
print(f"Result: {len(df)} rows")

# Test 4: What load_features actually does
print("\n=== TEST 4: Exact load_features logic ===")
where_clause = f"interval_ts >= '{start_date}'"
if end_date:
    where_clause += f" AND interval_ts < '{end_date}'"
query4 = f"SELECT * FROM features WHERE {where_clause} ORDER BY interval_ts"
print(f"Query: {query4}")
df2 = pd.read_sql(query4, conn, index_col='interval_ts', parse_dates=['interval_ts'])
print(f"Result: {len(df2)} rows")

conn.close()
