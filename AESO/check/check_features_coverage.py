"""
Diagnostic: Check features table column coverage and data quality
"""
import sqlite3
from pathlib import Path

DB_PATH = Path("data/sqlite/cache.db")

def main():
    conn = sqlite3.connect(str(DB_PATH))
    
    # Get all columns
    columns = [row[1] for row in conn.execute("PRAGMA table_info(features)").fetchall()]
    
    # Get total rows
    total_rows = conn.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    
    print(f"\n{'='*80}")
    print(f"FEATURES TABLE COVERAGE")
    print(f"{'='*80}")
    print(f"Total rows: {total_rows:,}\n")
    print(f"{'Column':<35} {'Non-Null':<12} {'Coverage':<10} {'Sample Values'}")
    print(f"{'-'*35} {'-'*12} {'-'*10} {'-'*30}")
    
    for col in sorted(columns):
        # Count non-null values
        non_null = conn.execute(f"SELECT COUNT({col}) FROM features WHERE {col} IS NOT NULL").fetchone()[0]
        coverage = (non_null / total_rows * 100) if total_rows > 0 else 0
        
        # Get 3 sample non-null values
        samples = conn.execute(
            f"SELECT {col} FROM features WHERE {col} IS NOT NULL LIMIT 3"
        ).fetchall()
        sample_str = ", ".join([f"{s[0]:.2f}" if isinstance(s[0], (int, float)) else str(s[0])[:20] 
                               for s in samples[:3]])
        
        # Flag if coverage is poor
        flag = "⚠" if coverage < 50 else "✓" if coverage > 95 else " "
        
        print(f"{flag} {col:<33} {non_null:>10,}  {coverage:>6.1f}%   {sample_str}")
    
    # Summary
    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    
    poor_coverage = []
    for col in columns:
        non_null = conn.execute(f"SELECT COUNT({col}) FROM features WHERE {col} IS NOT NULL").fetchone()[0]
        coverage = (non_null / total_rows * 100) if total_rows > 0 else 0
        if coverage < 50 and col not in ['interval_ts', 'available_at']:
            poor_coverage.append((col, coverage))
    
    if poor_coverage:
        print(f"\n⚠ Features with <50% coverage:")
        for col, cov in sorted(poor_coverage, key=lambda x: x[1]):
            print(f"  - {col}: {cov:.1f}%")
    else:
        print(f"\n✓ All features have >50% coverage")
    
    # Check critical features for price_forecast.py
    critical = [
        'cutplane_flow_mw',
        'supply_cushion', 'pool_price', 'next_day_flat_price',
        'current_regime', 'cond_vol', 'rv_vol_forecast', 'spike_prob'
    ]
    
    print(f"\n{'='*80}")
    print(f"CRITICAL FEATURES FOR PRICE FORECAST MODEL")
    print(f"{'='*80}")
    
    for col in critical:
        if col in columns:
            non_null = conn.execute(f"SELECT COUNT({col}) FROM features WHERE {col} IS NOT NULL").fetchone()[0]
            coverage = (non_null / total_rows * 100) if total_rows > 0 else 0
            flag = "✓" if coverage > 80 else "⚠" if coverage > 50 else "✗"
            print(f"{flag} {col:<35} {coverage:>6.1f}%")
        else:
            print(f"✗ {col:<35} NOT IN TABLE")
    
    conn.close()

if __name__ == "__main__":
    main()
