"""
Diagnostic: Check why OOS strategies produced $0 P&L

Run this after OOS completes to diagnose the issue.
"""
import sqlite3
import pandas as pd
import sys
sys.path.insert(0, 'backtest')
import walk_forward_retail_v2 as wf

DB_PATH = "data/sqlite/cache.db"

def diagnose():
    conn = sqlite3.connect(DB_PATH)
    
    # Load OOS window from Fold 1
    print("=" * 60)
    print("DIAGNOSING FOLD 1 (2025-01-14 to 2025-02-14)")
    print("=" * 60)
    
    # Check if data exists
    df, ctx = wf.load_data(conn, start_date="2025-01-14")
    print(f"\n✓ Loaded {len(df)} hourly rows")
    print(f"  Date range: {df.index.min()} to {df.index.max()}")
    print(f"  Context: {ctx}")
    
    # Build daily
    daily = wf.build_daily_data(df, ctx)
    print(f"\n✓ Built {len(daily)} daily rows")
    print(f"  Columns: {daily.columns.tolist()}")
    
    # Filter to OOS window
    daily_oos = daily[(daily.index >= "2025-01-14") & (daily.index < "2025-02-14")]
    print(f"\n✓ OOS window: {len(daily_oos)} trading days")
    
    # Check signal generation
    print("\n" + "=" * 60)
    print("SIGNAL DIAGNOSTICS")
    print("=" * 60)
    
    # Check if required columns exist
    required = ['flat_price', 'peak_price', 'offpeak_price', 'ensemble_spike_prob']
    for col in required:
        if col in daily_oos.columns:
            print(f"✓ {col}: exists")
            print(f"    Sample: {daily_oos[col].head(3).tolist()}")
        else:
            print(f"✗ {col}: MISSING")
    
    # Try running a strategy manually
    print("\n" + "=" * 60)
    print("TESTING STRATEGY_FLAT_DIRECTIONAL")
    print("=" * 60)
    
    try:
        import yaml
        with open("config/aeso_current.yaml") as f:
            cfg = yaml.unsafe_load(f)
        
        result = wf.strategy_flat_directional(daily_oos, cfg)
        print(f"\n✓ Strategy executed")
        print(f"  Result keys: {result.keys()}")
        print(f"  Total P&L: ${result.get('total_pnl', 0):,.2f}")
        print(f"  Trades: {result.get('n_trades', 0)}")
        print(f"  Wins: {result.get('n_wins', 0)}")
        
        if result.get('n_trades', 0) == 0:
            print("\n✗ NO TRADES GENERATED")
            print("  Checking signals...")
            
            # Check if pnl_series exists
            if 'pnl_series' in result:
                print(f"  pnl_series length: {len(result['pnl_series'])}")
                print(f"  pnl_series sum: {result['pnl_series'].sum()}")
            
    except Exception as e:
        print(f"\n✗ Strategy failed: {e}")
        import traceback
        traceback.print_exc()
    
    conn.close()

if __name__ == "__main__":
    diagnose()
