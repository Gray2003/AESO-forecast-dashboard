"""
Quick validation test: Run Fold 31 on BOTH expanding and rolling windows
Tests the exact fold that previously failed + verifies analysis outputs

Fold 31: train to 2024-07-01, eval 2024-07-01 to 2024-08-01
Expected runtime: ~20 minutes total
"""
import sys
from pathlib import Path
import shutil

def test_fold_31_expanding():
    """Test Fold 31 with EXPANDING window (2021-01-01 to 2024-07-01)"""
    print("\n" + "="*80)
    print("TEST 1: EXPANDING WINDOW - Fold 31")
    print("="*80)
    print("Train: 2021-01-01 to 2024-07-01 (expanding from 2021)")
    print("Eval:  2024-07-01 to 2024-08-01")
    print("-"*80)
    
    # Clear previous outputs
    output_dir = Path("analysis_output")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    
    sys.path.insert(0, "backtest")
    from walk_forward_oos import retrain_fold, backtest_oos_window
    import oos_analysis
    
    # Fold 31 definition (expanding window)
    fold = {
        "train_start": "2021-01-01",  # Fixed anchor
        "train_end": "2024-07-01",
        "eval_start": "2024-07-01",
        "eval_end": "2024-08-01"
    }
    
    print("\n[1/3] Retraining models (expanding window)...")
    success = retrain_fold(fold, {}, "config/aeso_current.yaml")
    if not success:
        print("✗ Retrain FAILED")
        return False
    print("✓ Retrain completed")
    
    print("\n[2/3] Evaluating OOS strategies...")
    result = backtest_oos_window(fold, {}, "config/aeso_current.yaml")
    if not result:
        print("✗ Evaluation FAILED")
        return False
    print("✓ Evaluation completed")
    
    print("\n[3/3] Generating analysis outputs...")
    oos_analysis.OUTPUT_DIR = Path("analysis_output")
    oos_analysis.OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    oos_analysis.generate_all_analyses([result], [fold])
    
    # Check outputs
    return check_outputs("analysis_output")

def test_fold_31_rolling():
    """Test Fold 31 with ROLLING window (2023-07-01 to 2024-07-01)"""
    print("\n" + "="*80)
    print("TEST 2: ROLLING WINDOW - Fold 31")
    print("="*80)
    print("Train: 2023-07-01 to 2024-07-01 (12-month rolling)")
    print("Eval:  2024-07-01 to 2024-08-01")
    print("⚠ WARNING: Training data has ZERO class 0 (tests 2-class fix)")
    print("-"*80)
    
    # Clear previous outputs
    output_dir = Path("analysis_output_roll")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    
    sys.path.insert(0, "backtest")
    from walk_forward_oos_roll import retrain_fold, backtest_oos_window
    import oos_analysis
    
    # Fold 31 definition (rolling window)
    fold = {
        "train_start": "2023-07-01",  # 12 months before eval
        "train_end": "2024-07-01",
        "eval_start": "2024-07-01",
        "eval_end": "2024-08-01"
    }
    
    print("\n[1/3] Retraining models (rolling window)...")
    success = retrain_fold(fold, {}, "config/aeso_current.yaml")
    if not success:
        print("✗ Retrain FAILED - check for 2-class error!")
        return False
    print("✓ Retrain completed (2-class handling worked!)")
    
    print("\n[2/3] Evaluating OOS strategies...")
    result = backtest_oos_window(fold, {}, "config/aeso_current.yaml")
    if not result:
        print("✗ Evaluation FAILED")
        return False
    print("✓ Evaluation completed")
    
    print("\n[3/3] Generating analysis outputs...")
    oos_analysis.OUTPUT_DIR = Path("analysis_output_roll")
    oos_analysis.OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    oos_analysis.generate_all_analyses([result], [fold])
    
    # Check outputs
    return check_outputs("analysis_output_roll")

def check_outputs(output_dir: str) -> bool:
    """Verify all expected analysis files were created"""
    print(f"\nChecking outputs in {output_dir}...")
    
    output_path = Path(output_dir)
    expected_files = [
        'equity_curves.png',
        'drawdowns.png',
        'monthly_heatmap.png',
        'strategy_comparison.png',
        'analysis_summary.txt'
    ]
    
    all_found = True
    for filename in expected_files:
        filepath = output_path / filename
        if filepath.exists():
            size = filepath.stat().st_size
            print(f"  ✓ {filename} ({size:,} bytes)")
        else:
            print(f"  ✗ {filename} MISSING")
            all_found = False
    
    return all_found

if __name__ == "__main__":
    print("="*80)
    print("FOLD 31 COMPARATIVE TEST: EXPANDING vs ROLLING")
    print("="*80)
    print("Validates:")
    print("  1. Classifier handles 2-class scenario (rolling window)")
    print("  2. Both pipelines complete successfully")
    print("  3. Analysis outputs saved to correct directories")
    print("  4. No directory conflicts between expanding/rolling")
    print("="*80)
    
    # Test both windows
    try:
        expanding_ok = test_fold_31_expanding()
    except Exception as e:
        print(f"\n✗ Expanding test crashed: {e}")
        expanding_ok = False
    
    try:
        rolling_ok = test_fold_31_rolling()
    except Exception as e:
        print(f"\n✗ Rolling test crashed: {e}")
        rolling_ok = False
    
    # Summary
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(f"Expanding window: {'✓ PASS' if expanding_ok else '✗ FAIL'}")
    print(f"Rolling window:   {'✓ PASS' if rolling_ok else '✗ FAIL'}")
    
    if expanding_ok and rolling_ok:
        print("\n🎉 ALL TESTS PASSED!")
        print("\nNext steps:")
        print("  • Expanding: python backtest\\walk_forward_oos.py --run --folds 39")
        print("  • Rolling:   python backtest\\walk_forward_oos_roll.py --run --folds 39")
    else:
        print("\n✗ SOME TESTS FAILED - fix before running full backtests")
        sys.exit(1)