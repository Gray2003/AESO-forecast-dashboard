# Skill: Refactor

Safe refactoring patterns for this codebase.

## Before Refactoring

1. Identify all callers using `.claude/docs/dependencies.md`
2. Check if the file is imported by OOS analysis scripts — changes there affect 36-fold results
3. Confirm the DB schema is not changing (schema changes require migration, not just refactor)

## Safe Patterns

**Extracting a helper function** — safe anywhere. Keep the public function signature identical.

**Renaming a local variable** — safe. Never rename DB column names or config YAML keys without updating all readers.

**Splitting a large function** — safe if the split functions are private (`_prefix`). Public functions keep their signatures.

**Adding an optional parameter with a default** — safe. Existing callers unaffected.

## Risky Patterns — Verify Before Doing

**Changing `build_features.py` feature columns** — any column rename or removal breaks:
- All model training scripts (they select by column name)
- `build_features_rt.py` (joins on `features` table columns)
- The dashboard `query.py` `build_history()` column list

**Changing `features_st` schema** — breaks the saved model pickle (feature_cols list stored in pickle).
After schema change: retrain with `--train`, then `--predict`.

**Changing `forecast_st_output` schema** — breaks `query.py` `build_forecast()`.

**Moving a script to a different directory** — update all import paths in the cross-file import map (`.claude/docs/dependencies.md`).

## Never Refactor

- `oos_analysis.py` — shared by both AESO and PJM backtest runners; any change affects both
- Walk-forward fold logic in `walk_forward_oos.py` — OOS integrity depends on exact split points
- FIX-4 lookahead check in `features.py` — safety critical
- FIX-9 regime label alignment in `walk_forward_retail_v2.py` — affects all 36 fold results
