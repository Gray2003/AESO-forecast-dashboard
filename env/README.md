# Environment Setup

Shared environment for all markets (AESO, PJM, NYISO, ERCOT).
All commands run from the project root (`power_trading/`).

## Requirements
- Python 3.11.x (exact — do NOT use 3.12+; tigramite 5.2 has compatibility constraints)
- Julia 1.10 (LTS) — for AESO/PJM regime and GARCH models only
- SQLite 3.x (system)

## Python Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If Activate.ps1 is blocked by execution policy (one-time fix):
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## Julia Setup

```powershell
julia --project=env/ -e 'using Pkg; Pkg.instantiate()'
```

## Verification

```powershell
python --version                    # Expect: Python 3.11.x
python -c "from tigramite.pcmci import RPCMCI; print('OK')"
python -c "from apscheduler.schedulers.background import BackgroundScheduler; print('OK')"
python -c "import shap; e = shap.TreeExplainer; print('OK')"
julia --project=env/ -e 'using ARCHModels, MarSwitching, SQLite; println("OK")'
julia --project=env/ -e 'using ARCHModels; m = GARCH{1,1}; println("OK")'
```

## Critical Notes
- ARCHModels.jl provides standard GARCH(1,1) ONLY. Realised GARCH is NOT available (GitHub issue #53).
- apscheduler must be >= 3.10. Version 1.x lacks BackgroundScheduler and will silently break paper_trader.py.
- The schedule library is NOT used — it blocks the main thread.
