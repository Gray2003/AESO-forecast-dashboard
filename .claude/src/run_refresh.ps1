# run_refresh.ps1 — Run the AESO hourly pipeline refresh
# Runs one full cycle (daily rebuild if needed, then hourly fast path).
# Omit --once to loop forever.

param(
    [switch]$Once,
    [int]$Interval = 3600
)

$root = "C:\Users\User\Downloads\Power Project (self)\power_trading"
$python = "$root\venv\Scripts\python.exe"

Set-Location "$root\AESO"

if ($Once) {
    & $python refresh_live.py --once
} else {
    & $python refresh_live.py --interval $Interval
}
