# start_dashboard.ps1 — Start the AESO live dashboard
# Run from anywhere; navigates to correct directory automatically.

$root = "C:\Users\User\Downloads\Power Project (self)\power_trading"
$dashboard = "$root\AESO\dashboard"

Write-Host "Starting AESO dashboard..." -ForegroundColor Cyan
Write-Host "  Dashboard: http://localhost:5173" -ForegroundColor Green
Write-Host "  Press Ctrl+C to stop" -ForegroundColor Yellow

Set-Location $dashboard
npm run dev
