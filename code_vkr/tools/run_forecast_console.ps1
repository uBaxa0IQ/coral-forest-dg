param([string]$RunId = 'forecast_1h_budget_v2')

$ErrorActionPreference = 'Continue'
$VkrWorkspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$VkrRun = Join-Path $VkrWorkspace ('runs\' + $RunId)
$VkrRuntime = Join-Path $VkrRun 'runtime\tools\run_forecast_study.py'
$VkrPython = Join-Path $VkrWorkspace '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VkrRuntime)) { throw "Frozen run is missing: $VkrRuntime" }
$VkrStatusPath = Join-Path (Split-Path $VkrWorkspace -Parent) ('vkr\results\' + $RunId + '\status.json')
if (Test-Path -LiteralPath $VkrStatusPath) {
    $VkrPreviousState = Get-Content -LiteralPath $VkrStatusPath -Raw | ConvertFrom-Json
    if ($VkrPreviousState.state -eq 'cancelled_by_user') { throw 'This run was cancelled by the user. Choose the agreed replacement run.' }
}
$Host.UI.RawUI.WindowTitle = 'VKR | BDG2 | ' + $RunId
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding
Set-Location -LiteralPath $VkrWorkspace
Write-Host 'BDG2: one-hour forecast, no past energy readings. Nested site/time CV.' -ForegroundColor Cyan
$VkrRunConfig = Get-Content -LiteralPath (Join-Path $VkrRun 'config.json') -Raw | ConvertFrom-Json
if ($null -ne $VkrRunConfig.budget) {
    Write-Host ('TRAINING CAPS: CV=' + $VkrRunConfig.budget.max_search_training_rows + ' rows; FINAL=' + $VkrRunConfig.budget.max_final_training_rows + ' rows. Full external evaluation.') -ForegroundColor Cyan
}
Write-Host 'This is a long run. Completed fits are saved automatically. Ctrl+C interrupts it.'
Write-Host ('Log: ' + (Join-Path $VkrRun 'console.log'))
& $VkrPython -u $VkrRuntime --workspace $VkrWorkspace --run-id $RunId 2>&1 | Tee-Object -FilePath (Join-Path $VkrRun 'console.log') -Append
$VkrExit = $LASTEXITCODE
if ($VkrExit -eq 0) {
    Write-Host 'COMPLETE. You can return to the chat; this window stays open.' -ForegroundColor Green
} else {
    Write-Host ("Stopped with exit code $VkrExit. See status.json and the log. Completed fits are preserved.") -ForegroundColor Yellow
}
