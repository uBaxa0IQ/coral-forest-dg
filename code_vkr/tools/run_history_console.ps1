param([string]$RunId = 'history_recipes_v1')

$ErrorActionPreference = 'Stop'
$VkrWorkspace = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$VkrPython = Join-Path $VkrWorkspace '.venv\Scripts\python.exe'
$VkrTool = Join-Path $VkrWorkspace 'tools\run_history_recipes.py'
$VkrRun = Join-Path $VkrWorkspace ('runs\' + $RunId)
if ($RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run ID' }
$Host.UI.RawUI.WindowTitle = 'VKR | History recipes | ' + $RunId
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
New-Item -ItemType Directory -Path (Join-Path $VkrWorkspace 'runs') -Force | Out-Null
Write-Host 'BDG2: HEEW-style 76 features + residual; BuildingsBench-style 168 lags.' -ForegroundColor Cyan
Write-Host '12 held-out sites; 24 fits; no large parameter search. Test: fixed sampled hours.'
# The tool creates the immutable run directory; log lives alongside, not inside it.
$VkrLog = Join-Path $VkrWorkspace ('runs\' + $RunId + '.console.log')
& $VkrPython -u $VkrTool --workspace $VkrWorkspace --run-id $RunId 2>&1 | Tee-Object -FilePath $VkrLog -Append
if ($LASTEXITCODE -ne 0) { throw "Run failed: $LASTEXITCODE. See $VkrLog" }
Write-Host 'COMPLETE. Results are in vkr/results. This window stays open.' -ForegroundColor Green
