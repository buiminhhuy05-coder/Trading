param(
    [int]$Interval = 60,
    [double]$Balance = 5000,
    [string]$Source = "TV_FX_IDC",
    [string]$Strategy = "ML_SIGNAL",
    [switch]$NoTelegram
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

$EnvFile = Join-Path $RootDir ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $key = $parts[0].Trim()
            $val = $parts[1].Trim().Trim('"').Trim("'")
            if ($key) {
                [System.Environment]::SetEnvironmentVariable($key, $val, "Process")
            }
        }
    }
    Write-Host "[OK] Loaded environment variables from .env"
}

$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Khong tim thay $PythonExe. Hay cai .venv truoc."
}

$env:GOLD_ENABLE_BACKGROUND_WORKER = "1"
Write-Host "Starting XAUUSD Dashboard + Embedded Forward Worker..."
Write-Host "  URL      : http://127.0.0.1:8001"
Write-Host "  Ledger   : data/journal/paper_sim.jsonl"
Write-Host "  Interval : $Interval s | Balance: `$$Balance | Strategy: $Strategy | Source: $Source"
if ($env:TELEGRAM_BOT_TOKEN -and $env:TELEGRAM_CHAT_ID -and -not $NoTelegram) {
    Write-Host "  Telegram : CONFIGURED"
} else {
    Write-Host "  Telegram : OFF (set TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID in .env to enable)"
}

$CmdArgs = @(
    "dashboard_server.py",
    "--with-worker",
    "--interval", "$Interval",
    "--balance", "$Balance",
    "--source", "$Source",
    "--strategy", "$Strategy"
)
if ($NoTelegram) {
    $CmdArgs += "--no-telegram"
}

& $PythonExe @CmdArgs
