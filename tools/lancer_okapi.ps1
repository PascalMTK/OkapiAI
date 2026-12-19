# Lance OkapiAI : les deux voix (lingala, tshiluba) puis le site, et ouvre la page.
#   powershell -ExecutionPolicy Bypass -File tools\lancer_okapi.ps1 [-Port 8010] [-Redemarrer] [-SansNavigateur]
# Ce qui tourne déjà est laissé tel quel ; -Redemarrer relance les serveurs d'OkapiAI (et eux seuls).
# Autre environnement pour les voix : variable OKAPI_VOIX_PYTHON.
param([int]$Port = 8010, [switch]$Redemarrer, [switch]$SansNavigateur)

$root = Split-Path -Parent $PSScriptRoot
$logs = Join-Path $root "backend\models\logs-serveurs"
New-Item -ItemType Directory -Force $logs | Out-Null
$voicePy = if ($env:OKAPI_VOIX_PYTHON) { $env:OKAPI_VOIX_PYTHON } else { "D:\okapi-venv-tts\Scripts\python.exe" }
if (-not $env:TTS_HOME -and (Test-Path "D:\tts-models")) { $env:TTS_HOME = "D:/tts-models" }
$env:PYTHONIOENCODING = "utf-8"
$env:OKAPI_TTS_LN_URL = "http://127.0.0.1:8100"
$env:OKAPI_TTS_LUA_URL = "http://127.0.0.1:8101"

$servers = @(
    @{ Nom = "Voix lingala";  Port = 8100; Exe = $voicePy; Args = "tools/voice_server.py --speaker florent --port 8100"; Dir = $root; Log = "voix_ln"; Url = "/health"; Motif = "voice_server.py" },
    @{ Nom = "Voix tshiluba"; Port = 8101; Exe = $voicePy; Args = "tools/voice_server.py --speaker tshiluba --port 8101 --noise 0.33 --noise-dp 0"; Dir = $root; Log = "voix_lua"; Url = "/health"; Motif = "voice_server.py" },
    @{ Nom = "Site";          Port = $Port; Exe = "python"; Args = "-m uvicorn app.main:app --host 0.0.0.0 --port $Port"; Dir = (Join-Path $root "backend"); Log = "backend"; Url = "/"; Motif = "uvicorn app.main:app" }
)

function Get-PortOwner([int]$p) {
    $c = Get-NetTCPConnection -State Listen -LocalPort $p -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { Get-CimInstance Win32_Process -Filter "ProcessId=$($c.OwningProcess)" }
}

$failed = $false
$waiting = @()
foreach ($s in $servers) {
    $owner = Get-PortOwner $s.Port
    $ours = $owner -and $owner.CommandLine -like "*$($s.Motif)*"
    if ($owner -and -not $ours) {
        Write-Host "$($s.Nom) : le port $($s.Port) est pris par un autre programme ($($owner.Name)), laissé en place." -ForegroundColor Yellow
        $failed = $true; continue
    }
    if ($ours -and $Redemarrer) { Stop-Process -Id $owner.ProcessId -Force; Start-Sleep 2; $ours = $false }
    if ($ours) { Write-Host "$($s.Nom) : déjà lancé (port $($s.Port))"; continue }
    if ($s.Exe -ne "python" -and -not (Test-Path $s.Exe)) {
        Write-Host "$($s.Nom) : $($s.Exe) introuvable, la voix de secours du site sera utilisée." -ForegroundColor Yellow
        continue
    }
    $log = Join-Path $logs $s.Log
    Start-Process $s.Exe $s.Args -WorkingDirectory $s.Dir -WindowStyle Hidden -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err.log"
    Write-Host "$($s.Nom) : démarrage (port $($s.Port))..."
    $waiting += $s
}

foreach ($s in $waiting) {
    $ok = $false
    for ($i = 0; $i -lt 60 -and -not $ok; $i++) {
        try { $ok = (Invoke-WebRequest "http://127.0.0.1:$($s.Port)$($s.Url)" -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200 } catch { Start-Sleep 3 }
    }
    if ($ok) { Write-Host "$($s.Nom) : prêt" -ForegroundColor Green }
    else { $failed = $true; Write-Host "$($s.Nom) : ne répond pas, voir $logs\$($s.Log).err.log" -ForegroundColor Red }
}

Write-Host "OkapiAI : http://127.0.0.1:$Port"
if (-not $SansNavigateur -and -not $failed) { Start-Process "http://127.0.0.1:$Port" }
if ($failed) { exit 1 }
