<#
    Claude-Skyfall web installer (bootstrap).

    One line, in PowerShell:
        irm https://raw.githubusercontent.com/piyush-v-patil/claude-skyfall/main/get.ps1 | iex

    With installer options (same switches as install.ps1):
        & ([scriptblock]::Create((irm https://raw.githubusercontent.com/piyush-v-patil/claude-skyfall/main/get.ps1))) -Cpu -Yes

    Downloads the latest Claude-Skyfall into %LOCALAPPDATA%\Programs\Claude-Skyfall
    (override with $env:SKYFALL_HOME), keeps an existing .venv and logs, then runs
    install.ps1 there. Running it again updates an existing install.
#>

# This file is run through Invoke-Expression, so it must never call `exit`
# (that would close the user's PowerShell window): errors are thrown instead.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$skyRepo = 'piyush-v-patil/claude-skyfall'
$skyBranch = 'main'
$skyZipUrl = "https://github.com/$skyRepo/archive/refs/heads/$skyBranch.zip"
$skyInstallArgs = @($args)

if ($env:OS -ne 'Windows_NT') { throw 'Claude-Skyfall only runs on Windows.' }

# Windows PowerShell 5.1 may default to TLS 1.0, which GitHub refuses.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

if ($env:SKYFALL_HOME) {
    $skyHome = $env:SKYFALL_HOME
} else {
    $skyHome = Join-Path $env:LOCALAPPDATA 'Programs\Claude-Skyfall'
}

Write-Host ''
Write-Host '   (o)  Claude-Skyfall web installer' -ForegroundColor DarkYellow
Write-Host "   installing to $skyHome" -ForegroundColor Gray
Write-Host ''

if (Test-Path (Join-Path $skyHome '.git')) {
    Write-Host '   Existing git checkout found - updating with git pull.' -ForegroundColor Cyan
    git -C $skyHome pull --ff-only
    if ($LASTEXITCODE -ne 0) { throw "git pull failed in $skyHome - resolve it, then run this again." }
} else {
    # Pin the exact commit, so the tray's "Check for updates" knows what is installed.
    $skySha = $null
    try {
        $skyApi = @{
            Uri             = "https://api.github.com/repos/$skyRepo/commits/$skyBranch"
            Headers         = @{ Accept = 'application/vnd.github.sha' }
            UseBasicParsing = $true
        }
        $skySha = (Invoke-RestMethod @skyApi).ToString().Trim()
        if ($skySha -notmatch '^[0-9a-f]{40}$') { $skySha = $null }
    } catch { $skySha = $null }
    if ($skySha) { $skyZipUrl = "https://github.com/$skyRepo/archive/$skySha.zip" }

    $skyTemp = Join-Path ([IO.Path]::GetTempPath()) ('skyfall-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $skyTemp | Out-Null
    try {
        $skyZip = Join-Path $skyTemp 'skyfall.zip'
        Write-Host "   Downloading $skyZipUrl" -ForegroundColor Cyan
        try {
            Invoke-WebRequest -Uri $skyZipUrl -OutFile $skyZip -UseBasicParsing
        } catch {
            throw "Download failed ($($_.Exception.Message)). If the repository is private, download the ZIP from GitHub in your browser and run install.bat instead."
        }
        Expand-Archive -Path $skyZip -DestinationPath $skyTemp -Force
        $skySource = Get-ChildItem -Path $skyTemp -Directory | Select-Object -First 1
        if (-not $skySource) { throw 'The downloaded archive was empty.' }
        New-Item -ItemType Directory -Path $skyHome -Force | Out-Null
        # Copy over the top: .venv, logs and the user's settings in the install folder are kept.
        Copy-Item -Path (Join-Path $skySource.FullName '*') -Destination $skyHome -Recurse -Force
        $skyVersion = Join-Path $skyHome 'version.txt'
        if ($skySha) { Set-Content -Path $skyVersion -Value $skySha -Encoding ASCII }
        else { Remove-Item -Path $skyVersion -Force -ErrorAction SilentlyContinue }
        Write-Host '   Files ready.' -ForegroundColor Green
    } finally {
        Remove-Item -Path $skyTemp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Run the real installer in a child process: a .ps1 file needs -ExecutionPolicy Bypass
# on machines with the default Restricted policy, and its `exit` must not close this window.
$skyHost = (Get-Process -Id $PID).Path
$skyScript = Join-Path $skyHome 'install.ps1'
& $skyHost -NoProfile -ExecutionPolicy Bypass -File $skyScript @skyInstallArgs
if ($LASTEXITCODE -ne 0) {
    Write-Host ''
    Write-Host "   Installation did not finish - fix the problem above, then run the same command again." -ForegroundColor Red
} else {
    Write-Host "   Installed in $skyHome" -ForegroundColor Green
}
