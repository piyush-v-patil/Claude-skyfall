<#
.SYNOPSIS
    One-click installer for Claude-Skyfall (Windows 10 2004+ / Windows 11).

.DESCRIPTION
    1. Checks Windows and finds Python 3.11+ (installs Python 3.12 with winget if missing).
    2. Creates an isolated virtual environment in .venv.
    3. Detects your NVIDIA GPU and installs the matching PyTorch build
       (CUDA 12.8 wheels for RTX 50-series / Blackwell sm_120), or the CPU pipeline.
    4. Installs requirements.txt.
    5. Pre-downloads the speech model and verifies every component.
    6. Connects to Claude: keeps an existing sign-in, otherwise downloads the Anthropic CLI
       and signs you in with your browser (or takes an API key).
    7. Creates Desktop + Start-menu shortcuts and offers to launch.

    Re-running is safe: every step is idempotent. Double-click install.bat instead
    of running this file directly.

.EXAMPLE
    .\install.ps1                 # interactive, auto-detect GPU
    .\install.ps1 -Cpu            # force the CPU pipeline
    .\install.ps1 -Yes            # accept defaults, no questions
    .\install.ps1 -DryRun         # show what would happen, change nothing
    .\install.ps1 -SignIn         # only connect Skyfall to Claude
    .\install.ps1 -Uninstall      # remove .venv and shortcuts
#>
[CmdletBinding()]
param(
    [switch]$Cpu,
    [switch]$Gpu,
    [switch]$Yes,
    [switch]$SkipModels,
    [switch]$NoShortcut,
    [switch]$NoLaunch,
    [switch]$DryRun,
    [switch]$SignIn,
    [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
# Windows PowerShell 5.1 may default to TLS 1.0, which GitHub refuses.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$Root = $PSScriptRoot
$Venv = Join-Path $Root '.venv'
$IsWin = ($env:OS -eq 'Windows_NT')
if ($IsWin) {
    $VenvPython = Join-Path $Venv 'Scripts\python.exe'
} else {
    $VenvPython = Join-Path $Venv 'bin/python'
}
$VenvPythonW = Join-Path $Venv 'Scripts\pythonw.exe'
$Launcher = Join-Path $Root 'skyfall.pyw'
$AppName = 'Claude-Skyfall'
$AntDir = if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'Programs\ant' } else { Join-Path $Root '.ant' }
$AntFallbackUrl = 'https://github.com/anthropics/anthropic-cli/releases/download/v2.20.0/ant_2.20.0_windows_{0}.zip'
$TotalSteps = 7
$script:Step = 0

# ----------------------------------------------------------------------------- output helpers
function Write-Banner {
    Write-Host ''
    Write-Host '   (o)  Claude-Skyfall installer' -ForegroundColor DarkYellow
    Write-Host '   ---------------------------------------------' -ForegroundColor DarkGray
    if ($DryRun) { Write-Host '   DRY RUN - nothing will be changed' -ForegroundColor Magenta }
    Write-Host ''
}
function Write-Step([string]$Text) {
    $script:Step++
    Write-Host ''
    Write-Host ("[{0}/{1}] {2}" -f $script:Step, $TotalSteps, $Text) -ForegroundColor Cyan
}
function Write-Ok([string]$Text)   { Write-Host "      OK   $Text" -ForegroundColor Green }
function Write-Info([string]$Text) { Write-Host "           $Text" -ForegroundColor Gray }
function Write-Warn([string]$Text) { Write-Host "      WARN $Text" -ForegroundColor Yellow }
function Fail([string]$Text) {
    Write-Host ''
    Write-Host "      FAIL $Text" -ForegroundColor Red
    exit 1
}

function Ask-YesNo([string]$Question, [bool]$Default = $true) {
    if ($Yes -or $DryRun) { return $Default }
    $hint = 'y/N'
    if ($Default) { $hint = 'Y/n' }
    $answer = Read-Host "      $Question [$hint]"
    if ([string]::IsNullOrWhiteSpace($answer)) { return $Default }
    return ($answer.Trim().ToLower().StartsWith('y'))
}

# Run a native command; print it in dry-run mode; fail on a non-zero exit code.
function Invoke-Native([string]$Exe, [string[]]$Arguments, [string]$What, [switch]$AllowFail) {
    $shown = ($Arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    if ($DryRun) {
        Write-Info "would run: $Exe $shown"
        return 0
    }
    # Out-Host keeps the tool's output on screen instead of in this function's return value.
    & $Exe @Arguments | Out-Host
    $code = $LASTEXITCODE
    if ($code -ne 0 -and -not $AllowFail) { Fail "$What failed (exit code $code)." }
    return $code
}

# ----------------------------------------------------------------------------- python discovery
function Get-PyVersion([string]$Exe, [string[]]$PreArgs) {
    try {
        # No double quotes in the code: Windows PowerShell 5.1 strips them from native arguments.
        $out = & $Exe @PreArgs -c 'import sys; print(*sys.version_info[:3], sep=chr(46))' 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { return [version]($out | Select-Object -First 1).Trim() }
    } catch { }
    return $null
}

# Every python.exe we can find: py launcher, PATH, the PEP 514 registry entries
# (python.org, winget, Store and the Python install manager all register there)
# and the usual install folders. Picks 3.12, then 3.11, then 3.13, then the newest.
function Get-PythonCandidates {
    $list = New-Object System.Collections.ArrayList
    foreach ($v in @('-3.12', '-3.11', '-3.13', '-3')) { [void]$list.Add(@{ Exe = 'py'; Args = @($v) }) }
    foreach ($name in @('python', 'python3')) {
        foreach ($cmd in @(Get-Command $name -All -CommandType Application -ErrorAction SilentlyContinue)) {
            [void]$list.Add(@{ Exe = $cmd.Source; Args = @() })
        }
    }
    if ($IsWin) {
        $roots = @('HKCU:\Software\Python', 'HKLM:\Software\Python', 'HKLM:\Software\WOW6432Node\Python')
        foreach ($root in $roots) {
            if (-not (Test-Path $root)) { continue }
            foreach ($key in @(Get-ChildItem $root -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -eq 'InstallPath' })) {
                $exe = $null
                try { $exe = $key.GetValue('ExecutablePath') } catch { }
                if (-not $exe) {
                    $dir = $null
                    try { $dir = $key.GetValue('') } catch { }
                    if ($dir) { $exe = Join-Path $dir 'python.exe' }
                }
                if ($exe -and (Test-Path $exe)) { [void]$list.Add(@{ Exe = $exe; Args = @() }) }
            }
        }
        $globs = @()
        if ($env:LOCALAPPDATA) {
            $globs += Join-Path $env:LOCALAPPDATA 'Programs\Python\Python3*\python.exe'
            $globs += Join-Path $env:LOCALAPPDATA 'Python\*\python.exe'
        }
        if ($env:ProgramFiles) { $globs += Join-Path $env:ProgramFiles 'Python3*\python.exe' }
        $globs += 'C:\Python3*\python.exe'
        foreach ($g in $globs) {
            foreach ($f in @(Get-ChildItem -Path $g -ErrorAction SilentlyContinue)) {
                [void]$list.Add(@{ Exe = $f.FullName; Args = @() })
            }
        }
    }
    return $list
}

function Find-Python([switch]$Report) {
    $seen = @{}
    $good = @()
    foreach ($c in (Get-PythonCandidates)) {
        $id = (@($c.Exe) + $c.Args) -join ' '
        if ($seen.ContainsKey($id)) { continue }
        $seen[$id] = $true
        if (-not (Get-Command $c.Exe -ErrorAction SilentlyContinue)) { continue }
        $v = Get-PyVersion $c.Exe $c.Args
        if (-not $v) { continue }
        if ($Report) { Write-Info ("found Python {0} at {1}" -f $v, $id) }
        if ($v -ge [version]'3.11.0') { $good += @{ Exe = $c.Exe; Args = $c.Args; Version = $v } }
    }
    if (-not $good) { return $null }
    foreach ($pref in @('3.12', '3.11', '3.13')) {
        $hit = $good | Where-Object { ('{0}.{1}' -f $_.Version.Major, $_.Version.Minor) -eq $pref } | Select-Object -First 1
        if ($hit) { return $hit }
    }
    return ($good | Sort-Object { $_.Version } -Descending | Select-Object -First 1)
}

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:Path = "$machine;$user"
}

# ----------------------------------------------------------------------------- Claude sign-in
function Find-Ant {
    $local = Join-Path $AntDir 'ant.exe'
    if (Test-Path $local) { return $local }
    $cmd = Get-Command ant -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    return $null
}

# Downloads the Anthropic CLI (ant) to %LOCALAPPDATA%\Programs\ant and puts it on PATH.
function Install-Ant {
    $arch = 'amd64'
    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { $arch = 'arm64' }
    $url = $AntFallbackUrl -f $arch
    try {
        $rel = Invoke-RestMethod -Uri 'https://api.github.com/repos/anthropics/anthropic-cli/releases/latest' -UseBasicParsing -TimeoutSec 20
        $asset = $rel.assets | Where-Object { $_.name -like "*_windows_$arch.zip" } | Select-Object -First 1
        if ($asset) { $url = $asset.browser_download_url }
    } catch { }
    Write-Info "downloading the Anthropic CLI: $url"
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('ant-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        $zip = Join-Path $tmp 'ant.zip'
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
        Expand-Archive -Path $zip -DestinationPath $tmp -Force
        $exe = Get-ChildItem -Path $tmp -Recurse -Filter 'ant.exe' | Select-Object -First 1
        if (-not $exe) { throw 'ant.exe was not in the download' }
        New-Item -ItemType Directory -Path $AntDir -Force | Out-Null
        Copy-Item -Path $exe.FullName -Destination (Join-Path $AntDir 'ant.exe') -Force
    } finally {
        Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not $userPath) { $userPath = '' }
    if (($userPath -split ';') -notcontains $AntDir) {
        [Environment]::SetEnvironmentVariable('Path', ($userPath.TrimEnd(';') + ';' + $AntDir).TrimStart(';'), 'User')
    }
    if (($env:Path -split ';') -notcontains $AntDir) { $env:Path = "$env:Path;$AntDir" }
    return (Join-Path $AntDir 'ant.exe')
}

# Returns how Skyfall will authenticate ('api_key', 'profile', ...) or $null.
# `ant auth status` exits 0 even when signed out, so read the credential it reports.
function Get-ClaudeCredential {
    if ($env:ANTHROPIC_API_KEY -or [Environment]::GetEnvironmentVariable('ANTHROPIC_API_KEY', 'User')) { return 'api_key' }
    $ant = Find-Ant
    if (-not $ant) { return $null }
    $c = $null
    try { $c = & $ant auth status --transform credential --raw-output 2>$null | Select-Object -First 1 } catch { }
    if ($c -and $c.Trim() -and $c.Trim() -ne 'null') { return $c.Trim() }
    return $null
}

function Read-ApiKey {
    Write-Info 'Create a key at https://platform.claude.com/settings/keys'
    $secure = Read-Host '      Paste your API key (input hidden, Enter to cancel)' -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { $key = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
    if ([string]::IsNullOrWhiteSpace($key)) { return }
    $key = $key.Trim()
    if (-not $key.StartsWith('sk-ant-')) {
        Write-Warn 'that does not look like an Anthropic API key (sk-ant-...) - not saved'
        return
    }
    [Environment]::SetEnvironmentVariable('ANTHROPIC_API_KEY', $key, 'User')
    $env:ANTHROPIC_API_KEY = $key
    Write-Ok 'API key saved to your Windows user environment (never to a file)'
}

# Connects Skyfall to Claude. Call it as a statement (not `$x = ...`) so the
# browser sign-in's output reaches the console. Sets $script:Signedin.
function Invoke-SignIn {
    $script:Signedin = Get-ClaudeCredential
    if ($script:Signedin) {
        Write-Ok "connected to Claude ($($script:Signedin))"
        return
    }
    if ($Yes -or $DryRun) {
        Write-Warn 'not connected to Claude yet - Skyfall will ask you to sign in the first time it starts'
        return
    }
    Write-Info 'Skyfall needs a Claude Console account (platform.claude.com). That is separate from a'
    Write-Info 'Claude.ai / Claude Code subscription, which other apps cannot use. API usage is billed per token.'
    Write-Host ''
    Write-Host '        1  Sign in with your browser   (recommended)' -ForegroundColor White
    Write-Host '        2  Paste an API key' -ForegroundColor White
    Write-Host '        3  Skip for now' -ForegroundColor White
    $choice = Read-Host '      Choose [1]'
    if ([string]::IsNullOrWhiteSpace($choice)) { $choice = '1' }
    switch ($choice.Trim()) {
        '1' {
            $ant = Find-Ant
            if (-not $ant) {
                try { $ant = Install-Ant } catch {
                    Write-Warn "could not download the Anthropic CLI ($($_.Exception.Message))"
                    Read-ApiKey
                    $script:Signedin = Get-ClaudeCredential
                    return
                }
            }
            Write-Info 'Your browser will open. Sign in, pick your organization, then come back here.'
            Write-Info 'If Claude Code ever says its /login is expiring, run /login in Claude Code first, or it may'
            Write-Info 'switch to this Console sign-in and bill your Claude Code use there.'
            try { & $ant auth login } catch { Write-Warn "sign-in failed: $($_.Exception.Message)" }
        }
        '2' { Read-ApiKey }
        default { }
    }
    $script:Signedin = Get-ClaudeCredential
    if ($script:Signedin) {
        Write-Ok "connected to Claude ($($script:Signedin))"
    } else {
        Write-Warn 'not connected yet - Skyfall will ask again the next time it starts'
    }
}

# ----------------------------------------------------------------------------- uninstall
function Invoke-Uninstall {
    Write-Banner
    Write-Host 'Removing Claude-Skyfall components (your code and logs stay).' -ForegroundColor Cyan
    $links = @()
    if ($IsWin) {
        $links += Join-Path ([Environment]::GetFolderPath('Desktop')) "$AppName.lnk"
        $links += Join-Path ([Environment]::GetFolderPath('Programs')) "$AppName.lnk"
    }
    foreach ($l in $links) {
        if (Test-Path $l) {
            if ($DryRun) { Write-Info "would delete $l" } else { Remove-Item $l -Force; Write-Ok "removed $l" }
        }
    }
    $runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    if ($IsWin -and (Get-ItemProperty -Path $runKey -Name $AppName -ErrorAction SilentlyContinue)) {
        if ($DryRun) { Write-Info 'would remove the start-with-Windows entry' }
        else { Remove-ItemProperty -Path $runKey -Name $AppName; Write-Ok 'removed start-with-Windows entry' }
    }
    if (Test-Path $Venv) {
        if ($DryRun) { Write-Info "would delete $Venv" } else { Remove-Item $Venv -Recurse -Force; Write-Ok 'removed .venv' }
    }
    if ([Environment]::GetEnvironmentVariable('ANTHROPIC_API_KEY', 'User')) {
        if (Ask-YesNo 'Also remove the ANTHROPIC_API_KEY user environment variable?' $false) {
            if (-not $DryRun) { [Environment]::SetEnvironmentVariable('ANTHROPIC_API_KEY', $null, 'User') }
            Write-Ok 'ANTHROPIC_API_KEY removed'
        }
    }
    Write-Host ''
    Write-Host 'Uninstalled. Delete this folder to remove Claude-Skyfall completely.' -ForegroundColor Green
    exit 0
}

if ($Uninstall) { Invoke-Uninstall }
if ($SignIn) {
    Write-Banner
    Write-Host 'Connect Claude-Skyfall to Claude' -ForegroundColor Cyan
    Invoke-SignIn
    if ($script:Signedin) { exit 0 }
    exit 1
}
if ($Cpu -and $Gpu) { Fail 'Use either -Cpu or -Gpu, not both.' }

Write-Banner
Set-Location $Root

# ============================================================================= 1. system
Write-Step 'Checking Windows'
if ($IsWin) {
    $build = [Environment]::OSVersion.Version.Build
    if ($build -lt 19041) { Fail "Windows build $build is too old: Windows 10 2004 (build 19041) or newer is required." }
    $osName = 'Windows 10'
    if ($build -ge 22000) { $osName = 'Windows 11' }
    Write-Ok "$osName (build $build)"
    if ($env:OneDrive -and $Root.StartsWith($env:OneDrive, [StringComparison]::OrdinalIgnoreCase)) {
        Write-Warn 'This folder is inside OneDrive. OneDrive will try to sync the ~3 GB .venv and can lock its files.'
        Write-Warn 'Better: install with the one-line command, which puts Skyfall in %LOCALAPPDATA%\Programs\Claude-Skyfall.'
        if (-not (Ask-YesNo 'Continue installing here anyway?' $true)) { Fail 'Cancelled.' }
    }
    # Files extracted from a downloaded ZIP carry Mark-of-the-Web; unblock them once.
    if (-not $DryRun) {
        Get-ChildItem -Path $Root -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -notlike "$Venv*" } |
            Unblock-File -ErrorAction SilentlyContinue
    }
} else {
    if (-not $DryRun) { Fail 'Claude-Skyfall only runs on Windows.' }
    Write-Warn 'not Windows - continuing only because this is a dry run'
}

# ============================================================================= 2. python
Write-Step 'Finding Python 3.11+'
$py = Find-Python
if (-not $py) {
    Write-Warn 'Python 3.11 or newer was not found.'
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) {
        Fail 'Install Python 3.12 from https://www.python.org/downloads/ (tick "Add python.exe to PATH"), then run install.bat again.'
    }
    if (-not (Ask-YesNo 'Install Python 3.12 now with winget (per-user, no admin)?' $true)) {
        Fail 'Python is required. Install it from https://www.python.org/downloads/ and re-run install.bat.'
    }
    $wingetCode = Invoke-Native 'winget' @('install', '-e', '--id', 'Python.Python.3.12', '--scope', 'user',
        '--accept-package-agreements', '--accept-source-agreements', '--silent') 'winget install Python' -AllowFail
    # 0x8A15002B "no applicable update" / 0x8A150061 "already installed": winget has
    # Python 3.12 on record, so look for it again rather than failing.
    $alreadyInstalled = @(-1978335189, -1978335135)
    if ($wingetCode -ne 0 -and $alreadyInstalled -notcontains $wingetCode) {
        Fail "winget could not install Python (exit code $wingetCode). Install Python 3.12 from https://www.python.org/downloads/ (tick ""Add python.exe to PATH""), then run this again."
    }
    if ($wingetCode -ne 0) { Write-Info 'winget reports Python 3.12 is already installed - searching for it again' }
    Update-SessionPath
    $py = Find-Python -Report
    if (-not $py -and -not $DryRun) {
        Write-Warn 'winget has Python 3.12 on record, but no working python.exe 3.11+ was found on this PC.'
        Write-Warn 'That usually means an earlier install was removed or broken. To fix it, run:'
        Write-Host '             winget uninstall -e --id Python.Python.3.12' -ForegroundColor White
        Write-Host '             winget install -e --id Python.Python.3.12 --scope user' -ForegroundColor White
        Fail 'Then open a new PowerShell window and run the installer again.'
    }
}
if ($py) { Write-Ok ("Python {0}  ({1})" -f $py.Version, ((@($py.Exe) + $py.Args) -join ' ')) }

# ============================================================================= 3. venv
Write-Step 'Creating the virtual environment (.venv)'
if (Test-Path $VenvPython) {
    Write-Ok 'existing .venv found - reusing it'
} else {
    Invoke-Native $py.Exe ($py.Args + @('-m', 'venv', $Venv)) 'Creating .venv' | Out-Null
    Write-Ok 'created .venv'
}
Invoke-Native $VenvPython @('-m', 'pip', 'install', '--upgrade', '--disable-pip-version-check', '-q', 'pip', 'wheel') 'Upgrading pip' | Out-Null
Write-Ok 'pip is up to date'

# ============================================================================= 4. GPU + torch
Write-Step 'Detecting GPU and installing PyTorch'
$useGpu = $false
$torchIndex = ''
$gpuName = ''
if (-not $Cpu) {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $line = $null
        try { $line = & nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>$null | Select-Object -First 1 } catch { }
        if ($line) {
            $parts = $line.Split(',') | ForEach-Object { $_.Trim() }
            $gpuName = $parts[0]
            $driver = [version]'0.0'
            try { $driver = [version]$parts[1] } catch { }
            $blackwell = ($gpuName -match 'RTX\s*50\d\d|Blackwell|RTX PRO \d+')
            Write-Info ("found {0}  (driver {1})" -f $gpuName, $parts[1])
            if ($driver.Major -ge 570) {
                $useGpu = $true; $torchIndex = 'https://download.pytorch.org/whl/cu128'
            } elseif ($blackwell) {
                Write-Warn "RTX 50-series (Blackwell) needs NVIDIA driver 570 or newer; you have $($parts[1])."
                Write-Warn 'Update the driver from https://www.nvidia.com/drivers, then re-run install.bat. Using CPU for now.'
            } elseif ($driver.Major -ge 560) {
                $useGpu = $true; $torchIndex = 'https://download.pytorch.org/whl/cu126'
                Write-Warn 'Driver older than 570: using CUDA 12.6 wheels.'
            } else {
                Write-Warn "Driver $($parts[1]) is too old for current CUDA wheels - using CPU. Update the NVIDIA driver for GPU speed."
            }
        } else {
            Write-Warn 'nvidia-smi is present but did not answer - using CPU.'
        }
    } elseif ($Gpu) {
        Fail '-Gpu was given but nvidia-smi was not found. Install the NVIDIA driver first.'
    } else {
        Write-Info 'no NVIDIA GPU detected'
    }
}
$torchReady = $false
if ($useGpu -and -not $DryRun -and (Test-Path $VenvPython)) {
    try {
        & $VenvPython -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' 2>$null | Out-Null
        $torchReady = ($LASTEXITCODE -eq 0)
    } catch { $torchReady = $false }
}
if ($useGpu -and $torchReady) {
    Write-Ok "PyTorch (CUDA) already installed for $gpuName - skipping the download"
    $runArgs = ''
} elseif ($useGpu) {
    Write-Info "installing PyTorch with CUDA from $torchIndex (about 3 GB, this can take a while)..."
    Invoke-Native $VenvPython @('-m', 'pip', 'install', '--disable-pip-version-check', '--upgrade', 'torch',
        '--index-url', $torchIndex) 'Installing CUDA PyTorch' | Out-Null
    Write-Ok "PyTorch (CUDA) installed for $gpuName"
    $runArgs = ''
} else {
    Write-Ok 'CPU pipeline selected (PyTorch is not needed for it - skipping the download)'
    $runArgs = '--cpu'
}

# ============================================================================= 5. requirements
Write-Step 'Installing Claude-Skyfall dependencies'
Invoke-Native $VenvPython @('-m', 'pip', 'install', '--disable-pip-version-check', '-r',
    (Join-Path $Root 'requirements.txt')) 'Installing requirements.txt' | Out-Null
Write-Ok 'requirements.txt installed'
# faster-whisper requires the CPU distribution. Keep the CUDA package in its own directory
# because both distributions export the same onnxruntime module.
if ($useGpu) {
    $ortDir = Join-Path $Venv 'ort-cuda'
    if (-not (Test-Path (Join-Path $ortDir 'onnxruntime_gpu-1.23.2.dist-info'))) {
        $ortCode = Invoke-Native $VenvPython @('-m', 'pip', 'install', '--disable-pip-version-check',
            '--target', $ortDir, '--upgrade', '--no-deps', 'onnxruntime-gpu==1.23.2') 'Parakeet CUDA runtime' -AllowFail
        if ($ortCode -ne 0) { Write-Warn 'Parakeet will use the CPU. Whisper GPU is unaffected.' }
    }
    # onnxruntime-gpu also loads the CUDA runtime and cuFFT on Windows; cuBLAS and cuDNN come from
    # requirements.txt. Without these it quietly falls back to the CPU.
    $cudaCode = Invoke-Native $VenvPython @('-m', 'pip', 'install', '--disable-pip-version-check',
        'nvidia-cuda-runtime-cu12~=12.0', 'nvidia-cufft-cu12~=11.0') 'CUDA runtime for Parakeet' -AllowFail
    if ($cudaCode -ne 0) { Write-Warn 'Parakeet will use the CPU. Whisper GPU is unaffected.' }
}
# Older versions passed --cpu through this file; the app now picks GPU/CPU itself (and in Settings).
$oldArgs = Join-Path $Venv 'skyfall_args.txt'
if ((Test-Path $oldArgs) -and -not $DryRun) { Remove-Item $oldArgs -Force }

# ============================================================================= 6. verify + models
Write-Step 'Verifying the installation'
$checkArgs = @((Join-Path $Root 'tools\check_install.py'))
if ($runArgs -eq '--cpu') { $checkArgs += '--cpu' }
if (-not $SkipModels) { $checkArgs += '--download-models' }
$code = Invoke-Native $VenvPython $checkArgs 'Verification' -AllowFail
if ($code -ne 0) {
    Write-Warn 'Some checks failed (see above). Claude-Skyfall may still run with reduced features.'
} else {
    Write-Ok 'all components verified'
}

# ============================================================================= 7. credentials + shortcuts
Write-Step 'Connecting to Claude and creating shortcuts'
Invoke-SignIn

if (-not $NoShortcut -and $IsWin) {
    $icon = Join-Path $Root 'assets\skyfall.ico'
    $targets = @(
        (Join-Path ([Environment]::GetFolderPath('Desktop')) "$AppName.lnk"),
        (Join-Path ([Environment]::GetFolderPath('Programs')) "$AppName.lnk")
    )
    foreach ($t in $targets) {
        if ($DryRun) { Write-Info "would create shortcut $t"; continue }
        $shell = New-Object -ComObject WScript.Shell
        $lnk = $shell.CreateShortcut($t)
        # pythonw.exe: no console window. Output goes to logs\console.log.
        $lnk.TargetPath = $VenvPythonW
        $lnk.Arguments = '"' + $Launcher + '"'
        $lnk.WorkingDirectory = $Root
        $lnk.Description = 'Claude-Skyfall desktop agent'
        if (Test-Path $icon) { $lnk.IconLocation = $icon }
        $lnk.Save()
    }
    Write-Ok 'Desktop and Start-menu shortcuts created'
}

Write-Host ''
Write-Host '   Claude-Skyfall is installed.' -ForegroundColor Green
Write-Host '   Start it from the desktop shortcut. It runs in the background: settings are in the tray icon (^ by the clock).' -ForegroundColor Gray
Write-Host '   Hold Ctrl+Shift+Space to talk  -  Ctrl+Shift+Enter to type  -  Esc Esc to stop' -ForegroundColor Gray
Write-Host ''

if (-not $NoLaunch -and -not $DryRun -and $IsWin) {
    if (Ask-YesNo 'Launch Claude-Skyfall now?' $true) {
        Start-Process -FilePath $VenvPythonW -ArgumentList ('"' + $Launcher + '"') -WorkingDirectory $Root
    }
}
exit 0
