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
    6. Sets up Anthropic credentials (keeps existing ones; otherwise asks for an API key).
    7. Creates Desktop + Start-menu shortcuts and offers to launch.

    Re-running is safe: every step is idempotent. Double-click install.bat instead
    of running this file directly.

.EXAMPLE
    .\install.ps1                 # interactive, auto-detect GPU
    .\install.ps1 -Cpu            # force the CPU pipeline
    .\install.ps1 -Yes            # accept defaults, no questions
    .\install.ps1 -DryRun         # show what would happen, change nothing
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
    [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Root = $PSScriptRoot
$Venv = Join-Path $Root '.venv'
$IsWin = ($env:OS -eq 'Windows_NT')
if ($IsWin) {
    $VenvPython = Join-Path $Venv 'Scripts\python.exe'
} else {
    $VenvPython = Join-Path $Venv 'bin/python'
}
$ArgsFile = Join-Path $Venv 'skyfall_args.txt'
$AppName = 'Claude-Skyfall'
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
if ($useGpu) {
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
if ($DryRun) {
    Write-Info "would write '$runArgs' to $ArgsFile"
} else {
    Set-Content -Path $ArgsFile -Value $runArgs -Encoding ASCII -NoNewline
}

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
Write-Step 'Anthropic credentials and shortcuts'
$haveKey = [bool]$env:ANTHROPIC_API_KEY -or [bool]([Environment]::GetEnvironmentVariable('ANTHROPIC_API_KEY', 'User'))
$antOk = $false
if (Get-Command ant -ErrorAction SilentlyContinue) {
    try {
        & ant auth status *> $null
        $antOk = ($LASTEXITCODE -eq 0)
    } catch { $antOk = $false }
}
if ($haveKey) {
    Write-Ok 'ANTHROPIC_API_KEY is already set'
} elseif ($antOk) {
    Write-Ok 'signed in with the ant CLI'
} elseif ($Yes -or $DryRun) {
    Write-Warn 'no credentials found - set ANTHROPIC_API_KEY or run "ant auth login" before using Skyfall'
} else {
    Write-Info 'No Anthropic credentials found. Create an API key at https://platform.claude.com/settings/keys'
    $secure = Read-Host '      Paste your API key (input hidden, Enter to skip)' -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { $key = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
    if ([string]::IsNullOrWhiteSpace($key)) {
        Write-Warn 'skipped - set ANTHROPIC_API_KEY or run "ant auth login" before using Skyfall'
    } elseif (-not $key.Trim().StartsWith('sk-ant-')) {
        Write-Warn 'that does not look like an Anthropic API key (sk-ant-...) - not saved'
    } else {
        [Environment]::SetEnvironmentVariable('ANTHROPIC_API_KEY', $key.Trim(), 'User')
        $env:ANTHROPIC_API_KEY = $key.Trim()
        Write-Ok 'API key saved to your user environment (ANTHROPIC_API_KEY)'
    }
    $key = $null
}

if (-not $NoShortcut -and $IsWin) {
    $runBat = Join-Path $Root 'run.bat'
    $icon = Join-Path $Root 'assets\skyfall.ico'
    $targets = @(
        (Join-Path ([Environment]::GetFolderPath('Desktop')) "$AppName.lnk"),
        (Join-Path ([Environment]::GetFolderPath('Programs')) "$AppName.lnk")
    )
    foreach ($t in $targets) {
        if ($DryRun) { Write-Info "would create shortcut $t"; continue }
        $shell = New-Object -ComObject WScript.Shell
        $lnk = $shell.CreateShortcut($t)
        $lnk.TargetPath = $runBat
        $lnk.WorkingDirectory = $Root
        $lnk.Description = 'Claude-Skyfall desktop agent'
        if (Test-Path $icon) { $lnk.IconLocation = $icon }
        $lnk.Save()
    }
    Write-Ok 'Desktop and Start-menu shortcuts created'
}

Write-Host ''
Write-Host '   Claude-Skyfall is installed.' -ForegroundColor Green
Write-Host '   Start it from the desktop shortcut or run.bat.' -ForegroundColor Gray
Write-Host '   Hold Ctrl+Shift+Space to talk  -  Ctrl+Shift+Enter to type  -  Esc Esc to stop' -ForegroundColor Gray
Write-Host ''

if (-not $NoLaunch -and -not $DryRun -and $IsWin) {
    if (Ask-YesNo 'Launch Claude-Skyfall now?' $true) {
        Start-Process -FilePath (Join-Path $Root 'run.bat') -WorkingDirectory $Root
    }
}
exit 0
