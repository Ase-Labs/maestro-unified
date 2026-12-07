<#
.SYNOPSIS
    Installs the Maestro Unified Daemon PRO into a target directory and
    optionally registers a scheduled task that brings it up at logon.

.PARAMETER InstallRoot
    Target directory. Defaults to C:\Ase_RamHeart\maestro_unified to match
    the v1 install path so the existing tooling keeps working.

.PARAMETER RegisterTask
    If set, registers (or replaces) the "Maestro Unified Daemon" task.

.PARAMETER ServerProfile
    Use the server config (config.server.json) instead of the workstation
    profile.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install.ps1 -RegisterTask
    powershell -ExecutionPolicy Bypass -File .\install.ps1 -ServerProfile
#>

[CmdletBinding()]
param(
    [string]$InstallRoot   = "C:\Ase_RamHeart\maestro_unified",
    [switch]$RegisterTask,
    [switch]$ServerProfile,
    [string]$TaskName      = "Maestro Unified Daemon"
)

$ErrorActionPreference = "Stop"

function Stop-MaestroIfRunning {
    Write-Host "Stopping previous instances..."
    Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-ScheduledTask -TaskName $_.TaskName -ErrorAction SilentlyContinue }
    taskkill /im maestro_unified_daemon.exe /f 2>$null | Out-Null
    Start-Sleep -Milliseconds 500
}

Stop-MaestroIfRunning

if (-not (Test-Path $InstallRoot)) {
    New-Item -ItemType Directory -Force -Path $InstallRoot | Out-Null
}
New-Item -ItemType Directory -Force -Path (Join-Path $InstallRoot "Logs") | Out-Null

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Definition

# Files to copy
$files = @(
    "maestro_unified_daemon.exe",
    "maestro_unified_client.py",
    "maestro_unified_gpu_worker.py",
    "maestro_training_helpers.py",
    "test_unified.py",
    "benchmark.py",
    "requirements.txt",
    "README.md",
    "CHANGELOG.md",
    "DEPLOYMENT.md",
    "BUILD_OPENBLAS.md"
)

foreach ($f in $files) {
    $src = Join-Path $ScriptRoot $f
    if (Test-Path $src) {
        Copy-Item $src -Destination $InstallRoot -Force
    } else {
        Write-Warning "Missing file: $f"
    }
}

# Config: workstation by default, server when -ServerProfile
$configSrc  = if ($ServerProfile) { "config.server.json" } else { "config.json" }
$configDest = Join-Path $InstallRoot "config.json"
Copy-Item (Join-Path $ScriptRoot $configSrc) -Destination $configDest -Force
Write-Host "Installed config from: $configSrc"

# Remove v1 leftovers
foreach ($old in "gpu_worker.py","maestro_worker.py","maestro_gpu_worker.py","worker_debug.log") {
    $p = Join-Path $InstallRoot $old
    if (Test-Path $p) { Remove-Item $p -Force }
}

Write-Host "Installed to: $InstallRoot"

if ($RegisterTask) {
    Write-Host "Registering scheduled task '$TaskName'..."
    $exe   = Join-Path $InstallRoot "maestro_unified_daemon.exe"
    $cfg   = Join-Path $InstallRoot "config.json"
    $log   = Join-Path $InstallRoot "Logs\daemon.log"
    $args  = "--config `"$cfg`" --log-file `"$log`""
    $action  = New-ScheduledTaskAction -Execute $exe -Argument $args -WorkingDirectory $InstallRoot
    $trigger = New-ScheduledTaskTrigger -AtLogOn
    $set     = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -StartWhenAvailable `
                  -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Highest

    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
                           -Settings $set -Principal $principal | Out-Null
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Task '$TaskName' registered and started."
}

Write-Host ""
Write-Host "Done. Try:"
Write-Host "  cd $InstallRoot"
Write-Host "  python test_unified.py"
