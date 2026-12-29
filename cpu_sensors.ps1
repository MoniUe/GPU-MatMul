# -*- coding: utf-8 -*-
# CPU sensor helper for the GPU-MatMul stress GUI.
# Run elevated (UAC) by the GUI. Uses LibreHardwareMonitorLib for CPU temp/power/clocks/fans.
# Writes a JSON snapshot every ~1s; exits when the GUI process (AppPid) is gone.
param(
    [string]$OutFile = '',
    [int]$AppPid = 0,
    [int]$IntervalMs = 1000,
    [string]$LhmDir = '',
    [string]$StopFile = ''
)

$ErrorActionPreference = 'Stop'
if (-not $OutFile) { $OutFile = Join-Path $env:TEMP 'dsh_gpu_matrix\cpu_sensors.json' }
$outDir = Split-Path -Parent $OutFile
if (-not $StopFile) { $StopFile = Join-Path $outDir 'cpu_helper.stop' }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Write-State($obj) {
    try {
        $tmp = $OutFile + '.tmp'
        $json = $obj | ConvertTo-Json -Depth 6 -Compress
        [System.IO.File]::WriteAllText($tmp, $json, (New-Object System.Text.UTF8Encoding($false)))
        Move-Item -LiteralPath $tmp -Destination $OutFile -Force
    } catch { }
}

function Now([string]$err) {
    return @{ ok = $false; ts = [math]::Round([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0, 1); error = $err }
}

# single instance
$created = $false
$mutex = New-Object System.Threading.Mutex($true, 'Local\DshGpuCpuSensors', [ref]$created)
if (-not $created) { exit 0 }

# locate LibreHardwareMonitor
$cands = @()
if ($LhmDir) { $cands += $LhmDir }
$cands += (Join-Path $PSScriptRoot 'LibreHardwareMonitor')
$lhm = $null
foreach ($c in $cands) {
    if ($c -and (Test-Path -LiteralPath (Join-Path $c 'LibreHardwareMonitorLib.dll'))) { $lhm = $c; break }
}
if (-not $lhm) { Write-State (Now 'LibreHardwareMonitorLib.dll not found'); exit 1 }

# Copy the library to %TEMP% first: LoadFrom the default-workspace folder is blocked (0x80131515)
$libDir = Join-Path $outDir 'lhm_lib'
$need = (-not (Test-Path -LiteralPath (Join-Path $libDir 'LibreHardwareMonitorLib.dll')))
if (-not $need) {
    $a = Get-Item -LiteralPath (Join-Path $lhm 'LibreHardwareMonitorLib.dll')
    $b = Get-Item -LiteralPath (Join-Path $libDir 'LibreHardwareMonitorLib.dll')
    if ($a.Length -ne $b.Length) { $need = $true }
}
if ($need) {
    New-Item -ItemType Directory -Force -Path $libDir | Out-Null
    Copy-Item -Path (Join-Path $lhm '*') -Destination $libDir -Recurse -Force
    Get-ChildItem -LiteralPath $libDir -File | Unblock-File -ErrorAction SilentlyContinue
}
try {
    [void][System.Reflection.Assembly]::LoadFrom((Join-Path $libDir 'LibreHardwareMonitorLib.dll'))
    $comp = New-Object LibreHardwareMonitor.Hardware.Computer
    $comp.IsCpuEnabled = $true
    $comp.IsMotherboardEnabled = $true
    $comp.IsControllerEnabled = $true
    $comp.IsMemoryEnabled = $true
    $comp.IsGpuEnabled = $false
    $comp.Open()
} catch {
    Write-State (Now ('lhm init: ' + $_.Exception.Message))
    exit 1
}

try {
    while ($true) {
        if (Test-Path -LiteralPath $StopFile) { break }
        if ($AppPid -gt 0) {
            $p = Get-Process -Id $AppPid -ErrorAction SilentlyContinue
            if (-not $p) { break }
        }

        foreach ($hw in $comp.Hardware) {
            try { $hw.Update() } catch { }
        }

        $cpuName = ''
        $totalLoad = $null
        $threads = New-Object System.Collections.ArrayList
        $tempPkg = $null
        $tempMax = $null
        $powerMap = @{}
        $pClocks = New-Object System.Collections.ArrayList
        $eClocks = New-Object System.Collections.ArrayList
        $lpClocks = New-Object System.Collections.ArrayList
        $fans = New-Object System.Collections.ArrayList
        $memUsed = $null
        $memTotal = $null

        foreach ($hw in $comp.Hardware) {
            $ht = [string]$hw.HardwareType
            foreach ($s in $hw.Sensors) {
                $st = [string]$s.SensorType
                $nm = [string]$s.Name
                $v = $s.Value
                if ($null -eq $v) { continue }
                if ($ht -eq 'Cpu') {
                    if ($cpuName -eq '' -and $hw.Name) { $cpuName = [string]$hw.Name }
                    if ($st -eq 'Load') {
                        if ($nm -eq 'CPU Total') { $totalLoad = [math]::Round([double]$v, 1) }
                        elseif ($nm -match '^CPU Core #') { [void]$threads.Add([math]::Round([double]$v, 1)) }
                    }
                    elseif ($st -eq 'Temperature') {
                        if ($nm -eq 'CPU Package') { $tempPkg = [math]::Round([double]$v, 1) }
                        elseif ($nm -eq 'Core Max') { $tempMax = [math]::Round([double]$v, 1) }
                    }
                    elseif ($st -eq 'Power') {
                        $powerMap[$nm] = [math]::Round([double]$v, 1)
                    }
                    elseif ($st -eq 'Clock') {
                        $cv = [math]::Round([double]$v, 0)
                        if ($nm -like 'P-Core*') { [void]$pClocks.Add($cv) }
                        elseif ($nm -match '^E-Core #(9|10)\b') { [void]$lpClocks.Add($cv) }
                        elseif ($nm -like 'E-Core*') { [void]$eClocks.Add($cv) }
                    }
                }
                elseif ($st -eq 'Fan') {
                    [void]$fans.Add(@{ name = $nm; rpm = [math]::Round([double]$v, 0) })
                }
                elseif ($ht -eq 'Memory') {
                    if ($nm -eq 'Memory Used') { $memUsed = [math]::Round([double]$v, 1) }
                    elseif ($nm -eq 'Memory Total') { $memTotal = [math]::Round([double]$v, 1) }
                }
            }
        }

        function Avg($arr) {
            if ($arr.Count -eq 0) { return $null }
            $sum = 0.0
            foreach ($x in $arr) { $sum += [double]$x }
            return [math]::Round($sum / $arr.Count, 0)
        }
        $allClocks = @($pClocks) + @($eClocks) + @($lpClocks)
        $clkMax = $null
        if ($allClocks.Count -gt 0) { $clkMax = ($allClocks | Measure-Object -Maximum).Maximum }

        $state = @{
            ok = $true
            ts = [math]::Round([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0, 1)
            elevated = $true
            pid = $PID
            name = $cpuName
            load_total = $totalLoad
            threads = @($threads)
            temp_pkg = $tempPkg
            temp_max = $tempMax
            power = $powerMap
            p_mhz = (Avg $pClocks)
            e_mhz = (Avg $eClocks)
            lp_mhz = (Avg $lpClocks)
            clk_max = $clkMax
            fans = @($fans)
        }
        Write-State $state

        Start-Sleep -Milliseconds $IntervalMs
    }
} catch {
    Write-State (Now ('helper loop: ' + $_.Exception.Message))
} finally {
    try { $comp.Close() } catch { }
}
