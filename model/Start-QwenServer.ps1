$ErrorActionPreference = 'Stop'
$modelId = 'qwen4-35b-a3b-qengine'
$qwen = 'http://127.0.0.1:18080'
$dashboard = 'http://127.0.0.1:18761'
$adapter = 'http://127.0.0.1:18486'
$workspace = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$wsl = @('-d', 'Ubuntu-24.04', '-u', 'root', '--cd', '/', '--exec')
$control = '/mnt/c/Server/Qwen/dashboard/qengine_control.py'
$checkpoint = 'Qwen4-35B-A3B-INT4-DenseINT8-QEngine'
$source = "/mnt/c/Server/Qwen/QEngine/model/$checkpoint"
$installedPath = "/mnt/c/Server/Qwen/QEngine - 1.7.1/models/$checkpoint"

function Get-Health([string] $Url) {
    try { Invoke-RestMethod -Uri $Url -TimeoutSec 2 -NoProxy }
    catch { $null }
}

function Wait-Ready([string] $Name, [string] $Url, [int] $Seconds, [scriptblock] $Check) {
    $deadline = [Diagnostics.Stopwatch]::StartNew()
    do {
        if (& $Check (Get-Health $Url)) {
            Write-Host "$Name ready ($Url)"
            return
        }
        Start-Sleep -Seconds 2
    } while ($deadline.Elapsed.TotalSeconds -lt $Seconds)
    throw "$Name did not become ready at $Url within $Seconds seconds."
}

try {
    $dashboardStarter = Join-Path $workspace 'dashboard/Start-QwenDashboard.ps1'
    if ((Get-Health "$dashboard/api/health").service -ne 'qwen-observatory') {
        & $dashboardStarter -Background
    }
    Write-Host 'Starting or checking Qwen4 on QEngine 1.7.1...'
    if ((Get-Health "$qwen/health").status -ne 'ok') {
        wsl.exe @wsl /usr/bin/test -f "$source/base.safetensors"
        if ($LASTEXITCODE) { throw "The Qwen4 checkpoint is missing at $source." }
        wsl.exe @wsl /usr/bin/test $source -ef $installedPath
        if ($LASTEXITCODE) {
            wsl.exe @wsl /usr/bin/ln -sT -- $source $installedPath
            if ($LASTEXITCODE) {
                wsl.exe @wsl /usr/bin/test $source -ef $installedPath
                if ($LASTEXITCODE) { throw "Could not link the Qwen4 checkpoint at $installedPath." }
            }
        }
        $dashboardPython = Join-Path $workspace 'dashboard/.venv/Scripts/python.exe'
        $qwenStartup = Join-Path $workspace 'dashboard/qengine_startup.py'
        & $dashboardPython -B $qwenStartup
        if ($LASTEXITCODE) { throw 'The QEngine 1.7.1 start command failed.' }
    }
    Wait-Ready 'Qwen Observatory' "$dashboard/api/health" 30 { param($result) $result.service -eq 'qwen-observatory' }
    Wait-Ready 'Qwen' "$qwen/health" 900 {
        param($result)
        if ($result.status -eq 'ok') { return $true }
        $state = wsl.exe @wsl /usr/bin/python3 -B $control status
        if ($LASTEXITCODE -or $state -ne 'running') {
            throw 'The managed QEngine process stopped before becoming ready.'
        }
        return $false
    }
    if ($modelId -cnotin (Get-Health "$qwen/v1/models").data.id) {
        throw "QEngine on port 18080 is serving a different model. Expected $modelId."
    }

    $adapterStarter = Join-Path $env:USERPROFILE '.codex/qwen-home/Start-ResponsesAdapter.ps1'
    & $adapterStarter -QEngine -Port 18486 -UpstreamPort 18080
    if ($LASTEXITCODE) { throw 'The Codex Responses adapter start command failed.' }
    Wait-Ready 'Codex Responses adapter' "$adapter/codex-qwen-proxy" 15 {
        param($result)
        $result.service -eq 'codex-qwen-responses' -and $result.version -eq 12 -and $result.upstream_port -eq 18080
    }
    Write-Host "Codex provider: $adapter/v1 (Responses), model: $modelId"
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    [Console]::Error.WriteLine('QEngine startup log in WSL: /opt/qengine-1.7.1/dashboard-launch.log')
    exit 1
}
