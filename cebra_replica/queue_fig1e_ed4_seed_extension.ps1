param([switch]$Resume, [switch]$MetricsOnly)

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$QueueRoot = Join-Path $ProjectRoot 'results/stime_condivise_1e_ext4_2d/seed_extension_10seed'
$PivaeOutputRoot = Join-Path $ProjectRoot 'results/rat_paper_fig1e_ed4_10seed_v2/pivae_extension_1000ep_seed48_51'
$MetricsScript = Join-Path $ProjectRoot 'cebra_replica/rat_rebuild_1e_ed4_metrics_10seed.py'
$CampaignScript = Join-Path $ProjectRoot 'cebra_replica/rat_paper_fig1e_ed4_pivae_campaign.py'
$PivaePython = 'C:\Users\loren\miniconda3\envs\pivae_tf\python.exe'
$CebraPython = 'C:\Users\loren\miniconda3\envs\cebra\python.exe'
$GpuBootstrap = Join-Path $ProjectRoot 'cebra_replica/pivae_gpu_runtime.py'
$GpuRuntime = Join-Path $QueueRoot 'runtime_gpu_dlls'
$UmapPid = 103268
$UmapStarted = [datetime]'2026-11-16 19:05:02'
$UmapMarker = Join-Path $ProjectRoot 'results/rat_paper_replication_2023_v1/ED3/manifold/umap/buddy/window10_flat/seed_42/RUNNING.json'
$QueueLog = Join-Path $QueueRoot 'queue.log'
$StatePath = Join-Path $QueueRoot 'QUEUE_STATE.json'

New-Item -ItemType Directory -Path $QueueRoot -Force | Out-Null

function Write-QueueLog([string]$Message) {
    $Line = "[$((Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))] $Message"
    Add-Content -LiteralPath $QueueLog -Value $Line -Encoding utf8
    Write-Output $Line
}

function Set-QueueState([string]$Status, [string]$Stage, [string]$Detail) {
    $Record = [ordered]@{
        status = $Status
        stage = $Stage
        detail = $Detail
        updated_local = (Get-Date).ToString('o')
        waiting_for_pid = $UmapPid
        pivae_output_root = $PivaeOutputRoot
        metric_output_root = (Join-Path $QueueRoot 'run_001')
        no_plots = $true
        soft_time_only_included = $false
    }
    $Record | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $StatePath -Encoding utf8
}

try {
    if (!(Test-Path -LiteralPath $PivaePython)) { throw "Missing pivae_tf interpreter: $PivaePython" }
    if (!(Test-Path -LiteralPath $CebraPython)) { throw "Missing cebra interpreter: $CebraPython" }
    if (!(Test-Path -LiteralPath $CampaignScript)) { throw "Missing piVAE campaign runner: $CampaignScript" }
    if (!(Test-Path -LiteralPath $MetricsScript)) { throw "Missing 10-seed metric scorer: $MetricsScript" }

    if (!$MetricsOnly) {
    Set-QueueState 'waiting' 'wait_for_umap_ed3' 'Wait for the active ED3 Buddy UMAP process before starting the 1E/ED4 seed extension.'
    Write-QueueLog "Queued: wait for ED3 UMAP PID $UmapPid, then fit piVAE seeds 48-51 at 1000 epochs, score existing 10-seed fits, and package CSV/provenance outputs."

    $NextHeartbeat = (Get-Date).AddMinutes(10)
    while ($true) {
        $Process = Get-Process -Id $UmapPid -ErrorAction SilentlyContinue
        $IsTargetUmap = $false
        if ($Process -and $Process.Path -eq $CebraPython -and $Process.StartTime -le $UmapStarted.AddMinutes(1)) {
            $IsTargetUmap = $true
        }
        if (!$IsTargetUmap) { break }
        if ((Get-Date) -ge $NextHeartbeat) {
            Write-QueueLog "Still waiting for UMAP PID $UmapPid; no 1E/ED4 fit has started."
            $NextHeartbeat = (Get-Date).AddMinutes(10)
        }
        Start-Sleep -Seconds 30
    }

    $UmapStatus = 'no final manifest found'
    $UmapManifest = Join-Path (Split-Path -Parent $UmapMarker) 'manifest.json'
    if (Test-Path -LiteralPath $UmapManifest) {
        try { $UmapStatus = (Get-Content -LiteralPath $UmapManifest -Raw -Encoding utf8 | ConvertFrom-Json).status }
        catch { $UmapStatus = 'manifest unreadable' }
    }
    Write-QueueLog "ED3 UMAP process ended; Buddy manifest status: $UmapStatus. Continue with the independent 1E/ED4 queue."

    if ((Test-Path -LiteralPath $PivaeOutputRoot) -and !$Resume) {
        $Contents = @(Get-ChildItem -LiteralPath $PivaeOutputRoot -Force -ErrorAction SilentlyContinue)
        if ($Contents.Count -gt 0) { throw "PiVAE extension output already contains files; inspect before resuming: $PivaeOutputRoot" }
    }
    $LockPath = Join-Path $PivaeOutputRoot 'RUNNING.lock'
    if (Test-Path -LiteralPath $LockPath) {
        $LockRecord = Get-Content -LiteralPath $LockPath -Raw -Encoding utf8 | ConvertFrom-Json
        if (Get-Process -Id $LockRecord.pid -ErrorAction SilentlyContinue) {
            throw "A piVAE campaign already holds the lock: PID $($LockRecord.pid)"
        }
        Copy-Item -LiteralPath $LockPath -Destination (Join-Path $QueueRoot "STALE_LOCK_$($LockRecord.pid).json") -Force
        Remove-Item -LiteralPath $LockPath
        Write-QueueLog "Archived and removed stale lock for terminated piVAE PID $($LockRecord.pid)."
    }
    Set-QueueState 'running' 'fit_pivae_seed48_51' '48 piVAE fits, rats x folds x seeds 48-51, 1000 epochs; q(z|x) and q(z|x,u) both come from each fit.'
    Write-QueueLog 'Starting the 48 missing piVAE fits in pivae_tf with 1000 epochs and the existing 1E/ED4 configuration.'
    if (!(Test-Path -LiteralPath (Join-Path $GpuRuntime 'zlibwapi.dll'))) { throw 'Missing qualified zlib GPU runtime DLL.' }
    $PivaeArguments = @('-u', ('"' + $GpuBootstrap + '"'), '--runtime-dir', ('"' + $GpuRuntime + '"'),
        ('"' + $CampaignScript + '"'), '--execute', '--seeds', '48', '49', '50', '51',
        '--campaign-label', 'rat_paper_fig1e_ed4_10seed_extension_seed48_51_1000ep',
        '--output-root', ('"' + $PivaeOutputRoot + '"'))
    $PivaeStdout = Join-Path $QueueRoot 'pivae_fit.stdout.log'
    $PivaeStderr = Join-Path $QueueRoot 'pivae_fit.stderr.log'
    $PivaeProcess = Start-Process -FilePath $PivaePython -ArgumentList $PivaeArguments -WindowStyle Hidden -PassThru -RedirectStandardOutput $PivaeStdout -RedirectStandardError $PivaeStderr
    Write-QueueLog "piVAE worker started: PID $($PivaeProcess.Id). Epoch progress is recorded in PROGRESS.json and training_history.csv."
    $LastProgressSignature = ''
    $LastProgressTime = Get-Date
    $NextProgressHeartbeat = (Get-Date).AddSeconds(60)
    while (!$PivaeProcess.HasExited) {
        Start-Sleep -Seconds 15
        $CampaignStatePath = Join-Path $PivaeOutputRoot 'CAMPAIGN_STATE.json'
        $Completed = 0
        if (Test-Path -LiteralPath $CampaignStatePath) {
            try { $Completed = (Get-Content -LiteralPath $CampaignStatePath -Raw -Encoding utf8 | ConvertFrom-Json).completed_fits } catch {}
        }
        $Histories = @(Get-ChildItem -LiteralPath (Join-Path $PivaeOutputRoot 'runs') -Filter 'training_history.csv' -File -Recurse -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending)
        $EpochLine = ''
        $HistoryPath = $null
        if ($Histories.Count -gt 0) {
            $HistoryPath = $Histories[0].FullName
            $EpochLine = [string](Get-Content -LiteralPath $HistoryPath -Tail 1 -ErrorAction SilentlyContinue)
        }
        $Signature = "$Completed|$HistoryPath|$EpochLine"
        if ($Signature -ne $LastProgressSignature) {
            $LastProgressSignature = $Signature
            $LastProgressTime = Get-Date
        }
        $Progress = [ordered]@{ updated_local = (Get-Date).ToString('o'); worker_pid = $PivaeProcess.Id;
            completed_fits = $Completed; planned_fits = 48; latest_history = $HistoryPath;
            latest_epoch_csv = $EpochLine; last_training_progress_local = $LastProgressTime.ToString('o') }
        $Progress | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $QueueRoot 'PROGRESS.json') -Encoding utf8
        if ((Get-Date) -ge $NextProgressHeartbeat) {
            Write-QueueLog "piVAE progress: $Completed/48 fits complete; latest epoch CSV: $EpochLine"
            $NextProgressHeartbeat = (Get-Date).AddSeconds(60)
        }
        if (!$PivaeProcess.HasExited -and ((Get-Date) - $LastProgressTime).TotalMinutes -gt 10) {
            Stop-Process -Id $PivaeProcess.Id -Force
            throw 'piVAE worker produced no epoch or completed-fit progress for ten minutes; stopped for inspection.'
        }
        $PivaeProcess.Refresh()
    }
    $PivaeProcess.WaitForExit()
    $PivaeExit = $PivaeProcess.ExitCode
    if ($null -ne $PivaeExit -and $PivaeExit -ne 0) { throw "piVAE extension exited with code $PivaeExit" }
    if ($null -eq $PivaeExit) { Write-QueueLog 'Windows returned no worker exit code; checking the complete campaign manifest directly.' }
    }
    $CampaignFinal = Get-Content -LiteralPath (Join-Path $PivaeOutputRoot 'CAMPAIGN_STATE.json') -Raw -Encoding utf8 | ConvertFrom-Json
    if ($CampaignFinal.status -ne 'complete' -or $CampaignFinal.completed_fits -ne 48) {
        throw "piVAE campaign incomplete: $($CampaignFinal.completed_fits)/48, status $($CampaignFinal.status)"
    }
    if ($MetricsOnly) { Write-QueueLog 'Metrics-only recovery: 48/48 piVAE fits already complete; no fit command was executed.' }

    Set-QueueState 'running' 'score_all_models_10seed' 'Score frozen 10-seed embeddings for all active methods; retain train consistency and held-out decoding; no figure rendering.'
    Write-QueueLog 'piVAE seed extension complete; scoring all active 1E/ED4 methods from frozen embeddings. Soft time_only and plots are excluded.'
    & $CebraPython -u $MetricsScript
    $MetricExit = $LASTEXITCODE
    if ($MetricExit -ne 0) { throw "10-seed metric scoring exited with code $MetricExit" }

    $MetricRunRoot = Join-Path $QueueRoot 'run_001'
    $SharedOutputs = @('embedding_inventory.csv', 'heldout_decoding.csv', 'train_run_consistency.csv',
                       'train_cross_subject_consistency.csv', 'cross_subject_blockers.csv', 'manifest.json')
    $Figure1eTarget = Join-Path $ProjectRoot 'results/figura_1/fig1e/output/metriche/seed_extension_10seed/run_001'
    $Ext4Target = Join-Path $ProjectRoot 'results/figura_1/ext4/output/metriche/seed_extension_10seed/run_001'
    foreach ($Target in @($Figure1eTarget, $Ext4Target)) {
        if (Test-Path -LiteralPath $Target) { throw "Figure output destination already exists; inspect before replacing: $Target" }
    }
    Set-QueueState 'running' 'package_figure_outputs' 'Copy the shared metrics/provenance into the Figure 1E and ED4 output compartments.'
    foreach ($Target in @($Figure1eTarget, $Ext4Target)) {
        New-Item -ItemType Directory -Path $Target -Force | Out-Null
        foreach ($Name in $SharedOutputs) {
            $Source = Join-Path $MetricRunRoot $Name
            if (Test-Path -LiteralPath $Source) { Copy-Item -LiteralPath $Source -Destination $Target }
        }
    }

    Set-QueueState 'complete' 'complete' 'piVAE seeds 48-51 fitted; 10-seed all-active-method score tables and provenance saved centrally and in Figure 1E/ED4 metric folders.'
    Write-QueueLog 'Queue complete. Metrics and provenance are in the shared seed_extension_10seed/run_001 folder and the Figure 1E/ED4 output compartments. No plots were generated.'
}
catch {
    Set-QueueState 'failed' 'failed' $_.Exception.Message
    Write-QueueLog "FAILED: $($_.Exception.Message)"
    throw
}
