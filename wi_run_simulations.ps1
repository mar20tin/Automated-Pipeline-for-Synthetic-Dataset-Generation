# wi_run_simulations.ps1  -  ray tracing per minute (wibatch)
#
# Layout for the pipeline: wibatch writes the .p2m files DIRECTLY into
# EXPERIMENT<m>_<NNNNN>/, where prepare_wi_output.py looks for them.
#
# The script reports a minute as complete only if the .p2m files of THIS run
# really exist for EVERY frame with an XML. It does not just count "processed"
# (= queued) frames, but verifies the output, retries failed frames
# sequentially (up to RetryPasses times) and writes a list of the frames that
# are still missing.
#
# Stale output: before a frame is traced, its .p2m files of the run
# RunSuffix (e.g. *.r002.p2m) are deleted. A frame only counts as successful
# if wibatch has written its doa AND dod file again. Without this, a frame
# whose wibatch call fails would keep the .p2m of an earlier run (e.g. of the
# old TX position before a re-scan), pass the check and be post-processed
# with the old rays.
#
# Usage (normally started by run_pipeline.py with the values of
# project_config.py):
#   $env:REMCOMINC_LICENSE_FILE = "25000@bowie"
#   .\wi_run_simulations.ps1                 # default: minute 1
#   .\wi_run_simulations.ps1 -Minute 2       # minute 2
#   .\wi_run_simulations.ps1 -Minute 2 -Sequential   # one wibatch at a time

param(
    [int]$Minute = 1,
    # Switch instead of a [bool] parameter: a bool cannot be set to false
    # with 'powershell -File' ('-Parallel:$false' arrives as a string).
    [switch]$Sequential,
    [int]$MaxConcurrent = 60,

    # Passed on by run_pipeline.py from project_config.py.
    # The defaults are only used for a standalone call.
    [string]$ProjectRoot     = "C:\User\martin\Documents\Pipeline_final",
    [string]$StudyAreaName   = "x3d",
    [int]$FramesPerMinute    = 600,
    [int]$FrameWidth         = 5,
    # Frame name prefix (project_config.FRAME_NAME_PREFIX)
    [string]$FramePrefix     = "EXPERIMENT",
    [string]$WiBatch         = "C:\Program Files\Remcom\Wireless InSite 3.4.4\bin\calc\wibatch.exe",
    [string]$LicenseServer   = "25000@bowie",
    # WI run number of the .p2m files (project_config.P2M_RUN_SUFFIX).
    # Passed by run_pipeline.py; used to delete the old output of this run
    # and to check the new one.
    [int]$RunSuffix          = 2,

    # How often failed frames are retried (sequentially) at the end.
    [int]$RetryPasses = 2
)

$BaseDir   = Join-Path $ProjectRoot "04_wireless_insite_raw\minute_$Minute"
$RunTag    = "r{0:D3}" -f $RunSuffix      # e.g. 'r002', as in prepare_wi_output.p2m_pair
$StartIdx  = ($Minute - 1) * $FramesPerMinute + 1
$EndIdx    = $Minute * $FramesPerMinute
$Parallel  = -not $Sequential

if (-not $env:REMCOMINC_LICENSE_FILE) {
    $env:REMCOMINC_LICENSE_FILE = $LicenseServer
    Write-Host "Setting REMCOMINC_LICENSE_FILE = $LicenseServer"
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "Wireless InSite Batch  |  Minute $Minute" -ForegroundColor Cyan
Write-Host " Frames:    $StartIdx .. $EndIdx" -ForegroundColor Cyan
Write-Host " Base dir:  $BaseDir" -ForegroundColor Cyan
Write-Host " Parallel:  $Parallel  (max $MaxConcurrent jobs)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Noise filter: hides known harmless wibatch messages, colors errors,
# warnings and license messages.
function Filter-WibatchOutput {
    process {
        $line = $_.ToString()
        $noisePatterns = @(
            "QSqlQuery::exec: database not open",
            "error: 0-based create",
            "QSqlDatabasePrivate::database",
            "QSqlQuery::prepare",
            "NativeCommandError",
            "CategoryInfo",
            "FullyQualifiedErrorId"
        )
        $isNoise = $false
        foreach ($pat in $noisePatterns) {
            if ($line -match [regex]::Escape($pat)) { $isNoise = $true; break }
        }
        if (-not $isNoise) {
            if ($line -match "ERROR:")        { Write-Host $line -ForegroundColor Red }
            elseif ($line -match "WARNING:")  { Write-Host $line -ForegroundColor Yellow }
            elseif ($line -match "license|checkout|FlexLM|feature") {
                Write-Host $line -ForegroundColor Magenta   # keep license messages visible
            } else { Write-Host $line }
        }
    }
}

# Worker block for the parallel variant (background job).
# Sets the license environment variable also INSIDE the job, so that wibatch
# reliably gets a license there.
$jobScript = {
    param($exePath, $xml, $out, $prefix, $license)
    if (-not $env:REMCOMINC_LICENSE_FILE) { $env:REMCOMINC_LICENSE_FILE = $license }
    & $exePath -file $xml -outdir $out -prefix $prefix 2>&1
}

# HELPERS
# The two files stage 3a needs (same names as prepare_wi_output.p2m_pair;
# only one transmitter t001 is supported, see project_config.N_TX).
function Get-FrameP2mPaths {
    param([string]$SceneDir, [string]$ExpName)
    return @((Join-Path $SceneDir "${ExpName}.doa.t001_01.${RunTag}.p2m"),
             (Join-Path $SceneDir "${ExpName}.dod.t001_01.${RunTag}.p2m"))
}

# Success criterion: wibatch wrote the doa AND the dod file of this run
# (not empty). As the old files are deleted before the run (Remove-FrameOutput),
# both can only exist if wibatch has written them in THIS run.
function Test-FrameOutput {
    param([string]$SceneDir, [string]$ExpName)
    foreach ($f in (Get-FrameP2mPaths -SceneDir $SceneDir -ExpName $ExpName)) {
        if (-not (Test-Path $f)) { return $false }
        if ((Get-Item $f).Length -eq 0) { return $false }
    }
    return $true
}

# Deletes all .p2m files of this frame that belong to the run RunTag
# (doa, dod, paths, ... - with '.' or '_' before the run tag). The .p2m files
# of other runs are kept.
function Remove-FrameOutput {
    param([string]$SceneDir, [string]$ExpName)
    if (-not (Test-Path $SceneDir)) { return 0 }
    $old = @(Get-ChildItem -Path $SceneDir -Filter "$ExpName*.p2m" -File -ErrorAction SilentlyContinue |
             Where-Object { $_.Name -match "[._]$RunTag\.p2m$" })
    foreach ($f in $old) { Remove-Item -Path $f.FullName -Force -ErrorAction SilentlyContinue }
    return $old.Count
}

function Invoke-FrameSync {
    param([string]$Xml, [string]$Out, [string]$Exp)
    & $WiBatch -file $Xml -outdir $Out -prefix $Exp 2>&1 | Filter-WibatchOutput
}

# BUILD THE WORK LIST (and delete the old output of this run)
$work       = New-Object System.Collections.ArrayList
$skippedXml = New-Object System.Collections.ArrayList
$nDeleted   = 0

for ($i = $StartIdx; $i -le $EndIdx; $i++) {
    $num      = "{0:D$FrameWidth}" -f $i
    $expName  = "${FramePrefix}${Minute}_${num}"
    $sceneDir = Join-Path $BaseDir $expName
    $xmlFile  = Join-Path $sceneDir "${expName}.${StudyAreaName}.xml"

    if (-not (Test-Path $xmlFile)) {
        [void]$skippedXml.Add($expName)
        continue
    }
    $nDeleted += Remove-FrameOutput -SceneDir $sceneDir -ExpName $expName
    [void]$work.Add([pscustomobject]@{ Exp = $expName; Xml = $xmlFile; Out = $sceneDir })
}

Write-Host "Frames with XML: $($work.Count)   without XML: $($skippedXml.Count)" -ForegroundColor Cyan
if ($nDeleted -gt 0) {
    Write-Host "Old output of run ${RunTag}: $nDeleted .p2m file(s) deleted before the run." -ForegroundColor DarkYellow
}

# RAY-TRACING
if ($Parallel) {
    $jobs = @()   # wrapper objects with .Job and .Exp

    foreach ($w in $work) {
        Write-Host "Queue:  $($w.Exp)" -ForegroundColor Cyan
        $j = Start-Job -ScriptBlock $jobScript `
                       -ArgumentList $WiBatch, $w.Xml, $w.Out, $w.Exp, $LicenseServer
        $jobs += [pscustomobject]@{ Job = $j; Exp = $w.Exp }

        # Throttle: as long as >= MaxConcurrent jobs are running, collect the
        # finished ones. Exactly the collected jobs are removed from the
        # tracking list: filtering again by state could drop a job that
        # finished in between without receiving its output or removing it.
        while (@($jobs | Where-Object { $_.Job.State -eq 'Running' -or $_.Job.State -eq 'NotStarted' }).Count -ge $MaxConcurrent) {
            $finished = @($jobs | Where-Object { $_.Job.State -ne 'Running' -and $_.Job.State -ne 'NotStarted' })
            if ($finished.Count -gt 0) {
                foreach ($f in $finished) {
                    Receive-Job -Job $f.Job | Filter-WibatchOutput
                    Remove-Job  -Job $f.Job
                }
                $jobs = @($jobs | Where-Object { $finished -notcontains $_ })
            } else {
                Start-Sleep -Milliseconds 200
            }
        }
    }

    # Wait for ALL remaining jobs and collect them.
    if (@($jobs).Count -gt 0) {
        Write-Host "Waiting for the last $(@($jobs).Count) job(s) ..." -ForegroundColor Yellow
        Wait-Job -Job @($jobs | ForEach-Object { $_.Job }) | Out-Null
        foreach ($f in $jobs) {
            Receive-Job -Job $f.Job | Filter-WibatchOutput
            Remove-Job  -Job $f.Job
        }
    }
} else {
    foreach ($w in $work) {
        Write-Host "Run:    $($w.Exp)" -ForegroundColor Cyan
        Invoke-FrameSync -Xml $w.Xml -Out $w.Out -Exp $w.Exp
    }
}

# VERIFICATION: which frames have NO doa/dod .p2m of this run?
$failed = New-Object System.Collections.ArrayList
foreach ($w in $work) {
    if (-not (Test-FrameOutput -SceneDir $w.Out -ExpName $w.Exp)) {
        [void]$failed.Add($w)
    }
}

# RETRY (sequential) for failed frames
# Sequential, because a frequent reason for failures is license contention
# with many parallel wibatch processes
$pass = 0
while ($failed.Count -gt 0 -and $pass -lt $RetryPasses) {
    $pass++
    Write-Host "Rerun $pass (sequential) for $($failed.Count) failed frame(s) ..." -ForegroundColor Yellow
    $still = New-Object System.Collections.ArrayList
    foreach ($w in $failed) {
        Write-Host "Retry:  $($w.Exp)" -ForegroundColor Yellow
        # Remove partial output of the failed attempt (e.g. only the doa file)
        [void](Remove-FrameOutput -SceneDir $w.Out -ExpName $w.Exp)
        Invoke-FrameSync -Xml $w.Xml -Out $w.Out -Exp $w.Exp
        if (-not (Test-FrameOutput -SceneDir $w.Out -ExpName $w.Exp)) {
            [void]$still.Add($w)
        }
    }
    $failed = $still
}

# REPORT
$total   = $EndIdx - $StartIdx + 1
$okCount = $work.Count - $failed.Count

Write-Host "------------------------------------------------------------" -ForegroundColor Green
Write-Host "Minute $Minute :" -ForegroundColor Green
Write-Host " - Frames total:          $total"
Write-Host " - without XML (skip):    $($skippedXml.Count)"
Write-Host " - with Output (doa+dod): $okCount / $($work.Count)"

if ($skippedXml.Count -gt 0) {
    $skipLog = Join-Path $BaseDir "_NOXML_minute_$Minute.txt"
    $skippedXml | Set-Content -Path $skipLog -Encoding ASCII
    Write-Host "  -> $($skippedXml.Count) Frame(s) without XML (wi_create_multisim?): $skipLog" -ForegroundColor DarkYellow
}

if ($failed.Count -gt 0) {
    Write-Host "WITHOUT Output (ERROR): $($failed.Count)" -ForegroundColor Red
    $failLog = Join-Path $BaseDir "_FAILED_minute_$Minute.txt"
    @($failed | ForEach-Object { $_.Exp }) | Set-Content -Path $failLog -Encoding ASCII
    Write-Host " -> List of missing frames: $failLog" -ForegroundColor Red
    Write-Host "Main reason during parallel runs: license contention." -ForegroundColor Red
    Write-Host " -> reduce -MaxConcurrent or check available licenses." -ForegroundColor Red
    Write-Host "------------------------------------------------------------" -ForegroundColor Green
    exit 2   # run_pipeline.py: warning, minute continues with the frames that exist
} else {
    Write-Host "All frames with XML have an output. Minute successful." -ForegroundColor Green
    Write-Host "------------------------------------------------------------" -ForegroundColor Green
    exit 0
}
