# run_v17_suite.ps1
# Delta V17 - Full 14-Entry Release Benchmark & Lossless Verification Suite
# Builds workspace binaries under target-cpu=native, then encodes + verifies all 14
# release targets (13 corpora, with crawl_chunk_01.txt tested under both SRP-lite
# and SRP-text) under unified suite conditions with live progress and logging.

$ErrorActionPreference = "Continue"

$RootDir    = $PSScriptRoot
$CorpusDir  = Join-Path $RootDir "TrainingCorpus"
$ScratchDir = Join-Path $RootDir "scratch"
$LogFile    = Join-Path $RootDir "local_suite_log.txt"

$EncoderExe  = Join-Path $RootDir "target\release\delta_v17.exe"
$VerifierExe = Join-Path $RootDir "target\release\decode_denc_v17.exe"

if (-not (Test-Path $ScratchDir)) {
    New-Item -ItemType Directory -Path $ScratchDir | Out-Null
}

function Write-Log {
    param([string]$Message)
    $Message | Tee-Object -FilePath $LogFile -Append
}

# Start fresh log
$StartTime = Get-Date
"================================================================================" | Out-File -FilePath $LogFile -Encoding utf8
Write-Log "DELTA V17 FULL SUITE RUN - Started: $($StartTime.ToString('yyyy-MM-dd HH:mm:ss'))"
Write-Log "Workspace: $RootDir"
Write-Log "Scratch:   $ScratchDir"
Write-Log "================================================================================"

# Step 0: Build workspace binaries (encoder + verifiers) under target-cpu=native
Write-Progress -Activity "Delta V17 Release Suite" -Status "Building workspace binaries (cargo build --release --workspace --bins)..." -PercentComplete 0
Write-Log ""
Write-Log "[BUILD] Running: cargo build --release --workspace --bins"
Push-Location $RootDir
& cargo build --release --workspace --bins 2>&1 | Tee-Object -FilePath $LogFile -Append
$BuildExit = $LASTEXITCODE
Pop-Location

if ($BuildExit -ne 0) {
    Write-Progress -Activity "Delta V17 Release Suite" -Completed
    Write-Log "[ERROR] Build failed with exit code $BuildExit. Aborting."
    exit $BuildExit
}

if (-not (Test-Path $EncoderExe) -or -not (Test-Path $VerifierExe)) {
    Write-Progress -Activity "Delta V17 Release Suite" -Completed
    Write-Log "[ERROR] Missing release binaries after build. Aborting."
    exit 1
}

# 14-Entry Release Matrix (13 corpora; crawl_chunk_01.txt tested under both SRP-lite and SRP-text)
$Corpora = @(
    @{ Name = "smollm_cosmopedia-v2.txt";       RelPath = "smollm_cosmopedia-v2.txt";      OutName = "smollm_cosmopedia_v17_native.denc"; SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $true  },
    @{ Name = "flores200_all_utf8.txt";         RelPath = "flores200_all_utf8.txt";        OutName = "flores200_all_utf8.denc";           SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "enwik8";                         RelPath = "enwik8\enwik8";                 OutName = "enwik8.denc";                       SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "rust_main_combined.txt";         RelPath = "rust_main_combined.txt";        OutName = "rust_main_combined.denc";           SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "wikitext103_full.txt";           RelPath = "wikitext103_full.txt";          OutName = "wikitext103_full.denc";             SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "enwik9";                         RelPath = "enwik9\enwik9";                 OutName = "enwik9.denc";                       SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "pile_1gb.txt";                   RelPath = "pile_1gb.txt";                  OutName = "pile_1gb.denc";                     SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "linux_combined.txt";             RelPath = "linux_combined.txt";            OutName = "linux_combined.denc";               SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "crawl_chunk_01.txt (SRP-lite)";  RelPath = "crawl_chunk_01.txt";            OutName = "crawl_chunk_01_srp_lite.denc";      SrpMode = "srp-lite"; PreEncoded = $false; KeepDenc = $false },
    @{ Name = "crawl_chunk_01.txt (SRP-text)";  RelPath = "crawl_chunk_01.txt";            OutName = "crawl_chunk_01_srp_text.denc";      SrpMode = "srp-text"; PreEncoded = $false; KeepDenc = $false },
    @{ Name = "python_codeparrot.txt";          RelPath = "python_codeparrot.txt";         OutName = "python_codeparrot.denc";            SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "fineweb_edu_10gb.txt";           RelPath = "fineweb_edu_10gb.txt";          OutName = "fineweb_edu_10gb.denc";             SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "pg19_full.txt";                  RelPath = "pg19_full.txt";                 OutName = "pg19_full.denc";                    SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false },
    @{ Name = "gutenberg_raw_hardwrapped.txt";  RelPath = "gutenberg_raw_hardwrapped.txt"; OutName = "gutenberg_raw_hardwrapped.denc";    SrpMode = "no-srp";   PreEncoded = $false; KeepDenc = $false }
)

$Total = $Corpora.Count
$Index = 0
$PassedCount = 0

foreach ($Item in $Corpora) {
    $Index++
    $Name    = $Item.Name
    $InPath  = Join-Path $CorpusDir $Item.RelPath
    $OutPath = Join-Path $ScratchDir $Item.OutName
    $SrpMode = $Item.SrpMode

    if (-not (Test-Path $InPath)) {
        Write-Progress -Activity "Delta V17 Release Suite" -Completed
        Write-Log "[ERROR] Missing input file: $InPath. Aborting."
        exit 1
    }

    $SizeGB = [Math]::Round((Get-Item $InPath).Length / 1GB, 3)
    $PctBase = [int]((($Index - 1) / $Total) * 100)

    Write-Log ""
    Write-Log "--------------------------------------------------------------------------------"
    Write-Log "[$Index/$Total] CORPUS: $Name ($SizeGB GB) [SRP=$SrpMode]"
    Write-Log "Input:  $InPath"
    Write-Log "Output: $OutPath"
    Write-Log "--------------------------------------------------------------------------------"

    # Build encoder flags and verify target path based on SRP mode
    $EncArgs = @($InPath, $OutPath)
    $VerifyTarget = $InPath
    $SrpTmpPath   = "$OutPath.srp.tmp"
    $MetaJsonPath = "$OutPath.meta.json"

    if ($SrpMode -eq "no-srp") {
        $EncArgs += @("--no-srp", "-v")
    } elseif ($SrpMode -eq "srp-lite") {
        $EncArgs += @("--keep-srp", "-v")
        $VerifyTarget = $SrpTmpPath
    } elseif ($SrpMode -eq "srp-text") {
        $EncArgs += @("--srp-text", "--keep-srp", "-v")
        $VerifyTarget = $SrpTmpPath
    }

    # 1. Encode (skip if pre-encoded Cosmopedia .denc is already present)
    if ($Item.PreEncoded -and (Test-Path $OutPath)) {
        Write-Log "[ENCODE] Reusing existing native encode on disk: $OutPath"
    } else {
        Write-Progress -Activity "Delta V17 Release Suite ($Index/$Total)" -Status "Encoding $Name ($SizeGB GB)..." -PercentComplete $PctBase
        Write-Log "[ENCODE] Running: delta_v17 $($EncArgs -join ' ')"
        & $EncoderExe @EncArgs 2>&1 | Tee-Object -FilePath $LogFile -Append
        $EncExit = $LASTEXITCODE
        if ($EncExit -ne 0) {
            Write-Progress -Activity "Delta V17 Release Suite" -Completed
            Write-Log "[FAIL] Encode failed on $Name (exit code $EncExit). Stopping; scratch preserved."
            exit $EncExit
        }
    }

    # Log provenance sidecar if SRP emitted one
    if (($SrpMode -eq "srp-lite" -or $SrpMode -eq "srp-text") -and (Test-Path $MetaJsonPath)) {
        Write-Log "[META] Provenance sidecar ($MetaJsonPath):"
        Get-Content -Path $MetaJsonPath | Tee-Object -FilePath $LogFile -Append
    }

    # 2. Verify (strict BYTES + FORMAT lossless proof against exact encoded target)
    $PctVer = [int]((($Index - 0.5) / $Total) * 100)
    Write-Progress -Activity "Delta V17 Release Suite ($Index/$Total)" -Status "Verifying $Name ($SizeGB GB)..." -PercentComplete $PctVer
    Write-Log "[VERIFY] Running: decode_denc_v17 --verify $VerifyTarget $OutPath"
    & $VerifierExe --verify $VerifyTarget $OutPath 2>&1 | Tee-Object -FilePath $LogFile -Append
    $VerExit = $LASTEXITCODE

    if ($VerExit -ne 0) {
        Write-Progress -Activity "Delta V17 Release Suite" -Completed
        Write-Log "[FAIL] Verify failed on $Name (exit code $VerExit). Stopping; scratch preserved at $OutPath."
        exit $VerExit
    }

    $PassedCount++
    Write-Log "[PASS] $Name - VERIFY BYTES: PASS & VERIFY FORMAT: PASS (exit 0)"

    # 3. Clean up scratch files after PASS (keeps D:\ QLC SLC cache clear)
    if (-not $Item.KeepDenc) {
        if (Test-Path $OutPath) {
            Remove-Item -Path $OutPath -Force
            Write-Log "[CLEAN] Removed scratch file: $OutPath"
        }
        if (Test-Path $SrpTmpPath) {
            Remove-Item -Path $SrpTmpPath -Force
            Write-Log "[CLEAN] Removed SRP temp file: $SrpTmpPath"
        }
        if (Test-Path $MetaJsonPath) {
            Remove-Item -Path $MetaJsonPath -Force
            Write-Log "[CLEAN] Removed SRP sidecar: $MetaJsonPath"
        }
    }
}

$EndTime = Get-Date
$Elapsed = $EndTime - $StartTime

Write-Progress -Activity "Delta V17 Release Suite" -Completed
Write-Log ""
Write-Log "================================================================================"
Write-Log "DELTA V17 FULL SUITE COMPLETE - $PassedCount / $Total PASSED (100% LOSSLESS)"
Write-Log "Finished: $($EndTime.ToString('yyyy-MM-dd HH:mm:ss')) (Total elapsed: $([Math]::Round($Elapsed.TotalSeconds, 1))s)"
Write-Log "Log saved to: $LogFile"
Write-Log "================================================================================"
