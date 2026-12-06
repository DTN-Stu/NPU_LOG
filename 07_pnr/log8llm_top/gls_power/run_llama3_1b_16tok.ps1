param(
    [switch]$DumpSaif,
    [switch]$SkipCompile,
    [switch]$TbOnly,
    [string]$ExtraPlusArgs = "+FAST_WARMUP=1 +DRAM_BW_MBPS=25600"
)
$ErrorActionPreference = "Stop"
Set-Location "c:\Users\nguyen\Desktop\NPU_LOG\07_pnr\log8llm_top\gls_power"

$License = "C:\MentorGraphics\Install\License\license.dat"
if (Test-Path $License) {
    $env:MGLS_LICENSE_FILE = $License
    $env:LM_LICENSE_FILE   = $License
}

$Vlib = "C:\questasim64_2024.1\win64\vlib.exe"
$Vlog = "C:\questasim64_2024.1\win64\vlog.exe"
$Vopt = "C:\questasim64_2024.1\win64\vopt.exe"
$Vsim = "C:\questasim64_2024.1\win64\vsim.exe"

if (-not $SkipCompile) {
    if (-not (Test-Path "work_1b")) {
        & $Vlib work_1b
    }
    $t0 = Get-Date
    if ($TbOnly) {
        Write-Host "[1/3] Recompiling testbench only into work_1b..."
        & $Vlog -work work_1b -sv -64 -timescale 1ns/1ps -suppress 2583,2685,2244,2181 tb_log8llm_llama3_1b_prefill_window_gls.sv | Tee-Object -FilePath "vlog_1b_tb.log"
    } else {
        Write-Host "[1/3] Compiling Llama-3.2-1B Windowed GLS..."
        & $Vlog -work work_1b -sv -64 -timescale 1ns/1ps +nospecify +notimingchecks +define+FUNCTIONAL -suppress 2583,2685,2244,2181 -f filelist_llama3_1b_window.f | Tee-Object -FilePath "vlog_1b.log"
    }
    if ($LASTEXITCODE -ne 0) { throw "vlog failed with $LASTEXITCODE" }
    Write-Host ("VLOG_1B_WALL_SEC={0:F2}" -f ((Get-Date) - $t0).TotalSeconds)
}

if ($DumpSaif) {
    $t1 = Get-Date
    Write-Host "[2/3] Optimizing with vopt (-O5 +acc=rn)..."
    & $Vopt -work work_1b -64 -O5 +acc=rn -suppress 7061,2718,2685,2583 tb_log8llm_llama3_1b_prefill_window_gls -o opt_1b_16tok_saif | Tee-Object -FilePath "vopt_1b_16tok_saif.log"
    if ($LASTEXITCODE -ne 0) { throw "vopt failed with $LASTEXITCODE" }
    Write-Host ("VOPT_16TOK_SAIF_WALL_SEC={0:F2}" -f ((Get-Date) - $t1).TotalSeconds)

    $t2 = Get-Date
    Write-Host "[3/3] Running vsim + 16-Distinct-Token SAIF capture (+SAIF_WIN=1 $ExtraPlusArgs)..."
    $doCmd = "run -all; power add -in -inout -out -internal -r /tb_log8llm_llama3_1b_prefill_window_gls/dut/*; run -all; power off; power report -all -bsaif log8llm_top_llama3_1b_16tok.saif; quit -f"
    $vsimArgs = @("-lib", "work_1b", "-c", "-64", "-t", "1ps", "-onfinish", "stop", "opt_1b_16tok_saif", "+SAIF_WIN=1")
    if ($ExtraPlusArgs -ne "") { $vsimArgs += ($ExtraPlusArgs -split "\s+") }
    $vsimArgs += @("-do", $doCmd)
    & $Vsim @vsimArgs | Tee-Object -FilePath "vsim_1b_16tok_saif.log"
    if ($LASTEXITCODE -ne 0) { throw "vsim failed with $LASTEXITCODE" }
    Write-Host ("VSIM_16TOK_SAIF_WALL_SEC={0:F2}" -f ((Get-Date) - $t2).TotalSeconds)
} else {
    $t1 = Get-Date
    Write-Host "[2/3] Optimizing with vopt (-O5)..."
    & $Vopt -work work_1b -64 -O5 -suppress 7061,2718,2685,2583 tb_log8llm_llama3_1b_prefill_window_gls -o opt_1b_16tok_func | Tee-Object -FilePath "vopt_1b_16tok_func.log"
    if ($LASTEXITCODE -ne 0) { throw "vopt failed with $LASTEXITCODE" }
    Write-Host ("VOPT_16TOK_FUNC_WALL_SEC={0:F2}" -f ((Get-Date) - $t1).TotalSeconds)

    $t2 = Get-Date
    Write-Host "[3/3] Running vsim functional (-O5 $ExtraPlusArgs)..."
    $vsimArgs = @("-lib", "work_1b", "-c", "-64", "-t", "1ps", "opt_1b_16tok_func")
    if ($ExtraPlusArgs -ne "") { $vsimArgs += ($ExtraPlusArgs -split "\s+") }
    $vsimArgs += @("-do", "run -all; quit -f")
    & $Vsim @vsimArgs | Tee-Object -FilePath "vsim_1b_16tok_func.log"
    if ($LASTEXITCODE -ne 0) { throw "vsim failed with $LASTEXITCODE" }
    Write-Host ("VSIM_16TOK_FUNC_WALL_SEC={0:F2}" -f ((Get-Date) - $t2).TotalSeconds)
}
