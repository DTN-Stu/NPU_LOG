param(
    [switch]$DumpSaif,
    [switch]$SkipCompile
)
$ErrorActionPreference = "Stop"
Set-Location "c:\Users\nguyen\Desktop\NPU_LOG\07_pnr\log8llm_top\gls_power"

# Windows QuestaSim license (matching sim/run_questa.ps1)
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
    if (Test-Path "work") { Remove-Item -Recurse -Force "work" }
    & $Vlib work

    $t0 = Get-Date
    Write-Host "[1/3] Compiling log8llm_top_pnr.v + ASAP7/SRAM libs with vlog..."
    & $Vlog -sv -64 -timescale 1ns/1ps +nospecify +notimingchecks +define+FUNCTIONAL -suppress 2583,2685,2244,2181 -f filelist_gls.f | Tee-Object -FilePath "vlog_gls.log"
    if ($LASTEXITCODE -ne 0) { throw "vlog failed with $LASTEXITCODE" }
    $t_vlog = ((Get-Date) - $t0).TotalSeconds
    Write-Host ("VLOG_WALL_SEC={0:F2}" -f $t_vlog)
}

if ($DumpSaif) {
    $t1 = Get-Date
    Write-Host "[2/3] Optimizing with vopt (-O5 +acc=rn for full hierarchical SAIF)..."
    & $Vopt -64 -O5 +acc=rn -suppress 7061,2718,2685,2583 tb_log8llm_e2e_verify_gls -o opt_gls_saif | Tee-Object -FilePath "vopt_saif.log"
    if ($LASTEXITCODE -ne 0) { throw "vopt failed with $LASTEXITCODE" }
    $t_vopt = ((Get-Date) - $t1).TotalSeconds
    Write-Host ("VOPT_SAIF_WALL_SEC={0:F2}" -f $t_vopt)

    $t2 = Get-Date
    Write-Host "[3/3] Running vsim + full hierarchical SAIF capture..."
    $doCmd = "power add -in -inout -out -internal -r /tb_log8llm_e2e_verify_gls/dut/*; run -all; power report -all -bsaif log8llm_top_e2e.saif; quit -f"
    & $Vsim -c -64 -t 1ps -onfinish stop opt_gls_saif -do $doCmd | Tee-Object -FilePath "vsim_saif.log"
    if ($LASTEXITCODE -ne 0) { throw "vsim failed with $LASTEXITCODE" }
    $t_vsim = ((Get-Date) - $t2).TotalSeconds
    Write-Host ("VSIM_SAIF_WALL_SEC={0:F2}" -f $t_vsim)
} else {
    if (-not $SkipCompile) {
        $t1 = Get-Date
        Write-Host "[2/3] Optimizing with vopt (-O5)..."
        & $Vopt -64 -O5 -suppress 7061,2718,2685,2583 tb_log8llm_e2e_verify_gls -o opt_gls | Tee-Object -FilePath "vopt_gls.log"
        if ($LASTEXITCODE -ne 0) { throw "vopt failed with $LASTEXITCODE" }
        $t_vopt = ((Get-Date) - $t1).TotalSeconds
        Write-Host ("VOPT_WALL_SEC={0:F2}" -f $t_vopt)
    }

    $t2 = Get-Date
    Write-Host "[3/3] Running vsim (functional zero-delay 500 MHz)..."
    & $Vsim -c -64 -t 1ps opt_gls -do "run -all; quit -f" | Tee-Object -FilePath "vsim_gls.log"
    if ($LASTEXITCODE -ne 0) { throw "vsim failed with $LASTEXITCODE" }
    $t_vsim = ((Get-Date) - $t2).TotalSeconds
    Write-Host ("VSIM_WALL_SEC={0:F2}" -f $t_vsim)
}
