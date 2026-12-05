#!/bin/bash
set -e
HGFS_GLS=/mnt/hgfs/NPU_LOG/07_pnr/log8llm_top/gls_power
LC=/EDA/Synopsys/libcompiler_v201806/bin/lc_shell
PT=/EDA/Synopsys/pt_v201806/bin/pt_shell

mkdir -p /tmp/ptpx_run/sram_lib_fixed /tmp/ptpx_run/reports_fixed_sram
cp -f "$HGFS_GLS/sram_lib_fixed/srambank_256x4x72_6t122.lib" /tmp/ptpx_run/sram_lib_fixed/
cp -f "$HGFS_GLS/run_ptpx_fixed_sram.tcl" /tmp/ptpx_run/

cd /tmp/ptpx_run/sram_lib_fixed
cat > compile_sram.tcl << 'EOF'
read_lib /tmp/ptpx_run/sram_lib_fixed/srambank_256x4x72_6t122.lib
write_lib srambank_256x4x72_6t122 -format db -output /tmp/ptpx_run/sram_lib_fixed/srambank_256x4x72_6t122.db
exit
EOF

echo "=== [1/2] Compiling fixed SRAM .lib -> .db with lc_shell ==="
nice -n 10 $LC -f /tmp/ptpx_run/sram_lib_fixed/compile_sram.tcl < /dev/null > /tmp/ptpx_run/reports_fixed_sram/lc_compile.log 2>&1
lc_rc=$?
echo "LC_RC=$lc_rc"
tail -n 20 /tmp/ptpx_run/reports_fixed_sram/lc_compile.log
if [ $lc_rc -ne 0 ]; then
    cp -f /tmp/ptpx_run/reports_fixed_sram/lc_compile.log "$HGFS_GLS/ptpx_reports_fixed_sram/"
    exit $lc_rc
fi
cp -f /tmp/ptpx_run/sram_lib_fixed/srambank_256x4x72_6t122.db "$HGFS_GLS/sram_lib_fixed/"

cd /tmp/ptpx_run
echo "=== [2/2] Running PrimeTime PX (pt_shell, single-core, nice -n 10) ==="
t0=$(date +%s)
nice -n 10 $PT -f /tmp/ptpx_run/run_ptpx_fixed_sram.tcl < /dev/null > /tmp/ptpx_run/reports_fixed_sram/ptpx_run.log 2>&1
pt_rc=$?
t1=$(date +%s)
echo "PTPX_FIXED_WALL_SEC=$((t1 - t0)) PT_RC=$pt_rc"

cp -rf /tmp/ptpx_run/reports_fixed_sram/* "$HGFS_GLS/ptpx_reports_fixed_sram/"
tail -n 25 /tmp/ptpx_run/reports_fixed_sram/ptpx_run.log
exit $pt_rc
