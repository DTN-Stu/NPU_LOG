#!/bin/bash
set -e
HGFS_GLS=/mnt/hgfs/NPU_LOG/07_pnr/log8llm_top/gls_power
HGFS_PNR=/mnt/hgfs/NPU_LOG/07_pnr/log8llm_top
PT=/EDA/Synopsys/pt_v201806/bin/pt_shell

rm -rf /tmp/ptpx_run
mkdir -p /tmp/ptpx_run/reports

echo "=== Staging files to /tmp/ptpx_run ==="
gzip -dc "$HGFS_GLS/log8llm_top_pnr.v.gz" > /tmp/ptpx_run/log8llm_top_pnr.v
cp -f "$HGFS_GLS/log8llm_top_500m.spef.gz" /tmp/ptpx_run/
gzip -dc "$HGFS_GLS/log8llm_top_e2e.saif.gz" > /tmp/ptpx_run/log8llm_top_e2e.saif
cp -f "$HGFS_PNR/log8llm_500mhz.sdc" /tmp/ptpx_run/
cp -f "$HGFS_GLS/run_ptpx.tcl" /tmp/ptpx_run/

cd /tmp/ptpx_run
echo "=== Launching PrimeTime PX (pt_shell, single-core, nice -n 10) ==="
t0=$(date +%s)
nice -n 10 $PT -f /tmp/ptpx_run/run_ptpx.tcl < /dev/null > /tmp/ptpx_run/reports/ptpx_run.log 2>&1
rc=$?
t1=$(date +%s)
echo "PTPX_WALL_SEC=$((t1 - t0)) RC=$rc"

cp -rf /tmp/ptpx_run/reports/* "$HGFS_GLS/ptpx_reports/"
tail -n 30 /tmp/ptpx_run/reports/ptpx_run.log
exit $rc
