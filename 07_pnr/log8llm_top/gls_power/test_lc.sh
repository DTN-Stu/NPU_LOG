#!/bin/bash
cd /tmp/ptpx_run/sram_lib_fixed
tr -d '\r' < srambank_256x4x72_6t122.lib > fixed_lf.lib

echo "=== Test 1: lc_shell -shell lc_shell on fixed_lf.lib ==="
nice -n 10 /EDA/Synopsys/libcompiler_v201806/bin/lc_shell -shell lc_shell -x "read_lib /tmp/ptpx_run/sram_lib_fixed/fixed_lf.lib; write_lib srambank_256x4x72_6t122 -format db -output /tmp/ptpx_run/sram_lib_fixed/srambank_lc1.db; exit" < /dev/null 2>&1
ls -lh /tmp/ptpx_run/sram_lib_fixed/srambank_lc1.db 2>/dev/null || true

if [ ! -f /tmp/ptpx_run/sram_lib_fixed/srambank_lc1.db ]; then
echo "=== Test 2: reordered bus(dataout) in lc2_shell ==="
python - << 'PY'
txt = open("fixed_lf.lib").read()
i0 = txt.index("    bus (dataout) {")
i1 = txt.index("      pin (dataout[71]) {")
i2 = txt.index("      max_capacitance : 368.64;")
i3 = txt.index("    }\n  }\n}")
new_txt = txt[:i0] + txt[i0:i1] + txt[i2:i3] + txt[i1:i2] + txt[i3:]
open("test_reordered.lib", "w").write(new_txt)
PY
nice -n 10 /EDA/Synopsys/libcompiler_v201806/bin/lc_shell -x "read_lib /tmp/ptpx_run/sram_lib_fixed/test_reordered.lib; write_lib srambank_256x4x72_6t122 -format db -output /tmp/ptpx_run/sram_lib_fixed/srambank_lc2.db; exit" < /dev/null 2>&1
ls -lh /tmp/ptpx_run/sram_lib_fixed/srambank_lc2.db 2>/dev/null || true
fi
