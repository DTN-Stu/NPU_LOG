import re, sys

p = sys.argv[1] if len(sys.argv) > 1 else r"c:\Users\nguyen\Desktop\NPU_LOG\07_pnr\log8llm_top\gls_power\ptpx_reports_fixed_sram\ptpx_power_hier.rpt"
with open(p, "r") as f:
    lines = f.readlines()

tot_mw = None
top_blocks = {}
core_blocks = {}
in_core = False
for line in lines:
    m0 = re.match(r"^log8llm_top\s+\S+\s+\S+\s+\S+\s+(\S+)\s+100\.0", line)
    if m0:
        tot_mw = float(m0.group(1)) * 1e3
        continue
    m1 = re.match(r"^  (\S+)\s+\([^)]+\)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", line)
    if m1:
        name, ip, sp, lp, tp, pct = m1.groups()
        top_blocks[name] = (float(ip)*1e3, float(sp)*1e3, float(lp)*1e3, float(tp)*1e3, float(pct))
        in_core = (name == "u_core")
        continue
    if in_core:
        m2 = re.match(r"^    (\S+)\s+\([^)]+\)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", line)
        if m2:
            name, ip, sp, lp, tp, pct = m2.groups()
            core_blocks[name] = (float(ip)*1e3, float(sp)*1e3, float(lp)*1e3, float(tp)*1e3, float(pct))

if tot_mw is None:
    tot_mw = 97.5
sum_top = sum(v[3] for v in top_blocks.values())
top_glue = tot_mw - sum_top
print(f"Report: {p}")
print(f"Total top (from report): {tot_mw:.4f} mW  (256 GOPS Peak -> {256.0/tot_mw:.2f} TOPS/W)")
print(f"Sum of 14 u_* blocks:    {sum_top:.4f} mW  -> Top clock/glue = {top_glue:.4f} mW ({top_glue/tot_mw*100:.2f}%)")

print("\n--- Top-level modules (mW) ---")
for k, v in sorted(top_blocks.items(), key=lambda x: -x[1][3]):
    print(f"  {k:<20s}: Int={v[0]:7.4f}  Sw={v[1]:7.4f}  Leak={v[2]:7.4f}  Total={v[3]:7.4f} mW  ({v[3]/tot_mw*100:5.2f}%)")

core_tot = top_blocks["u_core"][3]
sum_core_sub = sum(v[3] for v in core_blocks.values())
core_glue = core_tot - sum_core_sub
print(f"\n--- u_core sub-blocks (Total u_core = {core_tot:.4f} mW, {core_tot/tot_mw*100:.2f}%) ---")
for k, v in sorted(core_blocks.items(), key=lambda x: -x[1][3]):
    print(f"  {k:<20s}: Int={v[0]:7.4f}  Sw={v[1]:7.4f}  Leak={v[2]:7.4f}  Total={v[3]:7.4f} mW  ({v[3]/tot_mw*100:5.2f}%)")
print(f"  core_glue           : Total={core_glue:7.4f} mW  ({core_glue/tot_mw*100:5.2f}%)")

print(f"\n--- Table VIII Groupings (mW & % of {tot_mw:.2f} mW) ---")
groups = [
    ("u_tcdm (32x 6T SRAM)", ["u_tcdm"]),
    ("u_core (total)", ["u_core"]),
    ("u_sfu + u_sfu_fused_fifo", ["u_sfu", "u_sfu_fused_fifo"]),
    ("u_wt + u_act + u_read_256b + u_write_out", ["u_wt_streamer", "u_act_streamer", "u_read_256b", "u_write_out"]),
    ("u_dma", ["u_dma"]),
    ("u_v_transpose + u_v_trans_ctrl", ["u_v_transpose", "u_v_trans_ctrl"]),
    ("u_interconnect", ["u_interconnect"]),
    ("u_slq_encoder", ["u_slq_encoder"]),
    ("u_tile_fsm", ["u_tile_fsm"]),
]
for label, keys in groups:
    s = sum(top_blocks[k][3] for k in keys)
    print(f"  {label:<42s}: {s:7.4f} mW  ({s/tot_mw*100:5.2f}%)")
print(f"  Top Clock Tree & Glue                     : {top_glue:7.4f} mW  ({top_glue/tot_mw*100:5.2f}%)")
print(f"  u_tile_fsm + Top Clock & Glue             : {top_blocks['u_tile_fsm'][3]+top_glue:7.4f} mW  ({(top_blocks['u_tile_fsm'][3]+top_glue)/tot_mw*100:5.2f}%)")
