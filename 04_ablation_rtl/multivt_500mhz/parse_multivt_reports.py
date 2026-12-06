"""
Parse ASAP7 7nm Multi-Vt (500 MHz, TT 0.7V 25C) DC Synthesis & SAIF Power reports
across Stages 1, 2, and 3 in 04_ablation_rtl/multivt_500mhz/.
"""
import re
from pathlib import Path

STAGE1_CONFIGS = [
    ("C1: MXFP4 + FP32 + FF",           "cfg1_mxfp4_g16_fp32_ff",     "u_ff_acc"),
    ("C2: NVFP4 + FP32 + FF",           "cfg2_nvfp4_fp32_ff",         "u_ff_acc"),
    ("C3: Log8 + FP32 + FF",            "cfg6_log8_fp32_ff",          "u_ff_acc"),
    ("C4: Log8 + INT32 Lazy + FF",      "cfg4_log8_int32_lazy_ff",    "u_core/u_acc"),
    ("C5: Log8 + INT32 Lazy + D-Latch", "cfg5_log8_int32_lazy_latch", "u_core/u_acc"),
    ("B1: FP8 (E4M3) + FP32 + FF",      "cfg_fp8_e4m3_fp32_ff",       "u_ff_acc"),
    ("B2: FP16 + FP32 + FF",            "cfg_fp16_fp32_ff",           "u_ff_acc"),
]

STAGE2_CONFIGS = [
    ("Log8 Dynamic Quantizer (SLQ, 16-lane)",  "log_quantizer"),
    ("NVFP4 Dynamic Quantizer (16-lane)",      "nvfp4_dyn_quantizer"),
]

STAGE3_CONFIGS = [
    ("Log8LLM [C3] Exp-Free Attn Engine (16-lane)", "log8llm_c3_attn_engine"),
    ("PULP SoftEx BF16 Datapath (16-lane)",         "softex_datapath_16lane_wrap"),
]

TOPS = 0.256  # 256 MACs/cycle * 2 OPs/MAC * 0.5 GHz


def parse_area(path: Path) -> dict:
    if not path.exists():
        return {"total": 0.0, "comb": 0.0, "seq": 0.0, "macro": 0.0}
    txt = path.read_text(errors="ignore")
    total = re.search(r"Total cell area:\s+([\d.]+)", txt)
    comb  = re.search(r"Combinational area:\s+([\d.]+)", txt)
    seq   = re.search(r"Noncombinational area:\s+([\d.]+)", txt)
    macro = re.search(r"Macro/Black Box area:\s+([\d.]+)", txt)
    return {
        "total": float(total.group(1)) if total else 0.0,
        "comb":  float(comb.group(1))  if comb  else 0.0,
        "seq":   float(seq.group(1))   if seq   else 0.0,
        "macro": float(macro.group(1)) if macro else 0.0,
    }


def parse_hier_area(path: Path, inst: str) -> float:
    if not path.exists():
        return 0.0
    txt = path.read_text(errors="ignore")
    if inst == "u_core/u_acc":
        m = re.search(r"^\s*u_core/(?:GEN_ACC_[A-Z_]+\.)?u_acc\s+([\d.]+)", txt, re.MULTILINE)
    else:
        m = re.search(rf"^\s*{re.escape(inst)}\s+([\d.]+)", txt, re.MULTILINE)
    return float(m.group(1)) if m else 0.0


def parse_qor(path: Path) -> dict:
    if not path.exists():
        return {"wns": float("nan"), "tns": float("nan"), "leaf_cells": 0}
    txt = path.read_text(errors="ignore")
    wns = re.search(r"Critical Path Slack:\s+([-+]?[\d.]+)", txt)
    tns = re.search(r"Total Negative Slack:\s+([-+]?[\d.]+)", txt)
    leaf = re.search(r"Leaf Cell Count:\s+(\d+)", txt)
    return {
        "wns": float(wns.group(1)) if wns else float("nan"),
        "tns": float(tns.group(1)) if tns else float("nan"),
        "leaf_cells": int(leaf.group(1)) if leaf else 0,
    }


def parse_vt(path: Path) -> dict:
    if path.exists():
        txt = path.read_text(errors="ignore")
        rvt = lvt = slvt = 0.0
        for line in txt.splitlines():
            if line.strip().startswith("Total") and (rvt > 0.0 or lvt > 0.0 or slvt > 0.0):
                break
            m = re.match(r"^\s*(RVT|LVT|SLVT)\s+[\d.]+\s+\(\s*([\d.]+)%\)", line)
            if m:
                vt, pct = m.group(1), float(m.group(2))
                if vt == "RVT":
                    rvt += pct
                elif vt == "LVT":
                    lvt += pct
                elif vt == "SLVT":
                    slvt += pct
        if rvt > 0.0 or lvt > 0.0 or slvt > 0.0:
            return {"rvt": rvt, "lvt": lvt, "slvt": slvt}
    mix_path = path.with_name(path.name.replace("_vt.rpt", "_vt_mix.txt"))
    if mix_path.exists():
        mtxt = mix_path.read_text(errors="ignore")
        mr = re.search(r"RVT=\d+\s*\(([\d.]+)%\)", mtxt)
        ml = re.search(r"LVT=\d+\s*\(([\d.]+)%\)", mtxt)
        ms = re.search(r"SLVT=\d+\s*\(([\d.]+)%\)", mtxt)
        if mr and ml and ms:
            return {"rvt": float(mr.group(1)), "lvt": float(ml.group(1)), "slvt": float(ms.group(1))}
    return {"rvt": 0.0, "lvt": 0.0, "slvt": 0.0}


def parse_power_mw(path: Path, top_name: str) -> dict:
    if not path.exists():
        return {"total": 0.0, "int": 0.0, "sw": 0.0, "leak": 0.0}
    txt = path.read_text(errors="ignore")
    dyn_u = re.search(r"Dynamic Power Units\s*=\s*1(\S+)", txt)
    leak_u = re.search(r"Leakage Power Units\s*=\s*1(\S+)", txt)
    unit_map = {"W": 1e3, "mW": 1.0, "uW": 1e-3, "nW": 1e-6, "pW": 1e-9}
    d_scale = unit_map.get(dyn_u.group(1), 1.0) if dyn_u else 1.0
    l_scale = unit_map.get(leak_u.group(1), 1e-9) if leak_u else 1e-9

    m = re.search(
        rf"^\s*{re.escape(top_name)}\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+100\.0",
        txt,
        re.MULTILINE,
    )
    if not m:
        # Fallback for report_power without -hierarchy or Total line
        m2 = re.search(r"^\s*Total\s+([\d.eE+-]+)\s+\S+\s+([\d.eE+-]+)\s+\S+\s+([\d.eE+-]+)\s+\S+\s+([\d.eE+-]+)\s+\S+", txt, re.MULTILINE)
        if not m2:
            return {"total": 0.0, "int": 0.0, "sw": 0.0, "leak": 0.0}
        return {
            "int":   float(m2.group(1)) * d_scale,
            "sw":    float(m2.group(2)) * d_scale,
            "leak":  float(m2.group(3)) * l_scale,
            "total": float(m2.group(4)) * d_scale,
        }
    return {
        "sw":    float(m.group(1)) * d_scale,
        "int":   float(m.group(2)) * d_scale,
        "leak":  float(m.group(3)) * l_scale,
        "total": float(m.group(4)) * d_scale,
    }


def main():
    base = Path(__file__).resolve().parent

    print("### Stage 1: Iso-256-MAC Core Ablation & Baselines (500 MHz, ASAP7 7nm Multi-Vt TT)")
    print("| Config | WNS (ps) | TNS (ps) | Comb (um2) | Seq (um2) | Total Area (um2) | Acc Area (um2) | DP Area (um2) | Def Pwr (mW) | Real Pwr (mW) | Unif Pwr (mW) | Area Eff (TOPS/mm2) | Real Pwr Eff (TOPS/W) | RVT/LVT/SLVT (%) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    rep1 = base / "reports"
    for label, top, acc_inst in STAGE1_CONFIGS:
        ar = parse_area(rep1 / f"{top}_area.rpt")
        acc_a = parse_hier_area(rep1 / f"{top}_area.rpt", acc_inst)
        dp_a = ar["total"] - acc_a
        qor = parse_qor(rep1 / f"{top}_qor.rpt")
        vt = parse_vt(rep1 / f"{top}_vt.rpt")
        pd = parse_power_mw(rep1 / f"{top}_power_default.rpt", top)
        pr = parse_power_mw(rep1 / f"{top}_power_saif_real.rpt", top)
        pu = parse_power_mw(rep1 / f"{top}_power_saif_uniform.rpt", top)
        aeff = (TOPS * 1e6 / ar["total"]) if ar["total"] > 0 else 0.0
        peff = (TOPS * 1e3 / pr["total"]) if pr["total"] > 0 else 0.0
        print(
            f"| {label} | {qor['wns']:+.2f} | {qor['tns']:.2f} | {ar['comb']:.2f} | {ar['seq']:.2f} | "
            f"**{ar['total']:.2f}** | {acc_a:.2f} | {dp_a:.2f} | {pd['total']:.3f} | **{pr['total']:.3f}** | "
            f"{pu['total']:.3f} | {aeff:.2f} | {peff:.2f} | {vt['rvt']:.1f}/{vt['lvt']:.1f}/{vt['slvt']:.1f} |"
        )

    print("\n### Stage 2: [C2] Dynamic Quantizers (500 MHz, ASAP7 7nm Multi-Vt TT)")
    print("| Quantizer | WNS (ps) | TNS (ps) | Leaf Cells | Comb (um2) | Seq (um2) | Total Area (um2) | Def Pwr (mW) | Real SAIF Pwr (mW) | RVT/LVT/SLVT (%) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    rep2 = base / "stage2_quant" / "reports"
    for label, top in STAGE2_CONFIGS:
        ar = parse_area(rep2 / f"{top}_area.rpt")
        qor = parse_qor(rep2 / f"{top}_qor.rpt")
        vt = parse_vt(rep2 / f"{top}_vt.rpt")
        pd = parse_power_mw(rep2 / f"{top}_power_default.rpt", top)
        pr = parse_power_mw(rep2 / f"{top}_power_saif_real.rpt", top)
        print(
            f"| {label} | {qor['wns']:+.2f} | {qor['tns']:.2f} | {qor['leaf_cells']} | "
            f"{ar['comb']:.2f} | {ar['seq']:.2f} | **{ar['total']:.2f}** | "
            f"{pd['total']:.3f} | **{pr['total']:.3f}** | {vt['rvt']:.1f}/{vt['lvt']:.1f}/{vt['slvt']:.1f} |"
        )

    print("\n### Stage 3: [C3] Softmax / Attention Engines (500 MHz, ASAP7 7nm Multi-Vt TT)")
    print("| Engine | WNS (ps) | TNS (ps) | Leaf Cells | Comb (um2) | Seq (um2) | Total Area (um2) | Def Pwr (mW) | Real SAIF Pwr (mW) | Sw/Int/Leak (mW) | RVT/LVT/SLVT (%) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    rep3 = base / "stage3_softmax" / "reports"
    for label, top in STAGE3_CONFIGS:
        ar = parse_area(rep3 / f"{top}_area.rpt")
        qor = parse_qor(rep3 / f"{top}_qor.rpt")
        vt = parse_vt(rep3 / f"{top}_vt.rpt")
        pd = parse_power_mw(rep3 / f"{top}_power_default.rpt", top)
        pr = parse_power_mw(rep3 / f"{top}_power_saif_real.rpt", top)
        p_use = pr if pr["total"] > 0 else pd
        print(
            f"| {label} | {qor['wns']:+.2f} | {qor['tns']:.2f} | {qor['leaf_cells']} | "
            f"{ar['comb']:.2f} | {ar['seq']:.2f} | **{ar['total']:.2f}** | "
            f"{pd['total']:.3f} | **{pr['total']:.3f}** | {p_use['sw']:.3f}/{p_use['int']:.3f}/{p_use['leak']:.4f} | "
            f"{vt['rvt']:.1f}/{vt['lvt']:.1f}/{vt['slvt']:.1f} |"
        )


if __name__ == "__main__":
    main()
