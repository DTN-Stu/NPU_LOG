"""Standalone runner for Qwen/Qwen3-1.7B-Base full Tier-A evaluation (10 configs, seq_len=2048)."""

from pathlib import Path
import subprocess
import sys


def main() -> int:
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content")
    eval_script = here / "eval_edge_llm.py"
    out_dir = here / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run_qwen.log"

    cmd = [
        sys.executable,
        "-u",
        str(eval_script),
        "--model",
        "Qwen/Qwen3-1.7B-Base",
        "--configs",
        "fp16",
        "mxfp4_g32_floor",
        "mxfp4_g16_floor",
        "mxfp4_g16_ceil",
        "nvfp4_no_fp32",
        "nvfp4",
        "log8_fp4_exact",
        "log8_fp4",
        "log8_fp4_csd",
        "log8_fp4_expfree",
        "--eval_ppl",
        "--eval_attn_err",
        "--v_quant_axis",
        "token",
        "--base_scale_mode",
        "log2e",
        "--seq_len",
        "2048",
        "--max_chunks",
        "200",
        "--out_dir",
        str(out_dir),
    ]

    print("Running:", " ".join(cmd), flush=True)
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            logf.write(line)
            logf.flush()
        return proc.wait()


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
