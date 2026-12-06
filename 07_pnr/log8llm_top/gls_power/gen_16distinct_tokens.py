#!/usr/bin/env python3
"""Generate 16 genuinely distinct real Llama-3.2-1B Layer 0 post-RMSNorm Log8-FP4 tokens (18,432 B).

Outputs tile-major [128_k_blocks, 16_tokens, 9_bytes] matching TCDM_X_NORM layout (stride 0x100 per k_blk).
Asserts 100% distinctness across all 120 token pairs and validates byte alignment against existing x_norm_18kb.bin.
"""

import math
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYS_DIR = Path("/mnt/c/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem")
sys.path.insert(0, str(SYS_DIR))
from llama3_1b_e2e_verify import MODEL_ID, N_KV, PROMPT_TEXT, quant_slq_pack_blocks, read_log8_1d

OUT_BIN = Path("/mnt/c/Users/nguyen/Desktop/NPU_LOG/07_pnr/log8llm_top/gls_power/sim_vecs/x_norm_16distinct_18kb.bin")
REF_1TOK_BIN = Path("/mnt/c/Users/nguyen/Desktop/NPU_LOG/07_pnr/log8llm_top/gls_power/sim_vecs/x_norm_18kb.bin")


def main() -> None:
    print(f"[INFO] Loading {MODEL_ID} from local HF cache (CPU/GPU)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, local_files_only=True
    ).eval()

    ids = tokenizer(PROMPT_TEXT, return_tensors="pt").input_ids
    assert ids.shape[1] >= N_KV, f"Prompt too short: {ids.shape[1]}"
    ids = ids[:, -N_KV:]  # exact 32 real tokens

    layer0 = model.model.layers[0]
    with torch.no_grad():
        X_all = model.model.embed_tokens(ids)  # [1, 32, 2048] FP16
        # Take tokens 16..31 (16 distinct tokens ending at token #31)
        X_16 = X_all[0, 16:32, :].float()  # [16, 2048]
        eps = float(layer0.input_layernorm.variance_epsilon)
        gamma1 = layer0.input_layernorm.weight.detach().float()
        x_rms = (X_16 * torch.rsqrt(X_16.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.float16)
        x_norm_fp16 = (x_rms.float() * gamma1).to(torch.float16).cpu().numpy()  # [16, 2048]

    # Pairwise cosine similarity check in FP16
    x_f64 = x_norm_fp16.astype(np.float64)
    norms = np.linalg.norm(x_f64, axis=1, keepdims=True) + 1e-12
    cos_mat = (x_f64 @ x_f64.T) / (norms @ norms.T)
    triu = cos_mat[np.triu_indices(16, k=1)]
    print(f"[CHECK] FP16 post-RMSNorm pairwise CosSim across 120 pairs: min={triu.min():.4f}, mean={triu.mean():.4f}, max={triu.max():.4f}")

    # Quantize [16, 128, 16] via bit-exact quant_slq_pack_blocks -> [16, 128, 9]
    packed_m_k = np.frombuffer(
        quant_slq_pack_blocks(x_norm_fp16.reshape(16 * 128, 16)), dtype=np.uint8
    ).reshape(16, 128, 9)

    # Assert all 16 token byte slices are 100% distinct
    token_bytes = [packed_m_k[m].tobytes() for m in range(16)]
    unique_count = len(set(token_bytes))
    assert unique_count == 16, f"Expected 16 unique tokens, got {unique_count}"
    print(f"[PASS] Verified 16/16 quantized tokens have distinct 1,152-byte payloads (120/120 pairs differ).")

    # Compare token m=15 (pos #31) against RTL-dumped x_norm_18kb.bin (token #31) if present
    if REF_1TOK_BIN.exists():
        ref_bytes = np.frombuffer(REF_1TOK_BIN.read_bytes(), dtype=np.uint8).reshape(128, 16, 9)
        rtl_tok31 = np.ascontiguousarray(ref_bytes[:, 0, :]).tobytes()
        py_tok31 = token_bytes[15]
        v_rtl = read_log8_1d(rtl_tok31, 0, 2048)
        v_py = read_log8_1d(py_tok31, 0, 2048)
        cos_rtl_py = float(np.dot(v_rtl, v_py) / (np.linalg.norm(v_rtl) * np.linalg.norm(v_py) + 1e-12))
        same_bytes = sum(a == b for a, b in zip(rtl_tok31, py_tok31))
        print(f"[CHECK] Token #31 Py-vs-RTL alignment: byte_match={same_bytes}/1152 ({100*same_bytes/1152:.1f}%), CosSim={cos_rtl_py:.6f}")
        assert cos_rtl_py > 0.998, f"Unexpected mismatch vs RTL x_norm_18kb.bin: {cos_rtl_py}"

    # Transpose [16, 128, 9] -> tile-major [128, 16, 9] = 18,432 bytes
    tile_major = np.ascontiguousarray(packed_m_k.transpose(1, 0, 2))
    assert tile_major.nbytes == 18432
    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    OUT_BIN.write_bytes(tile_major.tobytes())
    print(f"[DONE] Wrote {OUT_BIN} ({OUT_BIN.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
