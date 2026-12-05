"""Unit tests for quantize_nvfp4_no_fp32 and optimized exp_free_softmax_requantizer."""

import math
import time
from typing import Optional

import torch
import torch.nn.functional as F

from quantizers import (
    CSD_Q5,
    E2M1_LEVELS,
    exp_free_softmax_requantizer,
    quantize_nvfp4,
    quantize_nvfp4_no_fp32,
)


@torch.no_grad()
def _orig_exp_free_softmax_requantizer(
    scores: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    base_scale_mode: str = "log2e",
) -> torch.Tensor:
    """Exact copy of original unchunked exp_free_softmax_requantizer for bit-exact verification."""
    orig_dtype = scores.dtype
    s = scores.float()

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            valid_mask = attn_mask.to(device=s.device)
        else:
            valid_mask = (attn_mask > -1e4).to(device=s.device)
    else:
        valid_mask = torch.ones_like(s, dtype=torch.bool)

    if base_scale_mode == "rtl_ln2":
        scale_factor = 45426.0 / 65536.0
    else:
        scale_factor = 1.0 / math.log(2.0)

    s_q16 = torch.round(s * scale_factor * 65536.0).clamp(-2147483648.0, 2147483647.0)

    block_size = 16
    k_len = s_q16.shape[-1]
    pad = (block_size - (k_len % block_size)) % block_size
    if pad > 0:
        s_q16 = F.pad(s_q16, (0, pad), value=-2147483648.0)
        valid_mask = F.pad(valid_mask, (0, pad), value=False)

    s_blk = s_q16.reshape(*s_q16.shape[:-1], -1, block_size)
    m_blk = valid_mask.reshape(*valid_mask.shape[:-1], -1, block_size)

    S_MIN = -2147483648.0
    s_masked = torch.where(m_blk, s_blk, torch.full_like(s_blk, S_MIN))

    blk_max = s_masked.max(dim=-1, keepdim=True).values
    row_max = blk_max.max(dim=-2, keepdim=True).values

    score_dist = blk_max - s_masked

    mag_idx = torch.zeros_like(score_dist, dtype=torch.long)
    mag_idx = torch.where(score_dist <= 300480.0, torch.full_like(mag_idx, 1), mag_idx)
    mag_idx = torch.where(score_dist <= 196608.0, torch.full_like(mag_idx, 2), mag_idx)
    mag_idx = torch.where(score_dist <= 148310.0, torch.full_like(mag_idx, 3), mag_idx)
    mag_idx = torch.where(score_dist <= 116497.0, torch.full_like(mag_idx, 4), mag_idx)
    mag_idx = torch.where(score_dist <= 82774.0, torch.full_like(mag_idx, 5), mag_idx)
    mag_idx = torch.where(score_dist <= 50961.0, torch.full_like(mag_idx, 6), mag_idx)
    mag_idx = torch.where(score_dist <= 17238.0, torch.full_like(mag_idx, 7), mag_idx)
    mag_idx = torch.where(m_blk, mag_idx, torch.zeros_like(mag_idx))

    levels = E2M1_LEVELS.to(s.device)
    code_val = levels[mag_idx]

    p_wide = torch.floor((blk_max - row_max + 4096.0) / 8192.0) - 21.0
    p_blk = torch.clamp(p_wide, -128.0, 127.0)

    q_s = torch.floor(p_blk / 8.0)
    r_s = p_blk.long() & 7
    csd = CSD_Q5.to(s.device)[r_s]
    s_blk_val = torch.pow(2.0, q_s) * (csd / 32.0)

    p_unnorm = code_val * s_blk_val
    p_unnorm = torch.where(m_blk, p_unnorm, torch.zeros_like(p_unnorm))
    p_unnorm = p_unnorm.reshape(*s.shape[:-1], -1)[..., :k_len]

    l_sum = p_unnorm.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    p_hat = p_unnorm / l_sum
    return p_hat.to(orig_dtype)


def test_exp_free_softmax_bit_exact():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    shapes = [
        (1, 4, 300, 300),   # crosses q_chunk=256 and non-multiple-of-16 K_len
        (2, 8, 520, 513),   # multi-batch + non-multiple-of-16 K_len
        (1, 16, 128, 128),  # smaller than q_chunk
    ]
    distributions = {
        "negative": lambda shp, dt: (-torch.rand(shp, device=device, dtype=dt) * 25.0 - 0.01),
        "zeros": lambda shp, dt: torch.zeros(shp, device=device, dtype=dt),
        "positive": lambda shp, dt: (torch.rand(shp, device=device, dtype=dt) * 25.0 + 0.01),
        "mixed_wide": lambda shp, dt: (torch.randn(shp, device=device, dtype=dt) * 40.0),
    }

    max_diff_overall = 0.0
    cases = 0
    for shp in shapes:
        _, _, q_len, k_len = shp
        causal_bool = torch.ones((q_len, k_len), dtype=torch.bool, device=device).tril(diagonal=k_len - q_len)
        causal_add = torch.where(causal_bool, 0.0, -1e9).unsqueeze(0).unsqueeze(0)
        masks = [None, causal_bool, causal_add]

        for dist_name, gen_fn in distributions.items():
            for dtype in (torch.float32, torch.float16):
                scores = gen_fn(shp, dtype)
                for mask_idx, mask in enumerate(masks):
                    for mode in ("log2e", "rtl_ln2"):
                        ref = _orig_exp_free_softmax_requantizer(scores, attn_mask=mask, base_scale_mode=mode)
                        opt = exp_free_softmax_requantizer(scores, attn_mask=mask, base_scale_mode=mode, q_chunk=256)
                        diff = (ref - opt).abs().max().item()
                        max_diff_overall = max(max_diff_overall, diff)
                        cases += 1
                        assert diff == 0.0, (
                            f"Mismatch for shape={shp}, dist={dist_name}, dtype={dtype}, "
                            f"mask_idx={mask_idx}, mode={mode}: max_diff={diff}"
                        )

    print(f"[PASS] exp_free_softmax_requantizer bit-exact across {cases} test cases: max_diff={max_diff_overall}")


def test_nvfp4_no_fp32():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(123)

    # When global_max == 6.0 * 448.0, tensor_scale == 1.0, so nvfp4 and nvfp4_no_fp32 must be identical
    x = torch.randn(8, 64, device=device, dtype=torch.float16)
    x[0, 0] = 6.0 * 448.0
    q_ref = quantize_nvfp4(x)
    q_no_fp32 = quantize_nvfp4_no_fp32(x)
    diff = (q_ref - q_no_fp32).abs().max().item()
    assert diff == 0.0, f"Expected exact match when tensor_scale=1.0, got diff={diff}"

    # Check extreme dynamic range (tiny + huge blocks) produces finite values and clips/zeros as 1-level UE4M3
    x_ext = torch.cat([
        torch.full((1, 16), 1e-4, device=device, dtype=torch.float32),
        torch.full((1, 16), 5000.0, device=device, dtype=torch.float32),
        torch.zeros((1, 16), device=device, dtype=torch.float32),
    ], dim=0)
    q_ext = quantize_nvfp4_no_fp32(x_ext)
    assert torch.isfinite(q_ext).all(), "nvfp4_no_fp32 produced non-finite values"
    assert q_ext[0].abs().max().item() == 0.0, "Expected tiny block (< UE4M3 min) to underflow to 0"
    assert q_ext[1].max().item() == 6.0 * 448.0, f"Expected saturated block at 2688.0, got {q_ext[1].max().item()}"
    assert q_ext[2].abs().max().item() == 0.0
    print("[PASS] quantize_nvfp4_no_fp32 exactness & saturation/underflow tests passed")


def test_seq2048_vram_benchmark():
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available for seq_len=2048 VRAM test")
        return
    device = "cuda"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    scores = torch.randn((1, 32, 2048, 2048), device=device, dtype=torch.float32)
    mask = torch.ones((2048, 2048), dtype=torch.bool, device=device).tril()

    t0 = time.perf_counter()
    p_hat = exp_free_softmax_requantizer(scores, attn_mask=mask, base_scale_mode="log2e", q_chunk=256)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    assert torch.isfinite(p_hat).all()
    print(f"[PASS] seq_len=2048 H=32 VRAM test: time={dt:.3f}s, peak_allocated={peak_gb:.2f} GB")


if __name__ == "__main__":
    test_exp_free_softmax_bit_exact()
    test_nvfp4_no_fp32()
    test_seq2048_vram_benchmark()
