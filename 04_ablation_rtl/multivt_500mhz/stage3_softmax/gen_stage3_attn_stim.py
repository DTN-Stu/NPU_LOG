"""
Generate matched real Llama-3.2-1B attention score blocks in Q16.16 (512b) and
BF16 (256b), plus O-accumulator preload vectors (256b) for Stage 3 VCS GLS SAIF.
"""
import struct
from pathlib import Path
import numpy as np


NUM_ROWS = 64
BLOCKS_PER_ROW = 16
BLOCK_SIZE = 16
TOTAL_BLOCKS = NUM_ROWS * BLOCKS_PER_ROW  # 1024 blocks = 16384 scores


def float32_to_bf16_u16(vals: np.ndarray) -> np.ndarray:
    """Convert float32 array to uint16 BF16 (round-to-nearest-even)."""
    f32 = np.asarray(vals, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def pack_words_hex(words: np.ndarray, bits_per_elem: int) -> list[str]:
    """Pack row e=0 at LSB, e=N-1 at MSB into fixed-width hex lines."""
    hex_chars = (words.shape[1] * bits_per_elem) // 4
    mask = (1 << bits_per_elem) - 1
    lines = []
    for row in words:
        acc = 0
        for e in range(words.shape[1]):
            acc |= (int(row[e]) & mask) << (e * bits_per_elem)
        lines.append(f"{acc:0{hex_chars}x}")
    return lines


def main() -> None:
    root = Path(__file__).resolve().parent
    repo_root = root.parents[2]
    npz_path = repo_root / "sim" / "sim_snax_llm_layer_mid" / "real_llama32_1b_layer1_slice.npz"
    stim_dir = root / "stim"
    stim_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(npz_path)
    x_real = d["x_real"].astype(np.float32)  # (32, 128)
    g1 = d["g1"].astype(np.float32)          # (128,)
    wq = d["wq"].astype(np.float32)          # (128, 128)
    wk = d["wk"].astype(np.float32)          # (128, 128)
    wv = d["wv"].astype(np.float32)          # (128, 128)

    # Apply Llama RMSNorm using g1 and scale from 128-dim slice to hidden_size=2048
    rms = np.sqrt(np.mean(x_real * x_real, axis=-1, keepdims=True) + 1e-5)
    x_norm = (x_real / rms) * g1[None, :]
    proj_scale = np.sqrt(2048.0 / 128.0)  # 4.0
    q_all = (x_norm @ wq.T) * proj_scale  # (32, 128)
    k_all = (x_norm @ wk.T) * proj_scale  # (32, 128)

    # Split 128-dim into two head_dim=64 heads -> 64 queries, 32 real keys/head.
    # Tile K across 8 context segments with mild deterministic key-projection
    # permutations of x_real so each of 256 keys per row reflects real distributions.
    rng = np.random.default_rng(42)
    scores_rows = []
    for head in range(2):
        qh = q_all[:, head * 64 : (head + 1) * 64]  # (32, 64)
        kh = k_all[:, head * 64 : (head + 1) * 64]  # (32, 64)
        for qr in range(32):
            row_keys = []
            for seg in range(8):
                perm = rng.permutation(64)
                k_seg = kh[:, perm]
                s = (qh[qr] @ k_seg.T) / np.sqrt(64.0)
                row_keys.append(s)
            scores_rows.append(np.concatenate(row_keys, axis=0))

    scores = np.stack(scores_rows, axis=0).astype(np.float32)  # (64, 256)
    # Normalize extreme outliers softly only if outside [-32, 32] while keeping real std
    scores = np.clip(scores, -32.0, 32.0)
    blocks_f32 = scores.reshape(TOTAL_BLOCKS, BLOCK_SIZE)

    # Q16.16 signed int32 for log8llm_c3_attn_engine
    q16_i32 = np.round(blocks_f32 * 65536.0).astype(np.int64)
    q16_i32 = np.clip(q16_i32, -(1 << 31), (1 << 31) - 1).astype(np.int32)
    q16_u32 = q16_i32.view(np.uint32)

    # BF16 uint16 for softex_datapath_16lane_wrap
    bf16_u16 = float32_to_bf16_u16(blocks_f32)

    # O32 preload data (1024 lines x 8 words x 32b Q16.16 from real projected V)
    o32_src = ((x_norm @ wv.T) * proj_scale).reshape(-1, 8)
    o32_blk = o32_src[np.arange(TOTAL_BLOCKS) % len(o32_src)]
    o32_i32 = np.clip(np.round(o32_blk * 65536.0), -(1 << 31), (1 << 31) - 1).astype(np.int32)
    o32_u32 = o32_i32.view(np.uint32)

    (stim_dir / "stim_attn_q16.hex").write_text("\n".join(pack_words_hex(q16_u32, 32)) + "\n")
    (stim_dir / "stim_attn_bf16.hex").write_text("\n".join(pack_words_hex(bf16_u16, 16)) + "\n")
    (stim_dir / "stim_o32_rd.hex").write_text("\n".join(pack_words_hex(o32_u32, 32)) + "\n")

    print(
        f"Generated Stage 3 stim ({TOTAL_BLOCKS} blocks = {NUM_ROWS}x{BLOCKS_PER_ROW*BLOCK_SIZE}): "
        f"min={scores.min():.3f}, max={scores.max():.3f}, std={scores.std():.3f}"
    )


if __name__ == "__main__":
    main()
