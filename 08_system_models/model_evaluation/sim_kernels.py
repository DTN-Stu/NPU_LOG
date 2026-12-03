"""Physical simulation kernels for Log8LLM and Iso-Resource baselines."""

from dataclasses import dataclass
import math
from typing import Tuple

from .hw_configs import ArchConfig
from .llm_profiles import LLMProfile


@dataclass
class OpStats:
    """Cycle, memory traffic, and energy accounting for one operator or stage."""

    name: str
    compute_cycles: float = 0.0
    dma_cycles: float = 0.0
    total_cycles: float = 0.0
    sram_rd_bytes: float = 0.0
    sram_wr_bytes: float = 0.0
    dram_rd_bytes: float = 0.0
    dram_wr_bytes: float = 0.0
    e_core_mac_pJ: float = 0.0
    e_softmax_sfu_pJ: float = 0.0
    e_quant_pJ: float = 0.0
    e_uncore_pJ: float = 0.0
    e_sram_dyn_pJ: float = 0.0
    e_sram_leak_pJ: float = 0.0
    e_dram_pJ: float = 0.0

    def add(self, other: "OpStats") -> None:
        self.compute_cycles += other.compute_cycles
        self.dma_cycles += other.dma_cycles
        self.total_cycles += other.total_cycles
        self.sram_rd_bytes += other.sram_rd_bytes
        self.sram_wr_bytes += other.sram_wr_bytes
        self.dram_rd_bytes += other.dram_rd_bytes
        self.dram_wr_bytes += other.dram_wr_bytes
        self.e_core_mac_pJ += other.e_core_mac_pJ
        self.e_softmax_sfu_pJ += other.e_softmax_sfu_pJ
        self.e_quant_pJ += other.e_quant_pJ
        self.e_uncore_pJ += other.e_uncore_pJ
        self.e_sram_dyn_pJ += other.e_sram_dyn_pJ
        self.e_sram_leak_pJ += other.e_sram_leak_pJ
        self.e_dram_pJ += other.e_dram_pJ

    def scaled(self, factor: float) -> "OpStats":
        return OpStats(
            name=self.name,
            compute_cycles=self.compute_cycles * factor,
            dma_cycles=self.dma_cycles * factor,
            total_cycles=self.total_cycles * factor,
            sram_rd_bytes=self.sram_rd_bytes * factor,
            sram_wr_bytes=self.sram_wr_bytes * factor,
            dram_rd_bytes=self.dram_rd_bytes * factor,
            dram_wr_bytes=self.dram_wr_bytes * factor,
            e_core_mac_pJ=self.e_core_mac_pJ * factor,
            e_softmax_sfu_pJ=self.e_softmax_sfu_pJ * factor,
            e_quant_pJ=self.e_quant_pJ * factor,
            e_uncore_pJ=self.e_uncore_pJ * factor,
            e_sram_dyn_pJ=self.e_sram_dyn_pJ * factor,
            e_sram_leak_pJ=self.e_sram_leak_pJ * factor,
            e_dram_pJ=self.e_dram_pJ * factor,
        )

    @property
    def e_logic_pJ(self) -> float:
        return self.e_core_mac_pJ + self.e_softmax_sfu_pJ + self.e_quant_pJ + self.e_uncore_pJ

    @property
    def e_sram_pJ(self) -> float:
        return self.e_sram_dyn_pJ + self.e_sram_leak_pJ

    @property
    def e_onchip_pJ(self) -> float:
        return self.e_logic_pJ + self.e_sram_pJ

    @property
    def e_total_pJ(self) -> float:
        return self.e_onchip_pJ + self.e_dram_pJ

    @property
    def dram_total_bytes(self) -> float:
        return self.dram_rd_bytes + self.dram_wr_bytes

    @property
    def sram_total_bytes(self) -> float:
        return self.sram_rd_bytes + self.sram_wr_bytes


def _finalize_energies(stats: OpStats, arch: ArchConfig, mac_active_cycles: float,
                       sfu_sm_active_cycles: float, sfu_sm_power_mw: float,
                       quant_active_cycles: float) -> OpStats:
    """Compute physical energy breakdown (pJ) from cycles and byte traffic."""
    ns_per_cyc = 1e9 / arch.freq_hz
    stats.e_core_mac_pJ = mac_active_cycles * ns_per_cyc * arch.mac_power_mw
    stats.e_softmax_sfu_pJ = sfu_sm_active_cycles * ns_per_cyc * sfu_sm_power_mw
    stats.e_quant_pJ = quant_active_cycles * ns_per_cyc * arch.quant_power_mw
    stats.e_uncore_pJ = stats.total_cycles * ns_per_cyc * arch.uncore_power_mw
    stats.e_sram_dyn_pJ = (
        stats.sram_rd_bytes * 8.0 * arch.sram_e_rd_pJ_per_bit
        + stats.sram_wr_bytes * 8.0 * arch.sram_e_wr_pJ_per_bit
    )
    stats.e_sram_leak_pJ = stats.total_cycles * ns_per_cyc * arch.sram_p_leak_mw
    stats.e_dram_pJ = stats.dram_total_bytes * 8.0 * arch.dram_e_pJ_per_bit
    return stats


def _optimal_3d_gemm_tiling(
    M: int, K: int, N: int, w_b: float, a_b: float, arch: ArchConfig
) -> Tuple[float, float, float, float, int]:
    """Iso-SRAM optimal 3D blocking (M_t, N_t, K_t) under 288 KB SRAM budget.

    Uses fixed double-buffering reservation (db_mult = 2) across all configs so
    Log8_Seq vs Log8_PingPong isolates DMA || Compute overlap without altering tiling.
    Returns (dram_w, dram_a, sram_rd_in, sram_wr_in, num_tiles).
    """
    usable_sram = float(max(32768, arch.sram_bytes - 8192))
    db_mult = 2.0
    lane_blk = 16

    w_total = K * N * w_b
    a_total = M * K * a_b

    # Candidate 0: Both matrices fit entirely inside usable_sram
    if w_total + a_total <= usable_sram:
        dram_w = w_total
        dram_a = a_total
        num_m_tiles = math.ceil(M / min(M, lane_blk))
        num_n_tiles = math.ceil(N / min(N, lane_blk))
        if w_total <= a_total:
            sram_rd_in = w_total * num_m_tiles + a_total
        else:
            sram_rd_in = a_total * num_n_tiles + w_total
        num_tiles = max(1, num_m_tiles * num_n_tiles)
        return dram_w, dram_a, sram_rd_in, dram_w + dram_a, num_tiles

    candidates = []  # (total_dram, sram_rd_in, dram_w, dram_a, num_tiles)

    # Family 1: N-outer (Weight-stationary, full K)
    m_unit = min(M, lane_blk)
    n_unit = min(N, lane_blk)
    a_stream_buf = db_mult * (m_unit * K * a_b)
    if a_stream_buf < usable_sram and (n_unit * K * w_b) <= (usable_sram - a_stream_buf):
        w_buf = usable_sram - a_stream_buf
        cols_per_sub = min(N, max(n_unit, lane_blk * max(1, int(w_buf // max(1.0, lane_blk * K * w_b)))))
        num_n = math.ceil(N / cols_per_sub)
        num_m = math.ceil(M / m_unit)
        dw = w_total
        da = a_total * num_n
        srd = dw * num_m + da
        candidates.append((dw + da, srd, dw, da, max(1, num_n * num_m)))

    # Family 2: M-outer (Activation-stationary, full K)
    w_stream_buf = db_mult * (n_unit * K * w_b)
    if w_stream_buf < usable_sram and (m_unit * K * a_b) <= (usable_sram - w_stream_buf):
        a_buf = usable_sram - w_stream_buf
        if M >= lane_blk:
            rows_per_sub = min(M, max(lane_blk, lane_blk * max(1, int(a_buf // max(1.0, lane_blk * K * a_b)))))
        else:
            rows_per_sub = M
        num_m = math.ceil(M / rows_per_sub)
        num_n = math.ceil(N / n_unit)
        dw = w_total * num_m
        da = a_total
        srd = da * num_n + dw
        candidates.append((dw + da, srd, dw, da, max(1, num_m * num_n)))

    # Family 3: 3D Output-Stationary K-Split Blocking (M_t, N_t, K_t)
    m_cands = sorted(set([min(M, v) for v in (16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512) if v <= M] + [M]))
    n_cands = sorted(set([min(N, v) for v in (16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512) if v <= N] + [N]))
    k_cands = sorted(set([min(K, v) for v in (64, 128, 256, 512, 1024, 2048) if v <= K] + [K]))

    for mt in m_cands:
        for nt in n_cands:
            for kt in k_cands:
                o_buf = (mt * nt * 4.0) if (kt < K and (mt > 16 or nt > 16)) else 0.0
                in_buf = db_mult * (mt * kt * a_b + kt * nt * w_b)
                if o_buf + in_buf <= usable_sram:
                    num_m = math.ceil(M / mt)
                    num_n = math.ceil(N / nt)
                    num_k = math.ceil(K / kt)
                    dw = w_total * num_m
                    da = a_total * num_n
                    o_rmw = (2.0 * M * N * 4.0 * max(0, num_k - 1)) if o_buf > 0.0 else 0.0
                    srd = dw * math.ceil(mt / 16.0) + da * math.ceil(nt / 16.0) + o_rmw
                    candidates.append((dw + da, srd, dw, da, max(1, num_m * num_n * num_k)))

    if not candidates:
        mt = m_unit
        nt = n_unit
        kt = min(K, max(16, int(usable_sram // max(1.0, db_mult * (mt * a_b + nt * w_b)))))
        num_m = math.ceil(M / mt)
        num_n = math.ceil(N / nt)
        num_k = math.ceil(K / kt)
        dw = w_total * num_m
        da = a_total * num_n
        srd = dw + da
        candidates.append((dw + da, srd, dw, da, max(1, num_m * num_n * num_k)))

    _, _, dram_w, dram_a, num_tiles = min(candidates, key=lambda c: (c[0], c[1]))
    sram_wr_in = dram_w + dram_a
    # Recompute exact sram_rd_in of the chosen best candidate
    best = min(candidates, key=lambda c: (c[0], c[1]))
    return best[2], best[3], best[1], sram_wr_in, best[4]


def sim_gemm(
    M: int,
    K: int,
    N: int,
    arch: ArchConfig,
    op_name: str = "gemm",
    quantize_out: bool = True,
    fused_with_sfu: bool = False,
) -> OpStats:
    """Simulate linear GEMM C(M,N) = A(M,K) * W(K,N) under Iso-SRAM & Iso-Throughput."""
    macs = M * K * N
    mac_cycles = math.ceil(macs / arch.macs_per_cycle)

    dram_w, dram_a, sram_rd_in, sram_wr_in, num_tiles = _optimal_3d_gemm_tiling(
        M, K, N, arch.w_bytes, arch.a_bytes, arch
    )

    out_elem_bytes = arch.a_bytes if quantize_out else 2.0
    dram_wr_out = M * N * out_elem_bytes

    # Fair 1-pass streaming quantization: no 2-pass SRAM penalty for NVFP4/INT8,
    # only the streaming quantizer hardware energy/latency when quantize_out=True.
    quant_cycles = math.ceil((M * N) / 16.0) if (quantize_out and arch.quant_power_mw > 0) else 0
    sram_wr_out = M * N * out_elem_bytes
    # If unfused and followed by SFU, SFU will read FP16 separately in sim_sfu_op.
    sram_rd_out = 0.0

    # When fused_with_sfu=True (e.g., Log8LLM gate/up -> SwiGLU), the intermediate GEMM
    # output flows through the on-chip skid FIFO to SFU without TCDM writeback.
    if fused_with_sfu and arch.fused_sfu:
        sram_wr_out = 0.0
        dram_wr_out = 0.0

    compute_cycles = mac_cycles + num_tiles * arch.tile_overhead_cycles + (
        arch.quant_latency_cycles if quant_cycles > 0 else 0
    )
    dram_rd_bytes = dram_w + dram_a
    total_dram = dram_rd_bytes + dram_wr_out
    dma_cycles = total_dram / arch.dram_bytes_per_cycle

    if arch.has_pingpong:
        total_cycles = arch.pingpong_prologue_epilogue_cycles + max(compute_cycles, dma_cycles)
    else:
        total_cycles = compute_cycles + dma_cycles

    stats = OpStats(
        name=op_name,
        compute_cycles=compute_cycles,
        dma_cycles=dma_cycles,
        total_cycles=total_cycles,
        sram_rd_bytes=sram_rd_in + sram_rd_out,
        sram_wr_bytes=sram_wr_in + sram_wr_out,
        dram_rd_bytes=dram_rd_bytes,
        dram_wr_bytes=dram_wr_out,
    )
    return _finalize_energies(
        stats,
        arch,
        mac_active_cycles=mac_cycles,
        sfu_sm_active_cycles=0.0,
        sfu_sm_power_mw=0.0,
        quant_active_cycles=quant_cycles,
    )


def sim_attention_unfused(
    M_q: int, N_kv: int, model: LLMProfile, arch: ArchConfig, is_decode: bool = False
) -> OpStats:
    """Simulate Unfused Attention (QK^T -> SoftEx 3-Pass Softmax -> P*V) with Fair GQA."""
    hq = model.num_q_heads
    hkv = model.num_kv_heads
    dh = model.head_dim

    # 1. QK^T and P*V MAC cycles
    qk_macs = hq * M_q * N_kv * dh
    pv_macs = hq * M_q * N_kv * dh
    qk_cycles = math.ceil(qk_macs / arch.macs_per_cycle)
    pv_cycles = math.ceil(pv_macs / arch.macs_per_cycle)

    # 2. Fair GQA DRAM traffic for Q, K, V, and O
    q_bytes = hq * M_q * dh * arch.a_bytes
    k_bytes = hkv * N_kv * dh * arch.kv_bytes
    v_bytes = hkv * N_kv * dh * arch.kv_bytes
    o_bytes = hq * M_q * dh * arch.a_bytes

    # 3. Unfused S (FP16) & P (arch.a_bytes) materialization + Iso-SRAM 288 KB spill
    s_per_head = M_q * N_kv * 2.0
    p_per_head = M_q * N_kv * arch.a_bytes
    sram_s_cap = float(arch.sram_bytes - 32 * 1024)  # 256 KB available for score matrix

    # S spill: write S to DRAM after QK^T, read S twice for SoftEx Pass 1 & Pass 2
    if s_per_head > sram_s_cap:
        dram_s_wr = hq * s_per_head
        dram_s_rd = 2.0 * hq * s_per_head
    else:
        dram_s_wr = 0.0
        dram_s_rd = 0.0

    # P spill: write P to DRAM after SoftEx Pass 2, read P before P*V
    if p_per_head > sram_s_cap:
        dram_p_wr = hq * p_per_head
        dram_p_rd = hq * p_per_head
    else:
        dram_p_wr = 0.0
        dram_p_rd = 0.0

    # TCDM SRAM traffic (Fair GQA reuse inside TCDM)
    sram_wr = q_bytes + k_bytes + v_bytes
    sram_rd = q_bytes + hq * (N_kv * dh * arch.kv_bytes) + hq * (N_kv * dh * arch.kv_bytes)
    # SoftEx 3-pass TCDM: QK writes S (1x), SoftEx Pass 1 reads S (1x),
    # Pass 2 reads S (1x) + writes P (1x), PV reads P (1x) + writes O (1x)
    sram_wr += hq * (s_per_head + p_per_head) + o_bytes
    sram_rd += hq * (2.0 * s_per_head + p_per_head)
    # DMA staging through TCDM when S or P spills to DRAM
    sram_rd += dram_s_wr + dram_p_wr
    sram_wr += dram_s_rd + dram_p_rd

    # SoftEx 16-lane cycles: 2 passes over N_kv + Newton-Raphson reciprocal latency
    softex_cycles = hq * M_q * (2 * math.ceil(N_kv / 16.0) + arch.softmax_nr_div_cycles)
    quant_cycles = math.ceil((hq * M_q * dh) / 16.0) if arch.quant_power_mw > 0 else 0

    compute_cycles = qk_cycles + softex_cycles + pv_cycles + 3 * hq * arch.tile_overhead_cycles
    dram_rd = q_bytes + k_bytes + v_bytes + dram_s_rd + dram_p_rd
    dram_wr = o_bytes + dram_s_wr + dram_p_wr
    dma_cycles = (dram_rd + dram_wr) / arch.dram_bytes_per_cycle

    if arch.has_pingpong:
        total_cycles = arch.pingpong_prologue_epilogue_cycles + max(compute_cycles, dma_cycles)
    else:
        total_cycles = compute_cycles + dma_cycles

    stats = OpStats(
        name="attention",
        compute_cycles=compute_cycles,
        dma_cycles=dma_cycles,
        total_cycles=total_cycles,
        sram_rd_bytes=sram_rd,
        sram_wr_bytes=sram_wr,
        dram_rd_bytes=dram_rd,
        dram_wr_bytes=dram_wr,
    )
    return _finalize_energies(
        stats,
        arch,
        mac_active_cycles=qk_cycles + pv_cycles,
        sfu_sm_active_cycles=softex_cycles,
        sfu_sm_power_mw=arch.softmax_power_mw,
        quant_active_cycles=quant_cycles,
    )


def sim_attention_log8_flash(
    M_q: int, N_kv: int, model: LLMProfile, arch: ArchConfig, is_decode: bool = False
) -> OpStats:
    """Simulate Log8LLM Exp-Free FlashAttention [C3] with Auto-dv and e_P Skip."""
    hq = model.num_q_heads
    hkv = model.num_kv_heads
    dh = model.head_dim

    skip_rate = arch.get_ep_skip_rate(N_kv, is_decode)
    pv_keep = 1.0 - skip_rate

    qk_macs = hq * M_q * N_kv * dh
    pv_macs = hq * M_q * N_kv * dh * pv_keep
    qk_cycles = math.ceil(qk_macs / arch.macs_per_cycle)
    pv_cycles = math.ceil(pv_macs / arch.macs_per_cycle)

    # Fair GQA DRAM reads: K and V read only num_kv_heads times; zero S/P DRAM spill!
    q_bytes = hq * M_q * dh * arch.a_bytes
    k_bytes = hkv * N_kv * dh * arch.kv_bytes
    v_bytes = hkv * N_kv * dh * arch.kv_bytes
    o_bytes = hq * M_q * dh * arch.a_bytes

    # Exp-Free Softmax [C3] runs inline on QK^T drain: 16-lane log-domain req + 1/l norm
    num_kv_blks = max(1, math.ceil(N_kv / 16.0))
    num_dv = max(1, math.ceil(dh / 16.0))
    softmax_cycles = hq * M_q * (num_kv_blks + arch.softmax_nr_div_cycles)

    # TCDM traffic:
    #   - 0 bytes for S!
    #   - P_tile (0.5625 B/elem) written after QK^T and read back by PV (0.5625 B/elem for kept blocks)
    #   - Auto-dv O_32b (4 B/elem) preload/save across kv_blk > 0 slices
    p_bytes = hq * M_q * N_kv * arch.a_bytes
    o32_rescal_bytes = hq * M_q * dh * 4.0 * max(0, num_kv_blks - 1) * pv_keep

    sram_wr = q_bytes + k_bytes + v_bytes + p_bytes + o32_rescal_bytes + o_bytes
    sram_rd = (
        q_bytes
        + hq * (N_kv * dh * arch.kv_bytes)
        + hq * (N_kv * dh * arch.kv_bytes) * pv_keep
        + p_bytes * pv_keep
        + o32_rescal_bytes
    )

    # CPU stall only when auto_dv=False (ablation step)
    num_q_tiles = max(1, math.ceil(M_q / 16.0))
    gqa_groups = hkv if is_decode else hq
    dv_stall_cycles = (
        0.0 if arch.auto_dv else gqa_groups * num_q_tiles * num_kv_blks * num_dv * arch.cpu_dv_irq_stall_cycles
    )

    quant_cycles = math.ceil((hq * M_q * dh) / 16.0)
    compute_cycles = (
        qk_cycles
        + pv_cycles
        + softmax_cycles
        + dv_stall_cycles
        + gqa_groups * num_q_tiles * num_kv_blks * arch.tile_overhead_cycles
    )
    dram_rd = q_bytes + k_bytes + v_bytes
    dram_wr = o_bytes
    dma_cycles = (dram_rd + dram_wr) / arch.dram_bytes_per_cycle

    if arch.has_pingpong:
        total_cycles = arch.pingpong_prologue_epilogue_cycles + max(compute_cycles, dma_cycles)
    else:
        total_cycles = compute_cycles + dma_cycles

    stats = OpStats(
        name="attention",
        compute_cycles=compute_cycles,
        dma_cycles=dma_cycles,
        total_cycles=total_cycles,
        sram_rd_bytes=sram_rd,
        sram_wr_bytes=sram_wr,
        dram_rd_bytes=dram_rd,
        dram_wr_bytes=dram_wr,
    )
    return _finalize_energies(
        stats,
        arch,
        mac_active_cycles=qk_cycles + pv_cycles,
        sfu_sm_active_cycles=softmax_cycles,
        sfu_sm_power_mw=arch.softmax_power_mw,
        quant_active_cycles=quant_cycles,
    )


def sim_sfu_op(
    M: int,
    dim: int,
    arch: ArchConfig,
    op_name: str,
    passes_read: int = 1,
    can_fuse: bool = True,
    quantize_out: bool = True,
) -> OpStats:
    """Simulate SFU non-linear operations (RMSNorm, RoPE, Residual, SwiGLU)."""
    elem_cycles = math.ceil((passes_read * M * dim) / arch.sfu_lanes)
    quant_cycles = math.ceil((M * dim) / 16.0) if (quantize_out and arch.quant_power_mw > 0) else 0

    if arch.fused_sfu and can_fuse:
        # Fused via on-chip skid FIFO: 0 extra TCDM round-trips, only small tail latency
        sram_rd = 0.0
        sram_wr = (M * dim * arch.a_bytes) if quantize_out else (M * dim * 2.0)
        dram_wr = sram_wr if op_name in ("res1", "res2") else 0.0
        dram_rd = (M * dim * arch.a_bytes) if op_name in ("res1", "res2") else 0.0
        compute_cycles = math.ceil(0.15 * elem_cycles) + arch.tile_overhead_cycles
    else:
        # Unfused (or entry RMSNorm): full TCDM read/write of FP16 intermediates
        sram_rd = passes_read * M * dim * 2.0
        sram_wr = (M * dim * arch.a_bytes) if quantize_out else (M * dim * 2.0)
        dram_rd = (M * dim * arch.a_bytes) if op_name in ("res1", "res2") else 0.0
        dram_wr = sram_wr if op_name in ("res1", "res2") else 0.0
        compute_cycles = elem_cycles + arch.tile_overhead_cycles + (
            arch.quant_latency_cycles if quant_cycles > 0 else 0
        )

    dma_cycles = (dram_rd + dram_wr) / arch.dram_bytes_per_cycle
    total_cycles = (
        max(compute_cycles, dma_cycles) if (arch.has_pingpong and (dram_rd + dram_wr) > 0)
        else (compute_cycles + dma_cycles)
    )

    stats = OpStats(
        name=op_name,
        compute_cycles=compute_cycles,
        dma_cycles=dma_cycles,
        total_cycles=total_cycles,
        sram_rd_bytes=sram_rd,
        sram_wr_bytes=sram_wr,
        dram_rd_bytes=dram_rd,
        dram_wr_bytes=dram_wr,
    )
    return _finalize_energies(
        stats,
        arch,
        mac_active_cycles=0.0,
        sfu_sm_active_cycles=elem_cycles,
        sfu_sm_power_mw=arch.sfu_power_mw,
        quant_active_cycles=quant_cycles,
    )
