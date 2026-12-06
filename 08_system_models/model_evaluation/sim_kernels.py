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
) -> Tuple[float, float, float, float, int, float]:
    """Iso-SRAM optimal 3D blocking (M_t, N_t, K_t) under Cluster-Split (addr[18]) 288 KB TCDM.

    Enforces per-cluster SRAM budget (Cluster A = 144 KB, Cluster B = 144 KB) for
    ping-pong double buffering, and accounts for K-Split O_32b preload/drain cycles.
    Returns (dram_w, dram_a, sram_rd_in, sram_wr_in, num_tiles, o32_cycles).
    """
    cluster_sram = float(max(16384, (arch.sram_bytes // 2) - 4096))
    usable_sram = 2.0 * cluster_sram
    lane_blk = 16

    w_total = K * N * w_b
    a_total = M * K * a_b

    # Candidate 0: Both matrices fit inside one 140 KB cluster (single-pass DMA)
    if w_total + a_total <= cluster_sram:
        dram_w = w_total
        dram_a = a_total
        num_m_tiles = math.ceil(M / min(M, lane_blk))
        num_n_tiles = math.ceil(N / min(N, lane_blk))
        if w_total <= a_total:
            sram_rd_in = w_total * num_m_tiles + a_total
        else:
            sram_rd_in = a_total * num_n_tiles + w_total
        num_tiles = max(1, num_m_tiles * num_n_tiles)
        return dram_w, dram_a, sram_rd_in, dram_w + dram_a, num_tiles, 0.0

    candidates = []  # (total_dram, sram_rd_in, dram_w, dram_a, num_tiles, o32_cycles)

    # Family 1: N-outer (Weight-stationary, full K, ping-pong across Cluster A/B)
    m_unit = min(M, lane_blk)
    n_unit = min(N, lane_blk)
    a_stream_buf = m_unit * K * a_b
    if a_stream_buf < cluster_sram and (n_unit * K * w_b) <= (cluster_sram - a_stream_buf):
        w_buf = cluster_sram - a_stream_buf
        cols_per_sub = min(N, max(n_unit, lane_blk * max(1, int(w_buf // max(1.0, lane_blk * K * w_b)))))
        num_n = math.ceil(N / cols_per_sub)
        num_m = math.ceil(M / m_unit)
        dw = w_total
        da = a_total * num_n
        srd = dw * num_m + da
        candidates.append((dw + da, srd, dw, da, max(1, num_n * num_m), 0.0))

    # Family 2: M-outer (Activation-stationary, full K, ping-pong across Cluster A/B)
    w_stream_buf = n_unit * K * w_b
    if w_stream_buf < cluster_sram and (m_unit * K * a_b) <= (cluster_sram - w_stream_buf):
        a_buf = cluster_sram - w_stream_buf
        if M >= lane_blk:
            rows_per_sub = min(M, max(lane_blk, lane_blk * max(1, int(a_buf // max(1.0, lane_blk * K * a_b)))))
        else:
            rows_per_sub = M
        num_m = math.ceil(M / rows_per_sub)
        num_n = math.ceil(N / n_unit)
        dw = w_total * num_m
        da = a_total
        srd = da * num_n + dw
        candidates.append((dw + da, srd, dw, da, max(1, num_m * num_n), 0.0))

    # Family 3: 3D Output-Stationary K-Split Blocking (M_t, N_t, K_t) under per-cluster budget
    m_cands = sorted(set([min(M, v) for v in (16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512) if v <= M] + [M]))
    n_cands = sorted(set([min(N, v) for v in (16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512) if v <= N] + [N]))
    k_cands = sorted(set([min(K, v) for v in (64, 128, 256, 512, 1024, 2048) if v <= K] + [K]))

    for mt in m_cands:
        for nt in n_cands:
            for kt in k_cands:
                o_buf = (mt * nt * 4.0) if (kt < K and (mt > 16 or nt > 16)) else 0.0
                if o_buf > cluster_sram * 0.5:
                    continue
                in_buf_per_cluster = mt * kt * a_b + kt * nt * w_b
                if o_buf + in_buf_per_cluster <= cluster_sram:
                    num_m = math.ceil(M / mt)
                    num_n = math.ceil(N / nt)
                    num_k = math.ceil(K / kt)
                    dw = w_total * num_m
                    da = a_total * num_n
                    o_rmw = (2.0 * M * N * 4.0 * max(0, num_k - 1)) if o_buf > 0.0 else 0.0
                    # K-Split O_32b preload (2 cyc/slot) + drain (2 cyc/slot) across 16-lane slices
                    o32_cyc = (
                        4.0 * math.ceil(M / 16.0) * math.ceil(N / 16.0) * min(16, M) * max(0, num_k - 1)
                        if o_buf > 0.0 else 0.0
                    )
                    srd = dw * math.ceil(mt / 16.0) + da * math.ceil(nt / 16.0) + o_rmw
                    candidates.append((dw + da, srd, dw, da, max(1, num_m * num_n * num_k), o32_cyc))

    if not candidates:
        mt = m_unit
        nt = n_unit
        kt = min(K, max(16, int(cluster_sram // max(1.0, mt * a_b + nt * w_b))))
        num_m = math.ceil(M / mt)
        num_n = math.ceil(N / nt)
        num_k = math.ceil(K / kt)
        dw = w_total * num_m
        da = a_total * num_n
        srd = dw + da
        candidates.append((dw + da, srd, dw, da, max(1, num_m * num_n * num_k), 0.0))

    best = min(candidates, key=lambda c: (c[0], c[1]))
    sram_wr_in = best[2] + best[3]
    return best[2], best[3], best[1], sram_wr_in, best[4], best[5]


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

    dram_w, dram_a, sram_rd_in, sram_wr_in, num_tiles, o32_cycles = _optimal_3d_gemm_tiling(
        M, K, N, arch.w_bytes, arch.a_bytes, arch
    )

    out_elem_bytes = arch.a_bytes if quantize_out else 2.0
    dram_wr_out = M * N * out_elem_bytes

    # Fair 1-pass streaming quantization: no 2-pass SRAM penalty for NVFP4/FP8,
    # only the streaming quantizer hardware energy/latency when quantize_out=True.
    quant_cycles = math.ceil((M * N) / 16.0) if (quantize_out and arch.quant_power_mw > 0) else 0
    sram_wr_out = M * N * out_elem_bytes
    # If unfused and followed by SFU, SFU will read FP16 separately in sim_sfu_op.
    sram_rd_out = 0.0

    # When fused_with_sfu=True (e.g., Log8LLM up_proj -> SwiGLU), the intermediate GEMM
    # output flows through the on-chip skid FIFO to SFU without TCDM writeback.
    if fused_with_sfu and arch.fused_sfu:
        sram_wr_out = 0.0
        dram_wr_out = 0.0

    compute_cycles = (
        mac_cycles
        + o32_cycles
        + num_tiles * arch.tile_overhead_cycles
        + (arch.quant_latency_cycles if quant_cycles > 0 else 0)
    )
    dram_rd_bytes = dram_w + dram_a
    total_dram = dram_rd_bytes + dram_wr_out
    dma_cycles = total_dram / arch.dram_eff_bytes_per_cycle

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
    M_q: int, N_kv: int, model: LLMProfile, arch: ArchConfig, is_decode: bool = False, causal: bool = True
) -> OpStats:
    """Simulate Unfused Attention (QK^T -> SoftEx 2-Pass Online Softmax -> P*V).

    Strictly fair physical modeling on 288 KB TCDM:
      - Row-buffered SoftEx (A1): when S spills to DRAM, DMA reads S once per row into TCDM
        while SoftEx performs 2-pass sweeps on TCDM (1x DRAM rd S + 2x SRAM rd S).
      - Symmetric TCDM capacity check (C1) for K and V when 1 KV-head exceeds 128 KB.
      - Full dynamic quantization (B) of both P and O when arch.quant_power_mw > 0.
      - Physically causal 3-phase timing when S/P spill to DRAM; allows V prefetch overlap
        during Phase 2 when S/P fit inside TCDM (e.g., Decode).
      - Conservative accumulator-stationary P*V: because softmax finishes before P*V begins,
        each 16x16 output tile can reduce across N_kv inside the 1-KB accumulator without
        O_32b TCDM spill (contrasting with FlashAttention, which alternates QK^T and P*V on
        the shared accumulator and explicitly pays O_32b preload/save cycles).
    """
    hq = model.num_q_heads
    hkv = model.num_kv_heads
    gqa = model.gqa_ratio
    dh = model.head_dim

    num_q_tiles = max(1, math.ceil(M_q / 16.0))
    use_causal = causal and (not is_decode) and (M_q == N_kv)
    causal_frac = ((num_q_tiles + 1) / (2.0 * num_q_tiles)) if use_causal else 1.0

    # 1. QK^T and P*V MAC cycles (causal upper-triangular block mask in Prefill)
    qk_macs = hq * M_q * N_kv * dh * causal_frac
    pv_macs = hq * M_q * N_kv * dh * causal_frac
    qk_cycles = math.ceil(qk_macs / arch.macs_per_cycle)
    pv_cycles = math.ceil(pv_macs / arch.macs_per_cycle)

    # 2. Fair GQA DRAM traffic for Q, K, V, and O with symmetric 288 KB TCDM K/V capacity check (C1)
    q_bytes = hq * M_q * dh * arch.a_bytes
    k_bytes_1x = hkv * N_kv * dh * arch.kv_bytes
    v_bytes_1x = hkv * N_kv * dh * arch.kv_bytes
    o_bytes = hq * M_q * dh * arch.a_bytes

    sram_cluster_cap = 128.0 * 1024.0  # 128 KB per ping-pong cluster
    k_per_head = N_kv * dh * arch.kv_bytes
    if (k_per_head <= sram_cluster_cap) or (M_q == 1):
        n_k_pass = 1.0
    else:
        q_grp_unf = max(16, 16 * int(sram_cluster_cap // max(1.0, 16.0 * gqa * dh * arch.a_bytes)))
        n_k_pass = max(1.0, math.ceil(M_q / float(q_grp_unf)) * causal_frac)
    dram_k = n_k_pass * k_bytes_1x
    dram_v = n_k_pass * v_bytes_1x

    # 3. Unfused S (BF16/FP16, 2 B) & P (arch.a_bytes) materialization + 288 KB TCDM spill
    s_per_head = M_q * N_kv * causal_frac * 2.0
    p_per_head = M_q * N_kv * causal_frac * arch.a_bytes
    sram_s_cap = float(arch.sram_bytes - 32 * 1024)  # 256 KB available for score/prob matrix

    # Row-buffered SoftEx (A1): 1x DRAM write S after QK^T, 1x DRAM read S into TCDM
    # (SoftEx still executes 2 full passes over S inside TCDM).
    if s_per_head > sram_s_cap:
        dram_s_wr = hq * s_per_head
        dram_s_rd = hq * s_per_head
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

    # TCDM SRAM traffic (Fair GQA reuse + symmetric causal_frac on K/V reads)
    sram_wr = q_bytes + dram_k + dram_v + dram_s_rd + dram_p_rd
    sram_rd = (
        q_bytes
        + 2.0 * hq * (N_kv * dh * causal_frac * arch.kv_bytes)
        + dram_s_wr
        + dram_p_wr
    )
    # SoftEx 2-pass TCDM: QK writes S (1x), SoftEx Pass 1 reads S (1x),
    # Pass 2 reads S (1x) + writes P (1x), PV reads P (1x) + writes O (1x)
    sram_wr += hq * (s_per_head + p_per_head) + o_bytes
    sram_rd += hq * (2.0 * s_per_head + p_per_head)

    # SoftEx 16-lane cycles: 2 passes over active N_kv + Newton-Raphson reciprocal latency
    softex_cycles = hq * M_q * (2 * math.ceil((N_kv * causal_frac) / 16.0) + arch.softmax_nr_div_cycles)
    # Dynamic quantization (B): quantize both P (post-SoftEx) and O (post-PV)
    if arch.quant_power_mw > 0:
        quant_cycles = math.ceil((hq * M_q * N_kv * causal_frac) / 16.0) + math.ceil((hq * M_q * dh) / 16.0)
    else:
        quant_cycles = 0

    ovh = hq * num_q_tiles * arch.tile_overhead_cycles
    c1 = qk_cycles + ovh
    c2 = softex_cycles + ovh
    c3 = pv_cycles + ovh
    bw = arch.dram_eff_bytes_per_cycle
    d1 = (q_bytes + dram_k + dram_s_wr) / bw
    d2 = (dram_s_rd + dram_p_wr) / bw
    d3 = (dram_p_rd + dram_v + o_bytes) / bw

    compute_cycles = c1 + c2 + c3
    dram_rd = q_bytes + dram_k + dram_v + dram_s_rd + dram_p_rd
    dram_wr = o_bytes + dram_s_wr + dram_p_wr
    dma_cycles = d1 + d2 + d3

    if arch.has_pingpong:
        if dram_s_wr == 0.0 and dram_p_wr == 0.0:
            # S and P fit in TCDM -> d2 == 0, DMA is free to prefetch V during Phase 2+3
            total_cycles = arch.pingpong_prologue_epilogue_cycles + max(c1, d1) + max(c2 + c3, d3)
        else:
            # S or P spills to DRAM -> 3 physically sequential phases
            total_cycles = arch.pingpong_prologue_epilogue_cycles + max(c1, d1) + max(c2, d2) + max(c3, d3)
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
    M_q: int, N_kv: int, model: LLMProfile, arch: ArchConfig, is_decode: bool = False, causal: bool = True
) -> OpStats:
    """Simulate Log8LLM Exp-Free FlashAttention [C3] with Auto-dv, O_32b Preload/Drain, and TCDM KV Check (C1)."""
    hq = model.num_q_heads
    hkv = model.num_kv_heads
    gqa = model.gqa_ratio
    dh = model.head_dim

    num_q_tiles = max(1, math.ceil(M_q / 16.0))
    use_causal = causal and (not is_decode) and (M_q == N_kv)
    causal_frac = ((num_q_tiles + 1) / (2.0 * num_q_tiles)) if use_causal else 1.0

    skip_rate = arch.get_ep_skip_rate(N_kv, is_decode)
    pv_keep = 1.0 - skip_rate

    qk_macs = hq * M_q * N_kv * dh * causal_frac
    pv_macs_full = hq * M_q * N_kv * dh * causal_frac
    qk_cycles = math.ceil(qk_macs / arch.macs_per_cycle)
    pv_cycles_full = math.ceil(pv_macs_full / arch.macs_per_cycle)

    if arch.ep_skip_cycle_mode:
        pv_cycles = math.ceil(pv_cycles_full * pv_keep)
        sram_keep = pv_keep
    else:
        pv_cycles = pv_cycles_full
        sram_keep = 1.0

    # Fair GQA DRAM reads with FlashAttention Theorem 1 TCDM KV-capacity check (C1); zero S/P spill!
    q_bytes = hq * M_q * dh * arch.a_bytes
    k_bytes_1x = hkv * N_kv * dh * arch.kv_bytes
    v_bytes_1x = hkv * N_kv * dh * arch.kv_bytes
    o_bytes = hq * M_q * dh * arch.a_bytes

    kv_per_head = 2.0 * N_kv * dh * arch.kv_bytes
    sram_kv_pin_cap = 240.0 * 1024.0  # 240 KB usable when KV-pinned (reserving 48 KB for Q/P/O32)
    sram_qgrp_cap = 128.0 * 1024.0    # 128 KB Cluster B budget for Q + O_32b when KV exceeds TCDM
    if (kv_per_head <= sram_kv_pin_cap) or (M_q == 1):
        n_kv_pass = 1.0
    else:
        bytes_per_qtok = gqa * (arch.a_bytes + 4.0) * dh
        q_grp_fa = max(16, 16 * int(sram_qgrp_cap // max(1.0, 16.0 * bytes_per_qtok)))
        n_kv_pass = max(1.0, math.ceil(M_q / float(q_grp_fa)) * causal_frac)
    dram_k = n_kv_pass * k_bytes_1x
    dram_v = n_kv_pass * v_bytes_1x

    bk = max(16, arch.attn_bk)
    num_dv = max(1, math.ceil(dh / 16.0))
    gqa_groups = hkv if is_decode else hq
    m_r = gqa if is_decode else min(16, M_q)

    # Exact per-Q-tile causal KV-block launches matching tb_log8llm_full_layer.sv:513-520
    if use_causal:
        blks_per_group = sum(
            max(1, math.ceil(min(N_kv, (q + 1) * 16) / float(bk)))
            for q in range(num_q_tiles)
        )
    else:
        blks_per_group = num_q_tiles * max(1, math.ceil(N_kv / float(bk)))

    total_blk_launches = float(gqa_groups * blks_per_group)
    rescaled_blks = max(0.0, total_blk_launches - float(gqa_groups * num_q_tiles))

    # Exp-Free Softmax [C3] runs pipelined INLINE on QK^T Rolling Drain (log8llm_tile_fsm.sv:164):
    # 0 sequential stall cycles added to compute_cycles; active power accounted via softmax_active_cycles.
    softmax_active_cycles = hq * M_q * (math.ceil((N_kv * causal_frac) / 16.0) + arch.softmax_nr_div_cycles)

    # O_32b Pre-load (ST_PRELOAD, 2 cyc/slot) + Save (ST_O32_DRAIN, 2 cyc/slot) across all dv slices
    o32_preload_drain_cycles = rescaled_blks * (4.0 * m_r * num_dv) * sram_keep

    # TCDM traffic:
    #   - 0 bytes for S!
    #   - P_tile (0.5625 B/elem) written after QK^T and read back by PV
    #   - Auto-dv O_32b (4 B/elem) preload/save across kv_blk > 0 slices
    p_bytes = hq * M_q * N_kv * causal_frac * arch.a_bytes
    o32_rescal_bytes = rescaled_blks * (m_r * dh * 4.0) * sram_keep

    sram_wr = q_bytes + dram_k + dram_v + p_bytes + o32_rescal_bytes + o_bytes
    sram_rd = (
        q_bytes
        + hq * (N_kv * dh * causal_frac * arch.kv_bytes)
        + hq * (N_kv * dh * causal_frac * arch.kv_bytes) * sram_keep
        + p_bytes * sram_keep
        + o32_rescal_bytes
    )

    # CPU stall only when auto_dv=False (ablation step)
    dv_stall_cycles = (
        0.0 if arch.auto_dv else total_blk_launches * num_dv * arch.cpu_dv_irq_stall_cycles
    )

    # Per-block CSR/launch/drain overhead calibrated to log8llm_tile_fsm.sv
    blk_csr_cycles = total_blk_launches * arch.attn_blk_csr_overhead_cycles

    # SLQ [C2] quantizes final O (P_tile is already quantized inside [C3] u_exp_free_softmax)
    quant_cycles = math.ceil((hq * M_q * dh) / 16.0)
    compute_cycles = (
        qk_cycles
        + pv_cycles
        + o32_preload_drain_cycles
        + dv_stall_cycles
        + blk_csr_cycles
    )
    dram_rd = q_bytes + dram_k + dram_v
    dram_wr = o_bytes
    dma_cycles = (dram_rd + dram_wr) / arch.dram_eff_bytes_per_cycle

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
        mac_active_cycles=qk_cycles + pv_cycles_full * pv_keep,
        sfu_sm_active_cycles=softmax_active_cycles,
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
    nvecs = math.ceil(dim / 16.0)
    if op_name.startswith("rmsnorm"):
        # Multi-stage 8-lane Custom-FP20 SFU (chunk + tree-sum + rsqrt NR + scale)
        elem_cycles = M * (
            passes_read * nvecs * arch.sfu_rmsnorm_cyc_per_vec_pass
            + arch.sfu_rmsnorm_token_overhead_cycles
        )
    else:
        elem_cycles = math.ceil((M * dim) / 16.0) * arch.sfu_elem_cyc_per_vec

    quant_cycles = math.ceil((M * dim) / 16.0) if (quantize_out and arch.quant_power_mw > 0) else 0

    # Activation TCDM capacity (one cluster minus reserve) for intermediate DRAM spill check
    act_sram_cap = arch.sram_bytes * 0.45
    out_bytes = (M * dim * arch.a_bytes) if quantize_out else (M * dim * 2.0)
    in_b_bytes = M * dim * 2.0  # FP16 second operand (e.g., Gate in SwiGLU, X in Residual)

    if arch.fused_sfu and can_fuse:
        # Fused via on-chip skid FIFO: primary operand A has 0 TCDM read,
        # secondary operand B (for 2-input SwiGLU / Residual) still reads from TCDM/DRAM.
        sram_rd = max(0, passes_read - 1) * in_b_bytes
        sram_wr = out_bytes
        dram_wr = out_bytes if (op_name in ("res1", "res2") or out_bytes > act_sram_cap) else 0.0
        dram_rd = (
            in_b_bytes
            if (passes_read > 1 and (op_name in ("res1", "res2") or in_b_bytes > act_sram_cap))
            else 0.0
        )
        # Final-tile non-overlapped SFU pipeline drain tail (all earlier tiles run overlapped
        # behind the GEMM array via the on-chip skid FIFO; full SFU energy is still accounted
        # via sfu_sm_active_cycles = elem_cycles).
        compute_cycles = min(16, M) * arch.sfu_elem_cyc_per_vec + arch.tile_overhead_cycles
    else:
        # Unfused (or entry RMSNorm): full TCDM read/write of FP16 intermediates
        sram_rd = passes_read * M * dim * 2.0
        sram_wr = out_bytes
        dram_wr = out_bytes if (op_name in ("res1", "res2") or out_bytes > act_sram_cap) else 0.0
        if op_name.startswith("rmsnorm"):
            # Gamma vector loaded once from DRAM per RMSNorm
            dram_rd = nvecs * 4.0 * 9.0
        else:
            dram_rd = (
                in_b_bytes
                if (op_name in ("res1", "res2") or (passes_read > 1 and in_b_bytes > act_sram_cap))
                else 0.0
            )
        compute_cycles = elem_cycles + arch.tile_overhead_cycles + (
            arch.quant_latency_cycles if quant_cycles > 0 else 0
        )

    dma_cycles = (dram_rd + dram_wr) / arch.dram_eff_bytes_per_cycle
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
