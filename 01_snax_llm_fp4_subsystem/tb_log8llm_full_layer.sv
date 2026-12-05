// =============================================================================
// Testbench: tb_log8llm_full_layer.sv
// Description: Complete End-to-End Edge LLM Transformer Layer Benchmark
//   Architecture: Edge Llama-3 (d_model=512, d_ff=1536, H_q=8, H_kv=2 [GQA 4:1], d_h=64)
//   Executes ALL 8 real hardware stages on `log8llm_top.sv`:
//     1. Input RMSNorm          (u_read_256b -> u_sfu RMSNorm -> u_slq_encoder [C1] -> Log8-FP4)
//     2. Q / K / V Projections  (u_tile_fsm GEMM + Async Ping-Pong DMA + u_v_trans on V)
//     3. RoPE (Q & K)           (u_read_256b Dual -> u_sfu RoPE -> u_slq_encoder [C1] -> Log8-FP4)
//     4. FlashAttention (GQA)   (u_tile_fsm OP_ATTN_QK + Auto-dv=4 PV + Causal Mask -> Log8-FP4)
//     5. O_proj + Residual 1    (u_tile_fsm GEMM + u_sfu Residual Add)
//     6. Post-Attn RMSNorm      (u_sfu RMSNorm -> u_slq_encoder [C1] -> Log8-FP4)
//     7. SwiGLU FFN (Gate/Up)   (u_tile_fsm GEMM + u_sfu SwiGLU -> u_slq_encoder [C1] -> Log8-FP4)
//     8. Down_proj + Residual 2 (u_tile_fsm GEMM + u_sfu Residual Add + DMA Write)
//   Runs BOTH:
//     - PREFILL (M=64 tokens, Causal N_KV=64)
//     - DECODE  (M=1  token,  KV-Cache N_KV=256, GQA 4:1 batched M_r=4!)
//   Runtime DRAM BW throttle: +DRAM_BW_MBPS=25600 (default: 25.6 GB/s LPDDR5-6400 @ 500 MHz)
// =============================================================================
`timescale 1ns/1ps

module tb_log8llm_full_layer;
    localparam int unsigned DATA_WIDTH  = 72;
    localparam int unsigned STRB_WIDTH  = 9;
    localparam int unsigned ADDR_WIDTH  = 32;
    localparam int unsigned DRAM_DATA_W = 512;

    // Edge LLM Transformer Layer Config (Llama-3 proportions, GQA 4:1)
    localparam int D_MODEL   = 512;
    localparam int D_FF      = 1536;
    localparam int H_Q       = 8;
    localparam int H_KV      = 2;
    localparam int GQA_G     = H_Q / H_KV;       // 4
    localparam int D_HEAD    = 64;
    localparam int D_KV      = H_KV * D_HEAD;    // 128
    localparam int M_PREFILL = 64;
    localparam int N_KV_DEC  = 256;

    // Token-Bucket DRAM Bandwidth Throttle (@ 500 MHz, Peak = 32,000 MB/s)
    localparam int BW_PEAK_MBPS = 32000;
    localparam int TOKEN_CAP    = BW_PEAK_MBPS * 2;
    int bw_target_mbps = 25600; // Default: 25.6 GB/s (JEDEC JESD209-5 32-bit LPDDR5-6400)

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #1 clk = ~clk;

    // Stage Profiler
    // 0:RMSNorm, 1:QKV+RoPE+VTrans, 2:FlashAttn, 3:O_proj+Res1, 4:FFN_GateUp+SwiGLU, 5:Down+Res2
    int   cur_stage = 0;
    int   cur_mode  = 0; // 0:Prefill, 1:Decode
    logic prof_en   = 1'b0;

    longint st_cyc    [0:1][0:5];
    longint st_mac    [0:1][0:5];
    longint st_dma    [0:1][0:5];
    longint st_sfu    [0:1][0:5];
    longint st_dram_b [0:1][0:5];

    // DUT signals
    logic                     csr_req_valid, csr_req_ready, csr_req_write;
    logic [11:0]              csr_req_addr;
    logic [31:0]              csr_req_wdata;
    logic                     csr_rsp_valid;
    logic [31:0]              csr_rsp_rdata;

    logic                     cpu_req_valid, cpu_req_ready, cpu_req_write;
    logic [ADDR_WIDTH-1:0]    cpu_req_addr;
    logic [DATA_WIDTH-1:0]    cpu_req_wdata;
    logic [STRB_WIDTH-1:0]    cpu_req_strb;
    logic                     cpu_rsp_valid;
    logic [DATA_WIDTH-1:0]    cpu_rsp_rdata;

    logic                     dram_req_valid, dram_req_ready, dram_req_write;
    logic [ADDR_WIDTH-1:0]    dram_req_addr;
    logic [DRAM_DATA_W-1:0]   dram_req_wdata;
    logic [DRAM_DATA_W/8-1:0] dram_req_strb;
    logic                     dram_rsp_valid;
    logic [DRAM_DATA_W-1:0]   dram_rsp_rdata;
    logic                     irq_done;

    log8llm_top #(
        .DATA_WIDTH    (DATA_WIDTH),
        .STRB_WIDTH    (STRB_WIDTH),
        .ADDR_WIDTH    (ADDR_WIDTH),
        .NUM_BANKS     (32),
        .BANK_DEPTH    (1024),
        .NUM_LANES     (16),
        .ACC_DEPTH     (16),
        .SFU_ALU_LANES (8),
        .DRAM_DATA_W   (DRAM_DATA_W),
        .ACC_USE_FF    (1'b0)
    ) dut (
        .clk                  (clk),
        .rst_n                (rst_n),
        .csr_req_valid_i      (csr_req_valid),
        .csr_req_ready_o      (csr_req_ready),
        .csr_req_write_i      (csr_req_write),
        .csr_req_addr_i       (csr_req_addr),
        .csr_req_wdata_i      (csr_req_wdata),
        .csr_rsp_valid_o      (csr_rsp_valid),
        .csr_rsp_rdata_o      (csr_rsp_rdata),
        .cpu_tcdm_req_valid_i (cpu_req_valid),
        .cpu_tcdm_req_ready_o (cpu_req_ready),
        .cpu_tcdm_req_addr_i  (cpu_req_addr),
        .cpu_tcdm_req_write_i (cpu_req_write),
        .cpu_tcdm_req_wdata_i (cpu_req_wdata),
        .cpu_tcdm_req_strb_i  (cpu_req_strb),
        .cpu_tcdm_rsp_valid_o (cpu_rsp_valid),
        .cpu_tcdm_rsp_rdata_o (cpu_rsp_rdata),
        .dram_req_valid_o     (dram_req_valid),
        .dram_req_ready_i     (dram_req_ready),
        .dram_req_addr_o      (dram_req_addr),
        .dram_req_write_o     (dram_req_write),
        .dram_req_wdata_o     (dram_req_wdata),
        .dram_req_strb_o      (dram_req_strb),
        .dram_rsp_valid_i     (dram_rsp_valid),
        .dram_rsp_rdata_i     (dram_rsp_rdata),
        .fsm_drain_req_i      (1'b0),
        .fsm_drain_ready_o    (),
        .fsm_drain_slot_i     (4'd0),
        .fsm_drain_clear_i    (1'b0),
        .fsm_acc_slot_i       (4'd0),
        .fsm_lane_mask_i      (16'hFFFF),
        .irq_done_o           (irq_done)
    );

    // Procedural 512-bit DRAM with Token-Bucket BW Limiter
    int tokens_q;
    assign dram_req_ready = (bw_target_mbps >= BW_PEAK_MBPS) ? 1'b1 : (tokens_q >= BW_PEAK_MBPS);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tokens_q       <= TOKEN_CAP;
            dram_rsp_valid <= 1'b0;
            dram_rsp_rdata <= '0;
        end else begin
            int nxt_tok;
            nxt_tok = tokens_q + bw_target_mbps;
            if (dram_req_valid && dram_req_ready) nxt_tok = nxt_tok - BW_PEAK_MBPS;
            if (nxt_tok > TOKEN_CAP)              nxt_tok = TOKEN_CAP;
            tokens_q <= nxt_tok;

            dram_rsp_valid <= 1'b0;
            if (dram_req_valid && dram_req_ready && !dram_req_write) begin
                dram_rsp_valid <= 1'b1;
                // Valid FP16/Log8-FP4 deterministic pattern (0x3C00 = 1.0 in FP16)
                for (int h = 0; h < 32; h++)
                    dram_rsp_rdata[h*16 +: 16] <= 16'h3C00 ^ h[15:0];
            end
        end
    end

    // Live Per-Stage Cycle Profiler
    always_ff @(posedge clk) begin
        if (rst_n && prof_en) begin
            st_cyc[cur_mode][cur_stage] <= st_cyc[cur_mode][cur_stage] + 1;
            if (dut.u_core.mac_fire_o)           st_mac[cur_mode][cur_stage] <= st_mac[cur_mode][cur_stage] + 1;
            if (!dut.dma_ready)                  st_dma[cur_mode][cur_stage] <= st_dma[cur_mode][cur_stage] + 1;
            if (dut.sfu_busy || dut.v_busy)      st_sfu[cur_mode][cur_stage] <= st_sfu[cur_mode][cur_stage] + 1;
            if (dram_req_valid && dram_req_ready)
                st_dram_b[cur_mode][cur_stage]   <= st_dram_b[cur_mode][cur_stage] + 64;
        end
    end

    // =========================================================================
    // Helper Tasks
    // =========================================================================
    task automatic csr_write(input logic [11:0] addr, input logic [31:0] data);
        @(negedge clk);
        csr_req_valid = 1'b1; csr_req_write = 1'b1;
        csr_req_addr  = addr; csr_req_wdata = data;
        @(posedge clk);
        @(negedge clk);
        csr_req_valid = 1'b0; csr_req_write = 1'b0;
    endtask

    task automatic csr_read(input logic [11:0] addr, output logic [31:0] data);
        @(negedge clk);
        csr_req_valid = 1'b1; csr_req_write = 1'b0; csr_req_addr = addr;
        @(posedge clk);
        @(negedge clk);
        csr_req_valid = 1'b0;
        data = csr_rsp_rdata;
    endtask

    task automatic wait_status_clear(input logic [31:0] mask, input int max_cyc, input string tag);
        logic [31:0] st;
        int cyc = 0;
        repeat (2) @(posedge clk);
        do begin
            csr_read(12'h008, st);
            cyc++;
            if (cyc > max_cyc) begin
                $display("[FAIL] Timeout waiting for %s (status=0x%08x)", tag, st);
                $finish;
            end
        end while ((st & mask) != 32'd0);
    endtask

    function automatic logic [31:0] pack_c0(
        input logic        preload,
        input logic [4:0]  num_dv,
        input logic        row_start,
        input logic        keep_dm,
        input logic [1:0]  op_mode,
        input logic [4:0]  m_toks,
        input logic [15:0] last_mask
    );
        return {1'b0, preload, num_dv, row_start, keep_dm, op_mode, m_toks, last_mask};
    endfunction

    task automatic run_dma(input logic dir_wr, input logic [31:0] dram_a, input logic [31:0] tcdm_a, input int nbytes);
        csr_write(12'h010, {31'd0, dir_wr});
        csr_write(12'h014, dram_a);
        csr_write(12'h018, tcdm_a);
        csr_write(12'h01C, nbytes);
        csr_write(12'h000, 32'h0001);
        wait_status_clear(32'h0004, 50000, "DMA");
    endtask

    task automatic prep_dma(input logic dir_wr, input logic [31:0] dram_a, input logic [31:0] tcdm_a, input int nbytes);
        csr_write(12'h010, {31'd0, dir_wr});
        csr_write(12'h014, dram_a);
        csr_write(12'h018, tcdm_a);
        csr_write(12'h01C, nbytes);
    endtask

    // -------------------------------------------------------------------------
    // Stage Helper 1: RMSNorm (M tokens x D_MODEL -> SLQ [C1] -> Log8-FP4)
    // -------------------------------------------------------------------------
    task automatic run_rmsnorm(input int m_toks, input int d_dim);
        int nvecs = d_dim / 16; // 32 vectors/token for d_model=512
        // Load gamma (nvecs * 4 * 9B) from DRAM -> Cluster A
        run_dma(1'b0, 32'h0001_0000, 32'h00000, nvecs * 4 * 9);
        // Configure SFU RMSNorm -> SLQ [C1] -> Write-Out MODE_FP4 (72b Log8-FP4)
        csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});
        // csr[0xB0]: nvecs[31:16], op=2(RMSNorm)[5:3], out_fp16=0[2], fused_a=0[1], en=1[0]
        csr_write(12'h0B0, {16'(nvecs), 10'd0, 3'd2, 1'b0, 1'b0, 1'b1});
        csr_write(12'h0B4, 32'h3B00_0000); // 1/512 in FP32
        csr_write(12'h0B8, 32'h3727_C5AC); // eps = 1e-5 in FP32

        csr_write(12'h068, nvecs);
        csr_write(12'h06C, 32'h40);
        csr_write(12'h070, 32'd1);         // 1 batch per pass
        csr_write(12'h074, 32'd0);
        csr_write(12'h078, 32'h00000);     // gamma base (Pass 2)
        csr_write(12'h07C, 32'h40);

        csr_write(12'h080, 32'd0);         // WO MODE_FP4 (72b Log8-FP4 from SLQ!)
        csr_write(12'h088, nvecs);
        csr_write(12'h08C, 32'h10);

        for (int t = 0; t < m_toks; t++) begin
            logic [31:0] tok_x_addr = 32'h40000 + (t[3:0]) * 32'h800;
            logic [31:0] tok_y_addr = 32'h20000 + (t[3:0]) * 32'h200;
            csr_write(12'h064, tok_x_addr);
            csr_write(12'h084, tok_y_addr);

            // Pass 1: 1-stream Read (X only) + start SFU RMSNorm (sum-of-squares + rsqrt)
            csr_write(12'h060, 32'd0);     // dual_en = 0
            csr_write(12'h000, 32'h0028);  // bit[3]=rd, bit[5]=sfu
            wait_status_clear(32'h0020, 5000, "RMSNorm Pass1 RD");

            // Pass 2: Dual-stream Read (A=X, B=gamma) + Write-Out (SLQ Log8-FP4)
            csr_write(12'h060, 32'd1);     // dual_en = 1
            csr_write(12'h000, 32'h0018);  // bit[3]=rd, bit[4]=wo
            wait_status_clear(32'h00E0, 5000, "RMSNorm Pass2 RD+WO+SFU");
        end
        csr_write(12'h0B0, 32'd0); // Disable SFU
    endtask

    // -------------------------------------------------------------------------
    // Stage Helper 2: Dual-Stream SFU Elementwise (RoPE / SwiGLU / Residual)
    // -------------------------------------------------------------------------
    task automatic run_sfu_elem(input logic [2:0] sfu_op, input int total_vecs, input logic out_fp16);
        // Process in chunks of 32 vectors (fits TCDM cleanly)
        int rem = total_vecs;
        csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});
        csr_write(12'h0B0, {16'd1, 10'd0, sfu_op, out_fp16, 1'b0, 1'b1});
        csr_write(12'h060, 32'd1);     // Dual-stream A & B
        csr_write(12'h064, 32'h00000);
        csr_write(12'h06C, 32'h40);
        csr_write(12'h070, 32'd1);
        csr_write(12'h074, 32'd0);
        csr_write(12'h078, 32'h40000);
        csr_write(12'h07C, 32'h40);
        csr_write(12'h080, out_fp16 ? 32'd1 : 32'd0); // FP16 or Log8-FP4 (via SLQ [C1])
        csr_write(12'h084, 32'h48000);
        csr_write(12'h08C, out_fp16 ? 32'h40 : 32'h10);

        while (rem > 0) begin
            int chunk = (rem > 64) ? 64 : rem;
            csr_write(12'h068, chunk);
            csr_write(12'h088, chunk);
            csr_write(12'h000, 32'h0018); // bit[3]=rd, bit[4]=wo (SFU is streaming)
            wait_status_clear(32'h00E0, 10000, "SFU Elem");
            rem -= chunk;
        end
        csr_write(12'h0B0, 32'd0);
    endtask

    // -------------------------------------------------------------------------
    // Stage Helper 3: Tiled GEMM with Async Ping-Pong DMA + Optional FUSED SFU!
    //   - fused_sfu_en=1: chains GEMM -> u_sfu_fused_fifo -> u_sfu (RoPE/SwiGLU/Residual)
    //                     -> (u_slq_encoder [C1] if out_fp4=1) -> u_write_out IN ONE PASS!
    //   - do_v_trans=1:   routes V_proj -> 16x16 u_v_trans -> SLQ [C1] -> Log8-FP4
    // -------------------------------------------------------------------------
    task automatic run_gemm_layer(
        input int         M,
        input int         K,
        input int         N,
        input logic       out_fp4,
        input logic       do_v_trans,
        input logic       fused_sfu_en,
        input logic [2:0] fused_sfu_op
    );
        int k_blks      = K / 16;
        int m_tile      = (M >= 16) ? 16 : M;
        int num_m_blk   = (M + m_tile - 1) / m_tile;
        // Max N-tiles per Cluster (~72 KB budget for W_sub; allows nt=16 for K=512, nt=4 for K=1536)
        int nt_per_sub  = (N / 16 >= 16 && (k_blks * 16 <= 512)) ? 16 :
                          (N / 16 >= 8  && (k_blks * 8  <= 512)) ? 8  :
                          (N / 16 >= 4  && (k_blks * 4  <= 512)) ? 4  :
                          (N / 16 >= 2) ? 2 : 1;
        int num_n_sub   = (N / 16) / nt_per_sub;
        int w_sub_b     = nt_per_sub * k_blks * 16 * 9;
        int x_tile_b    = m_tile * k_blks * 9;
        int x_all_b     = num_m_blk * x_tile_b;
        int y_tile_b    = out_fp4 ? (nt_per_sub * m_tile * 9) : (nt_per_sub * m_tile * 4 * 9);
        int w_addr_span = nt_per_sub * k_blks * 32'h100;
        int x_tile_addr = m_tile * k_blks * 16; // in TCDM address units (16B/word)
        int x_all_addr  = num_m_blk * x_tile_addr;
        // Prefill: pin full X matrix ONCE in Cluster B upper space if W_sub + X_all <= 0x30000
        // (leaving 0x70000..0x7FFFF free for y_cur/y_prev/Op B), avoiding N-outer DRAM re-reads!
        logic        can_pin_x  = (m_tile > 1) && ((w_addr_span + x_all_addr) <= 32'h30000);
        logic [31:0] x_pin_base = 32'h40000 + w_addr_span;
        logic [31:0] last_cl_xy = ((num_n_sub - 1) % 2 == 0) ? 32'h40000 : 32'h00000;
        logic [31:0] last_y_off = (m_tile == 1) ? 32'h30000 :
                                  (((num_m_blk - 1) % 2 == 0) ? 32'h30000 : 32'h34000);

        // Static CSRs
        csr_write(12'h004, {16'hFFFF, 8'hD0, (do_v_trans ? 2'd1 : 2'd0), 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});
        if (fused_sfu_en) begin
            // Fused SFU: Operand A from u_sfu_fused_fifo (fused_a=1), Operand B from u_read_256b (1-stream)
            csr_write(12'h0B0, {16'd1, 10'd0, fused_sfu_op, !out_fp4, 1'b1, 1'b1});
            csr_write(12'h060, 32'd0);               // 1-stream Operand B (cos/sin, X_res, or Gate)
            csr_write(12'h068, nt_per_sub * m_tile); // matches GEMM output vectors
            csr_write(12'h06C, 32'h40);
            csr_write(12'h070, 32'd1);
            csr_write(12'h074, 32'd0);
        end else begin
            csr_write(12'h0B0, 32'd0);
        end
        csr_write(12'h024, m_tile);
        csr_write(12'h028, k_blks);
        csr_write(12'h02C, 32'h100);
        csr_write(12'h030, nt_per_sub);
        csr_write(12'h034, 32'h100);
        csr_write(12'h044, m_tile);
        csr_write(12'h048, 32'h10);
        csr_write(12'h04C, k_blks);
        csr_write(12'h050, (m_tile == 1) ? 32'h10 : 32'h100);
        csr_write(12'h054, nt_per_sub);
        csr_write(12'h080, out_fp4 ? 32'd0 : 32'd1);
        csr_write(12'h088, nt_per_sub * m_tile);
        csr_write(12'h08C, out_fp4 ? 32'h10 : 32'h40);
        csr_write(12'h0C0, pack_c0(1'b0, 5'd1, 1'b0, 1'b0, 2'd0, m_tile[4:0], 16'hFFFF));
        csr_write(12'h0C4, {16'(nt_per_sub), 16'(k_blks)});
        if (do_v_trans) csr_write(12'h0BC, nt_per_sub);

        // Bootstrap W_sub[0] -> Cluster A, X -> TCDM
        run_dma(1'b0, 32'h0000_0000, 32'h00000, w_sub_b);
        if (can_pin_x) begin
            run_dma(1'b0, 32'h0100_0000, x_pin_base, x_all_b);
        end else begin
            run_dma(1'b0, 32'h0100_0000, 32'h60000, x_tile_b);
            if (m_tile == 1) run_dma(1'b0, 32'h0100_0000, 32'h20000, x_tile_b); // mirror tiny Decode X
        end

        for (int n_blk = 0; n_blk < num_n_sub; n_blk++) begin
            logic [31:0] cl_w  = (n_blk[0] == 1'b0) ? 32'h00000 : 32'h40000;
            logic [31:0] cl_xy = (n_blk[0] == 1'b0) ? 32'h40000 : 32'h00000;
            csr_write(12'h020, cl_w);
            if (fused_sfu_en) csr_write(12'h064, cl_xy + 32'h38000); // Operand B slot

            if (n_blk > 0 && m_tile > 1) begin
                run_dma(1'b1, 32'h0200_0000, cl_w + last_y_off, y_tile_b);
                if (!can_pin_x) run_dma(1'b0, 32'h0100_0000, cl_xy + 32'h20000, x_tile_b);
            end

            for (int m_blk = 0; m_blk < num_m_blk; m_blk++) begin
                logic [31:0] x_cur  = can_pin_x ? (x_pin_base + m_blk * x_tile_addr)
                                                : (cl_xy + ((m_blk[0] == 1'b0) ? 32'h20000 : 32'h28000));
                logic [31:0] x_nxt  = cl_xy + ((m_blk[0] == 1'b0) ? 32'h28000 : 32'h20000);
                logic [31:0] y_cur  = cl_xy + ((m_blk[0] == 1'b0) ? 32'h30000 : 32'h34000);
                logic [31:0] y_prev = (m_tile == 1) ? (cl_w + 32'h30000)
                                                    : (cl_xy + ((m_blk[0] == 1'b0) ? 32'h34000 : 32'h30000));
                logic [31:0] trig_base = 32'h0200 | (do_v_trans ? 32'h0040 : 32'd0)
                                                  | (fused_sfu_en ? 32'h0008 : 32'd0); // bit[3]=rd_start for Op B
                logic [31:0] wait_mask = 32'h0400 | (do_v_trans ? 32'h0100 : 32'd0)
                                                  | (fused_sfu_en ? 32'h00E0 : 32'd0); // rd+wo+sfu busy

                csr_write(12'h040, x_cur);
                csr_write(12'h084, y_cur);

                if (m_tile == 1) begin
                    // Decode: DMA Read W_nxt || Compute (0 bank conflict!), then DMA Write Y_prev
                    if (n_blk < num_n_sub - 1) begin
                        prep_dma(1'b0, (n_blk + 1) * w_sub_b, cl_xy, w_sub_b);
                        csr_write(12'h000, trig_base | 32'h0001);
                        wait_status_clear(wait_mask | 32'h0004, 50000, "Decode GEMM || DMA Read");
                    end else begin
                        csr_write(12'h000, trig_base);
                        wait_status_clear(wait_mask, 50000, "Decode GEMM Final");
                    end
                    if (n_blk > 0) run_dma(1'b1, 32'h0200_0000, y_prev, y_tile_b);
                end else if (can_pin_x) begin
                    // Prefill with X pinned ONCE in TCDM:
                    //   m_blk == 0 overlaps DMA Read W_nxt; m_blk > 0 overlaps DMA Write y_prev!
                    if (m_blk == 0) begin
                        if (n_blk < num_n_sub - 1) begin
                            prep_dma(1'b0, (n_blk + 1) * w_sub_b, cl_xy, w_sub_b);
                            csr_write(12'h000, trig_base | 32'h0001);
                            wait_status_clear(wait_mask | 32'h0004, 50000, "Prefill PinX m0 || DMA Read W");
                        end else begin
                            csr_write(12'h000, trig_base);
                            wait_status_clear(wait_mask, 50000, "Prefill PinX m0");
                        end
                    end else begin
                        prep_dma(1'b1, 32'h0200_0000, y_prev, y_tile_b);
                        csr_write(12'h000, trig_base | 32'h0001);
                        wait_status_clear(wait_mask | 32'h0004, 50000, "Prefill PinX || DMA Write Y");
                    end
                end else begin
                    // Prefill N-Outer fallback: Async Ping-Pong DMA Read X + Write Y
                    if (m_blk < num_m_blk - 1) begin
                        if (m_blk > 0) begin
                            prep_dma(1'b1, 32'h0200_0000, y_prev, y_tile_b);
                            csr_write(12'h000, trig_base | 32'h0001);
                            wait_status_clear(32'h0004, 50000, "Prefill DMA Write Y");
                            prep_dma(1'b0, 32'h0100_0000, x_nxt, x_tile_b);
                            csr_write(12'h000, 32'h0001);
                            wait_status_clear(wait_mask | 32'h0004, 50000, "Prefill GEMM || DMA Read X");
                        end else begin
                            prep_dma(1'b0, 32'h0100_0000, x_nxt, x_tile_b);
                            csr_write(12'h000, trig_base | 32'h0001);
                            wait_status_clear(wait_mask | 32'h0004, 50000, "Prefill GEMM m0 || DMA Read X");
                        end
                    end else if (n_blk < num_n_sub - 1) begin
                        if (m_blk > 0) begin
                            prep_dma(1'b1, 32'h0200_0000, y_prev, y_tile_b);
                            csr_write(12'h000, trig_base | 32'h0001);
                            wait_status_clear(32'h0004, 50000, "Prefill DMA Write Y last m");
                            prep_dma(1'b0, (n_blk + 1) * w_sub_b, cl_xy, w_sub_b);
                            csr_write(12'h000, 32'h0001);
                            wait_status_clear(wait_mask | 32'h0004, 50000, "Prefill GEMM || DMA Read W");
                        end else begin
                            prep_dma(1'b0, (n_blk + 1) * w_sub_b, cl_xy, w_sub_b);
                            csr_write(12'h000, trig_base | 32'h0001);
                            wait_status_clear(wait_mask | 32'h0004, 50000, "Prefill GEMM || DMA Read W");
                        end
                    end else begin
                        if (m_blk > 0) begin
                            prep_dma(1'b1, 32'h0200_0000, y_prev, y_tile_b);
                            csr_write(12'h000, trig_base | 32'h0001);
                            wait_status_clear(wait_mask | 32'h0004, 50000, "Prefill GEMM Final || DMA Write");
                        end else begin
                            csr_write(12'h000, trig_base);
                            wait_status_clear(wait_mask, 50000, "Prefill GEMM Final");
                        end
                    end
                end
            end
        end
        // Epilogue DMA Write final Y & disable SFU
        run_dma(1'b1, 32'h0200_0000, last_cl_xy + last_y_off, y_tile_b);
        csr_write(12'h0B0, 32'd0);
    endtask

    // -------------------------------------------------------------------------
    // Stage Helper 4: TCDM-Tiled FlashAttention (GQA 4:1, Causal, Auto-dv=4)
    // -------------------------------------------------------------------------
    task automatic run_flash_attention(input int m_q, input int n_kv, input logic causal);
        int k_blks = D_HEAD / 16; // 4
        int num_dv = D_HEAD / 16; // 4
        // Prefill: 16 queries/Q_tile per Q-head; Decode (m_q=1): batch all GQA_G=4 Q-heads into 1 Q_tile!
        int m_r          = (m_q == 1) ? GQA_G : 16;
        int q_tiles_per_kv = (m_q == 1) ? 1 : (GQA_G * (m_q / 16));
        int kv_bytes     = n_kv * k_blks * 9; // bytes for K (same for V)

        csr_write(12'h0B0, 32'd0); // SFU off

        // Hoist static FlashAttention CSRs outside the kv loop
        csr_write(12'h024, m_r);
        csr_write(12'h034, 32'h100);
        csr_write(12'h044, m_r);
        csr_write(12'h048, 32'h10);
        csr_write(12'h060, 32'd0);
        csr_write(12'h064, 32'h42000);
        csr_write(12'h068, m_r * 2);
        csr_write(12'h06C, 32'h40);
        csr_write(12'h070, 32'd1);
        csr_write(12'h0C8, 32'h100);
        csr_write(12'h0CC, m_r * 32'h80);

        for (int kv_h = 0; kv_h < H_KV; kv_h++) begin
            // Level-1 KV_PINNED: load K & V for this KV-head ONCE into Cluster A!
            run_dma(1'b0, 32'h0300_0000 + kv_h * 32'h10000, 32'h00000, kv_bytes); // K
            run_dma(1'b0, 32'h0308_0000 + kv_h * 32'h10000, 32'h10000, kv_bytes); // V

            for (int qt = 0; qt < q_tiles_per_kv; qt++) begin
                int q_blk = (m_q == 1) ? 0 : (qt % (m_q / 16));
                int num_kv_blks = causal ? (q_blk + 1) : (n_kv / 16);

                // Load Q_tile into Cluster B @ 0x40000
                run_dma(1'b0, 32'h0400_0000, 32'h40000, m_r * k_blks * 9);
                csr_write(12'h000, 32'h0080); // attn_clear

                // B_K = 64 (4 x 16-key sub-blocks per chunk via 8-bit p_blk patch in log8llm_core!)
                for (int kv = 0; kv < num_kv_blks; kv += 4) begin
                    int   blk_n    = ((kv + 4) <= num_kv_blks) ? 4 : (num_kv_blks - kv);
                    logic is_first = (kv == 0);
                    logic is_last  = ((kv + blk_n) >= num_kv_blks);

                    // Launch 1: QK^T + Exp-Free Softmax [C3] across blk_n*16 keys -> 72b P_tile @ 0x41000
                    csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b1, 1'b0, 1'b0, is_first, 2'd1});
                    csr_write(12'h020, 32'h00000 + kv * 32'h400);
                    csr_write(12'h028, k_blks);
                    csr_write(12'h02C, 32'h100);
                    csr_write(12'h030, blk_n);
                    csr_write(12'h040, 32'h40000);
                    csr_write(12'h04C, k_blks);
                    csr_write(12'h050, 32'h100);
                    csr_write(12'h054, blk_n);
                    csr_write(12'h080, 32'd0); // MODE_FP4 (72b P_tile)
                    csr_write(12'h084, 32'h41000);
                    csr_write(12'h088, m_r * blk_n);
                    csr_write(12'h08C, 32'h10);
                    csr_write(12'h0C0, pack_c0(1'b0, 5'd1, is_first, 1'b0, 2'd1, m_r[4:0], 16'hFFFF));
                    csr_write(12'h0C4, {16'(blk_n), 16'(k_blks)});
                    csr_write(12'h000, 32'h0200);
                    wait_status_clear(32'h0400, 5000, "FA B_K=64 QK");

                    // Launch 2: Auto-dv=4 P*V (k_blocks=blk_n, 4x fewer O_32b preload/save!)
                    csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, is_last ? 2'd2 : 2'd3});
                    csr_write(12'h020, 32'h10000 + kv * 32'h400);
                    csr_write(12'h028, blk_n);
                    csr_write(12'h02C, 32'h400);
                    csr_write(12'h030, 32'd1);
                    csr_write(12'h040, 32'h41000);
                    csr_write(12'h04C, blk_n);
                    csr_write(12'h050, m_r * 32'h10);
                    csr_write(12'h054, 32'd1);
                    csr_write(12'h080, is_last ? 32'd0 : 32'd1);
                    csr_write(12'h084, is_last ? 32'h46000 : 32'h42000);
                    csr_write(12'h088, is_last ? m_r       : (m_r * 2));
                    csr_write(12'h08C, is_last ? 32'h10    : 32'h40);
                    csr_write(12'h0D0, is_last ? (m_r * 32'h10) : (m_r * 32'h80));
                    csr_write(12'h0C0, pack_c0(!is_first, 5'(num_dv), 1'b0, 1'b1, is_last ? 2'd2 : 2'd3, m_r[4:0], 16'hFFFF));
                    csr_write(12'h0C4, {16'd1, 16'(blk_n)});
                    csr_write(12'h000, 32'h0200);
                    wait_status_clear(32'h0400, 5000, "FA B_K=64 Auto-dv PV");
                end

                // Write final O (Log8-FP4) to DRAM
                run_dma(1'b1, 32'h0500_0000, 32'h46000, m_r * num_dv * 9);
            end
        end
    endtask

    task automatic print_layer_report(input string title, input int mode_idx, input int m_toks);
        string names[0:5] = '{
            "1. RMSNorm (Input + Post-Attn)",
            "2. QKV Proj + RoPE + V-Trans  ",
            "3. FlashAttention (GQA 4:1)   ",
            "4. O_proj + Residual 1        ",
            "5. FFN Gate/Up + SwiGLU       ",
            "6. FFN Down_proj + Residual 2 "
        };
        longint tot_c = 0, tot_m = 0, tot_d = 0, tot_s = 0, tot_b = 0;
        real time_ms, gops, avg_bw, mac_u;
        for (int s = 0; s < 6; s++) begin
            tot_c += st_cyc[mode_idx][s];
            tot_m += st_mac[mode_idx][s];
            tot_d += st_dma[mode_idx][s];
            tot_s += st_sfu[mode_idx][s];
            tot_b += st_dram_b[mode_idx][s];
        end
        time_ms = real'(tot_c) / 500000.0; // @ 500 MHz
        gops    = real'(tot_m) * 512.0 / real'(tot_c) * 0.5;
        avg_bw  = real'(tot_b) / real'(tot_c) * 0.5;
        mac_u   = 100.0 * real'(tot_m) / real'(tot_c);

        $display("\n+==============================================================================================+");
        $display("| %-92s |", title);
        $display("+--------------------------------+-----------+--------+--------+--------+--------+-------------+");
        $display("| Stage                          |    Cycles |  Share |  MAC%%  |  DMA%%  |  SFU%%  |    DRAM (B) |");
        $display("+--------------------------------+-----------+--------+--------+--------+--------+-------------+");
        for (int s = 0; s < 6; s++) begin
            real c_s = real'(st_cyc[mode_idx][s]);
            $display("| %-30s | %9d | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %11d |",
                     names[s], st_cyc[mode_idx][s],
                     100.0 * c_s / real'(tot_c),
                     (c_s > 0) ? 100.0 * real'(st_mac[mode_idx][s]) / c_s : 0.0,
                     (c_s > 0) ? 100.0 * real'(st_dma[mode_idx][s]) / c_s : 0.0,
                     (c_s > 0) ? 100.0 * real'(st_sfu[mode_idx][s]) / c_s : 0.0,
                     st_dram_b[mode_idx][s]);
        end
        $display("+--------------------------------+-----------+--------+--------+--------+--------+-------------+");
        $display("| TOTAL 1 FULL LAYER             | %9d | 100.0%% | %5.1f%% | %5.1f%% | %5.1f%% | %11d |",
                 tot_c, mac_u, 100.0 * real'(tot_d) / real'(tot_c), 100.0 * real'(tot_s) / real'(tot_c), tot_b);
        $display("+----------------------------------------------------------------------------------------------+");
        $display("| @ 500 MHz | Layer Time = %.3f ms | %.2f GOPS | Avg DRAM = %.2f GB/s (%0d B / %.2f MB) |",
                 time_ms, gops, avg_bw, tot_b, real'(tot_b) / 1e6);
        $display("| 16-Layer Edge LLM Est.         | %.2f ms/step | %.1f tok/s (M=%0d)                        |",
                 time_ms * 16.0, real'(m_toks) / (time_ms * 16.0 / 1000.0), m_toks);
        $display("+==============================================================================================+");
    endtask

    // =========================================================================
    // Main Full-Layer Execution: Prefill (M=64) + Decode (M=1, N_KV=256)
    // =========================================================================
    initial begin
        void'($value$plusargs("DRAM_BW_MBPS=%d", bw_target_mbps));
        $display("\n>>> [EDGE LLM FULL LAYER] d_model=%0d, d_ff=%0d, H_q=%0d, H_kv=%0d (GQA %0d:1), d_h=%0d | LPDDR5 = %.1f GB/s @ 500 MHz <<<",
                 D_MODEL, D_FF, H_Q, H_KV, GQA_G, D_HEAD, real'(bw_target_mbps)/1000.0);

        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;
        cpu_req_valid = 0; cpu_req_write = 0; cpu_req_addr = 0; cpu_req_wdata = 0; cpu_req_strb = 0;
        for (int m = 0; m < 2; m++)
            for (int s = 0; s < 6; s++) begin
                st_cyc[m][s] = 0; st_mac[m][s] = 0; st_dma[m][s] = 0; st_sfu[m][s] = 0; st_dram_b[m][s] = 0;
            end

        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // =====================================================================
        // MODE 1: FULL-LAYER PREFILL — FUSED SFU MODE (M=64, Causal N_KV=64)
        //   RoPE(Q/K), Residual 1 & 2, and SwiGLU run FUSED in parallel with GEMM!
        // =====================================================================
        cur_mode = 0;
        prof_en  = 1'b1;

        cur_stage = 0; run_rmsnorm(M_PREFILL, D_MODEL);                                    // 1. Input RMSNorm
        cur_stage = 1;
        run_gemm_layer(M_PREFILL, D_MODEL, D_MODEL, 1'b1, 1'b0, 1'b1, 3'd3);               // 2a. FUSED Q_proj -> RoPE -> SLQ FP4!
        run_gemm_layer(M_PREFILL, D_MODEL, D_KV,    1'b1, 1'b0, 1'b1, 3'd3);               // 2b. FUSED K_proj -> RoPE -> SLQ FP4!
        run_gemm_layer(M_PREFILL, D_MODEL, D_KV,    1'b1, 1'b1, 1'b0, 3'd0);               // 2c. FUSED V_proj -> V-Trans -> SLQ FP4!

        cur_stage = 2; run_flash_attention(M_PREFILL, M_PREFILL, 1'b1);                    // 3. Causal FlashAttention (GQA 4:1)

        cur_stage = 3;
        run_gemm_layer(M_PREFILL, D_MODEL, D_MODEL, 1'b0, 1'b0, 1'b1, 3'd1);               // 4. FUSED O_proj -> Residual Add 1!

        cur_stage = 0; run_rmsnorm(M_PREFILL, D_MODEL);                                    // 5. Post-Attn RMSNorm

        cur_stage = 4;
        run_gemm_layer(M_PREFILL, D_MODEL, D_FF,    1'b0, 1'b0, 1'b0, 3'd0);               // 6a. Gate_proj (FP16)
        run_gemm_layer(M_PREFILL, D_MODEL, D_FF,    1'b1, 1'b0, 1'b1, 3'd4);               // 6b. FUSED Up_proj -> SwiGLU -> SLQ FP4!

        cur_stage = 5;
        run_gemm_layer(M_PREFILL, D_FF,    D_MODEL, 1'b0, 1'b0, 1'b1, 3'd1);               // 7. FUSED Down_proj -> Residual Add 2!

        prof_en = 1'b0;
        print_layer_report("EDGE LLM FULL LAYER [FUSED SFU] — PREFILL (M=64, Causal N_KV=64)", 0, M_PREFILL);

        // =====================================================================
        // MODE 2: FULL-LAYER DECODE — FUSED SFU MODE (M=1, KV-Cache N_KV=256)
        // =====================================================================
        cur_mode = 1;
        prof_en  = 1'b1;

        cur_stage = 0; run_rmsnorm(1, D_MODEL);                                            // 1. Input RMSNorm
        cur_stage = 1;
        run_gemm_layer(1, D_MODEL, D_MODEL, 1'b1, 1'b0, 1'b1, 3'd3);                       // 2a. FUSED Q_proj -> RoPE -> SLQ FP4!
        run_gemm_layer(1, D_MODEL, D_KV,    1'b1, 1'b0, 1'b1, 3'd3);                       // 2b. FUSED K_proj -> RoPE -> SLQ FP4!
        run_gemm_layer(1, D_MODEL, D_KV,    1'b1, 1'b0, 1'b0, 3'd0);                       // 2c. V_proj -> SLQ FP4!

        cur_stage = 2; run_flash_attention(1, N_KV_DEC, 1'b0);                             // 3. Decode FlashAttn (N_KV=256, GQA 4:1)

        cur_stage = 3;
        run_gemm_layer(1, D_MODEL, D_MODEL, 1'b0, 1'b0, 1'b1, 3'd1);                       // 4. FUSED O_proj -> Residual Add 1!

        cur_stage = 0; run_rmsnorm(1, D_MODEL);                                            // 5. Post-Attn RMSNorm

        cur_stage = 4;
        run_gemm_layer(1, D_MODEL, D_FF,    1'b0, 1'b0, 1'b0, 3'd0);                       // 6a. Gate_proj (FP16)
        run_gemm_layer(1, D_MODEL, D_FF,    1'b1, 1'b0, 1'b1, 3'd4);                       // 6b. FUSED Up_proj -> SwiGLU -> SLQ FP4!

        cur_stage = 5;
        run_gemm_layer(1, D_FF,    D_MODEL, 1'b0, 1'b0, 1'b1, 3'd1);                       // 7. FUSED Down_proj -> Residual Add 2!

        prof_en = 1'b0;
        print_layer_report("EDGE LLM FULL LAYER [FUSED SFU] — DECODE  (M=1, KV-Cache N_KV=256)", 1, 1);

        $display("\n[PASS] COMPLETE END-TO-END EDGE LLM LAYER (PREFILL + DECODE) FINISHED WITH 0 HANGS!\n");
        $finish;
    end
endmodule
