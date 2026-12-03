// =============================================================================
// Testbench: tb_log8llm_llama3_1b.sv
// Description: Full-Scale Real Pretrained NousResearch/Llama-3.2-1B Layer 0
//              End-to-End Hardware Verification on `log8llm_top.sv`
//   Architecture: d_model=2048, d_ff=8192, H_q=32, H_kv=8 (GQA 4:1), d_h=64
//   Mode: Decode M=1 token (token #31 attending to N_KV=32 prompt tokens)
//   Data: 100% Real Llama-3.2-1B weights & prompt embeddings loaded via
//         40 MB binary DRAM image (`llama3_1b_dram_init.bin`), 100% Async DMA,
//         ZERO cpu_write72 / cpu_read72!
// =============================================================================
`timescale 1ns/1ps

module tb_log8llm_llama3_1b;
    localparam int unsigned DATA_WIDTH  = 72;
    localparam int unsigned STRB_WIDTH  = 9;
    localparam int unsigned ADDR_WIDTH  = 32;
    localparam int unsigned DRAM_DATA_W = 512;
    localparam int unsigned DRAM_SIZE   = 40 * 1024 * 1024; // 40 MB

    // DRAM Memory Map (exact match to llama3_1b_e2e_verify.py)
    localparam logic [31:0] DRAM_X_IN     = 32'h0000_0000;
    localparam logic [31:0] DRAM_GAMMA1   = 32'h0000_2000;
    localparam logic [31:0] DRAM_GAMMA2   = 32'h0000_4000;
    localparam logic [31:0] DRAM_ROPE_Q   = 32'h0000_6000;
    localparam logic [31:0] DRAM_ROPE_K   = 32'h0000_8000;
    localparam logic [31:0] DRAM_K_CACHE  = 32'h0001_0000;
    localparam logic [31:0] DRAM_V_CACHE  = 32'h0002_0000;

    localparam logic [31:0] DRAM_WQ       = 32'h0010_0000;
    localparam logic [31:0] DRAM_WK       = 32'h0038_0000;
    localparam logic [31:0] DRAM_WV       = 32'h0044_0000;
    localparam logic [31:0] DRAM_WO       = 32'h0050_0000;
    localparam logic [31:0] DRAM_WUP      = 32'h0080_0000;
    localparam logic [31:0] DRAM_WGATE    = 32'h0118_0000;
    localparam logic [31:0] DRAM_WDOWN    = 32'h01B0_0000;

    localparam logic [31:0] DRAM_OUT_BASE = 32'h0250_0000;
    localparam logic [31:0] DRAM_Y_OUT    = 32'h0250_0000;
    localparam logic [31:0] DRAM_H1_OUT   = 32'h0250_2000;
    localparam logic [31:0] DRAM_O_ATTN   = 32'h0250_4000;
    localparam logic [31:0] DRAM_Q_OUT    = 32'h0250_5000;
    localparam logic [31:0] DRAM_K_OUT    = 32'h0250_6000;
    localparam logic [31:0] DRAM_V_OUT    = 32'h0250_7000;
    localparam int unsigned DRAM_OUT_SIZE = 32'h0001_0000; // 64 KB

    // TCDM Memory Map (Cluster A: 0x00000..0x3FFFF, Cluster B: 0x40000..0x7FFFF)
    localparam logic [31:0] TCDM_W_BUF   = 32'h00000; // 0x20000 (73,728 B max chunk)
    localparam logic [31:0] TCDM_GAMMA1  = 32'h20000; // 0x02000 (128 vecs)
    localparam logic [31:0] TCDM_GAMMA2  = 32'h22000; // 0x02000
    localparam logic [31:0] TCDM_ROPE_Q  = 32'h24000; // 0x02000
    localparam logic [31:0] TCDM_ROPE_K  = 32'h26000; // 0x00800
    localparam logic [31:0] TCDM_K_BUF   = 32'h28000; // 2 kv_blks * 0x400 = 0x0800
    localparam logic [31:0] TCDM_V_BUF   = 32'h29000; // 2 kv_blks * 0x400 = 0x0800

    localparam logic [31:0] TCDM_X_IN    = 32'h40000; // 0x02000 (2048 FP16)
    localparam logic [31:0] TCDM_X_NORM  = 32'h44000; // 0x00800 (128 pkts)
    localparam logic [31:0] TCDM_Q       = 32'h45000; // 0x00800 (128 pkts)
    localparam logic [31:0] TCDM_K_CUR   = 32'h46000; // 0x00200 (32 pkts)
    localparam logic [31:0] TCDM_V_CUR   = 32'h47000; // 0x00800 (32 vecs FP16)
    localparam logic [31:0] TCDM_P       = 32'h48000; // 0x00010 (1 pkt)
    localparam logic [31:0] TCDM_O32     = 32'h49000; // 0x00200 (4 dv * 0x80)
    localparam logic [31:0] TCDM_O_ATTN  = 32'h4A000; // 0x00800 (128 pkts)
    localparam logic [31:0] TCDM_H1      = 32'h4C000; // 0x02000 (2048 FP16)
    localparam logic [31:0] TCDM_H1_NORM = 32'h50000; // 0x00800 (128 pkts)
    localparam logic [31:0] TCDM_UP      = 32'h52000; // 0x08000 (512 vecs FP16)
    localparam logic [31:0] TCDM_FFN_MID = 32'h5C000; // 0x02000 (512 pkts)
    localparam logic [31:0] TCDM_Y_OUT   = 32'h60000; // 0x02000 (2048 FP16)

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #1 clk = ~clk;

    logic                     csr_req_valid, csr_req_ready, csr_req_write;
    logic [11:0]              csr_req_addr;
    logic [31:0]              csr_req_wdata;
    logic                     csr_rsp_valid;
    logic [31:0]              csr_rsp_rdata;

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
        .cpu_tcdm_req_valid_i (1'b0),
        .cpu_tcdm_req_ready_o (),
        .cpu_tcdm_req_addr_i  (32'd0),
        .cpu_tcdm_req_write_i (1'b0),
        .cpu_tcdm_req_wdata_i (72'd0),
        .cpu_tcdm_req_strb_i  (9'd0),
        .cpu_tcdm_rsp_valid_o (),
        .cpu_tcdm_rsp_rdata_o (),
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

    // 40 MB Byte-Addressable Mock DRAM
    logic [7:0] dram_mem [0:DRAM_SIZE-1];
    assign dram_req_ready = 1'b1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dram_rsp_valid <= 1'b0;
            dram_rsp_rdata <= '0;
        end else begin
            dram_rsp_valid <= 1'b0;
            if (dram_req_valid && dram_req_ready) begin
                int unsigned base_b;
                base_b = {dram_req_addr[25:6], 6'd0};
                if (dram_req_write) begin
                    for (int b = 0; b < 64; b++)
                        if (dram_req_strb[b] && (base_b + b < DRAM_SIZE))
                            dram_mem[base_b + b] <= dram_req_wdata[b*8 +: 8];
                end else begin
                    dram_rsp_valid <= 1'b1;
                    for (int b = 0; b < 64; b++)
                        dram_rsp_rdata[b*8 +: 8] <= (base_b + b < DRAM_SIZE) ? dram_mem[base_b + b] : 8'd0;
                end
            end
        end
    end

    // Helpers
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

    task automatic run_dma(input logic dir_wr, input logic [31:0] dram_a, input logic [31:0] tcdm_a, input int nbytes);
        csr_write(12'h010, {31'd0, dir_wr});
        csr_write(12'h014, dram_a);
        csr_write(12'h018, tcdm_a);
        csr_write(12'h01C, nbytes);
        csr_write(12'h000, 32'h0001);
        wait_status_clear(32'h0004, 100000, "DMA");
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

    // Stage Helper 1: RMSNorm (M=1, D=2048 -> 128 vecs -> SLQ [C1] -> 128 pkts Log8-FP4)
    task automatic run_rmsnorm_2048(
        input logic [31:0] x_base,
        input logic [31:0] gamma_base,
        input logic [31:0] y_base
    );
        csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});
        csr_write(12'h0B0, {16'd128, 10'd0, 3'd2, 1'b0, 1'b0, 1'b1}); // nvecs=128, RMSNorm, SLQ
        csr_write(12'h0B4, 32'h3A00_0000); // 1/2048 in IEEE FP32
        csr_write(12'h0B8, 32'h3727_C5AC); // eps = 1e-5 in IEEE FP32

        csr_write(12'h064, x_base);
        csr_write(12'h068, 32'd128);
        csr_write(12'h06C, 32'h40);
        csr_write(12'h070, 32'd1);
        csr_write(12'h074, 32'd0);
        csr_write(12'h078, gamma_base);
        csr_write(12'h07C, 32'h40);

        csr_write(12'h080, 32'd0); // MODE_FP4
        csr_write(12'h084, y_base);
        csr_write(12'h088, 32'd128);
        csr_write(12'h08C, 32'h10);

        // Pass 1: X only
        csr_write(12'h060, 32'd0);
        csr_write(12'h000, 32'h0028);
        wait_status_clear(32'h0020, 20000, "RMSNorm2048 P1");

        // Pass 2: X + gamma -> SLQ -> Y
        csr_write(12'h060, 32'd1);
        csr_write(12'h000, 32'h0018);
        wait_status_clear(32'h00E0, 20000, "RMSNorm2048 P2");
        csr_write(12'h0B0, 32'd0);
    endtask

    // Stage Helper 2: Tiled Decode GEMM (M=1, K=k_blks*16, N=nt_total*16) + Optional Fused SFU
    task automatic run_decode_gemm(
        input int          k_blks,
        input int          nt_total,
        input int          nt_sub,
        input logic [31:0] w_dram_base,
        input logic [31:0] x_tcdm_base,
        input logic [31:0] y_tcdm_base,
        input logic        out_fp4,
        input logic        fused_sfu_en,
        input logic [2:0]  fused_sfu_op,
        input logic [31:0] sfu_op_b_base
    );
        int n_chunks = nt_total / nt_sub;
        int w_chunk_bytes = nt_sub * k_blks * 16 * 9;

        csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});

        // Static streamer configs
        csr_write(12'h020, TCDM_W_BUF);
        csr_write(12'h024, 32'd1);
        csr_write(12'h028, k_blks);
        csr_write(12'h02C, 32'h100);
        csr_write(12'h030, nt_sub);
        csr_write(12'h034, 32'h100);

        csr_write(12'h040, x_tcdm_base);
        csr_write(12'h044, 32'd1);
        csr_write(12'h048, 32'h10);
        csr_write(12'h04C, k_blks);
        csr_write(12'h050, 32'h10); // M=1 Decode contiguous k_stride!
        csr_write(12'h054, nt_sub);

        csr_write(12'h080, out_fp4 ? 32'd0 : 32'd1);
        csr_write(12'h088, nt_sub);
        csr_write(12'h08C, out_fp4 ? 32'h10 : 32'h40);

        csr_write(12'h0C0, pack_c0(1'b0, 5'd1, 1'b0, 1'b0, 2'd0, 5'd1, 16'hFFFF));
        csr_write(12'h0C4, {16'(nt_sub), 16'(k_blks)});

        if (fused_sfu_en) begin
            csr_write(12'h0B0, {16'd1, 10'd0, fused_sfu_op, !out_fp4, 1'b1, 1'b1});
            csr_write(12'h060, 32'd0);
            csr_write(12'h068, nt_sub);
            csr_write(12'h06C, 32'h40);
            csr_write(12'h070, 32'd1);
            csr_write(12'h074, 32'd0);
        end else begin
            csr_write(12'h0B0, 32'd0);
        end

        for (int c = 0; c < n_chunks; c++) begin
            logic [31:0] trig = 32'h0200 | (fused_sfu_en ? 32'h0008 : 32'd0);
            logic [31:0] wmsk = 32'h0400 | (fused_sfu_en ? 32'h00E0 : 32'd0);
            run_dma(1'b0, w_dram_base + c * w_chunk_bytes, TCDM_W_BUF, w_chunk_bytes);
            if (fused_sfu_en)
                csr_write(12'h064, sfu_op_b_base + c * nt_sub * 32'h40);
            csr_write(12'h084, y_tcdm_base + c * nt_sub * (out_fp4 ? 32'h10 : 32'h40));
            csr_write(12'h000, trig);
            wait_status_clear(wmsk, 100000, "Decode GEMM");
        end
        csr_write(12'h0B0, 32'd0);
    endtask

    // Stage Helper 3: Decode FlashAttention for 1 Q-Head (M=1, N_KV=32 [2 blks], d_h=64 [Auto-dv=4])
    task automatic run_decode_fa_head(input logic [31:0] q_base, input logic [31:0] o_base);
        csr_write(12'h0B0, 32'd0);
        csr_write(12'h000, 32'h0080); // attn_clear

        for (int kv = 0; kv < 2; kv++) begin
            logic is_first = (kv == 0);
            logic is_last  = (kv == 1);

            // LAUNCH 1: QK^T (1x64 x 64x16 -> 1x16) + Softmax [C3] -> P
            csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b1, 1'b0, 1'b0, is_first, 2'd1});
            csr_write(12'h020, TCDM_K_BUF + kv * 32'h400);
            csr_write(12'h024, 32'd1);
            csr_write(12'h028, 32'd4);
            csr_write(12'h02C, 32'h100);
            csr_write(12'h030, 32'd1);
            csr_write(12'h034, 32'h100);
            csr_write(12'h040, q_base);
            csr_write(12'h044, 32'd1);
            csr_write(12'h048, 32'h10);
            csr_write(12'h04C, 32'd4);
            csr_write(12'h050, 32'h10);
            csr_write(12'h054, 32'd1);
            csr_write(12'h080, 32'd0);
            csr_write(12'h084, TCDM_P);
            csr_write(12'h088, 32'd1);
            csr_write(12'h08C, 32'h10);
            csr_write(12'h0C0, pack_c0(1'b0, 5'd1, is_first, 1'b0, 2'd1, 5'd1, 16'hFFFF));
            csr_write(12'h0C4, {16'd1, 16'd4});
            csr_write(12'h000, 32'h0200);
            wait_status_clear(32'h0400, 5000, "Decode FA QK");

            // LAUNCH 2: Auto-dv=4 P*V + Rescale -> O_32b (kv=0) or 1/l + SLQ [C1] -> O (kv=1)
            csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, is_last ? 2'd2 : 2'd3});
            csr_write(12'h020, TCDM_V_BUF + kv * 32'h400);
            csr_write(12'h024, 32'd1);
            csr_write(12'h028, 32'd1);
            csr_write(12'h02C, 32'h100);
            csr_write(12'h030, 32'd1);
            csr_write(12'h034, 32'h100);
            csr_write(12'h040, TCDM_P);
            csr_write(12'h044, 32'd1);
            csr_write(12'h048, 32'h10);
            csr_write(12'h04C, 32'd1);
            csr_write(12'h050, 32'h10);
            csr_write(12'h054, 32'd1);
            csr_write(12'h060, 32'd0);
            csr_write(12'h064, TCDM_O32);
            csr_write(12'h068, 32'd2);
            csr_write(12'h06C, 32'h40);
            csr_write(12'h070, 32'd1);
            csr_write(12'h080, is_last ? 32'd0   : 32'd1);
            csr_write(12'h084, is_last ? o_base  : TCDM_O32);
            csr_write(12'h088, is_last ? 32'd1   : 32'd2);
            csr_write(12'h08C, is_last ? 32'h10  : 32'h40);
            csr_write(12'h0C8, 32'h100);
            csr_write(12'h0CC, 32'h80);
            csr_write(12'h0D0, is_last ? 32'h10  : 32'h80);
            csr_write(12'h0C0, pack_c0(!is_first, 5'd4, 1'b0, 1'b1, is_last ? 2'd2 : 2'd3, 5'd1, 16'hFFFF));
            csr_write(12'h0C4, {16'd1, 16'd1});
            csr_write(12'h000, 32'h0200);
            wait_status_clear(32'h0400, 5000, "Decode FA PV");
        end
    endtask

    initial begin
        string vec_dir;
        int fd_in, fd_out, nread;
        fd_in = $fopen("sim_vecs/llama3_1b_dram_init.bin", "rb");
        if (fd_in != 0) begin
            vec_dir = "sim_vecs";
        end else begin
            vec_dir = "../01_snax_llm_fp4_subsystem/sim_vecs";
            fd_in = $fopen({vec_dir, "/llama3_1b_dram_init.bin"}, "rb");
        end
        if (fd_in == 0) begin
            $display("[FAIL] Cannot open llama3_1b_dram_init.bin!");
            $finish;
        end
        nread = $fread(dram_mem, fd_in);
        $fclose(fd_in);
        $display("\n=== [LLAMA-3.2-1B RTL] Loaded %0d bytes into 40 MB DRAM ===", nread);

        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;
        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // Load X_in, gamma1, gamma2, rope_q, rope_k via DMA
        run_dma(1'b0, DRAM_X_IN,   TCDM_X_IN,   4608);
        run_dma(1'b0, DRAM_GAMMA1, TCDM_GAMMA1, 4608);
        run_dma(1'b0, DRAM_GAMMA2, TCDM_GAMMA2, 4608);
        run_dma(1'b0, DRAM_ROPE_Q, TCDM_ROPE_Q, 4608);
        run_dma(1'b0, DRAM_ROPE_K, TCDM_ROPE_K, 1152);

        // 1. Input RMSNorm (2048) -> SLQ [C1]
        run_rmsnorm_2048(TCDM_X_IN, TCDM_GAMMA1, TCDM_X_NORM);
        $display("  [1/7] Input RMSNorm (2048) + SLQ [C1] DONE");

        // 2. Q_proj (2048->2048) + RoPE, K_proj (2048->512) + RoPE, V_proj (2048->512)
        run_decode_gemm(128, 128, 4, DRAM_WQ, TCDM_X_NORM, TCDM_Q,     1'b1, 1'b1, 3'd3, TCDM_ROPE_Q);
        run_decode_gemm(128,  32, 4, DRAM_WK, TCDM_X_NORM, TCDM_K_CUR, 1'b1, 1'b1, 3'd3, TCDM_ROPE_K);
        run_decode_gemm(128,  32, 4, DRAM_WV, TCDM_X_NORM, TCDM_V_CUR, 1'b0, 1'b0, 3'd0, 32'd0);
        run_dma(1'b1, DRAM_Q_OUT, TCDM_Q,     1152);
        run_dma(1'b1, DRAM_K_OUT, TCDM_K_CUR,  288);
        run_dma(1'b1, DRAM_V_OUT, TCDM_V_CUR, 1152);
        $display("  [2/7] Q/K+RoPE & V_proj (2048->2048/512) DONE");

        // 3. FlashAttention GQA 4:1 (8 KV-heads x 4 Q-heads = 32 heads, N_KV=32, Auto-dv=4)
        for (int hkv = 0; hkv < 8; hkv++) begin
            run_dma(1'b0, DRAM_K_CACHE + hkv * 1152, TCDM_K_BUF, 1152);
            run_dma(1'b0, DRAM_V_CACHE + hkv * 1152, TCDM_V_BUF, 1152);
            for (int g = 0; g < 4; g++) begin
                int hq = hkv * 4 + g;
                run_decode_fa_head(TCDM_Q + hq * 32'h40, TCDM_O_ATTN + hq * 32'h40);
            end
        end
        run_dma(1'b1, DRAM_O_ATTN, TCDM_O_ATTN, 1152);
        $display("  [3/7] FlashAttention GQA 4:1 (32 heads, Auto-dv=4, SLQ [C1]) DONE");

        // 4. Fused O_proj (2048->2048) + Residual 1 (+X_in) -> H1 FP16
        run_decode_gemm(128, 128, 4, DRAM_WO, TCDM_O_ATTN, TCDM_H1, 1'b0, 1'b1, 3'd1, TCDM_X_IN);
        run_dma(1'b1, DRAM_H1_OUT, TCDM_H1, 4608);
        $display("  [4/7] Fused O_proj + Residual 1 (2048->2048) DONE");

        // 5. Post-Attn RMSNorm (2048) -> SLQ [C1]
        run_rmsnorm_2048(TCDM_H1, TCDM_GAMMA2, TCDM_H1_NORM);
        $display("  [5/7] Post-Attn RMSNorm (2048) + SLQ [C1] DONE");

        // 6. SwiGLU FFN: Up_proj (2048->8192 FP16) + Fused Gate_proj (2048->8192) + SwiGLU + SLQ [C1]
        run_decode_gemm(128, 512, 4, DRAM_WUP,   TCDM_H1_NORM, TCDM_UP,      1'b0, 1'b0, 3'd0, 32'd0);
        run_decode_gemm(128, 512, 4, DRAM_WGATE, TCDM_H1_NORM, TCDM_FFN_MID, 1'b1, 1'b1, 3'd4, TCDM_UP);
        $display("  [6/7] SwiGLU FFN (Up + Fused Gate*SiLU, 2048->8192) DONE");

        // 7. Fused Down_proj (8192->2048) + Residual 2 (+H1) -> Y_out FP16 -> DRAM!
        run_decode_gemm(512, 128, 1, DRAM_WDOWN, TCDM_FFN_MID, TCDM_Y_OUT, 1'b0, 1'b1, 3'd1, TCDM_H1);
        run_dma(1'b1, DRAM_Y_OUT, TCDM_Y_OUT, 4608);
        $display("  [7/7] Fused Down_proj + Residual 2 (8192->2048) + DMA Write Y_out DONE");

        // Dump 64 KB output window to binary file
        fd_out = $fopen({vec_dir, "/llama3_1b_rtl_out.bin"}, "wb");
        for (int i = 0; i < DRAM_OUT_SIZE; i++) begin
            $fwrite(fd_out, "%c", dram_mem[DRAM_OUT_BASE + i]);
        end
        $fclose(fd_out);
        $display("=== [LLAMA-3.2-1B RTL] Dumped 64 KB outputs to %s/llama3_1b_rtl_out.bin ===\n", vec_dir);
        $finish;
    end
endmodule
