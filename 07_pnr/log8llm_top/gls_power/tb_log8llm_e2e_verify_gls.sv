// =============================================================================
// Testbench: tb_log8llm_e2e_verify_gls.sv
// Description: Post-P&R Zero-Delay Gate-Level Simulation (500 MHz) of the
//   complete placed-and-routed `log8llm_top` SoC (`log8llm_top_pnr.v`).
//   Runs ALL 8 real hardware stages (Prefill M=16, 100% Async DMA, ZERO
//   hierarchical/internal RTL probes) and checks for zero X-propagation.
// =============================================================================
`timescale 1ns/1ps

module tb_log8llm_e2e_verify_gls;
    localparam int unsigned DATA_WIDTH  = 72;
    localparam int unsigned STRB_WIDTH  = 9;
    localparam int unsigned ADDR_WIDTH  = 32;
    localparam int unsigned DRAM_DATA_W = 512;
    localparam int unsigned DRAM_SIZE   = 131072; // 128 KB

    // DRAM Memory Map (exact match to log8llm_e2e_verify.py)
    localparam logic [31:0] DRAM_X_IN   = 32'h00000;
    localparam logic [31:0] DRAM_GAMMA1 = 32'h01000;
    localparam logic [31:0] DRAM_GAMMA2 = 32'h01200;
    localparam logic [31:0] DRAM_ROPE_Q = 32'h02000;
    localparam logic [31:0] DRAM_ROPE_K = 32'h03000;
    localparam logic [31:0] DRAM_K_PAST = 32'h04000;
    localparam logic [31:0] DRAM_V_PAST = 32'h04400;
    localparam logic [31:0] DRAM_WQ     = 32'h05000;
    localparam logic [31:0] DRAM_WK     = 32'h06000;
    localparam logic [31:0] DRAM_WV     = 32'h06800;
    localparam logic [31:0] DRAM_WO     = 32'h07000;
    localparam logic [31:0] DRAM_WUP    = 32'h08000;
    localparam logic [31:0] DRAM_WGATE  = 32'h0A000;
    localparam logic [31:0] DRAM_WDOWN  = 32'h0C000;
    localparam logic [31:0] DRAM_Y_OUT  = 32'h10000;
    localparam logic [31:0] DRAM_H1_OUT = 32'h11000;
    localparam logic [31:0] DRAM_O_ATTN = 32'h12000;

    // TCDM Memory Map (Cluster A: 0x00000, Cluster B: 0x40000)
    localparam logic [31:0] TCDM_W_BUF   = 32'h00000; // max 0x2000
    localparam logic [31:0] TCDM_GAMMA1  = 32'h04000;
    localparam logic [31:0] TCDM_GAMMA2  = 32'h04200;
    localparam logic [31:0] TCDM_ROPE_Q  = 32'h05000;
    localparam logic [31:0] TCDM_ROPE_K  = 32'h06000;
    localparam logic [31:0] TCDM_K_PAST  = 32'h08000;
    localparam logic [31:0] TCDM_K_CUR   = 32'h08200;
    localparam logic [31:0] TCDM_V_PAST  = 32'h09000;
    localparam logic [31:0] TCDM_V_CUR   = 32'h09200;
    localparam logic [31:0] TCDM_UP      = 32'h10000; // 128 vecs * 0x40 = 0x2000

    localparam logic [31:0] TCDM_X_IN    = 32'h40000; // 64 vecs * 0x40 = 0x1000
    localparam logic [31:0] TCDM_X_NORM  = 32'h41000; // 64 pkts * 0x10 = 0x0400
    localparam logic [31:0] TCDM_Q       = 32'h42000; // 64 pkts * 0x10 = 0x0400
    localparam logic [31:0] TCDM_P       = 32'h43000; // 16 pkts * 0x10 = 0x0100
    localparam logic [31:0] TCDM_O32     = 32'h44000; // 2 dv * 0x800   = 0x1000
    localparam logic [31:0] TCDM_O_ATTN  = 32'h46000; // 64 pkts * 0x10 = 0x0400
    localparam logic [31:0] TCDM_H1      = 32'h48000; // 64 vecs * 0x40 = 0x1000
    localparam logic [31:0] TCDM_H1_NORM = 32'h49000; // 64 pkts * 0x10 = 0x0400
    localparam logic [31:0] TCDM_FFN_MID = 32'h4A000; // 128 pkts* 0x10 = 0x0800
    localparam logic [31:0] TCDM_Y_OUT   = 32'h4C000; // 64 vecs * 0x40 = 0x1000

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #1 clk = ~clk; // 500 MHz (2.000 ns period)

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

    // Gate-level DUT instantiation (NO parameter overrides)
    log8llm_top dut (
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

    // Cycle counter & X-propagation boundary monitor
    longint unsigned cyc_total = 0;
    int unsigned x_err_cnt = 0;
    always @(posedge clk) begin
        if (rst_n) begin
            cyc_total <= cyc_total + 1;
            if (^csr_req_ready === 1'bx || ^csr_rsp_valid === 1'bx ||
                ^dram_req_valid === 1'bx || irq_done === 1'bx) begin
                if (x_err_cnt < 10)
                    $display("[X-ERR] cyc=%0d csr_rdy=%b csr_rsp_v=%b dram_v=%b irq=%b",
                             cyc_total, csr_req_ready, csr_rsp_valid, dram_req_valid, irq_done);
                x_err_cnt++;
            end
            if (dram_req_valid && dram_req_write) begin
                if (^dram_req_addr === 1'bx || ^dram_req_strb === 1'bx) begin
                    if (x_err_cnt < 10)
                        $display("[X-ERR] cyc=%0d DRAM write X in addr/strb", cyc_total);
                    x_err_cnt++;
                end else begin
                    for (int b = 0; b < 64; b++) begin
                        if (dram_req_strb[b] && (^dram_req_wdata[b*8 +: 8] === 1'bx)) begin
                            if (x_err_cnt < 10)
                                $display("[X-ERR] cyc=%0d DRAM write X data byte=%0d addr=0x%08x",
                                         cyc_total, b, dram_req_addr);
                            x_err_cnt++;
                        end
                    end
                end
            end
        end
    end

    // 128 KB Byte-Addressable Mock DRAM
    logic [7:0] dram_mem [0:DRAM_SIZE-1];
    assign dram_req_ready = 1'b1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dram_rsp_valid <= 1'b0;
            dram_rsp_rdata <= '0;
        end else begin
            dram_rsp_valid <= 1'b0;
            if (dram_req_valid && dram_req_ready) begin
                logic [16:0] base_b;
                base_b = {dram_req_addr[16:6], 6'd0};
                if (dram_req_write) begin
                    for (int b = 0; b < 64; b++)
                        if (dram_req_strb[b])
                            dram_mem[base_b + b[16:0]] <= dram_req_wdata[b*8 +: 8];
                end else begin
                    dram_rsp_valid <= 1'b1;
                    for (int b = 0; b < 64; b++)
                        dram_rsp_rdata[b*8 +: 8] <= dram_mem[base_b + b[16:0]];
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
            if (^st === 1'bx) begin
                $display("[FAIL] X detected in CSR status during %s (status=0x%08x) at cyc=%0d", tag, st, cyc_total);
                $finish;
            end
            cyc++;
            if (cyc > max_cyc) begin
                $display("[FAIL] Timeout waiting for %s (status=0x%08x) at cyc=%0d", tag, st, cyc_total);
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
        wait_status_clear(32'h0004, 10000, "DMA");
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

    // Stage Helper: RMSNorm (16 tokens x 64 FP16 tile-major -> 16x64 Log8-FP4 tile-major)
    task automatic run_rmsnorm_16x64(
        input logic [31:0] x_base,
        input logic [31:0] gamma_base,
        input logic [31:0] y_base
    );
        csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});
        csr_write(12'h0B0, {16'd4, 10'd0, 3'd2, 1'b0, 1'b0, 1'b1});
        csr_write(12'h0B4, 32'h3C80_0000);
        csr_write(12'h0B8, 32'h3727_C5AC);

        csr_write(12'h068, 32'd4);
        csr_write(12'h06C, 32'h400);
        csr_write(12'h070, 32'd1);
        csr_write(12'h074, 32'd0);
        csr_write(12'h078, gamma_base);
        csr_write(12'h07C, 32'h40);

        csr_write(12'h080, 32'd0);
        csr_write(12'h088, 32'd4);
        csr_write(12'h08C, 32'h100);

        for (int m = 0; m < 16; m++) begin
            csr_write(12'h064, x_base + m * 32'h40);
            csr_write(12'h084, y_base + m * 32'h10);

            csr_write(12'h060, 32'd0);
            csr_write(12'h000, 32'h0028);
            wait_status_clear(32'h0020, 2000, "RMSNorm P1");

            csr_write(12'h060, 32'd1);
            csr_write(12'h000, 32'h0018);
            wait_status_clear(32'h00E0, 2000, "RMSNorm P2");
        end
        csr_write(12'h0B0, 32'd0);
    endtask

    // Stage Helper: GEMM (M=16, K=k_blks*16, N=n_tiles*16) + Optional Fused SFU or V-Trans
    task automatic run_gemm_16(
        input int          k_blks,
        input int          n_tiles,
        input logic [31:0] w_base,
        input logic [31:0] x_base,
        input logic [31:0] y_base,
        input logic        out_fp4,
        input logic        do_v_trans,
        input logic        fused_sfu_en,
        input logic [2:0]  fused_sfu_op,
        input logic [31:0] sfu_op_b_base
    );
        int total_vecs = n_tiles * 16;
        csr_write(12'h004, {16'hFFFF, 8'hD0, (do_v_trans ? 2'd1 : 2'd0), 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});

        if (fused_sfu_en) begin
            csr_write(12'h0B0, {16'd1, 10'd0, fused_sfu_op, !out_fp4, 1'b1, 1'b1});
            csr_write(12'h060, 32'd0);
            csr_write(12'h064, sfu_op_b_base);
            csr_write(12'h068, total_vecs);
            csr_write(12'h06C, 32'h40);
            csr_write(12'h070, 32'd1);
            csr_write(12'h074, 32'd0);
        end else begin
            csr_write(12'h0B0, 32'd0);
        end

        csr_write(12'h020, w_base);
        csr_write(12'h024, 32'd16);
        csr_write(12'h028, k_blks);
        csr_write(12'h02C, 32'h100);
        csr_write(12'h030, n_tiles);
        csr_write(12'h034, 32'h100);

        csr_write(12'h040, x_base);
        csr_write(12'h044, 32'd16);
        csr_write(12'h048, 32'h10);
        csr_write(12'h04C, k_blks);
        csr_write(12'h050, 32'h100);
        csr_write(12'h054, n_tiles);

        csr_write(12'h080, out_fp4 ? 32'd0 : 32'd1);
        csr_write(12'h084, y_base);
        csr_write(12'h088, total_vecs);
        csr_write(12'h08C, out_fp4 ? 32'h10 : 32'h40);

        if (do_v_trans) csr_write(12'h0BC, n_tiles);

        csr_write(12'h0C0, pack_c0(1'b0, 5'd1, 1'b0, 1'b0, 2'd0, 5'd16, 16'hFFFF));
        csr_write(12'h0C4, {16'(n_tiles), 16'(k_blks)});

        begin
            logic [31:0] trig = 32'h0200 | (do_v_trans ? 32'h0040 : 32'd0) | (fused_sfu_en ? 32'h0008 : 32'd0);
            logic [31:0] wmsk = 32'h0400 | (do_v_trans ? 32'h0100 : 32'd0) | (fused_sfu_en ? 32'h00E0 : 32'd0);
            csr_write(12'h000, trig);
            wait_status_clear(wmsk, 20000, "GEMM");
        end
        csr_write(12'h0B0, 32'd0);
    endtask

    // Stage Helper: FlashAttention for 1 Head (M=16, N_KV=32 [2 blks], d_h=32 [Auto-dv=2])
    task automatic run_flash_attn_head(input logic [31:0] q_base, input logic [31:0] o_base);
        csr_write(12'h0B0, 32'd0);
        csr_write(12'h000, 32'h0080);

        for (int kv = 0; kv < 2; kv++) begin
            logic        is_first = (kv == 0);
            logic        is_last  = (kv == 1);
            logic [15:0] k_mask   = is_last ? 16'h0FFF : 16'hFFFF;

            csr_write(12'h004, {k_mask, 8'hD0, 2'd0, 1'b1, 1'b0, 1'b0, is_first, 2'd1});
            csr_write(12'h020, TCDM_K_PAST + kv * 32'h200);
            csr_write(12'h024, 32'd16);
            csr_write(12'h028, 32'd2);
            csr_write(12'h02C, 32'h100);
            csr_write(12'h030, 32'd1);
            csr_write(12'h034, 32'h100);
            csr_write(12'h040, q_base);
            csr_write(12'h044, 32'd16);
            csr_write(12'h048, 32'h10);
            csr_write(12'h04C, 32'd2);
            csr_write(12'h050, 32'h100);
            csr_write(12'h054, 32'd1);
            csr_write(12'h080, 32'd0);
            csr_write(12'h084, TCDM_P);
            csr_write(12'h088, 32'd16);
            csr_write(12'h08C, 32'h10);
            csr_write(12'h0C0, pack_c0(1'b0, 5'd1, is_first, 1'b0, 2'd1, 5'd16, k_mask));
            csr_write(12'h0C4, {16'd1, 16'd2});
            csr_write(12'h000, 32'h0200);
            wait_status_clear(32'h0400, 5000, "FA QK");

            csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, is_last ? 2'd2 : 2'd3});
            csr_write(12'h020, TCDM_V_PAST + kv * 32'h200);
            csr_write(12'h024, 32'd16);
            csr_write(12'h028, 32'd1);
            csr_write(12'h02C, 32'h100);
            csr_write(12'h030, 32'd1);
            csr_write(12'h034, 32'h100);
            csr_write(12'h040, TCDM_P);
            csr_write(12'h044, 32'd16);
            csr_write(12'h048, 32'h10);
            csr_write(12'h04C, 32'd1);
            csr_write(12'h050, 32'h100);
            csr_write(12'h054, 32'd1);
            csr_write(12'h060, 32'd0);
            csr_write(12'h064, TCDM_O32);
            csr_write(12'h068, 32'd32);
            csr_write(12'h06C, 32'h40);
            csr_write(12'h070, 32'd1);
            csr_write(12'h080, is_last ? 32'd0    : 32'd1);
            csr_write(12'h084, is_last ? o_base   : TCDM_O32);
            csr_write(12'h088, is_last ? 32'd16   : 32'd32);
            csr_write(12'h08C, is_last ? 32'h10   : 32'h40);
            csr_write(12'h0C8, 32'h100);
            csr_write(12'h0CC, 32'h800);
            csr_write(12'h0D0, is_last ? 32'h100  : 32'h800);
            csr_write(12'h0C0, pack_c0(!is_first, 5'd2, 1'b0, 1'b1, is_last ? 2'd2 : 2'd3, 5'd16, 16'hFFFF));
            csr_write(12'h0C4, {16'd1, 16'd1});
            csr_write(12'h000, 32'h0200);
            wait_status_clear(32'h0400, 5000, "FA PV");
        end
    endtask

    initial begin
        string vec_dir;
        int fd_probe, fd_out;
        longint unsigned c_prev;

        fd_probe = $fopen("sim_vecs/e2e_dram_init.hex", "r");
        if (fd_probe != 0) begin
            $fclose(fd_probe);
            vec_dir = "sim_vecs";
        end else begin
            vec_dir = "../../../01_snax_llm_fp4_subsystem/sim_vecs";
        end

        $readmemh({vec_dir, "/e2e_dram_init.hex"}, dram_mem);
        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;

        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        $display("\n=== [E2E GLS 500MHz] Running Full 8-Stage Llama-3 Layer on log8llm_top_pnr.v ===");

        c_prev = cyc_total;
        run_dma(1'b0, DRAM_X_IN,   TCDM_X_IN,   2304);
        run_dma(1'b0, DRAM_GAMMA1, TCDM_GAMMA1,  144);
        run_dma(1'b0, DRAM_GAMMA2, TCDM_GAMMA2,  144);
        run_dma(1'b0, DRAM_ROPE_Q, TCDM_ROPE_Q, 2304);
        run_dma(1'b0, DRAM_ROPE_K, TCDM_ROPE_K, 1152);
        run_dma(1'b0, DRAM_K_PAST, TCDM_K_PAST,  288);
        run_dma(1'b0, DRAM_V_PAST, TCDM_V_PAST,  288);
        $display("  [0/7] Initial DMA Load DONE (cycles=%0d, total=%0d)", cyc_total - c_prev, cyc_total);

        c_prev = cyc_total;
        run_rmsnorm_16x64(TCDM_X_IN, TCDM_GAMMA1, TCDM_X_NORM);
        run_dma(1'b1, 32'h13000, TCDM_X_NORM, 576);
        $display("  [1/7] Input RMSNorm + SLQ [C1] DONE (cycles=%0d, total=%0d)", cyc_total - c_prev, cyc_total);

        c_prev = cyc_total;
        run_dma(1'b0, DRAM_WQ, TCDM_W_BUF, 2304);
        run_gemm_16(4, 4, TCDM_W_BUF, TCDM_X_NORM, TCDM_Q, 1'b1, 1'b0, 1'b1, 3'd3, TCDM_ROPE_Q);
        run_dma(1'b1, 32'h14000, TCDM_Q, 576);

        run_dma(1'b0, DRAM_WK, TCDM_W_BUF, 1152);
        run_gemm_16(4, 2, TCDM_W_BUF, TCDM_X_NORM, TCDM_K_CUR, 1'b1, 1'b0, 1'b1, 3'd3, TCDM_ROPE_K);
        run_dma(1'b1, 32'h15000, TCDM_K_CUR, 288);

        run_dma(1'b0, DRAM_WV, TCDM_W_BUF, 1152);
        run_gemm_16(4, 2, TCDM_W_BUF, TCDM_X_NORM, TCDM_V_CUR, 1'b1, 1'b1, 1'b0, 3'd0, 32'd0);
        run_dma(1'b1, 32'h16000, TCDM_V_CUR, 288);
        $display("  [2/7] Q/K+RoPE & V+V_trans + SLQ [C1] DONE (cycles=%0d, total=%0d)", cyc_total - c_prev, cyc_total);

        c_prev = cyc_total;
        run_flash_attn_head(TCDM_Q,           TCDM_O_ATTN);
        run_flash_attn_head(TCDM_Q + 32'h200, TCDM_O_ATTN + 32'h200);
        run_dma(1'b1, DRAM_O_ATTN, TCDM_O_ATTN, 576);
        $display("  [3/7] FlashAttention (GQA 2:1, Auto-dv=2, SLQ [C1]) DONE (cycles=%0d, total=%0d)", cyc_total - c_prev, cyc_total);

        c_prev = cyc_total;
        run_dma(1'b0, DRAM_WO, TCDM_W_BUF, 2304);
        run_gemm_16(4, 4, TCDM_W_BUF, TCDM_O_ATTN, TCDM_H1, 1'b0, 1'b0, 1'b1, 3'd1, TCDM_X_IN);
        run_dma(1'b1, DRAM_H1_OUT, TCDM_H1, 2304);
        $display("  [4/7] Fused O_proj + Residual 1 DONE (cycles=%0d, total=%0d)", cyc_total - c_prev, cyc_total);

        c_prev = cyc_total;
        run_rmsnorm_16x64(TCDM_H1, TCDM_GAMMA2, TCDM_H1_NORM);
        $display("  [5/7] Post-Attn RMSNorm + SLQ [C1] DONE (cycles=%0d, total=%0d)", cyc_total - c_prev, cyc_total);

        c_prev = cyc_total;
        run_dma(1'b0, DRAM_WUP, TCDM_W_BUF, 4608);
        run_gemm_16(4, 8, TCDM_W_BUF, TCDM_H1_NORM, TCDM_UP, 1'b0, 1'b0, 1'b0, 3'd0, 32'd0);
        run_dma(1'b1, 32'h17000, TCDM_UP, 4608);

        run_dma(1'b0, DRAM_WGATE, TCDM_W_BUF, 4608);
        run_gemm_16(4, 8, TCDM_W_BUF, TCDM_H1_NORM, TCDM_FFN_MID, 1'b1, 1'b0, 1'b1, 3'd4, TCDM_UP);
        run_dma(1'b1, 32'h19000, TCDM_FFN_MID, 1152);
        $display("  [6/7] SwiGLU FFN (Up + Fused Gate*SiLU + SLQ [C1]) DONE (cycles=%0d, total=%0d)", cyc_total - c_prev, cyc_total);

        c_prev = cyc_total;
        run_dma(1'b0, DRAM_WDOWN, TCDM_W_BUF, 4608);
        run_gemm_16(8, 4, TCDM_W_BUF, TCDM_FFN_MID, TCDM_Y_OUT, 1'b0, 1'b0, 1'b1, 3'd1, TCDM_H1);
        run_dma(1'b1, DRAM_Y_OUT, TCDM_Y_OUT, 2304);
        $display("  [7/7] Fused Down_proj + Residual 2 + DMA Write Y_out -> DRAM DONE (cycles=%0d, total=%0d)", cyc_total - c_prev, cyc_total);

        fd_out = $fopen({vec_dir, "/e2e_gls_dram_dump.hex"}, "w");
        for (int i = 0; i < DRAM_SIZE; i++) begin
            $fwrite(fd_out, "%02x\n", dram_mem[i]);
        end
        $fclose(fd_out);
        $display("=== [E2E GLS 500MHz] TOTAL_CYCLES=%0d SIM_TIME=%0t X_ERRORS=%0d ===", cyc_total, $time, x_err_cnt);
        $display("=== [E2E GLS 500MHz] Dumped DRAM to %s/e2e_gls_dram_dump.hex ===\n", vec_dir);
        $finish;
    end
endmodule
