// =============================================================================
// Testbench: tb_log8llm_flash_attn.sv
// Description: Bit-Exact Verification of Unified `log8llm_tile_fsm` FlashAttention
//   100% driven by hardware `u_tile_fsm` (ZERO manual fsm_* stimulus!):
//     - CASE 1 (Prefill FlashAttention + Auto-dv + Causal Mask):
//         M_q=16, N_KV=64 (4 KV-blocks x 16 keys), d_h=64 (4 dv slices),
//         last_kv_mask=16'h0FFF -> 1,024 FP16 outputs verified 100% BIT-EXACT!
//     - CASE 2 (Decode FlashAttention + Auto-dv):
//         M_q=1,  N_KV=64 (4 KV-blocks x 16 keys), d_h=64 (4 dv slices),
//         mask=16'hFFFF -> 64 FP16 outputs verified 100% BIT-EXACT!
// =============================================================================
`timescale 1ns/1ps

module tb_log8llm_flash_attn;
    localparam int unsigned DATA_WIDTH  = 72;
    localparam int unsigned STRB_WIDTH  = 9;
    localparam int unsigned ADDR_WIDTH  = 32;
    localparam int unsigned DRAM_DATA_W = 512;

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #1 clk = ~clk;

    int TEST_TH = 0;

    initial begin
`ifdef FST_TRACE
        $dumpfile("tb_log8llm_flash_attn.fst");
`else
        $dumpfile("tb_log8llm_flash_attn.vcd");
`endif
        $dumpvars(0, tb_log8llm_flash_attn);
    end

    // DUT Signals (manual fsm_* tied off — 100% driven by internal u_tile_fsm!)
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

    assign dram_req_ready = 1'b1;
    assign dram_rsp_valid = 1'b0;
    assign dram_rsp_rdata = '0;

    // Golden Vectors
    logic [71:0] pref_q [0:63];     // 4 kb * 16 q
    logic [71:0] pref_k [0:255];    // 4 kv * 4 kb * 16 lanes
    logic [71:0] pref_v [0:255];    // 4 kv * 4 dv * 16 lanes
    logic [15:0] pref_o [0:1023];   // 16 q * 64 d

    logic [71:0] dec_q  [0:3];      // 4 kb * 1 q
    logic [15:0] dec_o  [0:63];     // 1 q * 64 d

    int err_cnt = 0;

    // Helper Tasks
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

    task automatic cpu_write72(input logic [31:0] addr, input logic [71:0] data);
        @(negedge clk);
        cpu_req_valid = 1'b1; cpu_req_write = 1'b1;
        cpu_req_addr  = addr; cpu_req_wdata = data; cpu_req_strb = 9'h1FF;
        do @(posedge clk); while (!cpu_req_ready);
        @(negedge clk);
        cpu_req_valid = 1'b0; cpu_req_write = 1'b0;
    endtask

    task automatic cpu_read72(input logic [31:0] addr, output logic [71:0] data);
        @(negedge clk);
        cpu_req_valid = 1'b1; cpu_req_write = 1'b0; cpu_req_addr = addr;
        do @(posedge clk); while (!cpu_req_ready);
        @(negedge clk);
        cpu_req_valid = 1'b0;
        while (!cpu_rsp_valid) @(posedge clk);
        data = cpu_rsp_rdata;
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
                err_cnt++;
                return;
            end
        end while ((st & mask) != 32'd0);
    endtask

    // Pack CSR 0xC0 helper:
    //   [31]    raw_o32 (legacy=0, use op_mode[22:21])
    //   [30]    preload
    //   [29:25] num_dv
    //   [24]    row_start
    //   [23]    keep_dm
    //   [22:21] op_mode (0:GEMM, 1:ATTN_QK, 2:ATTN_PV, 3:RAW_O32)
    //   [20:16] m_toks
    //   [15:0]  last_mask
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

    initial begin
        string vec_dir;
        int fd_probe;
        fd_probe = $fopen("sim_vecs/fa_pref_q.hex", "r");
        if (fd_probe != 0) begin
            $fclose(fd_probe);
            vec_dir = "sim_vecs";
        end else begin
            vec_dir = "../01_snax_llm_fp4_subsystem/sim_vecs";
        end

        $readmemh({vec_dir, "/fa_pref_q.hex"},      pref_q);
        $readmemh({vec_dir, "/fa_pref_k.hex"},      pref_k);
        $readmemh({vec_dir, "/fa_pref_v.hex"},      pref_v);
        $readmemh({vec_dir, "/fa_pref_o_gold.hex"}, pref_o);
        $readmemh({vec_dir, "/fa_dec_q.hex"},       dec_q);
        $readmemh({vec_dir, "/fa_dec_o_gold.hex"},  dec_o);

        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;
        cpu_req_valid = 0; cpu_req_write = 0; cpu_req_addr = 0; cpu_req_wdata = 0; cpu_req_strb = 0;

        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // Load K (Cluster A @ 0x00000) & V (Cluster A @ 0x02000) — shared by both Case 1 & Case 2
        for (int kv = 0; kv < 4; kv++) begin
            for (int kb = 0; kb < 4; kb++)
                for (int l = 0; l < 16; l++)
                    cpu_write72(32'h00000 + kv*32'h400 + kb*32'h100 + l*32'h10,
                                pref_k[(kv*4 + kb)*16 + l]);
            for (int dv = 0; dv < 4; dv++)
                for (int l = 0; l < 16; l++)
                    cpu_write72(32'h02000 + kv*32'h400 + dv*32'h100 + l*32'h10,
                                pref_v[(kv*4 + dv)*16 + l]);
        end

        // =====================================================================
        // CASE 1: PREFILL FLASHATTENTION (M_q=16, N_KV=64, d_h=64, Auto-dv=4)
        //   4 KV-blocks x 16 keys, Causal/Tail Mask = 16'h0FFF on kv_blk=3
        //   Only 2 FSM launches per kv_blk: (1) QK+Softmax, (2) PV_all_dv(0..3)!
        // =====================================================================
        TEST_TH = 1;
        $display("\n=== [CASE 1] Prefill FlashAttention (M_q=16, N_KV=64, d_h=64, Auto-dv=4, Mask=0x0FFF) ===");
        begin
            int case_err = 0;
            // Load Q_tile into Cluster B @ 0x40000
            for (int kb = 0; kb < 4; kb++)
                for (int q = 0; q < 16; q++)
                    cpu_write72(32'h40000 + kb*32'h100 + q*32'h10, pref_q[kb*16 + q]);

            // Reset Softmax m_q & l_q for new Q-tile
            csr_write(12'h0B0, 32'd0); // SFU disabled
            csr_write(12'h000, 32'h0080); // bit[7] = attn_clear

            for (int kv = 0; kv < 4; kv++) begin
                logic        is_first = (kv == 0);
                logic        is_last  = (kv == 3);
                logic [15:0] k_mask   = is_last ? 16'h0FFF : 16'hFFFF;

                // --- LAUNCH 1: QK^T + Exp-Free Softmax [C3] -> 72b P_tile @ 0x41000 ---
                // csr[0x04]: ep_skip_en=0, wo_fp4_from_p=1 (bit[5]=1)
                csr_write(12'h004, {k_mask, 8'hD0, 2'd0, 1'b1, 1'b0, 1'b0, is_first, 2'd1});
                csr_write(12'h020, 32'h00000 + kv*32'h400); // K_blk[kv]
                csr_write(12'h024, 32'd16);                 // wt rep = 16 queries
                csr_write(12'h028, 32'd4);                  // wt kblks = 4 (d_h=64)
                csr_write(12'h02C, 32'h100);
                csr_write(12'h030, 32'd1);                  // 1 K-tile (B_K=16)
                csr_write(12'h034, 32'h100);
                csr_write(12'h040, 32'h40000);              // Q_tile
                csr_write(12'h044, 32'd16);                 // 16 queries
                csr_write(12'h048, 32'h10);
                csr_write(12'h04C, 32'd4);
                csr_write(12'h050, 32'h100);
                csr_write(12'h054, 32'd1);
                csr_write(12'h080, 32'd0);                  // WO MODE_FP4 (72b P_tile)
                csr_write(12'h084, 32'h41000);              // P_tile addr
                csr_write(12'h088, 32'd16);                 // 16 P_tile pkts
                csr_write(12'h08C, 32'h10);
                csr_write(12'h0C0, pack_c0(1'b0, 5'd1, is_first, 1'b0, 2'd1, 5'd16, k_mask));
                csr_write(12'h0C4, {16'd1, 16'd4});
                csr_write(12'h000, 32'h0200);               // tile_start!
                wait_status_clear(32'h0400, 500, "Case 1 QK+Softmax");

                // --- LAUNCH 2: AUTO-dv P*V (ALL 4 dv=0..3 slices in ONE FSM launch!) ---
                csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, is_last ? 2'd2 : 2'd3});
                csr_write(12'h020, 32'h02000 + kv*32'h400); // V_blk[kv], dv=0 base
                csr_write(12'h024, 32'd16);
                csr_write(12'h028, 32'd1);                  // 1 k_blk (B_K=16)
                csr_write(12'h02C, 32'h100);
                csr_write(12'h030, 32'd1);
                csr_write(12'h034, 32'h100);
                csr_write(12'h040, 32'h41000);              // P_tile (reused across all 4 dv!)
                csr_write(12'h044, 32'd16);
                csr_write(12'h048, 32'h10);
                csr_write(12'h04C, 32'd1);
                csr_write(12'h050, 32'h100);
                csr_write(12'h054, 32'd1);
                // O_32b Pre-load Read Streamer (used when kv > 0)
                csr_write(12'h060, 32'd0);                  // 1-stream
                csr_write(12'h064, 32'h42000);              // O_32b[dv=0] base
                csr_write(12'h068, 32'd32);                 // 16 slots x 2 beats
                csr_write(12'h06C, 32'h40);
                csr_write(12'h070, 32'd1);
                // Write-Out: intermediate -> Raw O_32b (32 beats @ 0x42000); final -> FP16 (16 vecs @ 0x44000)
                csr_write(12'h080, 32'd1);                  // MODE_FP16 / 256b
                csr_write(12'h084, is_last ? 32'h44000 : 32'h42000);
                csr_write(12'h088, is_last ? 32'd16    : 32'd32);
                csr_write(12'h08C, 32'h40);
                // Auto-dv strides: V += 0x100, O_32b_rd += 0x800, WO += (0x400 final / 0x800 inter)
                csr_write(12'h0C8, 32'h100);
                csr_write(12'h0CC, 32'h800);
                csr_write(12'h0D0, is_last ? 32'h400 : 32'h800);
                csr_write(12'h0C0, pack_c0(!is_first, 5'd4, 1'b0, 1'b1, is_last ? 2'd2 : 2'd3, 5'd16, 16'hFFFF));
                csr_write(12'h0C4, {16'd1, 16'd1});
                csr_write(12'h000, 32'h0200);               // ONE launch runs ALL 4 dv slices!
                wait_status_clear(32'h0400, 1000, "Case 1 Auto-dv PV");
            end

            // Verify ALL 1,024 FP16 outputs (16 queries x 64 head_dim)
            for (int dv = 0; dv < 4; dv++) begin
                for (int q = 0; q < 16; q++) begin
                    for (int w = 0; w < 4; w++) begin
                        logic [71:0] rd_w;
                        cpu_read72(32'h44000 + dv*32'h400 + q*32'h40 + w*32'h10, rd_w);
                        for (int e = 0; e < 4; e++) begin
                            int d_g = dv*16 + w*4 + e;
                            logic [15:0] got_h = rd_w[e*16 +: 16];
                            logic [15:0] exp_h = pref_o[q*64 + d_g];
                            if (got_h !== exp_h) begin
                                if (case_err < 5)
                                    $display("[FAIL] Case 1 O[%0d,%0d]: got 0x%04x exp 0x%04x",
                                             q, d_g, got_h, exp_h);
                                case_err++;
                                err_cnt++;
                            end
                        end
                    end
                end
            end
            if (case_err == 0)
                $display("[PASS] CASE 1: 1,024 / 1,024 Prefill FlashAttention FP16 BIT-EXACT! (0 errors)");
        end

        // =====================================================================
        // CASE 2: DECODE FLASHATTENTION (M_q=1, N_KV=64, d_h=64, Auto-dv=4)
        // =====================================================================
        TEST_TH = 2;
        $display("\n=== [CASE 2] Decode FlashAttention (M_q=1, N_KV=64, d_h=64, Auto-dv=4) ===");
        begin
            int case_err = 0;
            for (int kb = 0; kb < 4; kb++)
                cpu_write72(32'h40000 + kb*32'h10, dec_q[kb]);

            csr_write(12'h000, 32'h0080); // attn_clear

            for (int kv = 0; kv < 4; kv++) begin
                logic is_first = (kv == 0);
                logic is_last  = (kv == 3);

                // --- LAUNCH 1: QK^T + Softmax [C3] (M_q=1 -> 1 P_tile @ 0x41000) ---
                csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b1, 1'b0, 1'b0, is_first, 2'd1});
                csr_write(12'h020, 32'h00000 + kv*32'h400);
                csr_write(12'h024, 32'd1);
                csr_write(12'h028, 32'd4);
                csr_write(12'h02C, 32'h100);
                csr_write(12'h030, 32'd1);
                csr_write(12'h034, 32'h100);
                csr_write(12'h040, 32'h40000);
                csr_write(12'h044, 32'd1);
                csr_write(12'h048, 32'h10);
                csr_write(12'h04C, 32'd4);
                csr_write(12'h050, 32'h10);
                csr_write(12'h054, 32'd1);
                csr_write(12'h080, 32'd0);
                csr_write(12'h084, 32'h41000);
                csr_write(12'h088, 32'd1);
                csr_write(12'h08C, 32'h10);
                csr_write(12'h0C0, pack_c0(1'b0, 5'd1, is_first, 1'b0, 2'd1, 5'd1, 16'hFFFF));
                csr_write(12'h0C4, {16'd1, 16'd4});
                csr_write(12'h000, 32'h0200);
                wait_status_clear(32'h0400, 500, "Case 2 QK+Softmax");

                // --- LAUNCH 2: AUTO-dv P*V (M_q=1, ALL 4 dv=0..3 slices in ONE launch!) ---
                csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, is_last ? 2'd2 : 2'd3});
                csr_write(12'h020, 32'h02000 + kv*32'h400);
                csr_write(12'h024, 32'd1);
                csr_write(12'h028, 32'd1);
                csr_write(12'h02C, 32'h100);
                csr_write(12'h030, 32'd1);
                csr_write(12'h034, 32'h100);
                csr_write(12'h040, 32'h41000);
                csr_write(12'h044, 32'd1);
                csr_write(12'h048, 32'h10);
                csr_write(12'h04C, 32'd1);
                csr_write(12'h050, 32'h10);
                csr_write(12'h054, 32'd1);
                csr_write(12'h060, 32'd0);
                csr_write(12'h064, 32'h42000);
                csr_write(12'h068, 32'd2);                  // 1 slot x 2 beats
                csr_write(12'h06C, 32'h40);
                csr_write(12'h070, 32'd1);
                csr_write(12'h080, 32'd1);
                csr_write(12'h084, is_last ? 32'h44000 : 32'h42000);
                csr_write(12'h088, is_last ? 32'd1     : 32'd2);
                csr_write(12'h08C, 32'h40);
                csr_write(12'h0C8, 32'h100);
                csr_write(12'h0CC, 32'h80);                 // 2 beats x 0x40 = 0x80
                csr_write(12'h0D0, is_last ? 32'h40 : 32'h80);
                csr_write(12'h0C0, pack_c0(!is_first, 5'd4, 1'b0, 1'b1, is_last ? 2'd2 : 2'd3, 5'd1, 16'hFFFF));
                csr_write(12'h0C4, {16'd1, 16'd1});
                csr_write(12'h000, 32'h0200);
                wait_status_clear(32'h0400, 500, "Case 2 Auto-dv PV");
            end

            // Verify ALL 64 Decode FP16 outputs
            for (int dv = 0; dv < 4; dv++) begin
                for (int w = 0; w < 4; w++) begin
                    logic [71:0] rd_w;
                    cpu_read72(32'h44000 + dv*32'h40 + w*32'h10, rd_w);
                    for (int e = 0; e < 4; e++) begin
                        int d_g = dv*16 + w*4 + e;
                        logic [15:0] got_h = rd_w[e*16 +: 16];
                        logic [15:0] exp_h = dec_o[d_g];
                        if (got_h !== exp_h) begin
                            if (case_err < 5)
                                $display("[FAIL] Case 2 Decode O[0,%0d]: got 0x%04x exp 0x%04x",
                                         d_g, got_h, exp_h);
                            case_err++;
                            err_cnt++;
                        end
                    end
                end
            end
            if (case_err == 0)
                $display("[PASS] CASE 2: 64 / 64 Decode FlashAttention FP16 BIT-EXACT! (0 errors)");
        end

        $display("\n=====================================================================");
        if (err_cnt == 0)
            $display("  ALL 1,088 FLASHATTENTION OUTPUTS PASSED 100%% BIT-EXACT! (0 ERRORS)");
        else
            $display("  FLASHATTENTION VERIFICATION FAILED WITH %0d ERROR(S)!", err_cnt);
        $display("=====================================================================\n");
        $finish;
    end
endmodule
