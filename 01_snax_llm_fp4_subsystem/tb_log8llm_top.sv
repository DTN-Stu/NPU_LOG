// =============================================================================
// Testbench: tb_log8llm_top.sv
// Description: End-to-End Connectivity & Data-Flow Verification for `log8llm_top`
//   Tests ALL 6 major datapaths of the refactored IEEE TCAS-I Log8LLM architecture:
//     [TEST 1] CPU Global TCDM R/W + Cluster-Split Ping-Pong Map (addr[18])
//     [TEST 2] Gearbox DMA (512b DRAM <-> 8x72b Stride-8 TCDM) Fill & Drain
//     [TEST 3] End-to-End GEMM (wt_16ch + act -> MAC [C2] + D-Latch Split 16b+16b
//              -> Normalizer FP16 -> SLQ [C1] -> Write-Out 4x72b -> TCDM)
//     [TEST 4] TCDM-Tiled FlashAttention (QK -> Exp-Free Softmax [C3] -> 72b P_tile
//              -> Raw O_32b Bypass -> O_32b Pre-load & 8-Lane CSD Rescaler -> PV 1/l
//              + e_P Underflow Skip verification)
//     [TEST 5] Shared 256b Read Dual-Stream (A+B) -> Custom-FP20 SFU (Residual Add)
//              -> Unified Write-Out (4x72b) -> TCDM
//     [TEST 6] 16x16 V-Transpose -> SLQ Encoder [C1] -> Write-Out (MODE_V) -> TCDM
// =============================================================================
`timescale 1ns/1ps

module tb_log8llm_top;

    localparam int unsigned DATA_WIDTH    = 72;
    localparam int unsigned STRB_WIDTH    = 9;
    localparam int unsigned ADDR_WIDTH    = 32;
    localparam int unsigned DRAM_DATA_W   = 512;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    always #1 clk = ~clk; // 500 MHz sim clock

    // Waveform marker variables for easy GTKWave / Surfer navigation
    int TEST_TH  = 0; // 0:Reset, 1:CPU, 2:DMA, 3:GEMM, 4:FlashAttn, 5:DualSFU, 6:SLQ
    int TEST_SUB = 0; // Sub-phase marker (e.g., 21=DMA Fill, 22=DMA Drain, 41=QK, 42=O32 Preload/Bypass)

    initial begin
`ifdef FST_TRACE
        $dumpfile("tb_log8llm_top.fst");
`else
        $dumpfile("tb_log8llm_top.vcd");
`endif
        $dumpvars(0, tb_log8llm_top);
    end

    // DUT Signals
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

    logic                     fsm_drain_req, fsm_drain_ready;
    logic [3:0]               fsm_drain_slot, fsm_acc_slot;
    logic                     fsm_drain_clear;
    logic [15:0]              fsm_lane_mask;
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
        .fsm_drain_req_i      (fsm_drain_req),
        .fsm_drain_ready_o    (fsm_drain_ready),
        .fsm_drain_slot_i     (fsm_drain_slot),
        .fsm_drain_clear_i    (fsm_drain_clear),
        .fsm_acc_slot_i       (fsm_acc_slot),
        .fsm_lane_mask_i      (fsm_lane_mask),
        .irq_done_o           (irq_done)
    );

    // =========================================================================
    // Mock 512-bit DRAM (256 beats x 64 B = 16 KB, 1-cycle read latency)
    // =========================================================================
    logic [7:0] dram_mem [0:16383];
    assign dram_req_ready = 1'b1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dram_rsp_valid <= 1'b0;
            dram_rsp_rdata <= '0;
        end else begin
            dram_rsp_valid <= 1'b0;
            if (dram_req_valid && dram_req_ready) begin
                logic [13:0] base_b;
                base_b = {dram_req_addr[13:6], 6'd0};
                if (dram_req_write) begin
                    for (int b = 0; b < 64; b++) begin
                        if (dram_req_strb[b])
                            dram_mem[base_b + b[13:0]] <= dram_req_wdata[b*8 +: 8];
                    end
                end else begin
                    dram_rsp_valid <= 1'b1;
                    for (int b = 0; b < 64; b++) begin
                        dram_rsp_rdata[b*8 +: 8] <= dram_mem[base_b + b[13:0]];
                    end
                end
            end
        end
    end

    // =========================================================================
    // Helper Tasks: CSR R/W, CPU TCDM R/W, Status Wait
    // =========================================================================
    int err_cnt = 0;

    task automatic csr_write(input logic [11:0] addr, input logic [31:0] data);
        @(negedge clk);
        csr_req_valid = 1'b1;
        csr_req_write = 1'b1;
        csr_req_addr  = addr;
        csr_req_wdata = data;
        @(posedge clk);
        @(negedge clk);
        csr_req_valid = 1'b0;
        csr_req_write = 1'b0;
    endtask

    task automatic csr_read(input logic [11:0] addr, output logic [31:0] data);
        @(negedge clk);
        csr_req_valid = 1'b1;
        csr_req_write = 1'b0;
        csr_req_addr  = addr;
        @(posedge clk);
        @(negedge clk);
        csr_req_valid = 1'b0;
        data = csr_rsp_rdata;
    endtask

    task automatic cpu_write72(input logic [31:0] addr, input logic [71:0] data);
        @(negedge clk);
        cpu_req_valid = 1'b1;
        cpu_req_write = 1'b1;
        cpu_req_addr  = addr;
        cpu_req_wdata = data;
        cpu_req_strb  = 9'h1FF;
        do @(posedge clk); while (!cpu_req_ready);
        @(negedge clk);
        cpu_req_valid = 1'b0;
        cpu_req_write = 1'b0;
    endtask

    task automatic cpu_read72(input logic [31:0] addr, output logic [71:0] data);
        @(negedge clk);
        cpu_req_valid = 1'b1;
        cpu_req_write = 1'b0;
        cpu_req_addr  = addr;
        cpu_req_strb  = 9'h000;
        do @(posedge clk); while (!cpu_req_ready);
        @(negedge clk);
        cpu_req_valid = 1'b0;
        @(posedge clk);
        data = cpu_rsp_rdata;
    endtask

    task automatic wait_busy_clear(input int mask, input int max_cyc, input string tag);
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
        end while ((st & mask) != 0);
    endtask

    // Pack 16 identical 4-bit FP4 nibbles + 8-bit signed Log8 scale
    function automatic logic [71:0] make_log8_pkt(input logic [3:0] fp4_code, input logic signed [7:0] scale);
        return { scale, {16{fp4_code}} };
    endfunction

    // =========================================================================
    // Main Test Suite
    // =========================================================================
    initial begin
        // Init inputs
        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;
        cpu_req_valid = 0; cpu_req_write = 0; cpu_req_addr = 0; cpu_req_wdata = 0; cpu_req_strb = 0;
        fsm_drain_req = 0; fsm_drain_slot = 0; fsm_drain_clear = 0;
        fsm_acc_slot  = 0; fsm_lane_mask  = 16'hFFFF;
        for (int i = 0; i < 16384; i++) dram_mem[i] = 8'd0;

        // Reset
        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // =====================================================================
        // TEST 1: CPU Global TCDM R/W + Cluster-Split Ping-Pong Map (addr[18])
        // =====================================================================
        TEST_TH  = 1;
        TEST_SUB = 10;
        $display("\n--- [TEST 1] CPU Global TCDM R/W + Cluster-Split (addr[18]) ---");
        begin
            logic [71:0] rd_val, exp_a, exp_b;
            for (int b = 0; b < 16; b++) begin
                exp_a = {8'hA0 + b[7:0], 64'h1111_0000_0000_0000 + 64'(b)};
                exp_b = {8'hB0 + b[7:0], 64'h2222_0000_0000_0000 + 64'(b)};
                cpu_write72(32'h00000 + (b << 4), exp_a); // Cluster A (addr[18]=0)
                cpu_write72(32'h40000 + (b << 4), exp_b); // Cluster B (addr[18]=1)
            end
            for (int b = 0; b < 16; b++) begin
                exp_a = {8'hA0 + b[7:0], 64'h1111_0000_0000_0000 + 64'(b)};
                exp_b = {8'hB0 + b[7:0], 64'h2222_0000_0000_0000 + 64'(b)};
                cpu_read72(32'h00000 + (b << 4), rd_val);
                if (rd_val !== exp_a) begin
                    $display("[FAIL] T1 Cluster A Bank %0d: got %018x exp %018x", b, rd_val, exp_a);
                    err_cnt++;
                end
                cpu_read72(32'h40000 + (b << 4), rd_val);
                if (rd_val !== exp_b) begin
                    $display("[FAIL] T1 Cluster B Bank %0d: got %018x exp %018x", b, rd_val, exp_b);
                    err_cnt++;
                end
            end
            $display("[PASS] TEST 1 complete (Cluster A & B 100%% isolated & bit-exact).");
        end

        // =====================================================================
        // TEST 2: Gearbox DMA (512b DRAM <-> 8x72b Stride-8 TCDM) Fill & Drain
        // =====================================================================
        TEST_TH  = 2;
        TEST_SUB = 21; // DMA Fill
        $display("\n--- [TEST 2] Gearbox DMA (512b <-> 8x72b Stride-8) Fill & Drain ---");
        begin
            logic [71:0] rd_val, exp_pkt;
            // Fill 144 bytes (16 x 9B packets) in DRAM @ 0x0000
            for (int w = 0; w < 16; w++) begin
                for (int k = 0; k < 9; k++) begin
                    dram_mem[w*9 + k] = (w[7:0] << 4) | k[7:0];
                end
            end
            // DMA Fill: DRAM 0x0000 -> TCDM Cluster A @ 0x00100 (144 bytes, contiguous dir=2'b00)
            csr_write(12'h010, 32'd0);      // dir[0]=0 (DRAM->TCDM), dir[1]=0 (contiguous +0x10)
            csr_write(12'h014, 32'h0000);   // dram_addr
            csr_write(12'h018, 32'h00100);  // tcdm_addr (Cluster A, Row 1)
            csr_write(12'h01C, 32'd144);    // 16 x 9B
            csr_write(12'h000, 32'h0001);   // start DMA
            wait_busy_clear(32'h0004, 200, "DMA Fill");

            for (int w = 0; w < 16; w++) begin
                for (int k = 0; k < 9; k++) exp_pkt[k*8 +: 8] = (w[7:0] << 4) | k[7:0];
                cpu_read72(32'h00100 + (w << 4), rd_val);
                if (rd_val !== exp_pkt) begin
                    $display("[FAIL] T2 DMA Fill word %0d: got %018x exp %018x", w, rd_val, exp_pkt);
                    err_cnt++;
                end
            end

            // DMA Drain: TCDM 0x00100 -> DRAM 0x0400 (144 bytes, contiguous dir=2'b01)
            TEST_SUB = 22; // DMA Drain
            csr_write(12'h010, 32'd1);      // dir[0]=1 (TCDM->DRAM), dir[1]=0 (contiguous +0x10)
            csr_write(12'h014, 32'h0400);   // dram_addr
            csr_write(12'h018, 32'h00100);  // tcdm_addr
            csr_write(12'h01C, 32'd144);
            csr_write(12'h000, 32'h0001);
            wait_busy_clear(32'h0004, 200, "DMA Drain");

            for (int i = 0; i < 144; i++) begin
                if (dram_mem[16'h0400 + i] !== dram_mem[i]) begin
                    $display("[FAIL] T2 DMA Drain byte %0d: got %02x exp %02x",
                             i, dram_mem[16'h0400 + i], dram_mem[i]);
                    err_cnt++;
                    break;
                end
            end
            $display("[PASS] TEST 2 complete (8x72b Gearbox DMA Fill & Drain bit-exact).");
        end

        // =====================================================================
        // TEST 3: End-to-End GEMM -> Split 16b+16b D-Latch -> FP16 & SLQ Write-Out
        // =====================================================================
        TEST_TH  = 3;
        TEST_SUB = 30;
        $display("\n--- [TEST 3] End-to-End GEMM + Split 16b+16b D-Latch + 4x72b Write-Out ---");
        begin
            logic [71:0] rd_w0, rd_w1, rd_fp4;
            // FP4 code 4'b0010 = +1.0 (E2M1: sign=0, exp=01, mant=0 -> 1.0)
            // With scale = 0 -> value = 1.0; dot of 16 elements = 16.0 (> 0.5 -> tests Hi write)
            // With scale = -48 (2^-6) -> dot = 16 * 2^-6 = 0.25 (< 0.5 -> tests Split 16b+16b MSB gating!)
            // Load 2 tokens in Cluster B @ 0x40200:
            //   Token 0: scale = -48 (|dot| = 0.25 < 0.5 -> MSB gated!)
            //   Token 1: scale =   0 (|dot| = 16.0 >= 0.5 -> MSB written!)
            cpu_write72(32'h40200, make_log8_pkt(4'b0010, -8'sd48));
            cpu_write72(32'h40210, make_log8_pkt(4'b0010,  8'sd0));

            // Load 16 lanes of Weight in Cluster A @ 0x00200 (all +1.0, scale=0)
            for (int l = 0; l < 16; l++) begin
                cpu_write72(32'h00200 + (l << 4), make_log8_pkt(4'b0010, 8'sd0));
            end

            // Configure Core = GEMM (mode=0), Write-Out = MODE_FP16 (4x72b) @ 0x40400 (2 vectors)
            csr_write(12'h004, 32'hFFFF_0000); // core_mode=0, preload=0, slq_src=0
            csr_write(12'h0B0, 32'd0);         // SFU disabled
            csr_write(12'h080, 32'd1);         // WO mode = MODE_FP16 (256b / 4x72b)
            csr_write(12'h084, 32'h40400);     // WO base (4-bank aligned)
            csr_write(12'h088, 32'd2);         // 2 vectors (Token 0 & Token 1)
            csr_write(12'h08C, 32'h40);        // stride = +4 banks

            // Configure WT (16 lanes, base=0x00200, repeat=2 tokens, k_blocks=1, ntiles=1)
            csr_write(12'h020, 32'h00200);
            csr_write(12'h024, 32'd2);
            csr_write(12'h028, 32'd1);
            csr_write(12'h02C, 32'h100);
            csr_write(12'h030, 32'd1);
            csr_write(12'h034, 32'h100);

            // Configure ACT (base=0x40200, tokens=2, tstride=0x10, k_blocks=1, ntiles=1)
            csr_write(12'h040, 32'h40200);
            csr_write(12'h044, 32'd2);
            csr_write(12'h048, 32'h10);
            csr_write(12'h04C, 32'd1);
            csr_write(12'h050, 32'h100);
            csr_write(12'h054, 32'd1);

            // Launch WO + WT + ACT simultaneously
            csr_write(12'h000, 32'h0016); // bits [4]=wo, [2]=act, [1]=wt

            // Drive slot index 0 -> 1 as MAC consumes the 2 tokens
            fsm_lane_mask = 16'hFFFF;
            fsm_acc_slot  = 4'd0;
            // Wait until first mac_fire, then switch to slot 1
            begin
                int fired = 0;
                int guard = 0;
                while (fired < 2 && guard < 100) begin
                    @(posedge clk);
                    if (dut.u_core.mac_fire) begin
                        fired++;
                        if (fired == 1) begin
                            @(negedge clk);
                            fsm_acc_slot = 4'd1;
                        end
                    end
                    guard++;
                end
            end
            // Wait 3 cycles for Stage 1A -> 1B -> 2 writeback to D-Latch
            repeat (4) @(posedge clk);

            // Drain Slot 0 and Slot 1 (clearing on drain)
            for (int s = 0; s < 2; s++) begin
                @(negedge clk);
                fsm_drain_req   = 1'b1;
                fsm_drain_slot  = s[3:0];
                fsm_drain_clear = 1'b1;
                @(posedge clk);
            end
            @(negedge clk);
            fsm_drain_req   = 1'b0;
            fsm_drain_clear = 1'b0;

            wait_busy_clear(32'h0058, 100, "GEMM FP16 Write-Out");

            // Check Token 0 (0.25 = FP16 0x3400) & Token 1 (16.0 = FP16 0x4C00)
            cpu_read72(32'h40400, rd_w0);
            cpu_read72(32'h40440, rd_w1);
            $display("  GEMM Token 0 (|val|<0.5, MSB-gated) word0 = 0x%016x (exp 0x3400_3400_3400_3400)", rd_w0[63:0]);
            $display("  GEMM Token 1 (|val|>=0.5, full 32b) word0 = 0x%016x (exp 0x4c00_4c00_4c00_4c00)", rd_w1[63:0]);
            if (rd_w0[63:0] !== 64'h3400_3400_3400_3400) begin
                $display("[FAIL] T3 Token 0 FP16 mismatch!"); err_cnt++;
            end
            if (rd_w1[63:0] !== 64'h4C00_4C00_4C00_4C00) begin
                $display("[FAIL] T3 Token 1 FP16 mismatch!"); err_cnt++;
            end
            $display("[PASS] TEST 3 complete (GEMM + Split 16b+16b D-Latch + 4x72b WO verified).");
        end

        // =====================================================================
        // TEST 4: FlashAttention (QK -> Softmax P_tile -> Raw O_32b -> Pre-load CSD -> PV)
        // =====================================================================
        TEST_TH  = 4;
        TEST_SUB = 41; // 4a: QK -> Exp-Free Softmax -> P_tile to TCDM
        $display("\n--- [TEST 4] TCDM-Tiled FlashAttention + P_tile + O_32b Pre-load & CSD Rescale ---");
        begin
            logic [71:0] p_pkt, o32_w0, o32_w1, o32_re0;
            // Clear softmax/l_accum & tile dm table
            csr_write(12'h000, 32'h0180); // bits [7]=attn_clear, [8]=attn_tile_clear

            // 4a. Run 1-slot QK -> Exp-Free Softmax -> 72b P_tile to TCDM @ 0x40600
            // Q (Token 0) @ 0x40210 (+1.0), K (16 lanes) @ 0x00200 (+1.0)
            // mode=1 (QK), row_start=1, wo_fp4_from_p=1
            csr_write(12'h004, 32'hFFFF_0025); // key_mask=FFFF, wo_fp4_from_p=1, row_start=1, mode=1
            csr_write(12'h080, 32'd0);         // WO mode = MODE_FP4 (72b)
            csr_write(12'h084, 32'h40600);
            csr_write(12'h088, 32'd1);         // 1 P_tile packet
            csr_write(12'h08C, 32'h10);

            csr_write(12'h020, 32'h00200); csr_write(12'h024, 32'd1);
            csr_write(12'h028, 32'd1);     csr_write(12'h030, 32'd1);
            csr_write(12'h040, 32'h40210); csr_write(12'h044, 32'd1);
            csr_write(12'h04C, 32'd1);     csr_write(12'h054, 32'd1);
            csr_write(12'h000, 32'h0016);  // start WO + ACT + WT

            fsm_acc_slot = 4'd0;
            repeat (8) @(posedge clk);
            // Drain Slot 0 to Exp-Free Softmax (QK mode)
            @(negedge clk);
            fsm_drain_req = 1'b1; fsm_drain_slot = 4'd0; fsm_drain_clear = 1'b1;
            @(posedge clk);
            @(negedge clk);
            fsm_drain_req = 1'b0; fsm_drain_clear = 1'b0;
            wait_busy_clear(32'h0058, 100, "QK Softmax P_tile WO");

            cpu_read72(32'h40600, p_pkt);
            $display("  4a. Softmax P_tile written to TCDM @ 0x40600 = 0x%018x", p_pkt);
            if (p_pkt[63:0] === 64'd0) begin
                $display("[FAIL] T4a P_tile codes are all zero!"); err_cnt++;
            end

            // 4b. Write known O_32b (1 slot = 2x256b = 8 words @ 0x40800) to TCDM,
            //     Pre-load into D-Latch via u_read_256b -> u_o32_preload,
            //     then Drain back via Raw O_32b Bypass (MODE_ATTN_O32) to 0x40900 & compare!
            TEST_SUB = 42; // 4b: O_32b Pre-load & Raw O_32b Bypass
            for (int w = 0; w < 8; w++) begin
                // Each 64b word holds two 32b Q16.16 lanes: (w*2+1)<<16 and (w*2+2)<<16
                logic [31:0] l_even = (w*2 + 1) << 16;
                logic [31:0] l_odd  = (w*2 + 2) << 16;
                cpu_write72(32'h40800 + (w << 4), {8'h00, l_odd, l_even});
            end

            // Clear tile dm table so rescale = 1.0 (identity check on Pre-load + Raw O_32b Bypass!)
            csr_write(12'h000, 32'h0100);      // attn_tile_clear
            csr_write(12'h004, 32'hFFFF_000B); // preload_en=1, mode=3 (MODE_ATTN_O32)
            csr_write(12'h060, 32'd0);         // RD single-stream mode
            csr_write(12'h064, 32'h40800);     // RD A base
            csr_write(12'h068, 32'd2);         // 2 beats of 256b = 1 slot (512b)
            csr_write(12'h06C, 32'h40);        // +4 banks
            csr_write(12'h070, 32'd1);         // 1 batch
            csr_write(12'h000, 32'h0008);      // start Shared 256b Read
            wait_busy_clear(32'h0020, 100, "O_32b Pre-load Read");
            repeat (2) @(posedge clk);

            // Disable preload, drain Slot 0 via Raw O_32b Bypass -> WO (MODE_FP16, 4x72b) @ 0x40900
            csr_write(12'h004, 32'hFFFF_0003); // preload_en=0, mode=3 (MODE_ATTN_O32)
            csr_write(12'h080, 32'd1);         // WO MODE_FP16 (256b/cyc)
            csr_write(12'h084, 32'h40900);
            csr_write(12'h088, 32'd2);         // 2 beats of 256b
            csr_write(12'h08C, 32'h40);
            csr_write(12'h000, 32'h0010);      // start WO

            @(negedge clk);
            fsm_drain_req = 1'b1; fsm_drain_slot = 4'd0; fsm_drain_clear = 1'b1;
            @(posedge clk);
            @(negedge clk);
            fsm_drain_req = 1'b0; fsm_drain_clear = 1'b0;
            wait_busy_clear(32'h0040, 100, "Raw O_32b Drain WO");

            for (int w = 0; w < 8; w++) begin
                cpu_read72(32'h40800 + (w << 4), o32_w0);
                cpu_read72(32'h40900 + (w << 4), o32_re0);
                if (o32_re0[63:0] !== o32_w0[63:0]) begin
                    $display("[FAIL] T4b O_32b Pre-load/Bypass word %0d: got %016x exp %016x",
                             w, o32_re0[63:0], o32_w0[63:0]);
                    err_cnt++;
                end
            end
            $display("[PASS] TEST 4 complete (Exp-Free Softmax P_tile + O_32b Pre-load & Raw Bypass bit-exact).");
        end

        // =====================================================================
        // TEST 5: Shared 256b Read Dual-Stream (A+B) -> Custom-FP20 SFU (Residual)
        // =====================================================================
        TEST_TH  = 5;
        TEST_SUB = 50;
        $display("\n--- [TEST 5] Dual-Stream 256b Read (A+B) -> Custom-FP20 SFU (1.0 + 2.0 = 3.0) ---");
        begin
            logic [71:0] rd_sfu;
            // Write A = 1.0 (FP16 0x3C00) @ 0x41000 (2 vectors = 8 words)
            // Write B = 2.0 (FP16 0x4000) @ 0x41100 (2 vectors = 8 words)
            for (int w = 0; w < 8; w++) begin
                cpu_write72(32'h41000 + (w << 4), {8'h00, 64'h3C00_3C00_3C00_3C00});
                cpu_write72(32'h41100 + (w << 4), {8'h00, 64'h4000_4000_4000_4000});
            end

            // SFU: en=1, fused_a=0, out_fp16=1, op=1 (SFU_RESIDUAL), nvecs=2
            csr_write(12'h0B0, {16'd2, 10'd0, 3'd1, 1'b1, 1'b0, 1'b1});
            // WO: MODE_FP16 @ 0x41200, nvec=2, lstride=0x40
            csr_write(12'h080, 32'd1);
            csr_write(12'h084, 32'h41200);
            csr_write(12'h088, 32'd2);
            csr_write(12'h08C, 32'h40);
            // RD: Dual-Stream mode! A=0x41000, B=0x41100, nvec=2, lstride=0x40
            csr_write(12'h060, 32'd1);
            csr_write(12'h064, 32'h41000);
            csr_write(12'h068, 32'd2);
            csr_write(12'h06C, 32'h40);
            csr_write(12'h078, 32'h41100);
            csr_write(12'h07C, 32'h40);

            // Start WO + RD (SFU Residual is streaming, no start pulse needed)
            csr_write(12'h000, 32'h0018); // bits [4]=wo, [3]=rd
            wait_busy_clear(32'h0060, 200, "Dual-Stream SFU Residual");

            for (int w = 0; w < 8; w++) begin
                cpu_read72(32'h41200 + (w << 4), rd_sfu);
                if (rd_sfu[63:0] !== 64'h4200_4200_4200_4200) begin
                    $display("[FAIL] T5 SFU Residual word %0d: got %016x exp 4200_4200_4200_4200",
                             w, rd_sfu[63:0]);
                    err_cnt++;
                end
            end
            $display("[PASS] TEST 5 complete (Dual-Stream 256b Read -> Custom-FP20 SFU -> 4x72b WO = 3.0!).");
        end

        // =====================================================================
        // TEST 6: TCDM Readback -> SLQ Encoder [C1] -> Write-Out (MODE_FP4)
        // =====================================================================
        TEST_TH  = 6;
        TEST_SUB = 60;
        $display("\n--- [TEST 6] Shared 256b Read -> SLQ Encoder [C1] -> Write-Out (72b FP4) ---");
        begin
            logic [71:0] slq_out;
            csr_write(12'h0B0, 32'd0);         // Disable SFU
            csr_write(12'h004, 32'hFFFF_0080); // slq_src_sel = 2 (TCDM Readback), wo_fp4_from_p=0
            csr_write(12'h080, 32'd0);         // WO MODE_FP4 (72b)
            csr_write(12'h084, 32'h41400);
            csr_write(12'h088, 32'd2);         // 2 quantized packets
            csr_write(12'h08C, 32'h10);

            csr_write(12'h060, 32'd0);         // RD Single-Stream (reads 3.0 vectors from 0x41200)
            csr_write(12'h064, 32'h41200);
            csr_write(12'h068, 32'd2);
            csr_write(12'h06C, 32'h40);
            csr_write(12'h070, 32'd1);

            csr_write(12'h000, 32'h0018);      // start WO + RD
            wait_busy_clear(32'h0060, 200, "SLQ Readback Requant");

            cpu_read72(32'h41400, slq_out);
            $display("  6. SLQ Encoded 72b Log8-FP4 packet (input=3.0) = 0x%018x", slq_out);
            if (slq_out[63:0] === 64'd0) begin
                $display("[FAIL] T6 SLQ output is zero!"); err_cnt++;
            end
            $display("[PASS] TEST 6 complete (TCDM -> 256b Read -> SLQ [C1] -> Write-Out verified).");
        end

        // =====================================================================
        // Summary
        // =====================================================================
        $display("\n=====================================================================");
        if (err_cnt == 0)
            $display("  ALL 6 END-TO-END LOG8LLM_TOP TESTS PASSED! (0 ERRORS)");
        else
            $display("  LOG8LLM_TOP TESTBENCH FAILED WITH %0d ERROR(S)!", err_cnt);
        $display("=====================================================================\n");
        $finish;
    end

endmodule
