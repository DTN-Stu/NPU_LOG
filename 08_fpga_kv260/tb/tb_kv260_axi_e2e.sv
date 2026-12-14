`timescale 1ns/1ps

// =============================================================================
// Testbench: tb_kv260_axi_e2e.sv
// Description: Verifies log8llm_kv260_bd_wrap (+define+FPGA) end-to-end across
//   all 8 Llama-3 Transformer Layer stages through AXI4-Lite CSR + 128-bit
//   AXI4 Master DMA against realistic multi-cycle backpressured AXI4 DDR4.
// =============================================================================
module tb_kv260_axi_e2e;
    localparam int unsigned AXI_ADDR_W = 40;
    localparam int unsigned AXI_DATA_W = 128;
    localparam int unsigned AXI_ID_W   = 4;
    localparam int unsigned DRAM_SIZE  = 131072; // 128 KB
    localparam logic [39:0] CMA_BASE   = 40'h08_1000_0000;

    // Offsets matching log8llm_e2e_verify.py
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

    localparam logic [31:0] TCDM_W_BUF   = 32'h00000;
    localparam logic [31:0] TCDM_GAMMA1  = 32'h04000;
    localparam logic [31:0] TCDM_GAMMA2  = 32'h04200;
    localparam logic [31:0] TCDM_ROPE_Q  = 32'h05000;
    localparam logic [31:0] TCDM_ROPE_K  = 32'h06000;
    localparam logic [31:0] TCDM_K_PAST  = 32'h08000;
    localparam logic [31:0] TCDM_K_CUR   = 32'h08200;
    localparam logic [31:0] TCDM_V_PAST  = 32'h09000;
    localparam logic [31:0] TCDM_V_CUR   = 32'h09200;
    localparam logic [31:0] TCDM_UP      = 32'h10000;
    localparam logic [31:0] TCDM_X_IN    = 32'h40000;
    localparam logic [31:0] TCDM_X_NORM  = 32'h41000;
    localparam logic [31:0] TCDM_Q       = 32'h42000;
    localparam logic [31:0] TCDM_P       = 32'h43000;
    localparam logic [31:0] TCDM_O32     = 32'h44000;
    localparam logic [31:0] TCDM_O_ATTN  = 32'h46000;
    localparam logic [31:0] TCDM_H1      = 32'h48000;
    localparam logic [31:0] TCDM_H1_NORM = 32'h49000;
    localparam logic [31:0] TCDM_FFN_MID = 32'h4A000;
    localparam logic [31:0] TCDM_Y_OUT   = 32'h4C000;

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #4 clk = ~clk; // 125 MHz (8 ns)

    // AXI4-Lite CSR
    logic [11:0] awaddr, araddr;
    logic [2:0]  awprot = 3'd0, arprot = 3'd0;
    logic        awvalid, awready, wvalid, wready, bvalid, bready;
    logic [31:0] wdata, rdata;
    logic [3:0]  wstrb = 4'hF;
    logic [1:0]  bresp, rresp;
    logic        arvalid, arready, rvalid, rready;
    logic        irq_done;

    // AXI4 Full Master DRAM
    logic [AXI_ID_W-1:0]     m_awid, m_bid, m_arid, m_rid;
    logic [AXI_ADDR_W-1:0]   m_awaddr, m_araddr;
    logic [7:0]              m_awlen, m_arlen;
    logic [2:0]              m_awsize, m_arsize;
    logic [1:0]              m_awburst, m_arburst, m_bresp, m_rresp;
    logic                    m_awlock, m_arlock, m_awvalid, m_awready;
    logic [3:0]              m_awcache, m_awprot, m_awqos, m_arcache, m_arprot, m_arqos;
    logic [AXI_DATA_W-1:0]   m_wdata, m_rdata;
    logic [AXI_DATA_W/8-1:0] m_wstrb;
    logic                    m_wlast, m_wvalid, m_wready;
    logic                    m_bvalid, m_bready, m_arvalid, m_arready, m_rlast, m_rvalid, m_rready;

    log8llm_kv260_bd_wrap dut (
        .aclk               (clk),
        .aresetn            (rst_n),
        .s_axi_csr_awaddr   (awaddr),
        .s_axi_csr_awprot   (awprot),
        .s_axi_csr_awvalid  (awvalid),
        .s_axi_csr_awready  (awready),
        .s_axi_csr_wdata    (wdata),
        .s_axi_csr_wstrb    (wstrb),
        .s_axi_csr_wvalid   (wvalid),
        .s_axi_csr_wready   (wready),
        .s_axi_csr_bresp    (bresp),
        .s_axi_csr_bvalid   (bvalid),
        .s_axi_csr_bready   (bready),
        .s_axi_csr_araddr   (araddr),
        .s_axi_csr_arprot   (arprot),
        .s_axi_csr_arvalid  (arvalid),
        .s_axi_csr_arready  (arready),
        .s_axi_csr_rdata    (rdata),
        .s_axi_csr_rresp    (rresp),
        .s_axi_csr_rvalid   (rvalid),
        .s_axi_csr_rready   (rready),
        .m_axi_dram_awid    (m_awid),
        .m_axi_dram_awaddr  (m_awaddr),
        .m_axi_dram_awlen   (m_awlen),
        .m_axi_dram_awsize  (m_awsize),
        .m_axi_dram_awburst (m_awburst),
        .m_axi_dram_awlock  (m_awlock),
        .m_axi_dram_awcache (m_awcache),
        .m_axi_dram_awprot  (m_awprot),
        .m_axi_dram_awqos   (m_awqos),
        .m_axi_dram_awvalid (m_awvalid),
        .m_axi_dram_awready (m_awready),
        .m_axi_dram_wdata   (m_wdata),
        .m_axi_dram_wstrb   (m_wstrb),
        .m_axi_dram_wlast   (m_wlast),
        .m_axi_dram_wvalid  (m_wvalid),
        .m_axi_dram_wready  (m_wready),
        .m_axi_dram_bid     (m_bid),
        .m_axi_dram_bresp   (m_bresp),
        .m_axi_dram_bvalid  (m_bvalid),
        .m_axi_dram_bready  (m_bready),
        .m_axi_dram_arid    (m_arid),
        .m_axi_dram_araddr  (m_araddr),
        .m_axi_dram_arlen   (m_arlen),
        .m_axi_dram_arsize  (m_arsize),
        .m_axi_dram_arburst (m_arburst),
        .m_axi_dram_arlock  (m_arlock),
        .m_axi_dram_arcache (m_arcache),
        .m_axi_dram_arprot  (m_arprot),
        .m_axi_dram_arqos   (m_arqos),
        .m_axi_dram_arvalid (m_arvalid),
        .m_axi_dram_arready (m_arready),
        .m_axi_dram_rid     (m_rid),
        .m_axi_dram_rdata   (m_rdata),
        .m_axi_dram_rresp   (m_rresp),
        .m_axi_dram_rlast   (m_rlast),
        .m_axi_dram_rvalid  (m_rvalid),
        .m_axi_dram_rready  (m_rready),
        .irq_done           (irq_done)
    );

    // =========================================================================
    // Realistic Multi-Cycle Backpressured 128-bit AXI4 DDR4 Slave (40-bit addr)
    // =========================================================================
    logic [7:0] dram_mem [0:DRAM_SIZE-1];
    int cyc_cnt;

    typedef struct packed {
        logic [39:0] addr;
        logic [3:0]  id;
        logic [7:0]  len;
        int          rdy_cyc;
    } rd_req_t;

    rd_req_t rd_q[$];
    logic    rd_active;
    rd_req_t rd_cur;
    int      rd_beat_idx;

    logic [39:0] wr_aw_q[$];
    logic [3:0]  wr_id_q[$];
    int          wr_w_beat;
    logic        wr_w_done_q[$];
    int          wr_b_cnt[$];

    assign m_arready = rst_n && (rd_q.size() < 6) && ((cyc_cnt % 5) != 0);
    assign m_awready = rst_n && (wr_aw_q.size() < 6) && ((cyc_cnt % 4) != 0);
    assign m_wready  = rst_n && (wr_aw_q.size() > 0) && ((cyc_cnt % 3) != 0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cyc_cnt     <= 0;
            rd_q.delete();
            rd_active   <= 1'b0;
            rd_beat_idx <= 0;
            m_rvalid    <= 1'b0;
            m_rlast     <= 1'b0;
            m_rresp     <= 2'b00;
            m_rid       <= '0;
            m_rdata     <= '0;
            wr_aw_q.delete();
            wr_id_q.delete();
            wr_w_done_q.delete();
            wr_b_cnt.delete();
            wr_w_beat   <= 0;
            m_bvalid    <= 1'b0;
            m_bresp     <= 2'b00;
            m_bid       <= '0;
        end else begin
            cyc_cnt <= cyc_cnt + 1;

            // Accept AR burst
            if (m_arvalid && m_arready) begin
                rd_req_t req;
                if (m_araddr < CMA_BASE || m_araddr >= (CMA_BASE + DRAM_SIZE)) begin
                    $display("ERROR: AXI ARADDR 0x%010x out of CMA bounds!", m_araddr);
                    $fatal(1);
                end
                if (m_arlen != 8'd3 || m_arsize != 3'd4 || m_arburst != 2'b01) begin
                    $display("ERROR: Unexpected AR len=%0d size=%0d burst=%0d", m_arlen, m_arsize, m_arburst);
                    $fatal(1);
                end
                req.addr    = m_araddr;
                req.id      = m_arid;
                req.len     = m_arlen;
                req.rdy_cyc = cyc_cnt + 3;
                rd_q.push_back(req);
            end

            // Drive R channel
            if (m_rvalid && m_rready) begin
                if (m_rlast) begin
                    m_rvalid  <= 1'b0;
                    m_rlast   <= 1'b0;
                    rd_active <= 1'b0;
                end else begin
                    int next_b;
                    logic [39:0] baddr;
                    next_b = rd_beat_idx + 1;
                    baddr  = rd_cur.addr + next_b * 16 - CMA_BASE;
                    rd_beat_idx <= next_b;
                    m_rvalid    <= 1'b1;
                    m_rlast     <= (next_b == int'(rd_cur.len));
                    m_rid       <= rd_cur.id;
                    m_rresp     <= 2'b00;
                    for (int k = 0; k < 16; k++)
                        m_rdata[k*8 +: 8] <= dram_mem[baddr + k];
                end
            end else if (!m_rvalid && !rd_active && rd_q.size() > 0 && (cyc_cnt >= rd_q[0].rdy_cyc)) begin
                rd_req_t cur;
                logic [39:0] baddr;
                cur   = rd_q.pop_front();
                baddr = cur.addr - CMA_BASE;
                rd_cur      <= cur;
                rd_active   <= 1'b1;
                rd_beat_idx <= 0;
                m_rvalid    <= 1'b1;
                m_rlast     <= (cur.len == 0);
                m_rid       <= cur.id;
                m_rresp     <= 2'b00;
                for (int k = 0; k < 16; k++)
                    m_rdata[k*8 +: 8] <= dram_mem[baddr + k];
            end

            // Accept AW
            if (m_awvalid && m_awready) begin
                if (m_awaddr < CMA_BASE || m_awaddr >= (CMA_BASE + DRAM_SIZE)) begin
                    $display("ERROR: AXI AWADDR 0x%010x out of CMA bounds!", m_awaddr);
                    $fatal(1);
                end
                if (m_awlen != 8'd3 || m_awsize != 3'd4 || m_awburst != 2'b01) begin
                    $display("ERROR: Unexpected AW len=%0d size=%0d burst=%0d", m_awlen, m_awsize, m_awburst);
                    $fatal(1);
                end
                wr_aw_q.push_back(m_awaddr);
                wr_id_q.push_back(m_awid);
            end

            // Accept W beats for frontmost AW
            if (m_wvalid && m_wready) begin
                logic [39:0] baddr;
                baddr = wr_aw_q[0] + wr_w_beat * 16 - CMA_BASE;
                for (int k = 0; k < 16; k++) begin
                    if (m_wstrb[k]) dram_mem[baddr + k] <= m_wdata[k*8 +: 8];
                end
                if (m_wlast) begin
                    wr_w_beat <= 0;
                    void'(wr_aw_q.pop_front());
                    wr_w_done_q.push_back(1'b1);
                    wr_b_cnt.push_back(cyc_cnt + 2);
                end else begin
                    wr_w_beat <= wr_w_beat + 1;
                end
            end

            // Drive B channel
            if (m_bvalid && m_bready) begin
                m_bvalid <= 1'b0;
            end else if (!m_bvalid && wr_w_done_q.size() > 0 && cyc_cnt >= wr_b_cnt[0]) begin
                void'(wr_w_done_q.pop_front());
                void'(wr_b_cnt.pop_front());
                m_bid    <= wr_id_q.pop_front();
                m_bresp  <= 2'b00;
                m_bvalid <= 1'b1;
            end
        end
    end

    // =========================================================================
    // AXI4-Lite Master Tasks
    // =========================================================================
    task automatic csr_write(input logic [11:0] addr, input logic [31:0] data);
        logic aw_d, w_d;
        @(negedge clk);
        awaddr  = addr; awvalid = 1'b1;
        wdata   = data; wvalid  = 1'b1; wstrb = 4'hF;
        bready  = 1'b1;
        aw_d = 1'b0; w_d = 1'b0;
        while (!(aw_d && w_d)) begin
            @(posedge clk);
            if (awvalid && awready) aw_d = 1'b1;
            if (wvalid  && wready)  w_d  = 1'b1;
            @(negedge clk);
            if (aw_d) awvalid = 1'b0;
            if (w_d)  wvalid  = 1'b0;
        end
        while (!bvalid) @(posedge clk);
        @(negedge clk);
        bready = 1'b0;
    endtask

    task automatic csr_read(input logic [11:0] addr, output logic [31:0] data);
        @(negedge clk);
        araddr  = addr;
        arvalid = 1'b1;
        rready  = 1'b1;
        do begin
            @(posedge clk);
        end while (!arready);
        @(negedge clk);
        arvalid = 1'b0;
        while (!rvalid) @(posedge clk);
        data = rdata;
        @(negedge clk);
        rready = 1'b0;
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
                $fatal(1);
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
        logic [31:0] id_rd, lo_rd, hi_rd;
        int fd_out;

        $readmemh("d:/LVThs/NPU_PRJ/NPU_LOG/01_snax_llm_fp4_subsystem/sim_vecs/e2e_dram_init.hex", dram_mem);
        awvalid = 0; wvalid = 0; bready = 0; arvalid = 0; rready = 0;
        awaddr = 0; wdata = 0; araddr = 0;

        rst_n = 1'b0;
        repeat (6) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // Verify wrapper CSRs & 40-bit DRAM base addressing
        csr_read(12'h0E8, id_rd);
        if (id_rd !== 32'h4C38_2600) begin
            $display("[FAIL] WRAP_ID mismatch: got 0x%08x expected 0x4C382600", id_rd);
            $fatal(1);
        end
        csr_write(12'h0E0, CMA_BASE[31:0]);
        csr_write(12'h0E4, {24'd0, CMA_BASE[39:32]});
        csr_read(12'h0E0, lo_rd);
        csr_read(12'h0E4, hi_rd);
        if (lo_rd !== CMA_BASE[31:0] || hi_rd[7:0] !== CMA_BASE[39:32]) begin
            $display("[FAIL] DRAM_BASE readback mismatch!");
            $fatal(1);
        end
        $display("[KV260 AXI E2E] WRAP_ID=0x%08x, 40b CMA Base=0x%02x_%08x verified.", id_rd, hi_rd[7:0], lo_rd);

        run_dma(1'b0, DRAM_X_IN,   TCDM_X_IN,   2304);
        run_dma(1'b0, DRAM_GAMMA1, TCDM_GAMMA1,  144);
        run_dma(1'b0, DRAM_GAMMA2, TCDM_GAMMA2,  144);
        run_dma(1'b0, DRAM_ROPE_Q, TCDM_ROPE_Q, 2304);
        run_dma(1'b0, DRAM_ROPE_K, TCDM_ROPE_K, 1152);
        run_dma(1'b0, DRAM_K_PAST, TCDM_K_PAST,  288);
        run_dma(1'b0, DRAM_V_PAST, TCDM_V_PAST,  288);

        run_rmsnorm_16x64(TCDM_X_IN, TCDM_GAMMA1, TCDM_X_NORM);
        run_dma(1'b1, 32'h13000, TCDM_X_NORM, 576);
        $display("  [1/7] Input RMSNorm + SLQ [C1] DONE");

        run_dma(1'b0, DRAM_WQ, TCDM_W_BUF, 2304);
        run_gemm_16(4, 4, TCDM_W_BUF, TCDM_X_NORM, TCDM_Q, 1'b1, 1'b0, 1'b1, 3'd3, TCDM_ROPE_Q);
        run_dma(1'b1, 32'h14000, TCDM_Q, 576);

        run_dma(1'b0, DRAM_WK, TCDM_W_BUF, 1152);
        run_gemm_16(4, 2, TCDM_W_BUF, TCDM_X_NORM, TCDM_K_CUR, 1'b1, 1'b0, 1'b1, 3'd3, TCDM_ROPE_K);
        run_dma(1'b1, 32'h15000, TCDM_K_CUR, 288);

        run_dma(1'b0, DRAM_WV, TCDM_W_BUF, 1152);
        run_gemm_16(4, 2, TCDM_W_BUF, TCDM_X_NORM, TCDM_V_CUR, 1'b1, 1'b1, 1'b0, 3'd0, 32'd0);
        run_dma(1'b1, 32'h16000, TCDM_V_CUR, 288);
        $display("  [2/7] Q/K+RoPE & V+V_trans + SLQ [C1] DONE");

        run_flash_attn_head(TCDM_Q,           TCDM_O_ATTN);
        run_flash_attn_head(TCDM_Q + 32'h200, TCDM_O_ATTN + 32'h200);
        run_dma(1'b1, DRAM_O_ATTN, TCDM_O_ATTN, 576);
        $display("  [3/7] FlashAttention (GQA 2:1, Auto-dv=2, SLQ [C1]) DONE");

        run_dma(1'b0, DRAM_WO, TCDM_W_BUF, 2304);
        run_gemm_16(4, 4, TCDM_W_BUF, TCDM_O_ATTN, TCDM_H1, 1'b0, 1'b0, 1'b1, 3'd1, TCDM_X_IN);
        run_dma(1'b1, DRAM_H1_OUT, TCDM_H1, 2304);
        $display("  [4/7] Fused O_proj + Residual 1 DONE");

        run_rmsnorm_16x64(TCDM_H1, TCDM_GAMMA2, TCDM_H1_NORM);
        $display("  [5/7] Post-Attn RMSNorm + SLQ [C1] DONE");

        run_dma(1'b0, DRAM_WUP, TCDM_W_BUF, 4608);
        run_gemm_16(4, 8, TCDM_W_BUF, TCDM_H1_NORM, TCDM_UP, 1'b0, 1'b0, 1'b0, 3'd0, 32'd0);
        run_dma(1'b1, 32'h17000, TCDM_UP, 4608);

        run_dma(1'b0, DRAM_WGATE, TCDM_W_BUF, 4608);
        run_gemm_16(4, 8, TCDM_W_BUF, TCDM_H1_NORM, TCDM_FFN_MID, 1'b1, 1'b0, 1'b1, 3'd4, TCDM_UP);
        run_dma(1'b1, 32'h19000, TCDM_FFN_MID, 1152);
        $display("  [6/7] SwiGLU FFN DONE");

        run_dma(1'b0, DRAM_WDOWN, TCDM_W_BUF, 4608);
        run_gemm_16(8, 4, TCDM_W_BUF, TCDM_FFN_MID, TCDM_Y_OUT, 1'b0, 1'b0, 1'b1, 3'd1, TCDM_H1);
        run_dma(1'b1, DRAM_Y_OUT, TCDM_Y_OUT, 2304);
        $display("  [7/7] Fused Down_proj + Residual 2 -> DRAM DONE");

        fd_out = $fopen("d:/LVThs/NPU_PRJ/NPU_LOG/08_fpga_kv260/sim/e2e_kv260_dram_dump.hex", "w");
        for (int i = 0; i < DRAM_SIZE; i++) begin
            $fwrite(fd_out, "%02x\n", dram_mem[i]);
        end
        $fclose(fd_out);
        $display("=== [KV260 AXI E2E] Dumped e2e_kv260_dram_dump.hex cleanly ===");
        $finish;
    end
endmodule
