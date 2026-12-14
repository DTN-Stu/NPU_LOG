`timescale 1ns/1ps

// =============================================================================
// Module: log8llm_kv260_axi_wrap.sv
// Description: AMD/Xilinx Kria KV260 Zynq UltraScale+ AXI Wrapper for log8llm_top:
//   - s_axi_csr : 32-bit AXI4-Lite Slave -> log8llm_top CSR + 40-bit DRAM base
//       * 0x0E0: DRAM_BASE_LO (R/W, lower 32b physical CMA base offset)
//       * 0x0E4: DRAM_BASE_HI (R/W, upper 8b [7:0] -> 40-bit PS DDR4 address)
//       * 0x0E8: WRAP_ID      (RO,  32'h4C38_2600 = "L8&\x00")
//       * 0x0EC: AXI_STAT     (RO,  {16'd0, wr_b_inflight[7:0], rd_inflight[7:0]})
//   - m_axi_dram: 128-bit AXI4 Full Master (4-beat 16B INCR bursts = 64B = 512b)
// =============================================================================
module log8llm_kv260_axi_wrap #(
    parameter int unsigned ADDR_WIDTH    = 32,
    parameter int unsigned AXI_ADDR_W    = 40,
    parameter int unsigned AXI_DATA_W    = 128,
    parameter int unsigned AXI_ID_W      = 4,
    parameter int unsigned DATA_WIDTH    = 72,
    parameter int unsigned STRB_WIDTH    = 9,
    parameter int unsigned NUM_BANKS     = 32,
    parameter int unsigned BANK_DEPTH    = 1024,
    parameter int unsigned NUM_LANES     = 16,
    parameter int unsigned ACC_DEPTH     = 16,
    parameter int unsigned SFU_ALU_LANES = 8
)(
    input  logic                     aclk,
    input  logic                     aresetn,

    // AXI4-Lite Slave (CSR Control, connects to M_AXI_HPM0_LPD via SmartConnect)
    input  logic [11:0]              s_axi_csr_awaddr,
    input  logic [2:0]               s_axi_csr_awprot,
    input  logic                     s_axi_csr_awvalid,
    output logic                     s_axi_csr_awready,
    input  logic [31:0]              s_axi_csr_wdata,
    input  logic [3:0]               s_axi_csr_wstrb,
    input  logic                     s_axi_csr_wvalid,
    output logic                     s_axi_csr_wready,
    output logic [1:0]               s_axi_csr_bresp,
    output logic                     s_axi_csr_bvalid,
    input  logic                     s_axi_csr_bready,
    input  logic [11:0]              s_axi_csr_araddr,
    input  logic [2:0]               s_axi_csr_arprot,
    input  logic                     s_axi_csr_arvalid,
    output logic                     s_axi_csr_arready,
    output logic [31:0]              s_axi_csr_rdata,
    output logic [1:0]               s_axi_csr_rresp,
    output logic                     s_axi_csr_rvalid,
    input  logic                     s_axi_csr_rready,

    // AXI4 Full Master (128-bit DDR4 DMA, connects to S_AXI_HP0_FPD via SmartConnect)
    output logic [AXI_ID_W-1:0]      m_axi_dram_awid,
    output logic [AXI_ADDR_W-1:0]    m_axi_dram_awaddr,
    output logic [7:0]               m_axi_dram_awlen,
    output logic [2:0]               m_axi_dram_awsize,
    output logic [1:0]               m_axi_dram_awburst,
    output logic                     m_axi_dram_awlock,
    output logic [3:0]               m_axi_dram_awcache,
    output logic [2:0]               m_axi_dram_awprot,
    output logic [3:0]               m_axi_dram_awqos,
    output logic                     m_axi_dram_awvalid,
    input  logic                     m_axi_dram_awready,
    output logic [AXI_DATA_W-1:0]    m_axi_dram_wdata,
    output logic [AXI_DATA_W/8-1:0]  m_axi_dram_wstrb,
    output logic                     m_axi_dram_wlast,
    output logic                     m_axi_dram_wvalid,
    input  logic                     m_axi_dram_wready,
    input  logic [AXI_ID_W-1:0]      m_axi_dram_bid,
    input  logic [1:0]               m_axi_dram_bresp,
    input  logic                     m_axi_dram_bvalid,
    output logic                     m_axi_dram_bready,
    output logic [AXI_ID_W-1:0]      m_axi_dram_arid,
    output logic [AXI_ADDR_W-1:0]    m_axi_dram_araddr,
    output logic [7:0]               m_axi_dram_arlen,
    output logic [2:0]               m_axi_dram_arsize,
    output logic [1:0]               m_axi_dram_arburst,
    output logic                     m_axi_dram_arlock,
    output logic [3:0]               m_axi_dram_arcache,
    output logic [2:0]               m_axi_dram_arprot,
    output logic [3:0]               m_axi_dram_arqos,
    output logic                     m_axi_dram_arvalid,
    input  logic                     m_axi_dram_arready,
    input  logic [AXI_ID_W-1:0]      m_axi_dram_rid,
    input  logic [AXI_DATA_W-1:0]    m_axi_dram_rdata,
    input  logic [1:0]               m_axi_dram_rresp,
    input  logic                     m_axi_dram_rlast,
    input  logic                     m_axi_dram_rvalid,
    output logic                     m_axi_dram_rready,

    output logic                     irq_done
);

    localparam logic [31:0] WRAP_ID_CONST = 32'h4C38_2600;
    localparam int unsigned DRAM_DATA_W   = 512;

    // -------------------------------------------------------------------------
    // Core Interfaces
    // -------------------------------------------------------------------------
    logic                     csr_req_valid_q, csr_req_write_q;
    logic [11:0]              csr_req_addr_q;
    logic [31:0]              csr_req_wdata_q;
    logic                     csr_req_ready_w, csr_rsp_valid_w;
    logic [31:0]              csr_rsp_rdata_w;

    logic                     dram_req_valid_w, dram_req_ready_w, dram_req_write_w;
    logic [ADDR_WIDTH-1:0]    dram_req_addr_w;
    logic [DRAM_DATA_W-1:0]   dram_req_wdata_w;
    logic [DRAM_DATA_W/8-1:0] dram_req_strb_w;
    logic                     dram_rsp_valid_q;
    logic [DRAM_DATA_W-1:0]   dram_rsp_rdata_q;

    log8llm_top #(
        .DATA_WIDTH    (DATA_WIDTH),
        .STRB_WIDTH    (STRB_WIDTH),
        .ADDR_WIDTH    (ADDR_WIDTH),
        .NUM_BANKS     (NUM_BANKS),
        .BANK_DEPTH    (BANK_DEPTH),
        .NUM_LANES     (NUM_LANES),
        .ACC_DEPTH     (ACC_DEPTH),
        .SFU_ALU_LANES (SFU_ALU_LANES),
        .DRAM_DATA_W   (DRAM_DATA_W),
        .ACC_USE_FF    (1'b1)
    ) u_core_top (
        .clk                  (aclk),
        .rst_n                (aresetn),
        .csr_req_valid_i      (csr_req_valid_q),
        .csr_req_ready_o      (csr_req_ready_w),
        .csr_req_write_i      (csr_req_write_q),
        .csr_req_addr_i       (csr_req_addr_q),
        .csr_req_wdata_i      (csr_req_wdata_q),
        .csr_rsp_valid_o      (csr_rsp_valid_w),
        .csr_rsp_rdata_o      (csr_rsp_rdata_w),
        .cpu_tcdm_req_valid_i (1'b0),
        .cpu_tcdm_req_ready_o (),
        .cpu_tcdm_req_addr_i  (32'd0),
        .cpu_tcdm_req_write_i (1'b0),
        .cpu_tcdm_req_wdata_i (72'd0),
        .cpu_tcdm_req_strb_i  (9'd0),
        .cpu_tcdm_rsp_valid_o (),
        .cpu_tcdm_rsp_rdata_o (),
        .dram_req_valid_o     (dram_req_valid_w),
        .dram_req_ready_i     (dram_req_ready_w),
        .dram_req_addr_o      (dram_req_addr_w),
        .dram_req_write_o     (dram_req_write_w),
        .dram_req_wdata_o     (dram_req_wdata_w),
        .dram_req_strb_o      (dram_req_strb_w),
        .dram_rsp_valid_i     (dram_rsp_valid_q),
        .dram_rsp_rdata_i     (dram_rsp_rdata_q),
        .fsm_drain_req_i      (1'b0),
        .fsm_drain_ready_o    (),
        .fsm_drain_slot_i     (4'd0),
        .fsm_drain_clear_i    (1'b0),
        .fsm_acc_slot_i       (4'd0),
        .fsm_lane_mask_i      (16'hFFFF),
        .irq_done_o           (irq_done)
    );

    // -------------------------------------------------------------------------
    // 1. AXI4-Lite Slave -> CSR Bridge + Wrapper Local Registers
    // -------------------------------------------------------------------------
    logic        aw_seen_q, w_seen_q;
    logic [11:0] aw_addr_q;
    logic [31:0] w_data_q;
    logic [3:0]  w_strb_q;
    logic        bvalid_q;

    logic        ar_wait_rsp_q, ar_is_status_q;
    logic        rvalid_q;
    logic [31:0] rdata_q;

    logic [31:0] dram_base_lo_q;
    logic [7:0]  dram_base_hi_q;

    // Status tracking for AXI4 Master DMA bridge (forward declared)
    typedef enum logic [0:0] { WR_IDLE, WR_SEND } wr_state_t;
    wr_state_t   wr_state_q;
    logic [7:0]  wr_b_inflight_q;
    logic [7:0]  rd_inflight_q;

    wire axi_dma_wr_busy = (wr_state_q != WR_IDLE) || (wr_b_inflight_q != 8'd0);

    function automatic logic is_local_csr(input logic [11:0] a);
        return (a[7:0] == 8'hE0) || (a[7:0] == 8'hE4) || (a[7:0] == 8'hE8) || (a[7:0] == 8'hEC);
    endfunction

    assign s_axi_csr_awready = !aw_seen_q && !bvalid_q;
    assign s_axi_csr_wready  = !w_seen_q  && !bvalid_q;
    assign s_axi_csr_bresp   = 2'b00;
    assign s_axi_csr_bvalid  = bvalid_q;

    // Prioritize pending write commit over accepting new AR so CSR read/write never collide
    assign s_axi_csr_arready = !ar_wait_rsp_q && !rvalid_q && !(aw_seen_q && w_seen_q);
    assign s_axi_csr_rresp   = 2'b00;
    assign s_axi_csr_rvalid  = rvalid_q;
    assign s_axi_csr_rdata   = rdata_q;

    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            aw_seen_q       <= 1'b0;
            w_seen_q        <= 1'b0;
            aw_addr_q       <= 12'd0;
            w_data_q        <= 32'd0;
            w_strb_q        <= 4'hF;
            bvalid_q        <= 1'b0;
            ar_wait_rsp_q   <= 1'b0;
            ar_is_status_q  <= 1'b0;
            rvalid_q        <= 1'b0;
            rdata_q         <= 32'd0;
            csr_req_valid_q <= 1'b0;
            csr_req_write_q <= 1'b0;
            csr_req_addr_q  <= 12'd0;
            csr_req_wdata_q <= 32'd0;
            dram_base_lo_q  <= 32'd0;
            dram_base_hi_q  <= 8'd0;
        end else begin
            csr_req_valid_q <= 1'b0;

            if (s_axi_csr_awvalid && s_axi_csr_awready) begin
                aw_seen_q <= 1'b1;
                aw_addr_q <= s_axi_csr_awaddr;
            end
            if (s_axi_csr_wvalid && s_axi_csr_wready) begin
                w_seen_q <= 1'b1;
                w_data_q <= s_axi_csr_wdata;
                w_strb_q <= s_axi_csr_wstrb;
            end

            if (bvalid_q && s_axi_csr_bready) begin
                bvalid_q <= 1'b0;
            end

            if (rvalid_q && s_axi_csr_rready) begin
                rvalid_q <= 1'b0;
            end

            // Commit write once both AW and W have been captured
            if (aw_seen_q && w_seen_q && !bvalid_q) begin
                aw_seen_q <= 1'b0;
                w_seen_q  <= 1'b0;
                bvalid_q  <= 1'b1;
                if (is_local_csr(aw_addr_q)) begin
                    if (aw_addr_q[7:0] == 8'hE0) begin
                        for (int b = 0; b < 4; b++)
                            if (w_strb_q[b]) dram_base_lo_q[b*8 +: 8] <= w_data_q[b*8 +: 8];
                    end else if (aw_addr_q[7:0] == 8'hE4) begin
                        if (w_strb_q[0]) dram_base_hi_q <= w_data_q[7:0];
                    end
                end else begin
                    csr_req_valid_q <= 1'b1;
                    csr_req_write_q <= 1'b1;
                    csr_req_addr_q  <= aw_addr_q;
                    csr_req_wdata_q <= w_data_q;
                end
            end else if (s_axi_csr_arvalid && s_axi_csr_arready) begin
                if (is_local_csr(s_axi_csr_araddr)) begin
                    rvalid_q <= 1'b1;
                    case (s_axi_csr_araddr[7:0])
                        8'hE0:   rdata_q <= dram_base_lo_q;
                        8'hE4:   rdata_q <= {24'd0, dram_base_hi_q};
                        8'hE8:   rdata_q <= WRAP_ID_CONST;
                        8'hEC:   rdata_q <= {16'd0, wr_b_inflight_q, rd_inflight_q};
                        default: rdata_q <= 32'd0;
                    endcase
                end else begin
                    csr_req_valid_q <= 1'b1;
                    csr_req_write_q <= 1'b0;
                    csr_req_addr_q  <= s_axi_csr_araddr;
                    ar_wait_rsp_q   <= 1'b1;
                    ar_is_status_q  <= (s_axi_csr_araddr[7:0] == 8'h08);
                end
            end

            if (ar_wait_rsp_q && csr_rsp_valid_w) begin
                ar_wait_rsp_q <= 1'b0;
                rvalid_q      <= 1'b1;
                rdata_q       <= ar_is_status_q ? (csr_rsp_rdata_w | {29'd0, axi_dma_wr_busy, 2'b00})
                                                : csr_rsp_rdata_w;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2. 512-bit DRAM valid/ready <-> Native 128-bit AXI4 Full Master Bridge
    //    Each 64B beat maps cleanly to a 4-beat x 16B INCR AXI4 burst.
    // -------------------------------------------------------------------------
    wire [AXI_ADDR_W-1:0] full_dram_addr =
        {dram_base_hi_q, dram_base_lo_q} + {{(AXI_ADDR_W-ADDR_WIDTH){1'b0}}, dram_req_addr_w[ADDR_WIDTH-1:6], 6'd0};

    // Write channel state & buffers
    logic [AXI_ADDR_W-1:0]    wr_addr_q;
    logic [DRAM_DATA_W-1:0]   wr_data_q;
    logic [DRAM_DATA_W/8-1:0] wr_strb_q;
    logic                     aw_pending_q, w_done_q;
    logic [1:0]               w_beat_q;

    // Read channel state & buffers
    logic [1:0]               rd_beat_cnt_q;
    logic [2:0][AXI_DATA_W-1:0] rd_buf_q;

    wire rd_req_eligible = dram_req_valid_w && !dram_req_write_w && !axi_dma_wr_busy && (rd_inflight_q < 8'd16);
    wire wr_req_eligible = dram_req_valid_w &&  dram_req_write_w && (wr_state_q == WR_IDLE) && (wr_b_inflight_q < 8'd16);

    assign m_axi_dram_awid    = '0;
    assign m_axi_dram_awaddr  = wr_addr_q;
    assign m_axi_dram_awlen   = 8'd3;    // 4 beats x 16B = 64B
    assign m_axi_dram_awsize  = 3'd4;    // 16 bytes/beat
    assign m_axi_dram_awburst = 2'b01;   // INCR
    assign m_axi_dram_awlock  = 1'b0;
    assign m_axi_dram_awcache = 4'b0011; // Modifiable Normal Non-Cacheable Bufferable
    assign m_axi_dram_awprot  = 3'b000;
    assign m_axi_dram_awqos   = 4'b0000;
    assign m_axi_dram_awvalid = (wr_state_q == WR_SEND) && aw_pending_q;

    assign m_axi_dram_wdata   = wr_data_q[w_beat_q * AXI_DATA_W +: AXI_DATA_W];
    assign m_axi_dram_wstrb   = wr_strb_q[w_beat_q * (AXI_DATA_W/8) +: (AXI_DATA_W/8)];
    assign m_axi_dram_wlast   = (w_beat_q == 2'd3);
    assign m_axi_dram_wvalid  = (wr_state_q == WR_SEND) && !w_done_q;
    assign m_axi_dram_bready  = 1'b1;

    assign m_axi_dram_arid    = '0;
    assign m_axi_dram_araddr  = full_dram_addr;
    assign m_axi_dram_arlen   = 8'd3;
    assign m_axi_dram_arsize  = 3'd4;
    assign m_axi_dram_arburst = 2'b01;
    assign m_axi_dram_arlock  = 1'b0;
    assign m_axi_dram_arcache = 4'b0011;
    assign m_axi_dram_arprot  = 3'b000;
    assign m_axi_dram_arqos   = 4'b0000;
    assign m_axi_dram_arvalid = rd_req_eligible;
    assign m_axi_dram_rready  = 1'b1;

    assign dram_req_ready_w   = rd_req_eligible ? m_axi_dram_arready : wr_req_eligible;

    wire aw_fire = m_axi_dram_awvalid && m_axi_dram_awready;
    wire w_fire  = m_axi_dram_wvalid  && m_axi_dram_wready;
    wire b_fire  = m_axi_dram_bvalid  && m_axi_dram_bready;
    wire ar_fire = m_axi_dram_arvalid && m_axi_dram_arready;
    wire r_fire  = m_axi_dram_rvalid  && m_axi_dram_rready;

    always_ff @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            wr_state_q       <= WR_IDLE;
            wr_addr_q        <= '0;
            wr_data_q        <= '0;
            wr_strb_q        <= '0;
            aw_pending_q     <= 1'b0;
            w_done_q         <= 1'b0;
            w_beat_q         <= 2'd0;
            wr_b_inflight_q  <= 8'd0;
            rd_inflight_q    <= 8'd0;
            rd_beat_cnt_q    <= 2'd0;
            rd_buf_q         <= '0;
            dram_rsp_valid_q <= 1'b0;
            dram_rsp_rdata_q <= '0;
        end else begin
            dram_rsp_valid_q <= 1'b0;

            wr_b_inflight_q <= wr_b_inflight_q + (aw_fire ? 8'd1 : 8'd0) - (b_fire ? 8'd1 : 8'd0);
            rd_inflight_q   <= rd_inflight_q + (ar_fire ? 8'd1 : 8'd0)
                                             - ((r_fire && (rd_beat_cnt_q == 2'd3)) ? 8'd1 : 8'd0);

            case (wr_state_q)
                WR_IDLE: begin
                    if (wr_req_eligible) begin
                        wr_addr_q    <= full_dram_addr;
                        wr_data_q    <= dram_req_wdata_w;
                        wr_strb_q    <= dram_req_strb_w;
                        aw_pending_q <= 1'b1;
                        w_done_q     <= 1'b0;
                        w_beat_q     <= 2'd0;
                        wr_state_q   <= WR_SEND;
                    end
                end
                WR_SEND: begin
                    logic next_aw_pending, next_w_done;
                    next_aw_pending = aw_pending_q && !aw_fire;
                    next_w_done     = w_done_q;
                    if (w_fire) begin
                        if (w_beat_q == 2'd3) next_w_done = 1'b1;
                        w_beat_q <= w_beat_q + 2'd1;
                    end
                    aw_pending_q <= next_aw_pending;
                    w_done_q     <= next_w_done;
                    if (!next_aw_pending && next_w_done) begin
                        wr_state_q <= WR_IDLE;
                    end
                end
                default: wr_state_q <= WR_IDLE;
            endcase

            if (r_fire) begin
                if (rd_beat_cnt_q == 2'd3) begin
                    rd_beat_cnt_q    <= 2'd0;
                    dram_rsp_valid_q <= 1'b1;
                    dram_rsp_rdata_q <= {m_axi_dram_rdata, rd_buf_q[2], rd_buf_q[1], rd_buf_q[0]};
                end else begin
                    rd_buf_q[rd_beat_cnt_q] <= m_axi_dram_rdata;
                    rd_beat_cnt_q           <= rd_beat_cnt_q + 2'd1;
                end
            end
        end
    end

endmodule
