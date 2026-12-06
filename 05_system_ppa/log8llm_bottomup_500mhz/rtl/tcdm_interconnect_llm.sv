// =============================================================================
// Module: tcdm_interconnect_llm.sv
// Description: Dedicated Symmetric Sparse TCDM Interconnect (34 Ports -> 32 Banks)
//   - Address Mapping (2x16-Bank Cluster-Split Interleaved, 0-logic Ping-Pong):
//       * bank_id[4:0] = { addr[18], addr[7:4] }
//           - addr[18] == 0 -> Cluster A (Banks 0..15,  144 KB contiguous)
//           - addr[18] == 1 -> Cluster B (Banks 16..31, 144 KB contiguous)
//       * row[9:0]     = addr[17:8] (1,024 contiguous rows per Cluster)
//   - Sparse Connectivity (192 crosspoints vs 1,088 full = 5.7x reduction):
//       * Weight/KV [15:0] (RO) : Bank-Paired -> Lane k  <-> {k, k+16}
//       * DMA       [7:0]  (R/W): Stride-8    -> Port c  <-> {c, c+8, c+16, c+24}
//       * Shared Rd [3:0]  (RO) : Stride-4    -> Port i  <-> banks (b % 4 == i)
//       * Write-Out [3:0]  (WO) : Stride-4    -> Port i  <-> banks (b % 4 == i)
//       * Act       (1ch,  RO)  : Global      -> Banks 0..31
//       * CPU RV32I (1ch,  R/W) : Global      -> Banks 0..31
//   - Per-Bank Fixed Priority: wo[b%4] > act > rd[b%4] > wt[b%16] > cpu > dma[b%8]
// =============================================================================
`timescale 1ns/1ps

module tcdm_interconnect_llm #(
    parameter int unsigned DATA_WIDTH     = 72,
    parameter int unsigned STRB_WIDTH     = 9,
    parameter int unsigned ADDR_WIDTH     = 32,
    parameter int unsigned NUM_BANKS      = 32,
    parameter int unsigned BANK_DEPTH     = 1024,
    parameter int unsigned BYTE_OFFSET_W  = 4,    // 16B alignment per 72b slot
    localparam int unsigned CLUSTER_BK_W  = 4,    // 16 banks per cluster
    localparam int unsigned BANK_SEL_W    = 5,    // 32 banks total
    localparam int unsigned BANK_ADDR_W   = $clog2(BANK_DEPTH), // 10 bits
    localparam int unsigned CLUSTER_BIT   = BYTE_OFFSET_W + CLUSTER_BK_W + BANK_ADDR_W // bit 18
)(
    input  logic                                   clk,
    input  logic                                   rst_n,

    // -------------------------------------------------------------------------
    // 1. Activation / Q / P_tile Streamer (1x72b, Read-Only, Global)
    // -------------------------------------------------------------------------
    input  logic                                   act_req_valid_i,
    output logic                                   act_req_ready_o,
    input  logic [ADDR_WIDTH-1:0]                  act_req_addr_i,
    output logic                                   act_rsp_valid_o,
    output logic [DATA_WIDTH-1:0]                  act_rsp_rdata_o,

    // -------------------------------------------------------------------------
    // 2. Weight / KV Streamer (16x72b, Read-Only, Bank-Paired: {k, k+16})
    // -------------------------------------------------------------------------
    input  logic [15:0]                            wt_req_valid_i,
    output logic [15:0]                            wt_req_ready_o,
    input  logic [15:0][ADDR_WIDTH-1:0]            wt_req_addr_i,
    output logic [15:0]                            wt_rsp_valid_o,
    output logic [15:0][DATA_WIDTH-1:0]            wt_rsp_rdata_o,

    // -------------------------------------------------------------------------
    // 3. Shared 256b Read Streamer (4x72b, Read-Only, Stride-4 Global)
    //    Serves FP16 SFU (1-op & 2-op interleaved) and O_32b Pre-load
    // -------------------------------------------------------------------------
    input  logic [3:0]                             rd_req_valid_i,
    output logic [3:0]                             rd_req_ready_o,
    input  logic [3:0][ADDR_WIDTH-1:0]             rd_req_addr_i,
    output logic [3:0]                             rd_rsp_valid_o,
    output logic [3:0][DATA_WIDTH-1:0]             rd_rsp_rdata_o,

    // -------------------------------------------------------------------------
    // 4. Unified Write-Out Streamer (4x72b, Write-Only, Stride-4 Global)
    //    Serves 72b Log8-FP4 (1 active ch) & 256b FP16 / Raw O_32b (4 active ch)
    // -------------------------------------------------------------------------
    input  logic [3:0]                             wo_req_valid_i,
    output logic [3:0]                             wo_req_ready_o,
    input  logic [3:0][ADDR_WIDTH-1:0]             wo_req_addr_i,
    input  logic [3:0][DATA_WIDTH-1:0]             wo_req_wdata_i,
    input  logic [3:0][STRB_WIDTH-1:0]             wo_req_strb_i,

    // -------------------------------------------------------------------------
    // 5. CPU RV32I Host Port (1x72b, Full R/W, Global)
    // -------------------------------------------------------------------------
    input  logic                                   cpu_req_valid_i,
    output logic                                   cpu_req_ready_o,
    input  logic [ADDR_WIDTH-1:0]                  cpu_req_addr_i,
    input  logic                                   cpu_req_write_i,
    input  logic [DATA_WIDTH-1:0]                  cpu_req_wdata_i,
    input  logic [STRB_WIDTH-1:0]                  cpu_req_strb_i,
    output logic                                   cpu_rsp_valid_o,
    output logic [DATA_WIDTH-1:0]                  cpu_rsp_rdata_o,

    // -------------------------------------------------------------------------
    // 6. Gearbox DMA (8x72b, Full R/W, Stride-8 Global: {c, c+8, c+16, c+24})
    // -------------------------------------------------------------------------
    input  logic [7:0]                             dma_req_valid_i,
    output logic [7:0]                             dma_req_ready_o,
    input  logic [7:0][ADDR_WIDTH-1:0]             dma_req_addr_i,
    input  logic [7:0]                             dma_req_write_i,
    input  logic [7:0][DATA_WIDTH-1:0]             dma_req_wdata_i,
    input  logic [7:0][STRB_WIDTH-1:0]             dma_req_strb_i,
    output logic [7:0]                             dma_rsp_valid_o,
    output logic [7:0][DATA_WIDTH-1:0]             dma_rsp_rdata_o,

    // -------------------------------------------------------------------------
    // 7. 32 Single-Port 6T SRAM Banks Interface
    // -------------------------------------------------------------------------
    output logic [NUM_BANKS-1:0]                   b_req_o,
    output logic [NUM_BANKS-1:0]                   b_write_o,
    output logic [NUM_BANKS-1:0][BANK_ADDR_W-1:0]  b_addr_o,
    output logic [NUM_BANKS-1:0][DATA_WIDTH-1:0]   b_wdata_o,
    output logic [NUM_BANKS-1:0][STRB_WIDTH-1:0]   b_strb_o,
    input  logic [NUM_BANKS-1:0][DATA_WIDTH-1:0]   b_rdata_i,
    input  logic [NUM_BANKS-1:0]                   b_rvalid_i
);

    // =========================================================================
    // 1. CLUSTER-SPLIT ADDRESS DECODING
    //    bank_id = { addr[18], addr[7:4] }, row = addr[17:8]
    // =========================================================================
    function automatic logic [BANK_SEL_W-1:0] decode_bank(input logic [ADDR_WIDTH-1:0] addr);
        return {addr[CLUSTER_BIT], addr[BYTE_OFFSET_W +: CLUSTER_BK_W]};
    endfunction

    function automatic logic [BANK_ADDR_W-1:0] decode_row(input logic [ADDR_WIDTH-1:0] addr);
        return addr[(BYTE_OFFSET_W + CLUSTER_BK_W) +: BANK_ADDR_W];
    endfunction

    logic [BANK_SEL_W-1:0]        act_bank, cpu_bank;
    logic [BANK_ADDR_W-1:0]       act_row,  cpu_row;
    logic [15:0][BANK_SEL_W-1:0]  wt_bank;
    logic [15:0][BANK_ADDR_W-1:0] wt_row;
    logic [3:0][BANK_SEL_W-1:0]   rd_bank,  wo_bank;
    logic [3:0][BANK_ADDR_W-1:0]  rd_row,   wo_row;
    logic [7:0][BANK_SEL_W-1:0]   dma_bank;
    logic [7:0][BANK_ADDR_W-1:0]  dma_row;

    assign act_bank = decode_bank(act_req_addr_i);
    assign act_row  = decode_row (act_req_addr_i);
    assign cpu_bank = decode_bank(cpu_req_addr_i);
    assign cpu_row  = decode_row (cpu_req_addr_i);

    for (genvar k = 0; k < 16; k++) begin : GEN_WT_DEC
        assign wt_bank[k] = decode_bank(wt_req_addr_i[k]);
        assign wt_row[k]  = decode_row (wt_req_addr_i[k]);
    end

    for (genvar i = 0; i < 4; i++) begin : GEN_S4_DEC
        assign rd_bank[i] = decode_bank(rd_req_addr_i[i]);
        assign rd_row[i]  = decode_row (rd_req_addr_i[i]);
        assign wo_bank[i] = decode_bank(wo_req_addr_i[i]);
        assign wo_row[i]  = decode_row (wo_req_addr_i[i]);
    end

    for (genvar c = 0; c < 8; c++) begin : GEN_DMA_DEC
        assign dma_bank[c] = decode_bank(dma_req_addr_i[c]);
        assign dma_row[c]  = decode_row (dma_req_addr_i[c]);
    end

    // =========================================================================
    // 2. SYMMETRIC 32-BANK ARBITRATION, WRITE MUX & 1-CYCLE READ TRACKER
    //    Every bank b sees exactly 6 masters:
    //      wo[b%4] > act > rd[b%4] > wt[b%16] > cpu > dma[b%8]
    //    Write Mux: 3-to-1 (wo[b%4], cpu, dma[b%8])
    //    Read Tracker: 1b valid + 3b src ID = 4 FFs/bank (128 FFs total)
    // =========================================================================
    localparam logic [2:0] SRC_ACT = 3'd0;
    localparam logic [2:0] SRC_RD  = 3'd1;
    localparam logic [2:0] SRC_WT  = 3'd2;
    localparam logic [2:0] SRC_CPU = 3'd3;
    localparam logic [2:0] SRC_DMA = 3'd4;

    logic [NUM_BANKS-1:0]      gnt_wo, gnt_act, gnt_rd, gnt_wt, gnt_cpu, gnt_dma;
    logic [NUM_BANKS-1:0]      rd_vld_q;
    logic [NUM_BANKS-1:0][2:0] rd_src_q;

    generate
        for (genvar b = 0; b < NUM_BANKS; b++) begin : GEN_BANKS
            localparam logic [BANK_SEL_W-1:0] BANK_ID = BANK_SEL_W'(b);
            localparam int unsigned           S4_CH   = b % 4;
            localparam int unsigned           DMA_CH  = b % 8;
            localparam int unsigned           WT_CH   = b % 16;

            logic req_wo, req_act, req_rd, req_wt, req_cpu, req_dma;

            assign req_wo  = wo_req_valid_i[S4_CH]   && (wo_bank[S4_CH]   == BANK_ID);
            assign req_act = act_req_valid_i         && (act_bank         == BANK_ID);
            assign req_rd  = rd_req_valid_i[S4_CH]   && (rd_bank[S4_CH]   == BANK_ID);
            assign req_wt  = wt_req_valid_i[WT_CH]   && (wt_bank[WT_CH]   == BANK_ID);
            assign req_cpu = cpu_req_valid_i         && (cpu_bank         == BANK_ID);
            assign req_dma = dma_req_valid_i[DMA_CH] && (dma_bank[DMA_CH] == BANK_ID);

            // 6-Input Fixed-Priority Arbiter & 3-to-1 Write Data Mux
            always_comb begin
                gnt_wo[b]    = 1'b0;
                gnt_act[b]   = 1'b0;
                gnt_rd[b]    = 1'b0;
                gnt_wt[b]    = 1'b0;
                gnt_cpu[b]   = 1'b0;
                gnt_dma[b]   = 1'b0;

                b_req_o[b]   = 1'b0;
                b_write_o[b] = 1'b0;
                b_addr_o[b]  = '0;
                b_wdata_o[b] = '0;
                b_strb_o[b]  = '0;

                if (req_wo) begin
                    gnt_wo[b]    = 1'b1;
                    b_req_o[b]   = 1'b1;
                    b_write_o[b] = 1'b1;
                    b_addr_o[b]  = wo_row[S4_CH];
                    b_wdata_o[b] = wo_req_wdata_i[S4_CH];
                    b_strb_o[b]  = wo_req_strb_i[S4_CH];
                end else if (req_act) begin
                    gnt_act[b]   = 1'b1;
                    b_req_o[b]   = 1'b1;
                    b_addr_o[b]  = act_row;
                end else if (req_rd) begin
                    gnt_rd[b]    = 1'b1;
                    b_req_o[b]   = 1'b1;
                    b_addr_o[b]  = rd_row[S4_CH];
                end else if (req_wt) begin
                    gnt_wt[b]    = 1'b1;
                    b_req_o[b]   = 1'b1;
                    b_addr_o[b]  = wt_row[WT_CH];
                end else if (req_cpu) begin
                    gnt_cpu[b]   = 1'b1;
                    b_req_o[b]   = 1'b1;
                    b_write_o[b] = cpu_req_write_i;
                    b_addr_o[b]  = cpu_row;
                    b_wdata_o[b] = cpu_req_wdata_i;
                    b_strb_o[b]  = cpu_req_strb_i;
                end else if (req_dma) begin
                    gnt_dma[b]   = 1'b1;
                    b_req_o[b]   = 1'b1;
                    b_write_o[b] = dma_req_write_i[DMA_CH];
                    b_addr_o[b]  = dma_row[DMA_CH];
                    b_wdata_o[b] = dma_req_wdata_i[DMA_CH];
                    b_strb_o[b]  = dma_req_strb_i[DMA_CH];
                end
            end

            // 1-Cycle Pipelined Read Response Tracker (wo excluded)
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    rd_vld_q[b] <= 1'b0;
                    rd_src_q[b] <= SRC_ACT;
                end else begin
                    rd_vld_q[b] <= 1'b0;
                    if (gnt_act[b]) begin
                        rd_vld_q[b] <= 1'b1;
                        rd_src_q[b] <= SRC_ACT;
                    end else if (gnt_rd[b]) begin
                        rd_vld_q[b] <= 1'b1;
                        rd_src_q[b] <= SRC_RD;
                    end else if (gnt_wt[b]) begin
                        rd_vld_q[b] <= 1'b1;
                        rd_src_q[b] <= SRC_WT;
                    end else if (gnt_cpu[b] && !cpu_req_write_i) begin
                        rd_vld_q[b] <= 1'b1;
                        rd_src_q[b] <= SRC_CPU;
                    end else if (gnt_dma[b] && !dma_req_write_i[DMA_CH]) begin
                        rd_vld_q[b] <= 1'b1;
                        rd_src_q[b] <= SRC_DMA;
                    end
                end
            end
        end
    endgenerate

    // =========================================================================
    // 3. MASTER GRANT (READY) AGGREGATION
    // =========================================================================
    assign act_req_ready_o = |gnt_act;
    assign cpu_req_ready_o = |gnt_cpu;

    for (genvar k = 0; k < 16; k++) begin : GEN_WT_READY
        assign wt_req_ready_o[k] = gnt_wt[k] | gnt_wt[16 + k];
    end

    for (genvar i = 0; i < 4; i++) begin : GEN_S4_READY
        assign rd_req_ready_o[i] = gnt_rd[i]      | gnt_rd[i + 4]
                                 | gnt_rd[i + 8]  | gnt_rd[i + 12]
                                 | gnt_rd[i + 16] | gnt_rd[i + 20]
                                 | gnt_rd[i + 24] | gnt_rd[i + 28];
        assign wo_req_ready_o[i] = gnt_wo[i]      | gnt_wo[i + 4]
                                 | gnt_wo[i + 8]  | gnt_wo[i + 12]
                                 | gnt_wo[i + 16] | gnt_wo[i + 20]
                                 | gnt_wo[i + 24] | gnt_wo[i + 28];
    end

    for (genvar c = 0; c < 8; c++) begin : GEN_DMA_READY
        assign dma_req_ready_o[c] = gnt_dma[c]      | gnt_dma[c + 8]
                                  | gnt_dma[c + 16] | gnt_dma[c + 24];
    end

    // =========================================================================
    // 4. SPARSE READ RESPONSE ROUTING (STRICT 1-HOT MUXES)
    // =========================================================================
    // 4a. Weight[0..15]: 2-to-1 Mux per lane (Bank k vs Bank k+16)
    for (genvar k = 0; k < 16; k++) begin : GEN_WT_RSP
        logic hit_a, hit_b;
        assign hit_a = b_rvalid_i[k]    && rd_vld_q[k]    && (rd_src_q[k]    == SRC_WT);
        assign hit_b = b_rvalid_i[16+k] && rd_vld_q[16+k] && (rd_src_q[16+k] == SRC_WT);

        assign wt_rsp_valid_o[k] = hit_a | hit_b;
        assign wt_rsp_rdata_o[k] = hit_b ? b_rdata_i[16+k] : b_rdata_i[k];
    end

    // 4b. DMA[0..7]: 4-to-1 One-Hot Balanced AND-OR Mux (Banks c, c+8, c+16, c+24)
    for (genvar c = 0; c < 8; c++) begin : GEN_DMA_RSP
        logic [3:0] hit;
        for (genvar s = 0; s < 4; s++) begin : GEN_DMA_HIT
            localparam int unsigned IDX = c + (s * 8);
            assign hit[s] = b_rvalid_i[IDX] && rd_vld_q[IDX] && (rd_src_q[IDX] == SRC_DMA);
        end
        assign dma_rsp_valid_o[c] = |hit;
        always_comb begin
            dma_rsp_rdata_o[c] = '0;
            for (int s = 0; s < 4; s++) begin
                dma_rsp_rdata_o[c] |= {DATA_WIDTH{hit[s]}} & b_rdata_i[c + (s * 8)];
            end
        end
    end

    // 4c. Shared 256b Read[0..3]: 8-to-1 One-Hot Balanced AND-OR Mux (Banks i + 4*s)
    for (genvar i = 0; i < 4; i++) begin : GEN_RD_RSP
        logic [7:0] hit;
        for (genvar s = 0; s < 8; s++) begin : GEN_RD_HIT
            localparam int unsigned IDX = i + (s * 4);
            assign hit[s] = b_rvalid_i[IDX] && rd_vld_q[IDX] && (rd_src_q[IDX] == SRC_RD);
        end
        assign rd_rsp_valid_o[i] = |hit;
        always_comb begin
            rd_rsp_rdata_o[i] = '0;
            for (int s = 0; s < 8; s++) begin
                rd_rsp_rdata_o[i] |= {DATA_WIDTH{hit[s]}} & b_rdata_i[i + (s * 4)];
            end
        end
    end

    // 4d. Act & CPU: 32-to-1 One-Hot Balanced AND-OR Mux (Global: Banks 0..31)
    logic [NUM_BANKS-1:0] act_hit, cpu_hit;
    for (genvar b = 0; b < NUM_BANKS; b++) begin : GEN_GLOBAL_HIT
        assign act_hit[b] = b_rvalid_i[b] && rd_vld_q[b] && (rd_src_q[b] == SRC_ACT);
        assign cpu_hit[b] = b_rvalid_i[b] && rd_vld_q[b] && (rd_src_q[b] == SRC_CPU);
    end
    assign act_rsp_valid_o = |act_hit;
    assign cpu_rsp_valid_o = |cpu_hit;

    always_comb begin
        act_rsp_rdata_o = '0;
        cpu_rsp_rdata_o = '0;
        for (int b = 0; b < NUM_BANKS; b++) begin
            act_rsp_rdata_o |= {DATA_WIDTH{act_hit[b]}} & b_rdata_i[b];
            cpu_rsp_rdata_o |= {DATA_WIDTH{cpu_hit[b]}} & b_rdata_i[b];
        end
    end

endmodule
