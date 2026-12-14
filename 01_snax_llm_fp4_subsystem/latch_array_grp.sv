`timescale 1ns/1ps

// =============================================================================
// Module: latch_array_grp.sv
// Description: 1W2R Clock-Gated D-Latch Array with Per-Group Write Enable
//   - ICG_GROUP = 16 (default): splits each 32-bit Q16.16 lane into two
//     independent 16-bit clock-gated groups (Lower [15:0] & Upper [31:16])
//     for Split 16b+16b MSB Sign-Extension Gating (-43.8% latch clock toggles).
//   - Also gates `wdata_q` retiming FFs per-group in D-latch mode.
//   - Reuses `icg_cell`, `dlatch`, `dff`, `dff_no_rst` from `latch_array.sv`.
// =============================================================================
module latch_array_grp #(
    parameter int DEPTH        = 16,     // number of words (2^k)
    parameter int DW           = 512,    // word width in bits (16 lanes x 32b)
    parameter int ICG_GROUP    = 16,     // 16b per ICG -> 2 ICGs per 32b lane
    parameter bit USE_FF       = 1'b0,   // 0: D-latch (DHL), 1: D flip-flop (DFF)
    parameter bit FF_ASYNC_RST = 1'b1,
    localparam int AW          = $clog2(DEPTH),
    localparam int NUM_ICG     = (DW + ICG_GROUP - 1) / ICG_GROUP
) (
    input  logic                 clk,
    input  logic                 reset_n,

    input  logic [AW-1:0]        waddr,
    input  logic [DW-1:0]        wdata,
    input  logic [NUM_ICG-1:0]   wen_grp,  // Per-group write enable
    input  logic                 ren1,
    input  logic                 ren2,
    input  logic [AW-1:0]        raddr1,
    input  logic [AW-1:0]        raddr2,
    output logic [DW-1:0]        rdata1,
    output logic [DW-1:0]        rdata2
);

    logic [DEPTH-1:0][DW-1:0]      q_store;
    logic [DEPTH-1:0][NUM_ICG-1:0] en_col;
    logic [DEPTH-1:0][NUM_ICG-1:0] gclk_col;

`ifdef VERILATOR
  `ifdef LATCH_ARRAY_FF
    localparam bit USE_FF_EFF = 1'b1;
    localparam bit USE_MODEL  = 1'b0;
  `else
    localparam bit USE_FF_EFF = 1'b0;
    localparam bit USE_MODEL  = 1'b1;
  `endif
`else
    localparam bit USE_FF_EFF = USE_FF;
    localparam bit USE_MODEL  = 1'b0;
`endif

    generate
`ifdef FPGA
        for (genvar g = 0; g < NUM_ICG; g++) begin : gen_fpga_grp
            localparam int LO = g * ICG_GROUP;
            localparam int HI = ((LO + ICG_GROUP) <= DW) ? (LO + ICG_GROUP) : DW;
            localparam int W  = HI - LO;

            (* ram_style = "distributed" *) logic [W-1:0] mem_grp [0:DEPTH-1];

            always_ff @(posedge clk) begin
                if (wen_grp[g]) begin
                    mem_grp[waddr] <= wdata[LO +: W];
                end
            end

            assign rdata1[LO +: W] = ren1 ? mem_grp[raddr1] : '0;
            assign rdata2[LO +: W] = ren2 ? mem_grp[raddr2] : '0;
        end
`else
        if (USE_MODEL) begin : gen_model_storage
            always_ff @(posedge clk or negedge reset_n) begin
                if (!reset_n) begin
                    for (int i = 0; i < DEPTH; i++) q_store[i] <= '0;
                end else begin
                    for (int g = 0; g < NUM_ICG; g++) begin
                        if (wen_grp[g]) begin
                            for (int j = 0; j < ICG_GROUP; j++) begin
                                if ((g*ICG_GROUP + j) < DW) begin
                                    q_store[waddr][g*ICG_GROUP + j] <= wdata[g*ICG_GROUP + j];
                                end
                            end
                        end
                    end
                end
            end

        end else if (USE_FF_EFF) begin : gen_ff_storage
            for (genvar i = 0; i < DEPTH; i++) begin : col_gen
                for (genvar g = 0; g < NUM_ICG; g++) begin : icg_gen
                    assign en_col[i][g] = wen_grp[g] & (waddr == AW'(i));

                    icg_cell u_icg_cell (
                        .clk  (clk),
                        .en   (en_col[i][g]),
                        .gclk (gclk_col[i][g])
                    );

                    for (genvar j = 0; j < ICG_GROUP; j++) begin : row_gen
                        if ((g*ICG_GROUP + j) < DW) begin : bit_gen
                            if (FF_ASYNC_RST) begin : gen_rst_dff
                                dff u_dff (
                                    .clk   (gclk_col[i][g]),
                                    .rst_n (reset_n),
                                    .d     (wdata[g*ICG_GROUP + j]),
                                    .q     (q_store[i][g*ICG_GROUP + j])
                                );
                            end else begin : gen_compact_dff
                                dff_no_rst u_dff (
                                    .clk (gclk_col[i][g]),
                                    .d   (wdata[g*ICG_GROUP + j]),
                                    .q   (q_store[i][g*ICG_GROUP + j])
                                );
                            end
                        end
                    end
                end
            end

        end else begin : gen_latch_storage
            logic [DW-1:0] wdata_q;
            always_ff @(posedge clk or negedge reset_n) begin
                if (!reset_n) begin
                    wdata_q <= '0;
                end else begin
                    for (int g = 0; g < NUM_ICG; g++) begin
                        if (wen_grp[g]) begin
                            for (int j = 0; j < ICG_GROUP; j++) begin
                                if ((g*ICG_GROUP + j) < DW) begin
                                    wdata_q[g*ICG_GROUP + j] <= wdata[g*ICG_GROUP + j];
                                end
                            end
                        end
                    end
                end
            end

            for (genvar i = 0; i < DEPTH; i++) begin : col_gen
                for (genvar g = 0; g < NUM_ICG; g++) begin : icg_gen
                    assign en_col[i][g] = (~reset_n) | (wen_grp[g] & (waddr == AW'(i)));

                    icg_cell u_icg_cell (
                        .clk  (clk),
                        .en   (en_col[i][g]),
                        .gclk (gclk_col[i][g])
                    );

                    for (genvar j = 0; j < ICG_GROUP; j++) begin : row_gen
                        if ((g*ICG_GROUP + j) < DW) begin : bit_gen
                            dlatch u_dlatch (
                                .clk (gclk_col[i][g]),
                                .d   (wdata_q[g*ICG_GROUP + j]),
                                .q   (q_store[i][g*ICG_GROUP + j])
                            );
                        end
                    end
                end
            end
        end
`endif
    endgenerate

`ifndef FPGA
    wire [AW-1:0] raddr1_eff = ren1 ? raddr1 : '0;
    wire [AW-1:0] raddr2_eff = ren2 ? raddr2 : '0;
    assign rdata1 = ren1 ? q_store[raddr1_eff] : '0;
    assign rdata2 = ren2 ? q_store[raddr2_eff] : '0;
`endif

endmodule
