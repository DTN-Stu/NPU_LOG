// =============================================================================
// Synthesis/PnR wrapper: 32-bank TCDM mapped to ASAP7 1024x72 SRAM macros
// Matches the port list of multi_bank_tcdm_72b / sram_bank_72b exactly.
// Byte strobes are not supported by the ASAP7 macro: writes are full-word.
// =============================================================================
`timescale 1ns/1ps

module sram_bank_72b #(
    parameter int unsigned DATA_WIDTH  = 72,
    parameter int unsigned STRB_WIDTH  = 9,
    parameter int unsigned BANK_DEPTH  = 1024,
    localparam int unsigned BANK_ADDR_W = $clog2(BANK_DEPTH)
)(
    input  logic                   clk,
    input  logic                   rst_n,

    input  logic                   req_i,
    input  logic                   write_i,
    input  logic [BANK_ADDR_W-1:0] addr_i,
    input  logic [DATA_WIDTH-1:0]  wdata_i,
    input  logic [STRB_WIDTH-1:0]  strb_i,

    output logic [DATA_WIDTH-1:0]  rdata_o,
    output logic                   rvalid_o
);

    srambank_256x4x72_6t122 u_mem (
        .clk      (clk),
        .ADDRESS  (addr_i[BANK_ADDR_W-1:0]),
        .wd       (wdata_i[DATA_WIDTH-1:0]),
        .banksel  (req_i),
        .read     (req_i & ~write_i),
        .write    (req_i &  write_i),
        .dataout  (rdata_o)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) rvalid_o <= 1'b0;
        else        rvalid_o <= req_i & ~write_i;
    end

endmodule


module multi_bank_tcdm_72b #(
    parameter int unsigned NUM_BANKS   = 32,
    parameter int unsigned DATA_WIDTH  = 72,
    parameter int unsigned STRB_WIDTH  = 9,
    parameter int unsigned BANK_DEPTH  = 1024,
    localparam int unsigned BANK_ADDR_W = $clog2(BANK_DEPTH)
)(
    input  logic                                          clk,
    input  logic                                          rst_n,

    input  logic [NUM_BANKS-1:0]                          bank_req_i,
    input  logic [NUM_BANKS-1:0]                          bank_write_i,
    input  logic [NUM_BANKS-1:0][BANK_ADDR_W-1:0]         bank_addr_i,
    input  logic [NUM_BANKS-1:0][DATA_WIDTH-1:0]          bank_wdata_i,
    input  logic [NUM_BANKS-1:0][STRB_WIDTH-1:0]          bank_strb_i,

    output logic [NUM_BANKS-1:0][DATA_WIDTH-1:0]          bank_rdata_o,
    output logic [NUM_BANKS-1:0]                          bank_rvalid_o
);

    genvar b;
    generate
        for (b = 0; b < NUM_BANKS; b++) begin : GEN_BANKS
            sram_bank_72b #(
                .DATA_WIDTH (DATA_WIDTH),
                .STRB_WIDTH (STRB_WIDTH),
                .BANK_DEPTH (BANK_DEPTH)
            ) u_bank (
                .clk      (clk),
                .rst_n    (rst_n),
                .req_i    (bank_req_i[b]),
                .write_i  (bank_write_i[b]),
                .addr_i   (bank_addr_i[b]),
                .wdata_i  (bank_wdata_i[b]),
                .strb_i   (bank_strb_i[b]),
                .rdata_o  (bank_rdata_o[b]),
                .rvalid_o (bank_rvalid_o[b])
            );
        end
    endgenerate

endmodule
