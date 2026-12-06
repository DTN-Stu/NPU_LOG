// =============================================================================
// Module: log8llm_stream_act.sv
// Description: 3D Activation / Query / P_tile Broadcast Read Streamer (1x72b)
//   - 3D Nested Loop AGU (Tokens -> K-Blocks -> N-Tiles / P_tile 4x Replay)
//   - Shared `skid_buffer` (DEPTH = 3 -> 100% 1-word/cycle steady state)
//   - Read-Only TCDM port matching `tcdm_interconnect_llm`
// =============================================================================
`timescale 1ns/1ps

module log8llm_stream_act #(
    parameter int unsigned DATA_WIDTH = 72,
    parameter int unsigned ADDR_WIDTH = 32,
    parameter int unsigned SKID_DEPTH = 3
)(
    input  logic                  clk,
    input  logic                  rst_n,

    input  logic                  csr_start_i,
    output logic                  busy_o,
    output logic                  done_irq_o,

    input  logic [ADDR_WIDTH-1:0] cfg_base_addr_i,
    input  logic [31:0]           cfg_tokens_i,
    input  logic [31:0]           cfg_token_stride_i,
    input  logic [31:0]           cfg_k_blocks_i,
    input  logic [31:0]           cfg_k_stride_i,
    input  logic [31:0]           cfg_num_tiles_i,

    output logic                  m_tcdm_req_valid_o,
    output logic [ADDR_WIDTH-1:0] m_tcdm_req_addr_o,
    input  logic                  m_tcdm_req_ready_i,
    input  logic [DATA_WIDTH-1:0] m_tcdm_rsp_rdata_i,
    input  logic                  m_tcdm_rsp_valid_i,

    output logic [DATA_WIDTH-1:0] act_stream_data_o,
    output logic                  act_stream_valid_o,
    input  logic                  act_stream_ready_i
);

    localparam int unsigned TCDM_AW = 19;
    localparam int unsigned CNT_W   = 16;
    localparam int unsigned LVL_W   = $clog2(SKID_DEPTH + 1);

    typedef enum logic [1:0] { IDLE, STREAM, DRAIN } state_t;
    state_t state_q;

    logic [TCDM_AW-1:0] base_addr_q, token_stride_q, k_stride_q;
    logic [CNT_W-1:0]   tokens_q, k_blocks_q, num_tiles_q;

    logic [CNT_W-1:0]   tok_cnt_q, k_cnt_q, tile_cnt_q;
    logic [TCDM_AW-1:0] curr_addr_q, k_base_addr_q;
    logic [LVL_W-1:0]   inflight_q;

    logic                  skid_valid;
    logic [DATA_WIDTH-1:0] skid_data_out;
    logic [LVL_W-1:0]      skid_level;

    wire credit_ok = ({1'b0, skid_level} + {1'b0, inflight_q}) < (LVL_W+1)'(SKID_DEPTH);

    assign m_tcdm_req_valid_o = (state_q == STREAM) && credit_ok;
    assign m_tcdm_req_addr_o  = { {(ADDR_WIDTH-TCDM_AW){1'b0}}, curr_addr_q };

    wire tcdm_fire   = m_tcdm_req_valid_o && m_tcdm_req_ready_i;
    wire core_fire   = act_stream_valid_o && act_stream_ready_i;

    wire tok_last    = (tok_cnt_q  == tokens_q    - CNT_W'(1));
    wire k_last      = (k_cnt_q    == k_blocks_q  - CNT_W'(1));
    wire tile_last   = (tile_cnt_q == num_tiles_q - CNT_W'(1));
    wire all_drained = !skid_valid && (inflight_q == '0);

    assign done_irq_o = (state_q == DRAIN) && all_drained;
    assign busy_o     = (state_q != IDLE);

    wire [CNT_W-1:0] tokens_eff    = (cfg_tokens_i[CNT_W-1:0]    == '0) ? CNT_W'(1) : cfg_tokens_i[CNT_W-1:0];
    wire [CNT_W-1:0] k_blocks_eff  = (cfg_k_blocks_i[CNT_W-1:0]  == '0) ? CNT_W'(1) : cfg_k_blocks_i[CNT_W-1:0];
    wire [CNT_W-1:0] num_tiles_eff = (cfg_num_tiles_i[CNT_W-1:0] == '0) ? CNT_W'(1) : cfg_num_tiles_i[CNT_W-1:0];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q        <= IDLE;
            base_addr_q    <= '0;
            token_stride_q <= '0;
            k_stride_q     <= '0;
            tokens_q       <= CNT_W'(1);
            k_blocks_q     <= CNT_W'(1);
            num_tiles_q    <= CNT_W'(1);
            tok_cnt_q      <= '0;
            k_cnt_q        <= '0;
            tile_cnt_q     <= '0;
            curr_addr_q    <= '0;
            k_base_addr_q  <= '0;
            inflight_q     <= '0;
        end else begin
            inflight_q <= inflight_q
                        + (tcdm_fire          ? LVL_W'(1) : '0)
                        - (m_tcdm_rsp_valid_i ? LVL_W'(1) : '0);

            case (state_q)
                IDLE: begin
                    if (csr_start_i) begin
                        state_q        <= STREAM;
                        base_addr_q    <= cfg_base_addr_i[TCDM_AW-1:0];
                        token_stride_q <= cfg_token_stride_i[TCDM_AW-1:0];
                        k_stride_q     <= cfg_k_stride_i[TCDM_AW-1:0];
                        tokens_q       <= tokens_eff;
                        k_blocks_q     <= k_blocks_eff;
                        num_tiles_q    <= num_tiles_eff;
                        tok_cnt_q      <= '0;
                        k_cnt_q        <= '0;
                        tile_cnt_q     <= '0;
                        curr_addr_q    <= cfg_base_addr_i[TCDM_AW-1:0];
                        k_base_addr_q  <= cfg_base_addr_i[TCDM_AW-1:0];
                    end
                end

                STREAM: begin
                    if (tcdm_fire) begin
                        if (!tok_last) begin
                            tok_cnt_q   <= tok_cnt_q + CNT_W'(1);
                            curr_addr_q <= curr_addr_q + token_stride_q;
                        end else begin
                            tok_cnt_q <= '0;
                            if (!k_last) begin
                                k_cnt_q       <= k_cnt_q + CNT_W'(1);
                                k_base_addr_q <= k_base_addr_q + k_stride_q;
                                curr_addr_q   <= k_base_addr_q + k_stride_q;
                            end else begin
                                k_cnt_q <= '0;
                                if (!tile_last) begin
                                    tile_cnt_q    <= tile_cnt_q + CNT_W'(1);
                                    k_base_addr_q <= base_addr_q;
                                    curr_addr_q   <= base_addr_q;
                                end else begin
                                    state_q <= DRAIN;
                                end
                            end
                        end
                    end
                end

                DRAIN: begin
                    if (all_drained) begin
                        state_q <= IDLE;
                    end
                end

                default: state_q <= IDLE;
            endcase
        end
    end

    skid_buffer #(
        .DATA_WIDTH (DATA_WIDTH),
        .DEPTH      (SKID_DEPTH)
    ) u_skid_buffer (
        .clk      (clk),
        .rst_n    (rst_n),
        .push     (m_tcdm_rsp_valid_i),
        .data_in  (m_tcdm_rsp_rdata_i),
        .pop      (core_fire),
        .data_out (skid_data_out),
        .ready    (),
        .valid    (skid_valid),
        .level    (skid_level)
    );

    assign act_stream_data_o  = skid_data_out;
    assign act_stream_valid_o = skid_valid;

endmodule
