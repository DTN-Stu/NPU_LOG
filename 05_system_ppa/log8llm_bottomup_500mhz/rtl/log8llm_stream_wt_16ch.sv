// =============================================================================
// Module: log8llm_stream_wt_16ch.sv
// Description: 16-Channel Parallel Weight/Key/Value Read Streamer for Log8LLM
//   - Unified Producer (Fetch AGU) / Consumer (Replay Barrier)
//   - Partial-Grant Safe (`lane_issued_q[15:0]` + per-lane inflight)
//   - SKID_DEPTH = 3 (100% 1-vector/cycle zero-bubble throughput)
//   - Zero-adder Bank-Paired address fanout: {13'd0, f_addr_q[18:8], w[3:0], 4'd0}
// =============================================================================
`timescale 1ns/1ps

module log8llm_stream_wt_16ch #(
    parameter int unsigned DATA_WIDTH = 72,
    parameter int unsigned ADDR_WIDTH = 32,
    parameter int unsigned NUM_LANES  = 16,
    parameter int unsigned SKID_DEPTH = 3
)(
    input  logic                                  clk,
    input  logic                                  rst_n,

    input  logic                                  csr_start_i,
    output logic                                  busy_o,
    output logic                                  done_irq_o,

    input  logic [ADDR_WIDTH-1:0]                 cfg_base_addr_i,
    input  logic [31:0]                           cfg_repeat_tokens_i,
    input  logic [31:0]                           cfg_k_blocks_i,
    input  logic [31:0]                           cfg_k_stride_i,
    input  logic [31:0]                           cfg_num_tiles_i,
    input  logic [31:0]                           cfg_tile_step_i,

    output logic [NUM_LANES-1:0]                  m_tcdm_req_valid_o,
    output logic [NUM_LANES-1:0][ADDR_WIDTH-1:0]  m_tcdm_req_addr_o,
    input  logic [NUM_LANES-1:0]                  m_tcdm_req_ready_i,
    input  logic [NUM_LANES-1:0][DATA_WIDTH-1:0]  m_tcdm_rsp_rdata_i,
    input  logic [NUM_LANES-1:0]                  m_tcdm_rsp_valid_i,

    output logic [NUM_LANES-1:0][DATA_WIDTH-1:0]  wt_stream_data_o,
    output logic [NUM_LANES-1:0]                  wt_stream_valid_o,
    input  logic [NUM_LANES-1:0]                  wt_stream_ready_i
);

    localparam int unsigned TCDM_AW = 19;
    localparam int unsigned CNT_W   = 16;
    localparam int unsigned LVL_W   = $clog2(SKID_DEPTH + 1);

    typedef enum logic [1:0] { IDLE, FETCH, DRAIN } state_t;
    state_t state_q;

    logic [CNT_W-1:0]     repeat_q, k_blocks_q, num_tiles_q;
    logic [TCDM_AW-1:0]   k_stride_q, tile_step_q;

    logic [CNT_W-1:0]     f_kb_q, f_tile_q;
    logic [TCDM_AW-1:0]   f_addr_q;
    logic [NUM_LANES-1:0] lane_issued_q;
    logic [LVL_W-1:0]     inflight_q [0:NUM_LANES-1];

    logic [CNT_W-1:0]     rep_cnt_q;

    logic [NUM_LANES-1:0]  skid_valid;
    logic [DATA_WIDTH-1:0] skid_data_out [0:NUM_LANES-1];
    logic [LVL_W-1:0]      skid_level    [0:NUM_LANES-1];

    logic [NUM_LANES-1:0] lane_credit_ok;
    logic [NUM_LANES-1:0] lane_fire;
    logic [NUM_LANES-1:0] lane_inflight_nz;

    generate
        for (genvar w = 0; w < NUM_LANES; w++) begin : GEN_TCDM_REQS
            localparam logic [3:0] LANE_ID = w[3:0];

            assign lane_credit_ok[w]    = ({1'b0, skid_level[w]} + {1'b0, inflight_q[w]})
                                          < (LVL_W+1)'(SKID_DEPTH);
            assign lane_inflight_nz[w]  = (inflight_q[w] != '0);

            assign m_tcdm_req_valid_o[w] = (state_q == FETCH) && !lane_issued_q[w] && lane_credit_ok[w];
            assign lane_fire[w]          = m_tcdm_req_valid_o[w] && m_tcdm_req_ready_i[w];

            assign m_tcdm_req_addr_o[w]  = { {(ADDR_WIDTH-TCDM_AW){1'b0}},
                                             f_addr_q[TCDM_AW-1:8],
                                             LANE_ID,
                                             4'd0 };
        end
    endgenerate

    wire beat_all_issued = &(lane_issued_q | lane_fire);
    wire f_kb_last       = (f_kb_q   == k_blocks_q  - CNT_W'(1));
    wire f_tile_last     = (f_tile_q == num_tiles_q - CNT_W'(1));

    wire all_lanes_valid = &skid_valid;
    wire all_core_ready  = &wt_stream_ready_i;
    wire core_fire       = all_lanes_valid && all_core_ready;
    wire rep_last        = (rep_cnt_q == repeat_q - CNT_W'(1));
    wire core_pop_last   = core_fire && rep_last;

    wire all_drained     = !(|skid_valid) && !(|lane_inflight_nz);
    assign done_irq_o    = (state_q == DRAIN) && all_drained;
    assign busy_o        = (state_q != IDLE);

    wire [CNT_W-1:0] repeat_eff    = (cfg_repeat_tokens_i[CNT_W-1:0] == '0) ? CNT_W'(1) : cfg_repeat_tokens_i[CNT_W-1:0];
    wire [CNT_W-1:0] k_blocks_eff  = (cfg_k_blocks_i[CNT_W-1:0]      == '0) ? CNT_W'(1) : cfg_k_blocks_i[CNT_W-1:0];
    wire [CNT_W-1:0] num_tiles_eff = (cfg_num_tiles_i[CNT_W-1:0]     == '0) ? CNT_W'(1) : cfg_num_tiles_i[CNT_W-1:0];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q       <= IDLE;
            repeat_q      <= CNT_W'(1);
            k_blocks_q    <= CNT_W'(1);
            num_tiles_q   <= CNT_W'(1);
            k_stride_q    <= '0;
            tile_step_q   <= '0;
            f_kb_q        <= '0;
            f_tile_q      <= '0;
            f_addr_q      <= '0;
            lane_issued_q <= '0;
            rep_cnt_q     <= '0;
            for (int l = 0; l < NUM_LANES; l++) inflight_q[l] <= '0;
        end else begin
            for (int l = 0; l < NUM_LANES; l++) begin
                inflight_q[l] <= inflight_q[l]
                               + (lane_fire[l]          ? LVL_W'(1) : '0)
                               - (m_tcdm_rsp_valid_i[l] ? LVL_W'(1) : '0);
            end

            if (state_q == IDLE) begin
                rep_cnt_q <= '0;
            end else if (core_fire) begin
                rep_cnt_q <= rep_last ? '0 : (rep_cnt_q + CNT_W'(1));
            end

            case (state_q)
                IDLE: begin
                    if (csr_start_i) begin
                        state_q       <= FETCH;
                        repeat_q      <= repeat_eff;
                        k_blocks_q    <= k_blocks_eff;
                        num_tiles_q   <= num_tiles_eff;
                        k_stride_q    <= cfg_k_stride_i[TCDM_AW-1:0];
                        tile_step_q   <= cfg_tile_step_i[TCDM_AW-1:0];
                        f_kb_q        <= '0;
                        f_tile_q      <= '0;
                        f_addr_q      <= cfg_base_addr_i[TCDM_AW-1:0];
                        lane_issued_q <= '0;
                    end
                end

                FETCH: begin
                    if (beat_all_issued) begin
                        lane_issued_q <= '0;
                        if (!f_kb_last) begin
                            f_kb_q   <= f_kb_q + CNT_W'(1);
                            f_addr_q <= f_addr_q + k_stride_q;
                        end else begin
                            f_kb_q <= '0;
                            if (!f_tile_last) begin
                                f_tile_q <= f_tile_q + CNT_W'(1);
                                f_addr_q <= f_addr_q + tile_step_q;
                            end else begin
                                state_q <= DRAIN;
                            end
                        end
                    end else begin
                        lane_issued_q <= lane_issued_q | lane_fire;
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

    generate
        for (genvar w = 0; w < NUM_LANES; w++) begin : GEN_SKID_BUFFERS
            skid_buffer #(
                .DATA_WIDTH (DATA_WIDTH),
                .DEPTH      (SKID_DEPTH)
            ) u_skid_buffer (
                .clk      (clk),
                .rst_n    (rst_n),
                .push     (m_tcdm_rsp_valid_i[w]),
                .data_in  (m_tcdm_rsp_rdata_i[w]),
                .pop      (core_pop_last),
                .data_out (skid_data_out[w]),
                .ready    (),
                .valid    (skid_valid[w]),
                .level    (skid_level[w])
            );

            assign wt_stream_data_o[w]  = skid_data_out[w];
            assign wt_stream_valid_o[w] = all_lanes_valid;
        end
    endgenerate

endmodule
