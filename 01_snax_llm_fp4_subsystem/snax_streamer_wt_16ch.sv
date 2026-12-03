// =============================================================================
// Module: snax_streamer_wt_16ch.sv (Refactored)
// Description: 16-Channel Parallel Weight/Key/Value Read Streamer
//   - Unified Producer (Fetch AGU) / Consumer (Replay Barrier) architecture:
//       * Decode  (cfg_repeat_tokens == 1): 100% 1-vector/cycle zero-bubble
//       * Prefill (cfg_repeat_tokens >  1): FIFO-head replay + auto-prefetch
//   - Partial-Grant Safe: `lane_issued_q[15:0]` prevents phantom reads/desync
//     whenever any bank is won by higher-priority masters (wo/act/rd).
//   - Zero-Adder Bank-Paired Address Fanout:
//       addr[w] = { 13'd0, f_addr_q[18:8], w[3:0], 4'd0 }
//       (addr[18] selects Cluster A/B for 0-overhead Ping-Pong)
// =============================================================================
`timescale 1ns/1ps

module snax_streamer_wt_16ch #(
    parameter int unsigned DATA_WIDTH = 72,
    parameter int unsigned ADDR_WIDTH = 32,
    parameter int unsigned NUM_LANES  = 16,
    parameter int unsigned SKID_DEPTH = 3     // 3 = minimum for 100% 1-cyc throughput w/o comb path
)(
    input  logic                                  clk,
    input  logic                                  rst_n,

    // -------------------------------------------------------------------------
    // 1. CSR Control & 3D AGU Configuration
    // -------------------------------------------------------------------------
    input  logic                                  csr_start_i,
    output logic                                  busy_o,
    output logic                                  done_irq_o,

    input  logic [ADDR_WIDTH-1:0]                 cfg_base_addr_i,     // 16-bank aligned (addr[7:0] == 0)
    input  logic [31:0]                           cfg_repeat_tokens_i, // Replay count (1 = Decode, >1 = Prefill)
    input  logic [31:0]                           cfg_k_blocks_i,      // K packets per tile (K_TILE / 16)
    input  logic [31:0]                           cfg_k_stride_i,      // Stride to next K packet (e.g., 0x100)
    input  logic [31:0]                           cfg_num_tiles_i,     // Number of N-tiles
    input  logic [31:0]                           cfg_tile_step_i,     // Stride to next N-tile

    // -------------------------------------------------------------------------
    // 2. TCDM Interconnect Read-Only Ports (Bank-Paired: Lane w -> {w, w+16})
    // -------------------------------------------------------------------------
    output logic [NUM_LANES-1:0]                  m_tcdm_req_valid_o,
    output logic [NUM_LANES-1:0][ADDR_WIDTH-1:0]  m_tcdm_req_addr_o,
    input  logic [NUM_LANES-1:0]                  m_tcdm_req_ready_i,
    input  logic [NUM_LANES-1:0][DATA_WIDTH-1:0]  m_tcdm_rsp_rdata_i,
    input  logic [NUM_LANES-1:0]                  m_tcdm_rsp_valid_i,

    // -------------------------------------------------------------------------
    // 3. Accelerator Core Interface (Lock-Step 16-Lane Barrier)
    // -------------------------------------------------------------------------
    output logic [NUM_LANES-1:0][DATA_WIDTH-1:0]  wt_stream_data_o,
    output logic [NUM_LANES-1:0]                  wt_stream_valid_o,
    input  logic [NUM_LANES-1:0]                  wt_stream_ready_i
);

    localparam int unsigned TCDM_AW = 19; // 288 KB (2x16 banks x 1024 rows x 16B slot)
    localparam int unsigned CNT_W   = 16;
    localparam int unsigned LVL_W   = $clog2(SKID_DEPTH + 1); // 2 bits for DEPTH=3

    // =========================================================================
    // 1. STATE & INTERNAL DESCRIPTORS (COMPACT WIDTHS)
    // =========================================================================
    typedef enum logic [1:0] { IDLE, FETCH, DRAIN } state_t;
    state_t state_q;

    // Latched job descriptors
    logic [CNT_W-1:0]   repeat_q, k_blocks_q, num_tiles_q;
    logic [TCDM_AW-1:0] k_stride_q, tile_step_q;

    // Producer (Fetch AGU)
    logic [CNT_W-1:0]     f_kb_q, f_tile_q;
    logic [TCDM_AW-1:0]   f_addr_q;
    logic [NUM_LANES-1:0] lane_issued_q;
    logic [LVL_W-1:0]     inflight_q [0:NUM_LANES-1];

    // Consumer (Replay Counter)
    logic [CNT_W-1:0]     rep_cnt_q;

    // Skid Buffer signals
    logic [NUM_LANES-1:0]  skid_valid;
    logic [DATA_WIDTH-1:0] skid_data_out [0:NUM_LANES-1];
    logic [LVL_W-1:0]      skid_level    [0:NUM_LANES-1];

    // =========================================================================
    // 2. PRODUCER: PARTIAL-GRANT-SAFE 16-LANE ISSUE & CREDIT CHECK
    // =========================================================================
    logic [NUM_LANES-1:0] lane_credit_ok;
    logic [NUM_LANES-1:0] lane_fire;
    logic [NUM_LANES-1:0] lane_inflight_nz;

    generate
        for (genvar w = 0; w < NUM_LANES; w++) begin : GEN_TCDM_REQS
            localparam logic [3:0] LANE_ID = 4'(w);

            assign lane_credit_ok[w]    = ({1'b0, skid_level[w]} + {1'b0, inflight_q[w]})
                                          < (LVL_W+1)'(SKID_DEPTH);
            assign lane_inflight_nz[w]  = (inflight_q[w] != '0);

            // Issue each unissued lane independently once its own credit is available
            assign m_tcdm_req_valid_o[w] = (state_q == FETCH) && !lane_issued_q[w] && lane_credit_ok[w];
            assign lane_fire[w]          = m_tcdm_req_valid_o[w] && m_tcdm_req_ready_i[w];

            // Zero-adder address fanout: Cluster[18], Row[17:8], Bank[7:4]=w, Offset[3:0]=0
            assign m_tcdm_req_addr_o[w]  = { {(ADDR_WIDTH-TCDM_AW){1'b0}},
                                             f_addr_q[TCDM_AW-1:8],
                                             LANE_ID,
                                             4'd0 };
        end
    endgenerate

    wire beat_all_issued = &(lane_issued_q | lane_fire);
    wire f_kb_last       = (f_kb_q   == k_blocks_q  - CNT_W'(1));
    wire f_tile_last     = (f_tile_q == num_tiles_q - CNT_W'(1));

    // =========================================================================
    // 3. CONSUMER: 16-LANE BARRIER & REPLAY CONTROL
    // =========================================================================
    wire all_lanes_valid = &skid_valid;
    wire all_core_ready  = &wt_stream_ready_i;
    wire core_fire       = all_lanes_valid && all_core_ready;
    wire rep_last        = (rep_cnt_q == repeat_q - CNT_W'(1));
    wire core_pop_last   = core_fire && rep_last;

    wire all_drained     = !(|skid_valid) && !(|lane_inflight_nz);
    assign done_irq_o    = (state_q == DRAIN) && all_drained;
    assign busy_o        = (state_q != IDLE);

    // =========================================================================
    // 4. SEQUENTIAL CONTROL (PRODUCER + CONSUMER + PER-LANE INFLIGHT)
    // =========================================================================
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
            // Per-lane inflight tracking (exact: increments ONLY on that lane's fire)
            for (int l = 0; l < NUM_LANES; l++) begin
                inflight_q[l] <= inflight_q[l]
                               + (lane_fire[l]          ? LVL_W'(1) : '0)
                               - (m_tcdm_rsp_valid_i[l] ? LVL_W'(1) : '0);
            end

            // Consumer replay counter
            if (state_q == IDLE) begin
                rep_cnt_q <= '0;
            end else if (core_fire) begin
                rep_cnt_q <= rep_last ? '0 : (rep_cnt_q + CNT_W'(1));
            end

            // Producer FSM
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
                        // Latch whichever lanes succeeded this cycle; retry only the rest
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

    // =========================================================================
    // 5. 16x SKID BUFFERS (DEPTH = 3) & BARRIER OUTPUT
    // =========================================================================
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
