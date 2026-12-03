// =============================================================================
// Module: snax_streamer_write_out.sv (Refactored - 4x72b Stride-4)
// Description: Unified 4-Channel Write-Out Streamer (Write-Only, Stride-4)
//   - Modes (cfg_mode_i):
//       * 2'd0 (MODE_FP4)    : 1x72b Log8-FP4 / P_tile linear (1 active ch = addr[5:4])
//       * 2'd1 (MODE_FP16)   : 4x72b parallel 256b FP16 / Raw O_32b (1 vector/cycle!)
//       * 2'd2 (MODE_V)      : 1x72b V-Transpose 2D batch write
//       * 2'd3 (MODE_FP4_4D) : 1x72b 4D nested-loop FP4 write
//   - Hardware savings vs old 1x72b version:
//       * 4x faster 256b writeback (eliminates 4-beat `word_cnt` serialization)
//       * FIFO_DEPTH reduced 16 -> 4 (-3,072 FFs!)
//       * 4 copy-pasted FSM states unified into 1 clean 4D AGU (~220 lines)
//       * Write-Only TCDM ports matching `tcdm_interconnect_llm`
// =============================================================================
`timescale 1ns/1ps

module snax_streamer_write_out #(
    parameter int unsigned DATA_WIDTH = 72,
    parameter int unsigned ADDR_WIDTH = 32,
    parameter int unsigned NUM_LANES  = 16,
    parameter int unsigned STRB_WIDTH = 9,
    parameter int unsigned FIFO_DEPTH = 4      // 4x256b is ample at 1-vector/cyc drain
)(
    input  logic                            clk,
    input  logic                            rst_n,

    // -------------------------------------------------------------------------
    // 1. CSR / Sequencer Control & 4D AGU Configuration
    // -------------------------------------------------------------------------
    input  logic                            csr_start_i,
    output logic                            busy_o,
    output logic                            done_irq_o,

    input  logic [1:0]                      cfg_mode_i,          // 0:FP4, 1:FP16/O32, 2:V, 3:FP4_4D
    input  logic [ADDR_WIDTH-1:0]           cfg_base_addr_i,     // 4-bank aligned for MODE_FP16
    input  logic [31:0]                     cfg_num_vectors_i,   // dim0 count
    input  logic [31:0]                     cfg_line_stride_i,   // dim0 stride (0x40 for 256b linear)
    input  logic [31:0]                     cfg_num_batches_i,   // dim1 count (V / 4D)
    input  logic [31:0]                     cfg_batch_stride_i,  // dim1 stride (V / 4D)
    input  logic [31:0]                     cfg_dim2_cnt_i,      // dim2 count (4D)
    input  logic [31:0]                     cfg_dim2_stride_i,   // dim2 stride (4D)
    input  logic [31:0]                     cfg_dim3_cnt_i,      // dim3 count (4D)
    input  logic [31:0]                     cfg_dim3_stride_i,   // dim3 stride (4D)
    input  logic                            cfg_wrap_en_i,
    input  logic [15:0]                     cfg_wrap_words_m1_i,

    // -------------------------------------------------------------------------
    // 2. Producer Interfaces (256b FP16/O_32b Bus & 72b FP4/P_tile Bus)
    // -------------------------------------------------------------------------
    input  logic [NUM_LANES*16-1:0]         core_out_fp16_data_i,
    input  logic                            core_out_fp16_valid_i,
    output logic                            core_out_fp16_ready_o,

    input  logic [DATA_WIDTH-1:0]           core_out_fp4_data_i,
    input  logic                            core_out_fp4_valid_i,
    output logic                            core_out_fp4_ready_o,

    output logic                            fifo_has_headroom_o,

    // -------------------------------------------------------------------------
    // 3. TCDM Interconnect Write-Only Ports (4x72b Stride-4: Port i -> b%4==i)
    // -------------------------------------------------------------------------
    output logic [3:0]                      m_tcdm_req_valid_o,
    output logic [3:0][ADDR_WIDTH-1:0]      m_tcdm_req_addr_o,
    output logic [3:0][DATA_WIDTH-1:0]      m_tcdm_req_wdata_o,
    output logic [3:0][STRB_WIDTH-1:0]      m_tcdm_req_strb_o,
    input  logic [3:0]                      m_tcdm_req_ready_i
);

    localparam logic [1:0]  MODE_FP4    = 2'd0;
    localparam logic [1:0]  MODE_FP16   = 2'd1;
    localparam logic [1:0]  MODE_V      = 2'd2;
    localparam logic [1:0]  MODE_FP4_4D = 2'd3;

    localparam int unsigned VEC_W   = NUM_LANES * 16; // 256 bits
    localparam int unsigned TCDM_AW = 19;             // 288 KB TCDM
    localparam int unsigned CNT_W   = 16;
    localparam int unsigned LVL_W   = $clog2(FIFO_DEPTH + 1);

    // =========================================================================
    // 1. STATE, DESCRIPTORS & UNIFIED 4D AGU REGISTERS
    // =========================================================================
    typedef enum logic { IDLE = 1'b0, RUN = 1'b1 } state_t;
    state_t state_q;

    logic               start_q;
    logic [1:0]         mode_q;
    logic [TCDM_AW-1:0] base_q, lstride_q, bstride_q, d2_stride_q, d3_stride_q;
    logic [CNT_W-1:0]   d0_max_q, d1_max_q, d2_max_q, d3_max_q;
    logic               wrap_en_q;
    logic [15:0]        wrap_words_m1_q;

    logic [CNT_W-1:0]   d0_cnt_q, d1_cnt_q, d2_cnt_q, d3_cnt_q;
    logic [TCDM_AW-1:0] wr_addr_q, d1_base_q, d2_base_q, d3_base_q;
    logic [15:0]        bank_word_cnt_q;
    logic [3:0]         lane_issued_q; // Partial-grant guard for 4-ch wide mode

    wire start_pulse = csr_start_i && !start_q;
    wire is_wide_256 = (mode_q == MODE_FP16);

    // =========================================================================
    // 2. INPUT VECTOR FIFO (DEPTH = 4, 256-bit)
    // =========================================================================
    logic             in_fifo_pop;
    wire              in_fifo_ready;
    wire              in_fifo_valid;
    wire [VEC_W-1:0]  in_fifo_rdata;
    wire [LVL_W-1:0]  in_fifo_level;

    wire              push_is_wide = (state_q == IDLE) ? (cfg_mode_i == MODE_FP16) : is_wide_256;
    wire              push_valid   = push_is_wide ? core_out_fp16_valid_i : core_out_fp4_valid_i;
    wire [VEC_W-1:0]  push_data    = push_is_wide ? core_out_fp16_data_i
                                                  : {{(VEC_W-DATA_WIDTH){1'b0}}, core_out_fp4_data_i};
    wire              push_en      = (state_q == RUN) && push_valid && in_fifo_ready;

    skid_buffer #(
        .DATA_WIDTH (VEC_W),
        .DEPTH      (FIFO_DEPTH)
    ) u_in_fifo (
        .clk      (clk),
        .rst_n    (rst_n),
        .push     (push_en),
        .data_in  (push_data),
        .pop      (in_fifo_pop),
        .data_out (in_fifo_rdata),
        .ready    (in_fifo_ready),
        .valid    (in_fifo_valid),
        .level    (in_fifo_level)
    );

    assign core_out_fp16_ready_o = (state_q == RUN) &&  is_wide_256 && in_fifo_ready;
    assign core_out_fp4_ready_o  = (state_q == RUN) && !is_wide_256 && in_fifo_ready;
    assign fifo_has_headroom_o   = (state_q == RUN) && (in_fifo_level <= LVL_W'(FIFO_DEPTH - 2));

    // =========================================================================
    // 3. 4-CHANNEL STRIDE-4 TCDM WRITE ISSUE
    //    - Wide 256b (FP16 / Raw O_32b): all 4 channels fire in 1 cycle
    //    - Narrow 72b (FP4 / V / P_tile): only channel `wr_addr_q[5:4]` fires
    // =========================================================================
    wire [1:0] active_ch = wr_addr_q[5:4]; // bank % 4
    logic [3:0] lane_fire;

    generate
        for (genvar ch = 0; ch < 4; ch++) begin : GEN_WO_CH
            localparam logic [1:0] CH_ID = 2'(ch);

            assign m_tcdm_req_valid_o[ch] = (state_q == RUN) && in_fifo_valid &&
                                            (is_wide_256 ? !lane_issued_q[ch]
                                                         : (active_ch == CH_ID));

            assign lane_fire[ch]          = m_tcdm_req_valid_o[ch] && m_tcdm_req_ready_i[ch];

            // Zero-adder 4-bank aligned fanout for wide 256b; exact addr for narrow 72b
            assign m_tcdm_req_addr_o[ch]  = is_wide_256
                                            ? { {(ADDR_WIDTH-TCDM_AW){1'b0}}, wr_addr_q[TCDM_AW-1:6], CH_ID, 4'd0 }
                                            : { {(ADDR_WIDTH-TCDM_AW){1'b0}}, wr_addr_q };

            assign m_tcdm_req_wdata_o[ch] = is_wide_256
                                            ? { 8'h00, in_fifo_rdata[ch*64 +: 64] }
                                            : in_fifo_rdata[DATA_WIDTH-1:0];

            assign m_tcdm_req_strb_o[ch]  = {STRB_WIDTH{1'b1}};
        end
    endgenerate

    wire beat_done = is_wide_256 ? (&(lane_issued_q | lane_fire)) : lane_fire[active_ch];
    assign in_fifo_pop = (state_q == RUN) && beat_done;

    // Cluster-Split wrap (wraps bank[7:4] inside the active cluster wr_addr_q[18])
    wire wrap_hit = wrap_en_q && (bank_word_cnt_q == wrap_words_m1_q);
    wire [TCDM_AW-1:0] next_d0_addr = wrap_hit
        ? { wr_addr_q[18], base_q[17:8], (wr_addr_q[7:4] + 4'd1), 4'd0 }
        : (wr_addr_q + lstride_q);

    wire d0_last = (d0_cnt_q == d0_max_q - CNT_W'(1));
    wire d1_last = (d1_cnt_q == d1_max_q - CNT_W'(1));
    wire d2_last = (d2_cnt_q == d2_max_q - CNT_W'(1));
    wire d3_last = (d3_cnt_q == d3_max_q - CNT_W'(1));
    wire job_last_beat = d0_last && d1_last && d2_last && d3_last;

    // Effective outer loop counts based on mode
    wire [CNT_W-1:0] cfg_d0_eff = cfg_num_vectors_i[CNT_W-1:0];
    wire [CNT_W-1:0] cfg_d1_eff = (cfg_mode_i == MODE_V || cfg_mode_i == MODE_FP4_4D)
                                  ? cfg_num_batches_i[CNT_W-1:0] : CNT_W'(1);
    wire [CNT_W-1:0] cfg_d2_eff = (cfg_mode_i == MODE_FP4_4D) ? cfg_dim2_cnt_i[CNT_W-1:0] : CNT_W'(1);
    wire [CNT_W-1:0] cfg_d3_eff = (cfg_mode_i == MODE_FP4_4D) ? cfg_dim3_cnt_i[CNT_W-1:0] : CNT_W'(1);
    wire             zero_job   = (cfg_d0_eff == '0) || (cfg_d1_eff == '0)
                               || (cfg_d2_eff == '0) || (cfg_d3_eff == '0);

    assign busy_o     = (state_q != IDLE);
    assign done_irq_o = ((state_q == IDLE) && start_pulse && zero_job)
                     || ((state_q == RUN)  && beat_done && job_last_beat);

    // =========================================================================
    // 4. SEQUENTIAL 4D AGU CONTROLLER
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q         <= IDLE;
            start_q         <= 1'b0;
            mode_q          <= MODE_FP4;
            base_q          <= '0;
            lstride_q       <= '0;
            bstride_q       <= '0;
            d2_stride_q     <= '0;
            d3_stride_q     <= '0;
            d0_max_q        <= CNT_W'(1);
            d1_max_q        <= CNT_W'(1);
            d2_max_q        <= CNT_W'(1);
            d3_max_q        <= CNT_W'(1);
            wrap_en_q       <= 1'b0;
            wrap_words_m1_q <= '0;
            d0_cnt_q        <= '0;
            d1_cnt_q        <= '0;
            d2_cnt_q        <= '0;
            d3_cnt_q        <= '0;
            wr_addr_q       <= '0;
            d1_base_q       <= '0;
            d2_base_q       <= '0;
            d3_base_q       <= '0;
            bank_word_cnt_q <= '0;
            lane_issued_q   <= '0;
        end else begin
            start_q <= csr_start_i;

            case (state_q)
                IDLE: begin
                    if (start_pulse && !zero_job) begin
                        state_q         <= RUN;
                        mode_q          <= cfg_mode_i;
                        base_q          <= cfg_base_addr_i[TCDM_AW-1:0];
                        lstride_q       <= cfg_line_stride_i[TCDM_AW-1:0];
                        bstride_q       <= cfg_batch_stride_i[TCDM_AW-1:0];
                        d2_stride_q     <= cfg_dim2_stride_i[TCDM_AW-1:0];
                        d3_stride_q     <= cfg_dim3_stride_i[TCDM_AW-1:0];
                        d0_max_q        <= cfg_d0_eff;
                        d1_max_q        <= cfg_d1_eff;
                        d2_max_q        <= cfg_d2_eff;
                        d3_max_q        <= cfg_d3_eff;
                        wrap_en_q       <= cfg_wrap_en_i;
                        wrap_words_m1_q <= cfg_wrap_words_m1_i;
                        d0_cnt_q        <= '0;
                        d1_cnt_q        <= '0;
                        d2_cnt_q        <= '0;
                        d3_cnt_q        <= '0;
                        wr_addr_q       <= cfg_base_addr_i[TCDM_AW-1:0];
                        d1_base_q       <= cfg_base_addr_i[TCDM_AW-1:0];
                        d2_base_q       <= cfg_base_addr_i[TCDM_AW-1:0];
                        d3_base_q       <= cfg_base_addr_i[TCDM_AW-1:0];
                        bank_word_cnt_q <= '0;
                        lane_issued_q   <= '0;
                    end
                end

                RUN: begin
                    if (beat_done) begin
                        lane_issued_q <= '0;
                        if (!d0_last) begin
                            d0_cnt_q        <= d0_cnt_q + CNT_W'(1);
                            wr_addr_q       <= next_d0_addr;
                            bank_word_cnt_q <= wrap_hit ? 16'd0 : (bank_word_cnt_q + 16'd1);
                        end else begin
                            d0_cnt_q        <= '0;
                            bank_word_cnt_q <= '0;
                            if (!d1_last) begin
                                d1_cnt_q  <= d1_cnt_q + CNT_W'(1);
                                d1_base_q <= d1_base_q + bstride_q;
                                wr_addr_q <= d1_base_q + bstride_q;
                            end else begin
                                d1_cnt_q <= '0;
                                if (!d2_last) begin
                                    d2_cnt_q  <= d2_cnt_q + CNT_W'(1);
                                    d2_base_q <= d2_base_q + d2_stride_q;
                                    d1_base_q <= d2_base_q + d2_stride_q;
                                    wr_addr_q <= d2_base_q + d2_stride_q;
                                end else begin
                                    d2_cnt_q <= '0;
                                    if (!d3_last) begin
                                        d3_cnt_q  <= d3_cnt_q + CNT_W'(1);
                                        d3_base_q <= d3_base_q + d3_stride_q;
                                        d2_base_q <= d3_base_q + d3_stride_q;
                                        d1_base_q <= d3_base_q + d3_stride_q;
                                        wr_addr_q <= d3_base_q + d3_stride_q;
                                    end else begin
                                        state_q <= IDLE;
                                    end
                                end
                            end
                        end
                    end else if (is_wide_256) begin
                        lane_issued_q <= lane_issued_q | lane_fire;
                    end
                end
            endcase
        end
    end

endmodule
