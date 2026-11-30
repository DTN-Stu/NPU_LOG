// =============================================================================
// Module: snax_stream_read_256b.sv
// Description: Shared 4x72b (256b/cycle) Stride-4 Pipelined Read Streamer
//   - Single-Stream Mode (cfg_dual_en_i == 0): 256b/cycle (O_32b / Fused SFU / Readback)
//   - Dual-Stream Mode   (cfg_dual_en_i == 1): Interleaved A & B with lock-step `hold_a_q`
//   - Partial-Grant Safe (`lane_issued_q[3:0]` + 4x independent 64b skid buffers)
// =============================================================================
`timescale 1ns/1ps

module snax_stream_read_256b #(
    parameter int unsigned DATA_WIDTH = 72,
    parameter int unsigned ADDR_WIDTH = 32,
    parameter int unsigned SKID_DEPTH = 3
)(
    input  logic                       clk,
    input  logic                       rst_n,

    input  logic                       csr_start_i,
    output logic                       busy_o,
    output logic                       done_irq_o,

    input  logic                       cfg_dual_en_i,
    input  logic [ADDR_WIDTH-1:0]      cfg_a_base_addr_i,
    input  logic [31:0]                cfg_a_num_vectors_i,
    input  logic [31:0]                cfg_a_line_stride_i,
    input  logic [31:0]                cfg_a_num_batches_i,
    input  logic [31:0]                cfg_a_batch_stride_i,
    input  logic [ADDR_WIDTH-1:0]      cfg_b_base_addr_i,
    input  logic [31:0]                cfg_b_line_stride_i,

    output logic [3:0]                 m_tcdm_req_valid_o,
    output logic [3:0][ADDR_WIDTH-1:0] m_tcdm_req_addr_o,
    input  logic [3:0]                 m_tcdm_req_ready_i,
    input  logic [3:0][DATA_WIDTH-1:0] m_tcdm_rsp_rdata_i,
    input  logic [3:0]                 m_tcdm_rsp_valid_i,

    output logic [255:0]               stream_a_data_o,
    output logic                       stream_a_valid_o,
    input  logic                       stream_a_ready_i,

    output logic [255:0]               stream_b_data_o,
    output logic                       stream_b_valid_o,
    input  logic                       stream_b_ready_i
);

    localparam int unsigned TCDM_AW = 19;
    localparam int unsigned CNT_W   = 16;
    localparam int unsigned LVL_W   = $clog2(SKID_DEPTH + 1);

    typedef enum logic [1:0] { IDLE, FETCH, DRAIN } state_t;
    state_t state_q;

    logic               start_q;
    logic               dual_en_q;
    logic [CNT_W-1:0]   nvec_q, nbatch_q;
    logic [TCDM_AW-1:0] a_lstride_q, a_bstride_q, b_lstride_q;

    logic [CNT_W-1:0]   vec_cnt_q, batch_cnt_q;
    logic [TCDM_AW-1:0] a_addr_q, a_batch_base_q, b_addr_q;
    logic               fetch_sel_b_q;
    logic [3:0]         lane_issued_q;
    logic [LVL_W-1:0]   inflight_q [0:3];

    logic [255:0]       hold_a_q;
    logic               hold_a_vld_q;
    logic               out_sel_b_q;

    logic [3:0]         ch_valid;
    logic [63:0]        ch_rdata [0:3];
    logic [LVL_W-1:0]   ch_level [0:3];

    wire start_pulse = csr_start_i && !start_q;

    wire [TCDM_AW-1:0] cur_addr = (dual_en_q && fetch_sel_b_q) ? b_addr_q : a_addr_q;

    logic [3:0] ch_credit_ok;
    logic [3:0] lane_fire;
    logic [3:0] ch_inflight_nz;

    generate
        for (genvar ch = 0; ch < 4; ch++) begin : GEN_RD_CH
            localparam logic [1:0] CH_ID = ch[1:0];

            assign ch_credit_ok[ch]   = ({1'b0, ch_level[ch]} + {1'b0, inflight_q[ch]})
                                        < (LVL_W+1)'(SKID_DEPTH);
            assign ch_inflight_nz[ch] = (inflight_q[ch] != '0);

            assign m_tcdm_req_valid_o[ch] = (state_q == FETCH) && !lane_issued_q[ch] && ch_credit_ok[ch];
            assign lane_fire[ch]          = m_tcdm_req_valid_o[ch] && m_tcdm_req_ready_i[ch];

            assign m_tcdm_req_addr_o[ch]  = { {(ADDR_WIDTH-TCDM_AW){1'b0}},
                                              cur_addr[TCDM_AW-1:6],
                                              CH_ID,
                                              4'd0 };
        end
    endgenerate

    wire beat_all_issued = &(lane_issued_q | lane_fire);
    wire vec_last        = (vec_cnt_q   == nvec_q   - CNT_W'(1));
    wire batch_last      = (batch_cnt_q == nbatch_q - CNT_W'(1));

    wire         all_ch_valid = &ch_valid;
    wire [255:0] barrier_vec  = { ch_rdata[3], ch_rdata[2], ch_rdata[1], ch_rdata[0] };

    wire dual_load_a = dual_en_q && all_ch_valid && !out_sel_b_q && !hold_a_vld_q;

    assign stream_a_data_o  = dual_en_q ? hold_a_q     : barrier_vec;
    assign stream_a_valid_o = dual_en_q ? hold_a_vld_q : all_ch_valid;

    assign stream_b_data_o  = barrier_vec;
    assign stream_b_valid_o = dual_en_q && all_ch_valid && out_sel_b_q;

    wire a_fire      = stream_a_valid_o && stream_a_ready_i;
    wire b_fire      = stream_b_valid_o && stream_b_ready_i;
    wire barrier_pop = dual_en_q ? (dual_load_a || b_fire) : a_fire;

    wire all_drained = !(|ch_valid) && !(|ch_inflight_nz) && !hold_a_vld_q;

    wire [CNT_W-1:0] cfg_nvec_eff   = cfg_a_num_vectors_i[CNT_W-1:0];
    wire [CNT_W-1:0] cfg_nbatch_eff = cfg_dual_en_i ? CNT_W'(1)
                                      : ((cfg_a_num_batches_i[CNT_W-1:0] == '0) ? CNT_W'(1)
                                                                                : cfg_a_num_batches_i[CNT_W-1:0]);
    wire             zero_job       = (cfg_nvec_eff == '0);

    assign busy_o     = (state_q != IDLE);
    assign done_irq_o = ((state_q == IDLE)  && start_pulse && zero_job)
                     || ((state_q == DRAIN) && all_drained);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q        <= IDLE;
            start_q        <= 1'b0;
            dual_en_q      <= 1'b0;
            nvec_q         <= CNT_W'(1);
            nbatch_q       <= CNT_W'(1);
            a_lstride_q    <= '0;
            a_bstride_q    <= '0;
            b_lstride_q    <= '0;
            vec_cnt_q      <= '0;
            batch_cnt_q    <= '0;
            a_addr_q       <= '0;
            a_batch_base_q <= '0;
            b_addr_q       <= '0;
            fetch_sel_b_q  <= 1'b0;
            lane_issued_q  <= '0;
            hold_a_q       <= '0;
            hold_a_vld_q   <= 1'b0;
            out_sel_b_q    <= 1'b0;
            for (int c = 0; c < 4; c++) inflight_q[c] <= '0;
        end else begin
            start_q <= csr_start_i;

            for (int c = 0; c < 4; c++) begin
                inflight_q[c] <= inflight_q[c]
                               + (lane_fire[c]          ? LVL_W'(1) : '0)
                               - (m_tcdm_rsp_valid_i[c] ? LVL_W'(1) : '0);
            end

            if (state_q == IDLE) begin
                hold_a_vld_q <= 1'b0;
                out_sel_b_q  <= 1'b0;
            end else if (dual_en_q) begin
                if (dual_load_a) begin
                    hold_a_q     <= barrier_vec;
                    hold_a_vld_q <= 1'b1;
                    out_sel_b_q  <= 1'b1;
                end else begin
                    if (a_fire) hold_a_vld_q <= 1'b0;
                    if (b_fire) out_sel_b_q  <= 1'b0;
                end
            end

            case (state_q)
                IDLE: begin
                    if (start_pulse && !zero_job) begin
                        state_q        <= FETCH;
                        dual_en_q      <= cfg_dual_en_i;
                        nvec_q         <= cfg_nvec_eff;
                        nbatch_q       <= cfg_nbatch_eff;
                        a_lstride_q    <= cfg_a_line_stride_i[TCDM_AW-1:0];
                        a_bstride_q    <= cfg_a_batch_stride_i[TCDM_AW-1:0];
                        b_lstride_q    <= cfg_b_line_stride_i[TCDM_AW-1:0];
                        vec_cnt_q      <= '0;
                        batch_cnt_q    <= '0;
                        a_addr_q       <= cfg_a_base_addr_i[TCDM_AW-1:0];
                        a_batch_base_q <= cfg_a_base_addr_i[TCDM_AW-1:0];
                        b_addr_q       <= cfg_b_base_addr_i[TCDM_AW-1:0];
                        fetch_sel_b_q  <= 1'b0;
                        lane_issued_q  <= '0;
                    end
                end

                FETCH: begin
                    if (beat_all_issued) begin
                        lane_issued_q <= '0;
                        if (dual_en_q && !fetch_sel_b_q) begin
                            a_addr_q      <= a_addr_q + a_lstride_q;
                            fetch_sel_b_q <= 1'b1;
                        end else begin
                            fetch_sel_b_q <= 1'b0;
                            if (dual_en_q) begin
                                b_addr_q <= b_addr_q + b_lstride_q;
                            end else begin
                                a_addr_q <= a_addr_q + a_lstride_q;
                            end

                            if (!vec_last) begin
                                vec_cnt_q <= vec_cnt_q + CNT_W'(1);
                            end else begin
                                vec_cnt_q <= '0;
                                if (!batch_last) begin
                                    batch_cnt_q    <= batch_cnt_q + CNT_W'(1);
                                    a_batch_base_q <= a_batch_base_q + a_bstride_q;
                                    a_addr_q       <= a_batch_base_q + a_bstride_q;
                                end else begin
                                    state_q <= DRAIN;
                                end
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
        for (genvar ch = 0; ch < 4; ch++) begin : GEN_CH_SKID
            skid_buffer #(
                .DATA_WIDTH (64),
                .DEPTH      (SKID_DEPTH)
            ) u_ch_skid (
                .clk      (clk),
                .rst_n    (rst_n),
                .push     (m_tcdm_rsp_valid_i[ch]),
                .data_in  (m_tcdm_rsp_rdata_i[ch][63:0]),
                .pop      (barrier_pop),
                .data_out (ch_rdata[ch]),
                .ready    (),
                .valid    (ch_valid[ch]),
                .level    (ch_level[ch])
            );
        end
    endgenerate

endmodule
