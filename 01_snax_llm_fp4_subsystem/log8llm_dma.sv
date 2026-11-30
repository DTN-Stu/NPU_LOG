// =============================================================================
// Module: log8llm_dma.sv
// Description: Stride-8 Gearbox DMA (512-bit DRAM <-> 8x72-bit TCDM, 43.2 GB/s)
//   Matched to `tcdm_interconnect_llm` (Cluster-Split addr[18] + Stride-8 b%8):
//     - dir[0] = 0: DRAM -> TCDM, dir[0] = 1: TCDM -> DRAM
//     - dir[1] = 0: Cluster-Split contiguous (+0x10, walks Banks 0..15 -> Row+1)
//     - dir[1] = 1: Same-bank column stride (+0x100, next row in same bank)
//     - Exact Stride-8 port assignment (`ch = cur_taddr[6:4]` = bank % 8) so
//       unaligned 512b->72b gearbox beats (7 words + 8b remainder) ALWAYS route
//       to their exact connected Stride-8 DMA port with ZERO deadlock!
// =============================================================================
`timescale 1ns/1ps

module log8llm_dma #(
    parameter int unsigned ADDR_WIDTH  = 32,
    parameter int unsigned TCDM_DATA_W = 72,
    parameter int unsigned TCDM_STRB_W = 9,
    parameter int unsigned TCDM_PORTS  = 8,
    parameter int unsigned DRAM_DATA_W = 512,
    parameter int unsigned DRAM_STRB_W = DRAM_DATA_W / 8
)(
    input  logic                                    clk,
    input  logic                                    rst_n,

    input  logic                                    desc_valid_i,
    output logic                                    desc_ready_o,
    input  logic [1:0]                              desc_dir_i,
    input  logic [ADDR_WIDTH-1:0]                   desc_dram_addr_i,
    input  logic [ADDR_WIDTH-1:0]                   desc_tcdm_addr_i,
    input  logic [31:0]                             desc_size_bytes_i,
    output logic                                    desc_done_o,

    output logic [TCDM_PORTS-1:0]                   tcdm_req_valid_o,
    input  logic [TCDM_PORTS-1:0]                   tcdm_req_ready_i,
    output logic [TCDM_PORTS-1:0][ADDR_WIDTH-1:0]   tcdm_req_addr_o,
    output logic [TCDM_PORTS-1:0]                   tcdm_req_write_o,
    output logic [TCDM_PORTS-1:0][TCDM_DATA_W-1:0]  tcdm_req_wdata_o,
    output logic [TCDM_PORTS-1:0][TCDM_STRB_W-1:0]  tcdm_req_strb_o,
    input  logic [TCDM_PORTS-1:0]                   tcdm_rsp_valid_i,
    input  logic [TCDM_PORTS-1:0][TCDM_DATA_W-1:0]  tcdm_rsp_rdata_i,

    output logic                                    dram_req_valid_o,
    input  logic                                    dram_req_ready_i,
    output logic [ADDR_WIDTH-1:0]                   dram_req_addr_o,
    output logic                                    dram_req_write_o,
    output logic [DRAM_DATA_W-1:0]                  dram_req_wdata_o,
    output logic [DRAM_STRB_W-1:0]                  dram_req_strb_o,
    input  logic                                    dram_rsp_valid_i,
    input  logic [DRAM_DATA_W-1:0]                  dram_rsp_rdata_i,

    output logic [31:0]                             stat_dram_rd_beats_o,
    output logic [31:0]                             stat_dram_wr_beats_o,
    output logic [31:0]                             stat_tcdm_words_o,
    output logic [31:0]                             stat_busy_cycles_o
);

    localparam int unsigned BUF_W = DRAM_DATA_W * 4 + TCDM_DATA_W * 2; // 2192 bits
    localparam int unsigned DRAM_BEAT_BYTES = DRAM_DATA_W / 8;         // 64 bytes

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_DRAM_TO_TCDM,
        ST_TCDM_TO_DRAM,
        ST_DONE
    } dma_state_t;

    dma_state_t state_q;

    logic [1:0]            dir_q;
    logic [ADDR_WIDTH-1:0] dram_addr_q;
    logic [ADDR_WIDTH-1:0] tcdm_addr_q;
    logic [31:0]           rem_bytes_tcdm_q;
    logic [31:0]           rem_bytes_dram_q;
    logic [3:0]            dram_rd_inflight_q;
    logic [5:0]            rd_skip_bytes_q;
    logic [5:0]            wr_skip_bytes_q;
    logic [31:0]           wr_rem_bytes_q;

    logic [BUF_W-1:0]      buf_q;
    logic [12:0]           buf_bits_q;

    logic [TCDM_PORTS-1:0]                  hold_valid_q;
    logic [TCDM_PORTS-1:0][ADDR_WIDTH-1:0]  hold_addr_q;
    logic [TCDM_PORTS-1:0][TCDM_DATA_W-1:0] hold_data_q;

    // In-order TCDM->DRAM batch staging (tracks starting Stride-8 channel)
    logic [2:0]                             rd_cur_start_ch_q, rd_commit_start_ch_q;
    logic [3:0]                             rd_cur_cnt_q,      rd_commit_cnt_q;
    logic                                   rd_commit_pending_q;
    logic [TCDM_PORTS-1:0][TCDM_DATA_W-1:0] rd_stage_data_q;

    // Cluster-Split address increment:
    //   dir[1] == 0: +0x10 (walks Banks 0..15 contiguously inside Cluster A or B)
    //   dir[1] == 1: +0x100 (same bank, next row)
    function automatic logic [ADDR_WIDTH-1:0] next_tcdm_addr(
        input logic [ADDR_WIDTH-1:0] cur,
        input logic                  col_stride_mode
    );
        if (col_stride_mode)
            next_tcdm_addr = cur + 32'h0000_0100;
        else
            next_tcdm_addr = cur + 32'h0000_0010;
    endfunction

    assign desc_ready_o = (state_q == ST_IDLE);

    logic dram_rd_issue, dram_wr_issue;
    logic [TCDM_PORTS-1:0] tcdm_wr_fire, tcdm_rd_fire;

    always_comb begin
        dram_req_valid_o = 1'b0;
        dram_req_addr_o  = dram_addr_q;
        dram_req_write_o = 1'b0;
        dram_req_wdata_o = buf_q[DRAM_DATA_W-1:0];
        dram_req_strb_o  = {DRAM_STRB_W{1'b1}};

        for (int p = 0; p < TCDM_PORTS; p++) begin
            tcdm_req_valid_o[p] = 1'b0;
            tcdm_req_addr_o[p]  = hold_addr_q[p];
            tcdm_req_write_o[p] = 1'b0;
            tcdm_req_wdata_o[p] = hold_data_q[p];
            tcdm_req_strb_o[p]  = {TCDM_STRB_W{1'b1}};
        end

        if (state_q == ST_DRAM_TO_TCDM) begin
            if ((rem_bytes_dram_q != 32'd0) &&
                ((buf_bits_q + (13'(dram_rd_inflight_q) * 13'(DRAM_DATA_W))) <= 13'(BUF_W - DRAM_DATA_W))) begin
                dram_req_valid_o = 1'b1;
                dram_req_write_o = 1'b0;
            end
            for (int p = 0; p < TCDM_PORTS; p++) begin
                tcdm_req_valid_o[p] = hold_valid_q[p];
                tcdm_req_write_o[p] = hold_valid_q[p];
            end
        end else if (state_q == ST_TCDM_TO_DRAM) begin
            for (int p = 0; p < TCDM_PORTS; p++) begin
                tcdm_req_valid_o[p] = hold_valid_q[p];
                tcdm_req_write_o[p] = 1'b0;
                tcdm_req_addr_o[p]  = hold_addr_q[p];
            end
            if ((buf_bits_q >= 13'(DRAM_DATA_W)) ||
                ((rem_bytes_tcdm_q == 32'd0) && (hold_valid_q == '0) && !rd_commit_pending_q && (buf_bits_q > 13'd0))) begin
                dram_req_valid_o = 1'b1;
                dram_req_write_o = 1'b1;
                for (int b = 0; b < DRAM_STRB_W; b++) begin
                    dram_req_strb_o[b] = (7'(b) >= {1'b0, wr_skip_bytes_q}) &&
                                         ((32'(b) - {26'd0, wr_skip_bytes_q}) < wr_rem_bytes_q);
                end
            end
        end
    end

    assign dram_rd_issue = dram_req_valid_o && !dram_req_write_o && dram_req_ready_i;
    assign dram_wr_issue = dram_req_valid_o &&  dram_req_write_o && dram_req_ready_i;
    always_comb begin
        for (int p = 0; p < TCDM_PORTS; p++) begin
            tcdm_wr_fire[p] = tcdm_req_valid_o[p] &&  tcdm_req_write_o[p] && tcdm_req_ready_i[p];
            tcdm_rd_fire[p] = tcdm_req_valid_o[p] && !tcdm_req_write_o[p] && tcdm_req_ready_i[p];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q              <= ST_IDLE;
            desc_done_o          <= 1'b0;
            dir_q                <= 2'd0;
            dram_addr_q          <= '0;
            tcdm_addr_q          <= '0;
            rem_bytes_tcdm_q     <= 32'd0;
            rem_bytes_dram_q     <= 32'd0;
            dram_rd_inflight_q   <= 4'd0;
            rd_skip_bytes_q      <= 6'd0;
            wr_skip_bytes_q      <= 6'd0;
            wr_rem_bytes_q       <= 32'd0;
            buf_q                <= '0;
            buf_bits_q           <= 13'd0;
            hold_valid_q         <= '0;
            hold_addr_q          <= '0;
            hold_data_q          <= '0;
            rd_cur_start_ch_q    <= 3'd0;
            rd_commit_start_ch_q <= 3'd0;
            rd_cur_cnt_q         <= 4'd0;
            rd_commit_cnt_q      <= 4'd0;
            rd_commit_pending_q  <= 1'b0;
            rd_stage_data_q      <= '0;
            stat_dram_rd_beats_o <= 32'd0;
            stat_dram_wr_beats_o <= 32'd0;
            stat_tcdm_words_o    <= 32'd0;
            stat_busy_cycles_o   <= 32'd0;
        end else begin
            desc_done_o <= 1'b0;

            if (state_q != ST_IDLE) begin
                stat_busy_cycles_o <= stat_busy_cycles_o + 32'd1;
            end

            case (state_q)
                ST_IDLE: begin
                    if (desc_valid_i) begin
                        dir_q                <= desc_dir_i;
                        dram_addr_q          <= {desc_dram_addr_i[ADDR_WIDTH-1:6], 6'd0};
                        tcdm_addr_q          <= desc_tcdm_addr_i;
                        rem_bytes_tcdm_q     <= desc_size_bytes_i;
                        rem_bytes_dram_q     <= desc_size_bytes_i + {26'd0, desc_dram_addr_i[5:0]};
                        dram_rd_inflight_q   <= 4'd0;
                        rd_skip_bytes_q      <= desc_dram_addr_i[5:0];
                        wr_skip_bytes_q      <= desc_dram_addr_i[5:0];
                        wr_rem_bytes_q       <= desc_size_bytes_i;
                        buf_q                <= '0;
                        buf_bits_q           <= desc_dir_i[0] ? {4'd0, desc_dram_addr_i[5:0], 3'd0} : 13'd0;
                        hold_valid_q         <= '0;
                        rd_cur_start_ch_q    <= 3'd0;
                        rd_commit_start_ch_q <= 3'd0;
                        rd_cur_cnt_q         <= 4'd0;
                        rd_commit_cnt_q      <= 4'd0;
                        rd_commit_pending_q  <= 1'b0;
                        if (desc_size_bytes_i == 32'd0)
                            state_q <= ST_DONE;
                        else if (desc_dir_i[0] == 1'b0)
                            state_q <= ST_DRAM_TO_TCDM;
                        else
                            state_q <= ST_TCDM_TO_DRAM;
                    end
                end

                ST_DRAM_TO_TCDM: begin
                    logic [BUF_W-1:0]      next_buf;
                    logic [12:0]           next_bits;
                    logic [TCDM_PORTS-1:0] next_hold_valid;
                    logic [ADDR_WIDTH-1:0] cur_taddr;
                    logic [31:0]           cur_rem;
                    int unsigned           wr_done_cnt;

                    next_buf        = buf_q;
                    next_bits       = buf_bits_q;
                    next_hold_valid = hold_valid_q;
                    cur_taddr       = tcdm_addr_q;
                    cur_rem         = rem_bytes_tcdm_q;
                    wr_done_cnt     = 0;

                    for (int p = 0; p < TCDM_PORTS; p++) begin
                        if (tcdm_wr_fire[p]) begin
                            next_hold_valid[p] = 1'b0;
                            wr_done_cnt++;
                        end
                    end
                    stat_tcdm_words_o <= stat_tcdm_words_o + 32'(wr_done_cnt);

                    if (dram_rsp_valid_i) begin
                        logic [12:0]            skip_bits;
                        logic [DRAM_DATA_W-1:0] shifted_beat;
                        skip_bits    = {4'd0, rd_skip_bytes_q, 3'd0};
                        shifted_beat = dram_rsp_rdata_i >> skip_bits;
                        next_buf     = next_buf | ({{(BUF_W-DRAM_DATA_W){1'b0}}, shifted_beat} << next_bits);
                        next_bits    = next_bits + (13'(DRAM_DATA_W) - skip_bits);
                        rd_skip_bytes_q <= 6'd0;
                        stat_dram_rd_beats_o <= stat_dram_rd_beats_o + 32'd1;
                    end

                    dram_rd_inflight_q <= dram_rd_inflight_q +
                                          (dram_rd_issue ? 4'd1 : 4'd0) -
                                          (dram_rsp_valid_i ? 4'd1 : 4'd0);

                    if (dram_rd_issue) begin
                        dram_addr_q      <= dram_addr_q + DRAM_BEAT_BYTES;
                        rem_bytes_dram_q <= (rem_bytes_dram_q >= DRAM_BEAT_BYTES) ?
                                            (rem_bytes_dram_q - DRAM_BEAT_BYTES) : 32'd0;
                    end

                    // Route each word to its exact Stride-8 channel: ch = cur_taddr[6:4] (bank % 8)
                    if (next_hold_valid == '0) begin
                        for (int k = 0; k < TCDM_PORTS; k++) begin
                            logic [2:0] ch;
                            ch = cur_taddr[6:4];
                            if (!next_hold_valid[ch] && (cur_rem >= TCDM_STRB_W) && (next_bits >= 13'(TCDM_DATA_W))) begin
                                next_hold_valid[ch] = 1'b1;
                                hold_addr_q[ch]     <= cur_taddr;
                                hold_data_q[ch]     <= next_buf[TCDM_DATA_W-1:0];
                                next_buf            = next_buf >> TCDM_DATA_W;
                                next_bits           = next_bits - 13'(TCDM_DATA_W);
                                cur_taddr           = next_tcdm_addr(cur_taddr, dir_q[1]);
                                cur_rem             = cur_rem - TCDM_STRB_W;
                            end
                        end
                    end

                    hold_valid_q     <= next_hold_valid;
                    tcdm_addr_q      <= cur_taddr;
                    rem_bytes_tcdm_q <= cur_rem;
                    buf_q            <= next_buf;
                    buf_bits_q       <= next_bits;

                    if ((cur_rem == 32'd0) && (next_hold_valid == '0) && (dram_rd_inflight_q == 4'd0) && !dram_rsp_valid_i) begin
                        state_q <= ST_DONE;
                    end
                end

                ST_TCDM_TO_DRAM: begin
                    logic [BUF_W-1:0]      next_buf;
                    logic [12:0]           next_bits;
                    logic [TCDM_PORTS-1:0] next_hold_valid;
                    logic [2:0]            next_cur_start_ch;
                    logic [3:0]            next_cur_cnt;
                    logic                  next_commit_pending;
                    logic [2:0]            next_commit_start_ch;
                    logic [3:0]            next_commit_cnt;
                    logic [ADDR_WIDTH-1:0] cur_taddr;
                    logic [31:0]           cur_rem;
                    int unsigned           rsp_cnt;

                    next_buf             = buf_q;
                    next_bits            = buf_bits_q;
                    next_hold_valid      = hold_valid_q;
                    next_cur_start_ch    = rd_cur_start_ch_q;
                    next_cur_cnt         = rd_cur_cnt_q;
                    next_commit_pending  = 1'b0;
                    next_commit_start_ch = rd_commit_start_ch_q;
                    next_commit_cnt      = rd_commit_cnt_q;
                    cur_taddr            = tcdm_addr_q;
                    cur_rem              = rem_bytes_tcdm_q;
                    rsp_cnt              = 0;

                    if (dram_wr_issue) begin
                        logic [31:0] beat_valid_bytes;
                        beat_valid_bytes = 32'(DRAM_STRB_W) - {26'd0, wr_skip_bytes_q};
                        next_buf  = next_buf >> DRAM_DATA_W;
                        next_bits = (next_bits >= 13'(DRAM_DATA_W)) ?
                                    (next_bits - 13'(DRAM_DATA_W)) : 13'd0;
                        dram_addr_q     <= dram_addr_q + DRAM_BEAT_BYTES;
                        wr_skip_bytes_q <= 6'd0;
                        wr_rem_bytes_q  <= (wr_rem_bytes_q >= beat_valid_bytes) ?
                                           (wr_rem_bytes_q - beat_valid_bytes) : 32'd0;
                        stat_dram_wr_beats_o <= stat_dram_wr_beats_o + 32'd1;
                    end

                    for (int p = 0; p < TCDM_PORTS; p++) begin
                        if (tcdm_rsp_valid_i[p]) begin
                            rsp_cnt++;
                            rd_stage_data_q[p] <= tcdm_rsp_rdata_i[p];
                        end
                    end
                    stat_tcdm_words_o <= stat_tcdm_words_o + 32'(rsp_cnt);

                    // Commit completed batch in exact issue order: ch = (start_ch + k) % 8
                    if (rd_commit_pending_q) begin
                        for (int k = 0; k < TCDM_PORTS; k++) begin
                            if (4'(k) < rd_commit_cnt_q) begin
                                logic [2:0] ch;
                                logic [TCDM_DATA_W-1:0] w_data;
                                ch        = dir_q[1] ? rd_commit_start_ch_q : (rd_commit_start_ch_q + 3'(k));
                                w_data    = tcdm_rsp_valid_i[ch] ? tcdm_rsp_rdata_i[ch] : rd_stage_data_q[ch];
                                next_buf  = next_buf | ({{(BUF_W-TCDM_DATA_W){1'b0}}, w_data} << next_bits);
                                next_bits = next_bits + 13'(TCDM_DATA_W);
                            end
                        end
                    end

                    if (|hold_valid_q) begin
                        for (int p = 0; p < TCDM_PORTS; p++) begin
                            if (tcdm_rd_fire[p]) begin
                                next_hold_valid[p] = 1'b0;
                            end
                        end
                        if (next_hold_valid == '0) begin
                            next_commit_pending  = 1'b1;
                            next_commit_start_ch = rd_cur_start_ch_q;
                            next_commit_cnt      = rd_cur_cnt_q;
                        end
                    end

                    // Issue next batch mapped to exact Stride-8 channel `ch = cur_taddr[6:4]`
                    if ((next_hold_valid == '0) && (cur_rem != 32'd0) &&
                        ((next_bits + (next_commit_pending ? 13'(TCDM_PORTS * TCDM_DATA_W) : 13'd0)) <= 13'(BUF_W - TCDM_PORTS * TCDM_DATA_W))) begin
                        next_cur_start_ch = cur_taddr[6:4];
                        next_cur_cnt      = 4'd0;
                        for (int k = 0; k < TCDM_PORTS; k++) begin
                            logic [2:0] ch;
                            ch = cur_taddr[6:4];
                            if (!next_hold_valid[ch] && (cur_rem != 32'd0)) begin
                                next_hold_valid[ch] = 1'b1;
                                hold_addr_q[ch]     <= cur_taddr;
                                next_cur_cnt        = next_cur_cnt + 4'd1;
                                cur_taddr           = next_tcdm_addr(cur_taddr, dir_q[1]);
                                cur_rem             = (cur_rem >= TCDM_STRB_W) ? (cur_rem - TCDM_STRB_W) : 32'd0;
                            end
                        end
                    end

                    hold_valid_q         <= next_hold_valid;
                    rd_cur_start_ch_q    <= next_cur_start_ch;
                    rd_cur_cnt_q         <= next_cur_cnt;
                    rd_commit_pending_q  <= next_commit_pending;
                    rd_commit_start_ch_q <= next_commit_start_ch;
                    rd_commit_cnt_q      <= next_commit_cnt;
                    tcdm_addr_q          <= cur_taddr;
                    rem_bytes_tcdm_q     <= cur_rem;
                    buf_q                <= next_buf;
                    buf_bits_q           <= next_bits;

                    if ((cur_rem == 32'd0) && (next_hold_valid == '0) && !next_commit_pending &&
                        (next_bits == 13'd0)) begin
                        state_q <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    desc_done_o <= 1'b1;
                    state_q     <= ST_IDLE;
                end

                default: state_q <= ST_IDLE;
            endcase
        end
    end

endmodule
