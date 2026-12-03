// =============================================================================
// Module: log8llm_dma.sv
// Description: Area-Optimized Stride-8 Gearbox DMA
//              (512-bit DRAM <-> 8x72-bit TCDM, 43.2 GB/s @ 600 MHz)
//   Matched to `tcdm_interconnect_llm` (Cluster-Split addr[18] + Stride-8 b%8):
//     - dir[0] = 0: DRAM -> TCDM, dir[0] = 1: TCDM -> DRAM
//     - dir[1] = 0: Cluster-Split contiguous (+0x10, walks Banks 0..15 -> Row+1)
//     - dir[1] = 1: Same-bank column stride (+0x100, next row in same bank)
//     - Exact Stride-8 port assignment (`ch = cur_taddr[6:4]` = bank % 8) so
//       unaligned 512b->72b gearbox beats (7 words + 8b remainder) ALWAYS route
//       to their exact connected Stride-8 DMA port with ZERO deadlock!
//
//   Microarchitecture (7nm Area & Timing Optimized):
//     - 4 x 64B (256-byte) banked circular ring buffer (`bank_q[0..3]`):
//         * DRAM reads write directly into 1 of 4 banks (0 shifters!)
//         * DRAM writes read directly from 1 of 4 banks (0 shifters!)
//     - Single shared 6-stage logarithmic byte barrel shifter (135 bytes):
//         * Shared between DRAM->TCDM read alignment and TCDM->DRAM write
//           alignment (via zero-cost wire byte-reversal), replacing 9x 2192-bit
//           bit-granular shifters and 8-deep serial shift loops.
//     - Single shared 3-stage 8x72-bit cyclic channel rotator.
//     - Single shared 8x72-bit port staging register (`port_data_q`) reused
//       across half-duplex DRAM->TCDM write hold and TCDM->DRAM read staging.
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

    localparam int unsigned DRAM_BEAT_BYTES = DRAM_DATA_W / 8;         // 64 bytes
    localparam int unsigned TCDM_BATCH_BYTES = TCDM_PORTS * TCDM_STRB_W; // 72 bytes
    localparam int unsigned NUM_BANKS       = 4;
    localparam int unsigned RING_BYTES      = NUM_BANKS * DRAM_BEAT_BYTES; // 256 bytes
    // Max window across 3 consecutive 64B banks: 63 (max offset) + 72 (8 words) = 135 bytes
    localparam int unsigned WIN_BYTES       = (DRAM_BEAT_BYTES - 1) + TCDM_BATCH_BYTES; // 135
    localparam int unsigned B2_BYTES        = WIN_BYTES - 2 * DRAM_BEAT_BYTES;          // 7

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
    logic [2:0]            dram_rd_inflight_q;
    logic [5:0]            rd_skip_bytes_q;
    logic [5:0]            wr_skip_bytes_q;
    logic [31:0]           wr_rem_bytes_q;

    // 4 x 64-byte banked circular ring buffer (256 bytes = 2,048 FFs)
    logic [NUM_BANKS-1:0][DRAM_BEAT_BYTES-1:0][7:0] bank_q;
    // 9-bit byte pointers: [8]=wrap bit, [7:6]=bank index, [5:0]=byte offset inside bank
    logic [8:0]            rd_ptr_q;
    logic [8:0]            wr_ptr_q;
    // 3-bit 64B-block pointers: [2]=wrap bit, [1:0]=bank index
    logic [2:0]            wr_issued_blk_q;
    logic [2:0]            wr_done_blk_q;
    logic [2:0]            rd_blk_q;
    // Number of valid bytes available in ring (0..256)
    logic [8:0]            avail_bytes_q;

    // Shared 8-port TCDM holding / staging registers (half-duplex reuse)
    logic [TCDM_PORTS-1:0]                  hold_valid_q;
    logic [TCDM_PORTS-1:0][ADDR_WIDTH-1:0]  hold_addr_q;
    logic [TCDM_PORTS-1:0][TCDM_DATA_W-1:0] port_data_q;

    // In-order TCDM->DRAM batch commit tracking
    logic [2:0]            rd_cur_start_ch_q, rd_commit_start_ch_q;
    logic [3:0]            rd_cur_cnt_q,      rd_commit_cnt_q;
    logic                  rd_commit_pending_q;

    assign desc_ready_o = (state_q == ST_IDLE);

    // =========================================================================
    // Helper functions: byte count <-> TCDM word count (0..8, 9B/word, 0 div)
    // =========================================================================
    function automatic logic [3:0] bytes_to_words_floor8(input logic [8:0] b);
        if      (b >= 9'd72) return 4'd8;
        else if (b >= 9'd63) return 4'd7;
        else if (b >= 9'd54) return 4'd6;
        else if (b >= 9'd45) return 4'd5;
        else if (b >= 9'd36) return 4'd4;
        else if (b >= 9'd27) return 4'd3;
        else if (b >= 9'd18) return 4'd2;
        else if (b >= 9'd9)  return 4'd1;
        else                 return 4'd0;
    endfunction

    function automatic logic [3:0] rem_to_words_floor8(input logic [31:0] rem);
        if      (rem >= 32'd72) return 4'd8;
        else if (rem >= 32'd63) return 4'd7;
        else if (rem >= 32'd54) return 4'd6;
        else if (rem >= 32'd45) return 4'd5;
        else if (rem >= 32'd36) return 4'd4;
        else if (rem >= 32'd27) return 4'd3;
        else if (rem >= 32'd18) return 4'd2;
        else if (rem >= 32'd9)  return 4'd1;
        else                    return 4'd0;
    endfunction

    function automatic logic [3:0] rem_to_words_ceil8(input logic [31:0] rem);
        if      (rem > 32'd63) return 4'd8;
        else if (rem > 32'd54) return 4'd7;
        else if (rem > 32'd45) return 4'd6;
        else if (rem > 32'd36) return 4'd5;
        else if (rem > 32'd27) return 4'd4;
        else if (rem > 32'd18) return 4'd3;
        else if (rem > 32'd9)  return 4'd2;
        else if (rem > 32'd0)  return 4'd1;
        else                   return 4'd0;
    endfunction

    function automatic logic [6:0] words_x9(input logic [3:0] w);
        return {w, 3'b000} + {3'b000, w}; // w * 9 (valid for w = 0..8 -> 0..72)
    endfunction

    // =========================================================================
    // 1. Shared 3-Bank Read Window (serves BOTH DRAM->TCDM pop AND DRAM wr data)
    // =========================================================================
    wire [1:0] cur_rd_bank = (state_q == ST_DRAM_TO_TCDM) ? rd_ptr_q[7:6] : rd_blk_q[1:0];
    wire [1:0] cur_rd_b1   = cur_rd_bank + 2'd1;
    wire [1:0] cur_rd_b2   = cur_rd_bank + 2'd2;

    logic [DRAM_BEAT_BYTES-1:0][7:0] win_b0, win_b1;
    logic [B2_BYTES-1:0][7:0]        win_b2;

    always_comb begin
        win_b0 = bank_q[cur_rd_bank];
        win_b1 = bank_q[cur_rd_b1];
        for (int i = 0; i < B2_BYTES; i++) begin
            win_b2[i] = bank_q[cur_rd_b2][i];
        end
    end

    // =========================================================================
    // 2. Handshake & Bus Outputs (7-bit clamped strobe, zero 32-bit comparators)
    // =========================================================================
    logic dram_rd_issue, dram_wr_issue;
    logic [TCDM_PORTS-1:0] tcdm_wr_fire, tcdm_rd_fire;

    wire [2:0] rd_issued_diff = wr_issued_blk_q - rd_ptr_q[8:6];
    wire [6:0] wr_rem_clamped = (wr_rem_bytes_q >= 32'd64) ? 7'd64 : wr_rem_bytes_q[6:0];

    always_comb begin
        dram_req_valid_o = 1'b0;
        dram_req_addr_o  = dram_addr_q;
        dram_req_write_o = 1'b0;
        dram_req_wdata_o = win_b0;
        dram_req_strb_o  = {DRAM_STRB_W{1'b1}};

        for (int p = 0; p < TCDM_PORTS; p++) begin
            tcdm_req_valid_o[p] = 1'b0;
            tcdm_req_addr_o[p]  = hold_addr_q[p];
            tcdm_req_write_o[p] = 1'b0;
            tcdm_req_wdata_o[p] = port_data_q[p];
            tcdm_req_strb_o[p]  = {TCDM_STRB_W{1'b1}};
        end

        if (state_q == ST_DRAM_TO_TCDM) begin
            // Allow up to 4 outstanding 64B banks (never overwrite rd_ptr_q's bank)
            if ((rem_bytes_dram_q != 32'd0) && (rd_issued_diff < 3'd4)) begin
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
            if ((avail_bytes_q >= 9'd64) ||
                ((rem_bytes_tcdm_q == 32'd0) && (hold_valid_q == '0) && !rd_commit_pending_q && (avail_bytes_q > 9'd0))) begin
                dram_req_valid_o = 1'b1;
                dram_req_write_o = 1'b1;
                for (int b = 0; b < DRAM_STRB_W; b++) begin
                    dram_req_strb_o[b] = (7'(b) >= {1'b0, wr_skip_bytes_q}) &&
                                         ((7'(b) - {1'b0, wr_skip_bytes_q}) < wr_rem_clamped);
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

    // =========================================================================
    // 3. Purely Acyclic Gearbox Datapath:
    //    - TCDM->DRAM: rd_rot (3-stage 8x72b) -> SHARED 6-stage 135B Shifter -> bank_q
    //    - DRAM->TCDM: bank_q -> SHARED 6-stage 135B Shifter -> wr_rot (3-stage 8x72b)
    // =========================================================================
    wire is_tcdm_to_dram = (state_q == ST_TCDM_TO_DRAM);

    // 3a. TCDM->DRAM 3-Stage 8x72b Read De-Rotator: ord[k] = raw[(k + rd_commit_start_ch_q) & 7]
    logic [TCDM_PORTS-1:0][TCDM_DATA_W-1:0] tcdm_rd_words, rd_rot_s1, rd_rot_s2, rd_rot_out;
    logic [TCDM_BATCH_BYTES-1:0][7:0]       commit_bytes;

    always_comb begin
        for (int p = 0; p < TCDM_PORTS; p++) begin
            tcdm_rd_words[p] = tcdm_rsp_valid_i[p] ? tcdm_rsp_rdata_i[p] : port_data_q[p];
        end
        for (int i = 0; i < TCDM_PORTS; i++) begin
            rd_rot_s1[i] = rd_commit_start_ch_q[2] ? tcdm_rd_words[(i + 4) & 7] : tcdm_rd_words[i];
        end
        for (int i = 0; i < TCDM_PORTS; i++) begin
            rd_rot_s2[i] = rd_commit_start_ch_q[1] ? rd_rot_s1[(i + 2) & 7] : rd_rot_s1[i];
        end
        for (int i = 0; i < TCDM_PORTS; i++) begin
            rd_rot_out[i] = rd_commit_start_ch_q[0] ? rd_rot_s2[(i + 1) & 7] : rd_rot_s2[i];
        end
        for (int k = 0; k < TCDM_PORTS; k++) begin
            for (int b = 0; b < TCDM_STRB_W; b++) begin
                commit_bytes[k * TCDM_STRB_W + b] = rd_rot_out[k][b*8 +: 8];
            end
        end
    end

    // 3b. Shared 6-Stage 135-Byte Right-Shifter (reused as Left-Shifter via wire byte-reversal)
    logic [WIN_BYTES-1:0][7:0] sh_in, sh_s5, sh_s4, sh_s3, sh_s2, sh_s1, sh_out;
    logic [5:0]                sh_amt;
    logic [WIN_BYTES-1:0][7:0] wr_win_bytes;

    always_comb begin
        sh_amt = is_tcdm_to_dram ? wr_ptr_q[5:0] : rd_ptr_q[5:0];

        if (!is_tcdm_to_dram) begin
            for (int i = 0; i < DRAM_BEAT_BYTES; i++) sh_in[i]                     = win_b0[i];
            for (int i = 0; i < DRAM_BEAT_BYTES; i++) sh_in[DRAM_BEAT_BYTES + i]   = win_b1[i];
            for (int i = 0; i < B2_BYTES; i++)        sh_in[2*DRAM_BEAT_BYTES + i] = win_b2[i];
        end else begin
            // Reverse commit_bytes[0..71] into top of sh_in[63..134] so right-shift becomes left-shift
            for (int i = 0; i < WIN_BYTES; i++) begin
                if ((WIN_BYTES - 1 - i) < TCDM_BATCH_BYTES)
                    sh_in[i] = commit_bytes[WIN_BYTES - 1 - i];
                else
                    sh_in[i] = 8'd0;
            end
        end

        for (int i = 0; i < WIN_BYTES; i++)
            sh_s5[i] = sh_amt[5] ? ((i + 32 < WIN_BYTES) ? sh_in[i + 32] : 8'd0) : sh_in[i];
        for (int i = 0; i < WIN_BYTES; i++)
            sh_s4[i] = sh_amt[4] ? ((i + 16 < WIN_BYTES) ? sh_s5[i + 16] : 8'd0) : sh_s5[i];
        for (int i = 0; i < WIN_BYTES; i++)
            sh_s3[i] = sh_amt[3] ? ((i +  8 < WIN_BYTES) ? sh_s4[i +  8] : 8'd0) : sh_s4[i];
        for (int i = 0; i < WIN_BYTES; i++)
            sh_s2[i] = sh_amt[2] ? ((i +  4 < WIN_BYTES) ? sh_s3[i +  4] : 8'd0) : sh_s3[i];
        for (int i = 0; i < WIN_BYTES; i++)
            sh_s1[i] = sh_amt[1] ? ((i +  2 < WIN_BYTES) ? sh_s2[i +  2] : 8'd0) : sh_s2[i];
        for (int i = 0; i < WIN_BYTES; i++)
            sh_out[i] = sh_amt[0] ? ((i + 1 < WIN_BYTES) ? sh_s1[i +  1] : 8'd0) : sh_s1[i];

        // Reverse back for TCDM->DRAM write window
        for (int j = 0; j < WIN_BYTES; j++) begin
            wr_win_bytes[j] = sh_out[WIN_BYTES - 1 - j];
        end
    end

    // 3c. DRAM->TCDM 3-Stage 8x72b Channel Rotator: port[p] = pop[(p - tcdm_addr_q[6:4]) & 7]
    logic [TCDM_PORTS-1:0][TCDM_DATA_W-1:0] pop_words, wr_rot_s1, wr_rot_s2, rot_out;
    wire  [2:0]                             wr_rot_amt = 3'd0 - tcdm_addr_q[6:4];

    always_comb begin
        for (int k = 0; k < TCDM_PORTS; k++) begin
            for (int b = 0; b < TCDM_STRB_W; b++) begin
                pop_words[k][b*8 +: 8] = sh_out[k * TCDM_STRB_W + b];
            end
        end
        for (int i = 0; i < TCDM_PORTS; i++) begin
            wr_rot_s1[i] = wr_rot_amt[2] ? pop_words[(i + 4) & 7] : pop_words[i];
        end
        for (int i = 0; i < TCDM_PORTS; i++) begin
            wr_rot_s2[i] = wr_rot_amt[1] ? wr_rot_s1[(i + 2) & 7] : wr_rot_s1[i];
        end
        for (int i = 0; i < TCDM_PORTS; i++) begin
            rot_out[i] = wr_rot_amt[0] ? wr_rot_s2[(i + 1) & 7] : wr_rot_s2[i];
        end
    end

    // Write-enable mask for TCDM->DRAM commit inside 135-byte window
    wire [6:0] commit_nbytes = words_x9(rd_commit_cnt_q);
    wire [7:0] commit_end    = {2'b00, wr_ptr_q[5:0]} + {1'b0, commit_nbytes};
    logic [WIN_BYTES-1:0] wr_win_we;
    always_comb begin
        for (int j = 0; j < WIN_BYTES; j++) begin
            wr_win_we[j] = (8'(j) >= {2'b00, wr_ptr_q[5:0]}) && (8'(j) < commit_end);
        end
    end

    // Pre-compute pop count for DRAM->TCDM (parallel, 0 serial loops)
    wire [3:0] avail_w_floor = bytes_to_words_floor8(avail_bytes_q);
    wire [3:0] rem_w_floor   = rem_to_words_floor8(rem_bytes_tcdm_q);
    wire [3:0] min_w_floor   = (avail_w_floor < rem_w_floor) ? avail_w_floor : rem_w_floor;
    wire [3:0] pop_nwords    = dir_q[1] ? ((min_w_floor != 4'd0) ? 4'd1 : 4'd0) : min_w_floor;
    wire [6:0] pop_nbytes    = words_x9(pop_nwords);

    // Pre-compute issue count for TCDM->DRAM (parallel, 0 serial loops)
    wire [3:0] rem_w_ceil    = rem_to_words_ceil8(rem_bytes_tcdm_q);
    wire [3:0] issue_nwords  = dir_q[1] ? ((rem_w_ceil != 4'd0) ? 4'd1 : 4'd0) : rem_w_ceil;
    wire [6:0] issue_nbytes  = words_x9(issue_nwords);

    // =========================================================================
    // 4. Main Sequential Datapath & FSM
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q              <= ST_IDLE;
            desc_done_o          <= 1'b0;
            dir_q                <= 2'd0;
            dram_addr_q          <= '0;
            tcdm_addr_q          <= '0;
            rem_bytes_tcdm_q     <= 32'd0;
            rem_bytes_dram_q     <= 32'd0;
            dram_rd_inflight_q   <= 3'd0;
            rd_skip_bytes_q      <= 6'd0;
            wr_skip_bytes_q      <= 6'd0;
            wr_rem_bytes_q       <= 32'd0;
            bank_q               <= '0;
            rd_ptr_q             <= 9'd0;
            wr_ptr_q             <= 9'd0;
            wr_issued_blk_q      <= 3'd0;
            wr_done_blk_q        <= 3'd0;
            rd_blk_q             <= 3'd0;
            avail_bytes_q        <= 9'd0;
            hold_valid_q         <= '0;
            hold_addr_q          <= '0;
            port_data_q          <= '0;
            rd_cur_start_ch_q    <= 3'd0;
            rd_commit_start_ch_q <= 3'd0;
            rd_cur_cnt_q         <= 4'd0;
            rd_commit_cnt_q      <= 4'd0;
            rd_commit_pending_q  <= 1'b0;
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
                        dram_rd_inflight_q   <= 3'd0;
                        rd_skip_bytes_q      <= desc_dram_addr_i[5:0];
                        wr_skip_bytes_q      <= desc_dram_addr_i[5:0];
                        wr_rem_bytes_q       <= desc_size_bytes_i;
                        rd_ptr_q             <= {3'd0, desc_dram_addr_i[5:0]};
                        wr_ptr_q             <= {3'd0, desc_dram_addr_i[5:0]};
                        wr_issued_blk_q      <= 3'd0;
                        wr_done_blk_q        <= 3'd0;
                        rd_blk_q             <= 3'd0;
                        avail_bytes_q        <= desc_dir_i[0] ? {3'd0, desc_dram_addr_i[5:0]} : 9'd0;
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
                    logic [TCDM_PORTS-1:0] next_hold_valid;
                    logic [8:0]            next_avail;
                    logic [8:0]            next_rd_ptr;
                    logic [31:0]           next_rem_tcdm;
                    logic [3:0]            wr_done_cnt;

                    next_hold_valid = hold_valid_q & ~tcdm_wr_fire;
                    next_avail      = avail_bytes_q;
                    next_rd_ptr     = rd_ptr_q;
                    next_rem_tcdm   = rem_bytes_tcdm_q;

                    wr_done_cnt = 4'd0;
                    for (int p = 0; p < TCDM_PORTS; p++) begin
                        wr_done_cnt = wr_done_cnt + {3'd0, tcdm_wr_fire[p]};
                    end
                    stat_tcdm_words_o <= stat_tcdm_words_o + {28'd0, wr_done_cnt};

                    // 1. Pop up to 8 aligned 72-bit words from bank_q (already registered)
                    if ((next_hold_valid == '0) && (pop_nwords != 4'd0)) begin
                        logic [2:0] start_ch;
                        start_ch = tcdm_addr_q[6:4];
                        for (int p = 0; p < TCDM_PORTS; p++) begin
                            logic [2:0] k_p;
                            k_p = 3'(p) - start_ch;
                            if ({1'b0, k_p} < pop_nwords) begin
                                next_hold_valid[p] = 1'b1;
                                hold_addr_q[p]     <= dir_q[1] ? tcdm_addr_q
                                                               : (tcdm_addr_q + {25'd0, k_p, 4'd0});
                                port_data_q[p]     <= rot_out[p];
                            end
                        end
                        next_rd_ptr   = next_rd_ptr + {2'b00, pop_nbytes};
                        next_avail    = next_avail  - {2'b00, pop_nbytes};
                        next_rem_tcdm = next_rem_tcdm - {25'd0, pop_nbytes};
                        tcdm_addr_q  <= dir_q[1] ? (tcdm_addr_q + 32'h0000_0100)
                                                 : (tcdm_addr_q + {24'd0, pop_nwords, 4'd0});
                    end

                    // 2. DRAM Read Response -> direct write into bank_q[wr_done_blk_q[1:0]] (0 shifters!)
                    if (dram_rsp_valid_i) begin
                        bank_q[wr_done_blk_q[1:0]] <= dram_rsp_rdata_i;
                        wr_done_blk_q              <= wr_done_blk_q + 3'd1;
                        next_avail                  = next_avail + (9'd64 - {3'd0, rd_skip_bytes_q});
                        rd_skip_bytes_q            <= 6'd0;
                        stat_dram_rd_beats_o       <= stat_dram_rd_beats_o + 32'd1;
                    end

                    // 3. DRAM Read Issue tracking
                    if (dram_rd_issue) begin
                        wr_issued_blk_q  <= wr_issued_blk_q + 3'd1;
                        dram_addr_q      <= dram_addr_q + DRAM_BEAT_BYTES;
                        rem_bytes_dram_q <= (rem_bytes_dram_q >= DRAM_BEAT_BYTES) ?
                                            (rem_bytes_dram_q - DRAM_BEAT_BYTES) : 32'd0;
                    end

                    dram_rd_inflight_q <= dram_rd_inflight_q +
                                          (dram_rd_issue ? 3'd1 : 3'd0) -
                                          (dram_rsp_valid_i ? 3'd1 : 3'd0);

                    hold_valid_q     <= next_hold_valid;
                    rd_ptr_q         <= next_rd_ptr;
                    avail_bytes_q    <= next_avail;
                    rem_bytes_tcdm_q <= next_rem_tcdm;

                    if ((next_rem_tcdm == 32'd0) && (next_hold_valid == '0) &&
                        (dram_rd_inflight_q == 3'd0) && !dram_rsp_valid_i && !dram_rd_issue) begin
                        state_q <= ST_DONE;
                    end
                end

                ST_TCDM_TO_DRAM: begin
                    logic [TCDM_PORTS-1:0] next_hold_valid;
                    logic [8:0]            next_avail;
                    logic [8:0]            next_wr_ptr;
                    logic [2:0]            next_cur_start_ch;
                    logic [3:0]            next_cur_cnt;
                    logic                  next_commit_pending;
                    logic [2:0]            next_commit_start_ch;
                    logic [3:0]            next_commit_cnt;
                    logic [31:0]           next_rem_tcdm;
                    logic [3:0]            rsp_cnt;

                    next_hold_valid      = hold_valid_q;
                    next_avail           = avail_bytes_q;
                    next_wr_ptr          = wr_ptr_q;
                    next_cur_start_ch    = rd_cur_start_ch_q;
                    next_cur_cnt         = rd_cur_cnt_q;
                    next_commit_pending  = 1'b0;
                    next_commit_start_ch = rd_commit_start_ch_q;
                    next_commit_cnt      = rd_commit_cnt_q;
                    next_rem_tcdm        = rem_bytes_tcdm_q;

                    // 1. DRAM Write Issue (reads registered bank_q[rd_blk_q[1:0]] -> 0 shifters!)
                    if (dram_wr_issue) begin
                        logic [6:0] beat_valid_bytes;
                        beat_valid_bytes = 7'd64 - {1'b0, wr_skip_bytes_q};
                        rd_blk_q        <= rd_blk_q + 3'd1;
                        next_avail       = (next_avail >= 9'd64) ? (next_avail - 9'd64) : 9'd0;
                        dram_addr_q     <= dram_addr_q + DRAM_BEAT_BYTES;
                        wr_skip_bytes_q <= 6'd0;
                        wr_rem_bytes_q  <= (wr_rem_bytes_q >= {25'd0, beat_valid_bytes}) ?
                                           (wr_rem_bytes_q - {25'd0, beat_valid_bytes}) : 32'd0;
                        stat_dram_wr_beats_o <= stat_dram_wr_beats_o + 32'd1;
                    end

                    // 2. Stage TCDM read responses into shared port_data_q
                    rsp_cnt = 4'd0;
                    for (int p = 0; p < TCDM_PORTS; p++) begin
                        if (tcdm_rsp_valid_i[p]) begin
                            rsp_cnt = rsp_cnt + 4'd1;
                            port_data_q[p] <= tcdm_rsp_rdata_i[p];
                        end
                    end
                    stat_tcdm_words_o <= stat_tcdm_words_o + {28'd0, rsp_cnt};

                    // 3. Commit completed batch into bank_q[wr_blk .. wr_blk+2] via shared 135B shifter
                    if (rd_commit_pending_q) begin
                        logic [1:0] wb0, wb1, wb2;
                        wb0 = wr_ptr_q[7:6];
                        wb1 = wr_ptr_q[7:6] + 2'd1;
                        wb2 = wr_ptr_q[7:6] + 2'd2;
                        for (int b = 0; b < DRAM_BEAT_BYTES; b++) begin
                            if (wr_win_we[b])
                                bank_q[wb0][b] <= wr_win_bytes[b];
                            if (wr_win_we[DRAM_BEAT_BYTES + b])
                                bank_q[wb1][b] <= wr_win_bytes[DRAM_BEAT_BYTES + b];
                        end
                        for (int b = 0; b < B2_BYTES; b++) begin
                            if (wr_win_we[2 * DRAM_BEAT_BYTES + b])
                                bank_q[wb2][b] <= wr_win_bytes[2 * DRAM_BEAT_BYTES + b];
                        end
                        next_wr_ptr = next_wr_ptr + {2'b00, commit_nbytes};
                        next_avail  = next_avail  + {2'b00, commit_nbytes};
                    end

                    // 4. Track in-flight TCDM read requests
                    if (|hold_valid_q) begin
                        next_hold_valid = hold_valid_q & ~tcdm_rd_fire;
                        if (next_hold_valid == '0) begin
                            next_commit_pending  = 1'b1;
                            next_commit_start_ch = rd_cur_start_ch_q;
                            next_commit_cnt      = rd_cur_cnt_q;
                        end
                    end

                    // 5. Issue next parallel TCDM read batch when ring has >= 72B free
                    if ((next_hold_valid == '0) && (issue_nwords != 4'd0) &&
                        ((next_avail + (next_commit_pending ? 9'(TCDM_BATCH_BYTES) : 9'd0))
                            <= 9'(RING_BYTES - TCDM_BATCH_BYTES))) begin
                        logic [2:0] start_ch;
                        start_ch          = tcdm_addr_q[6:4];
                        next_cur_start_ch = start_ch;
                        next_cur_cnt      = issue_nwords;
                        for (int p = 0; p < TCDM_PORTS; p++) begin
                            logic [2:0] k_p;
                            k_p = 3'(p) - start_ch;
                            if ({1'b0, k_p} < issue_nwords) begin
                                next_hold_valid[p] = 1'b1;
                                hold_addr_q[p]     <= dir_q[1] ? tcdm_addr_q
                                                               : (tcdm_addr_q + {25'd0, k_p, 4'd0});
                            end
                        end
                        tcdm_addr_q   <= dir_q[1] ? (tcdm_addr_q + 32'h0000_0100)
                                                  : (tcdm_addr_q + {24'd0, issue_nwords, 4'd0});
                        next_rem_tcdm  = (next_rem_tcdm >= {25'd0, issue_nbytes}) ?
                                         (next_rem_tcdm - {25'd0, issue_nbytes}) : 32'd0;
                    end

                    hold_valid_q         <= next_hold_valid;
                    rd_cur_start_ch_q    <= next_cur_start_ch;
                    rd_cur_cnt_q         <= next_cur_cnt;
                    rd_commit_pending_q  <= next_commit_pending;
                    rd_commit_start_ch_q <= next_commit_start_ch;
                    rd_commit_cnt_q      <= next_commit_cnt;
                    rem_bytes_tcdm_q     <= next_rem_tcdm;
                    wr_ptr_q             <= next_wr_ptr;
                    avail_bytes_q        <= next_avail;

                    if ((next_rem_tcdm == 32'd0) && (next_hold_valid == '0) &&
                        !next_commit_pending && (next_avail == 9'd0)) begin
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
