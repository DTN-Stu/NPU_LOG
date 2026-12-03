# Hướng dẫn hiểu nhanh `snax_llm_sequencer` (Kiến trúc 3 Sub-FSM)

`snax_llm_sequencer` là **"nhạc trưởng"** của toàn bộ NPU subsystem. Khi CPU gửi cấu hình một tác vụ (GEMM, FlashAttention, V-Transpose, Readback hoặc DMA đơn thuần) và bật xung `start_i`, Sequencer sẽ tự động điều khiển đồng thời **DMA**, **Streamer đọc A/W**, **Core tính toán**, **Softmax/Quantizer** và **Write-Out** cho đến khi xong việc rồi bật `done_o`.

---

## 1. Cấu trúc 4 file RTL

Để code gọn, dễ đọc và dễ bảo trì, Sequencer được tách thành **1 top-level wrapper** và **3 Sub-FSM chạy song song**:

| File | Module | Nhiệm vụ chính |
|---|---|---|
| `snax_llm_sequencer.sv` | `snax_llm_sequencer` | Top-level wrapper: giữ nguyên port giao tiếp với hệ thống, nối dây giữa 3 Sub-FSM và giữ các tín hiệu debug cho testbench. |
| `snax_seq_cmp_fsm.sv` | `snax_seq_cmp_fsm` | **Sub-FSM 1 (Compute):** Quản lý vòng lặp bài toán, tính tham số khởi đầu (`CMP_PARAM_INIT`), điều khiển Streamer & Core, tạo causal mask. |
| `snax_seq_dr_fsm.sv` | `snax_seq_dr_fsm` | **Sub-FSM 2 (Drain):** Xả kết quả từ Core Port-B ra Write-Out, giữ nhịp `OUT_PIPE_CREDITS = 4` và chống ghi đè WAR. |
| `snax_seq_dma_fsm.sv` | `snax_seq_dma_fsm` | **Sub-FSM 3 (DMA):** Phân xử yêu cầu DMA (Weight/KV Ring, Activation Ping-Pong, Output Ping-Pong, Standalone WB) và quản lý `KV-Pin`. |

```mermaid
flowchart LR
    CPU["CPU / Config"] -->|start_i, cfg_*| TOP["snax_llm_sequencer (Wrapper)"]
    subgraph TOP_IN["3 Sub-FSM chạy song song"]
        CMP["Sub-FSM 1: Compute\n(snax_seq_cmp_fsm)"]
        DR["Sub-FSM 2: Drain\n(snax_seq_dr_fsm)"]
        DMA["Sub-FSM 3: DMA\n(snax_seq_dma_fsm)"]
    end
    CMP -->|"drain_start_pulse\nsm_drain_req"| DR
    DR -->|"dr_busy\ngemm_beat_ok"| CMP
    CMP -->|"w_release_credit\nmacro_a_rel / o_flush_commit"| DMA
    DMA -->|"w_ready_tiles\na_buf_ready / o_buf_wb_busy"| CMP
    CMP -->|act/wt/core/sfu/v/rd ctrl| CORE["Streamers + Core + SFU"]
    DR -->|Port-B drain + key_mask| CORE
    DMA -->|dma_req_*| DMA_HW["Gearbox DMA Engine"]
```

---

## 2. Sequencer hỗ trợ 5 chế độ nào?

Tùy vào `cfg_dma_wb_i` và `cfg_op_mode_i`, Sequencer chạy 1 trong 5 luồng:

1. **Standalone DMA (`cfg_dma_wb_i == 1`):** Copy dữ liệu thẳng giữa DRAM ↔ TCDM thông qua DMA (`CMP_DMA_WB_ISSUE` → `CMP_DMA_WB_WAIT`).
2. **GEMM Output-Stationary (`cfg_op_mode_i == 2'b00`):** Nhân ma trận 4 vòng lặp `M_macro → N_16 → M_sub → K_TILES`, có hỗ trợ:
   - Nạp Weight theo **Ring Buffer** (`NUM_RING_SLOTS = 4`) và tái sử dụng Weight qua nhiều hàng `M_sub`.
   - Nạp Activation A và đẩy Output O theo **Macro-DMA Ping-Pong** (2 buffer luân phiên).
   - Xả Port-B cuốn chiếu (**Rolling Drain**) và xuất FP16 / FP4 / Fused V-Transpose.
3. **FlashAttention + GQA + Online Softmax (`cfg_op_mode_i == 2'b01`):**
   - Vòng lặp `h_kv → h_grp → Q_macro → qi → dvi → kj`.
   - Tính `Q×K^T` (`CMP_ATTN_QK_*`) → xả Softmax (`CMP_ATTN_SM_DRAIN`) → tính `P×V` (`CMP_ATTN_PV_*`) → xả Output O (`CMP_ATTN_PV_DRAIN`).
   - Hỗ trợ **KV-Pinning** (ghim K/V vào TCDM để các query head dùng chung không phải đọc lại DRAM) và **Causal Mask** động.
4. **Hardware V-Transpose + LogQ (`cfg_op_mode_i == 2'b10`):** Đọc ma trận V từ TCDM, chuyển vị qua transpose buffer, lượng tử hóa LogQ và ghi lại (`CMP_V_LAUNCH` → `CMP_V_RUN`).
5. **TCDM FP16 Readback + Requantize (`cfg_op_mode_i == 2'b11`):** Đọc FP16 từ TCDM, requantize rồi ghi ra (`CMP_RD_LAUNCH` → `CMP_RD_RUN`).

---

## 3. Vai trò chi tiết của từng Sub-FSM

### Sub-FSM 1: `snax_seq_cmp_fsm` — "Bộ não tính toán"
- **Khởi tạo tham số (`CMP_PARAM_INIT` - 12 chu kỳ):** Thay vì dùng nhiều bộ nhân 32×32 tốn diện tích, khi nhận `start_i`, FSM đi qua 12 bước (`PINIT_N = 12`) dùng chung **duy nhất 1 bộ nhân 16×16** để tính sẵn các hằng số kích thước (stride, số byte chunk A/O, `sz_kv0_q`, `kt_stride_q`, ...).
- **Khởi tạo buffer O (`CMP_O_INIT`):** Dùng lại chính bộ nhân 16×16 đó để tính địa chỉ đầu cho macro tile O.
- **Điều phối tính toán:** Phát xung `act_start_o`, `wt_start_o`, `core_start_o` cho từng K-tile hoặc Attention block; khi xong 1 tile đầu ra thì phát `drain_start_pulse` sang Sub-FSM 2 để xả kết quả.
- **Báo hiệu giải phóng bộ nhớ cho DMA:**
  - Dùng xong 1 slot Weight/KV trên Ring → phát `w_release_credit_pulse`.
  - Dùng xong 1 macro-buffer A → phát `macro_a_rel_pulse`.
  - Xả xong 1 macro-buffer O → phát `o_flush_commit_pulse`.

### Sub-FSM 2: `snax_seq_dr_fsm` — "Người gác cổng xả kết quả"
Module này rất gọn (3 trạng thái: `DR_IDLE`, `DR_WAIT_D1`, `DR_RUN`), làm 3 việc quan trọng:
1. **Xả Port-B:** Khi nhận `drain_start_pulse_i`, lần lượt yêu cầu Core xả từng hàng (`tile_drain_req_o`, `tile_drain_idx_o`) kèm `tile_clear_on_drain_o = 1` để xóa accumulator chuẩn bị cho tile tiếp theo.
2. **Giữ ống xả không bị tràn (`OUT_PIPE_CREDITS = 4`):** Đếm số beat đang bay trong pipeline Write-Out (`inflight_out_cnt_q`). Chỉ phát lệnh drain tiếp khi `inflight_out_cnt_q < 4` và `core_out_fifo_ready_i == 1`.
3. **Chống lỗi ghi đè WAR (`gemm_beat_ok_o`):** Trong lúc tile cũ đang xả dở, nếu tile mới bắt đầu chạy vào Core, `gemm_beat_ok_o` chỉ cho phép Core ghi kết quả mới vào hàng `cnt_gbeat_i` khi hàng đó **đã xả xong** (`cnt_gbeat_i < dr_slot_q`), đảm bảo không bao giờ ghi đè dữ liệu chưa kịp xả.

### Sub-FSM 3: `snax_seq_dma_fsm` — "Người vận chuyển DRAM ↔ TCDM"
Module này chỉ có 2 trạng thái (`DMA_IDLE`, `DMA_INFLIGHT`) và phân xử 4 loại yêu cầu DMA theo thứ tự ưu tiên mỗi khi `dma_window_active` bật:
1. **Ưu tiên 1 — Standalone WB (`DMA_TAG_WB`):** Khi `cfg_dma_wb_i == 1`.
2. **Ưu tiên 2 — Đẩy Output O ra DRAM (`DMA_TAG_O`):** Khi một buffer Ping-Pong O đã được Compute chốt (`o_buf_wb_busy_q[sel] == 1`).
3. **Ưu tiên 3 — Nạp Activation/Q (`DMA_TAG_A`):** Khi một buffer Ping-Pong A đang trống (`a_buf_ready_q[sel] == 0`) và còn macro-tile để nạp trước.
4. **Ưu tiên 4 — Nạp Weight / KV (`DMA_TAG_W`):** Khi Ring Buffer còn slot trống (`w_free_credits_q > 0`). Nếu bật `cfg_attn_kv_pin_i`, DMA nạp đủ K/V của `h_kv` một lần rồi **ghim lại** (`kv_pin_hkv_done_q = 1`) để các `h_grp` sau dùng lại mà không tốn băng thông DRAM.

---

## 4. Ba cơ chế giúp chạy nhanh và an toàn (Che độ trễ DMA)

1. **Ring Buffer 4 slot (`NUM_RING_SLOTS = 4`) cho Weight / KV:**
   - `DMA` có `w_free_credits_q` (ban đầu = 4). Cứ nạp xong 1 tile vào TCDM thì `w_free_credits_q` giảm 1 và `w_ready_tiles_q` tăng 1.
   - `Compute` thấy `w_ready_tiles_q > 0` là chạy ngay; dùng xong 1 tile thì phát `w_release_credit_pulse` để `DMA` nạp tiếp tile mới vào slot vừa trống.
2. **Ping-Pong 2 buffer cho Activation (A) và Output (O):**
   - Trong lúc `Compute` đọc **Buffer A0** và tích lũy vào **Buffer O0**, `DMA` có thể song song nạp trước dữ liệu cho **Buffer A1** hoặc đẩy kết quả cũ từ **Buffer O1** ra DRAM.
3. **Tính sẵn tham số + Con trỏ tịnh tiến (Tối ưu diện tích & Timing 600 MHz):**
   - Toàn bộ phép nhân kích thước lớn chỉ chạy tuần tự qua **1 bộ nhân 16×16** trong `CMP_PARAM_INIT` / `CMP_O_INIT`, kết quả lưu vào các thanh ghi (`a_full_bytes_q`, `a_rem_bytes_q`, `sz_kv0_q`, `kt_stride_q`, ...).
   - Khi chạy vòng lặp, địa chỉ DRAM và TCDM được cập nhật bằng phép **cộng tịnh tiến** (`+= stride`) và phép nhân nhỏ 5-bit (`mul_u32_u5`), loại bỏ hoàn toàn cây nhân 32×32 và đường tổ hợp dài giúp đóng timing dễ dàng.

---

## 5. Luồng chạy một bài toán từ đầu đến cuối

1. **Nhận lệnh:** CPU cấu hình `cfg_*` và kích `start_i = 1`.
2. **Khởi tạo (12 chu kỳ):** `u_cmp_fsm` vào `CMP_PARAM_INIT`, tính trước các kích thước/stride và đánh thức `u_dma_fsm` (`dma_window_active = 1`).
3. **Chạy song song:**
   - `u_dma_fsm` nạp trước Weight/KV vào Ring và Activation vào buffer Ping-Pong.
   - `u_cmp_fsm` thấy đủ dữ liệu là chạy Streamer + Core, không cần chờ DMA nạp hết cả layer.
   - Mỗi khi xong 1 output tile, `u_dr_fsm` tự động xả cuốn chiếu ra Write-Out/TCDM; `u_dma_fsm` đẩy tiếp macro O ra DRAM.
4. **Kết thúc:** Khi mọi vòng lặp compute đã xong, `u_dr_fsm` xả hết dữ liệu (`dr_busy_o == 0`, `inflight_out_cnt_q == 0`) và `u_dma_fsm` ghi xong hết ra DRAM (`dma_busy_q == 0`, `o_buf_wb_busy_q == 0`), `u_cmp_fsm` chuyển từ `CMP_WAIT_DONE` sang `CMP_DONE` và bật `done_o = 1`.
