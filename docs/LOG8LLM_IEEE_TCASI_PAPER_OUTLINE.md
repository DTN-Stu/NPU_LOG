# Đề cương Chi tiết Bài báo IEEE TCAS-I: **Log8LLM**

> **Tên đề xuất (Working Title):**  
> *Log8LLM: An End-to-End 72-Bit Log8-FP4 Edge LLM Accelerator with Multiplier-Less Streaming Quantization and Exp-Free Log-Domain FlashAttention*
>
> **Định dạng đích:** IEEE Transactions on Circuits and Systems I: Regular Papers (**IEEE TCAS-I**)  
> **Độ dài dự kiến:** **12 – 14 trang** (chuẩn 2 cột `IEEEtran`)  
> **Tổng hợp tài nguyên bài báo:** **16 Công thức**, **14 Hình vẽ**, **7 Bảng biểu**, **~30–35 Tài liệu tham khảo**

---

## TỔNG QUAN CẤU TRÚC & PHÂN BỔ TRANG

| Phần | Tiêu đề | Số trang dự kiến | Vai trò chiến lược trong bài báo |
| :--- | :--- | :---: | :--- |
| **Title & Abstract** | Tiêu đề, Tóm tắt & Index Terms | ~0.3 trang | Khóa ngay định vị *Algorithm–Circuit–System Co-Design* + số liệu định lượng nổi bật |
| **Section I** | Introduction | ~1.5 trang | Đặt bài toán, chỉ ra 3 điểm nghẽn rời rạc của SoTA, giới thiệu tổng quan Log8LLM và 4 Contributions |
| **Section II** | Background & Motivation | ~1.5 trang | Chứng minh định lượng vì sao `FP16/BF16`, `FP8`, `MXFP4`, `NVFP4`, `SoftEx` đều bị kẹt ở ít nhất 1 trục (Accuracy / Circuit PPA / Long-Context DRAM) |
| **Section III** | Log8-FP4 Arithmetic & Exp-Free Attention Co-Design | ~2.5 trang | Nền tảng toán học cho `[C1]` (72-bit Log8-FP4, 3-Term CSD), `[C2]` (1-Pass SLQ), và `[C3]` (Exp-Free FlashAttention + đồng bộ mũ 8-bit) |
| **Section IV** | Hardware Microarchitecture & End-to-End System Integration | ~3.5 trang | Thiết kế mạch chi tiết mức cổng/RTL cho `[C1]–[C3]` và tích hợp hệ thống Native 72-bit `[C4]` (trọng tâm *Circuits & Systems* của TCAS-I) |
| **Section V** | Experimental Results & State-of-the-Art Comparison | ~3.8 trang | Kiểm chứng RTL, Zero-Shot PTQ Accuracy, Circuit PPA 7nm, System PPA, End-to-End Evaluation (4 thí nghiệm), và Bảng so sánh SoTA |
| **Section VI** | Conclusion | ~0.3 trang | Tóm tắt ngắn gọn thành tựu định lượng và hướng mở rộng |
| **References** | Tài liệu tham khảo | ~0.8 trang | ~30–35 bài báo chuẩn (IEEE TCAS-I, JETCAS, JSSC, ISSCC, ISCA, MICRO, NeurIPS, ICML) |

---

## ABSTRACT (~200–250 từ)

### Nội dung & Lập luận (cấu trúc 5 câu chuẩn IEEE)
1. **Bối cảnh & Vấn đề:** Triển khai các mô hình ngôn ngữ lớn (LLM) trên thiết bị biên bị chặn đồng thời bởi băng thông DRAM ở pha Decode, lưu lượng ma trận Attention bậc hai $O(L^2)$ ở pha Prefill ngữ cảnh dài, và chi phí diện tích/công suất lớn của các đơn vị nhân hệ số tỉ lệ, lượng tử hóa động và tính hàm mũ $\exp(\cdot)$.
2. **Đề xuất cốt lõi:** Giới thiệu **Log8LLM**, bộ tăng tốc Edge LLM đầu-cuối đồng thiết kế ở ba tầng thuật toán–mạch–hệ thống xoay quanh định dạng gói thống nhất **72-bit Log8-FP4 (`4.5 bit/phần tử`)** cho chế độ **Zero-Shot PTQ** không cần tinh chỉnh lại trọng số.
3. **Đổi mới mạch (`[C1]–[C3]`):** (i) Thay bộ nhân scale FP8 và bộ cộng dồn FP32 bằng phép cộng số nguyên kết hợp bộ nhân 3-term Canonical Signed Digit (CSD) và bộ tích lũy INT32 D-Latch phân tách cổng xung nhịp 16b+16b; (ii) Bộ lượng tử hóa động 1-pass trực tuyến không dùng bộ nhân, bộ chia hay barrel shifter; (iii) Kiến trúc FlashAttention miền logarit không dùng `exp()` với bộ tái tỉ lệ Shift-CSD 8 lane và đồng bộ mũ 8-bit trực tuyến cho kích thước khối linh hoạt ($B_K = 64/128$).
4. **Tích hợp hệ thống (`[C4]`):** Hệ thống nhớ đệm `288 KB` Native 72-bit chia hai cụm kết hợp bộ DMA chuyển đổi độ rộng bus (`512b DRAM ↔ 8×72b SRAM`), khối xử lý phi tuyến 8-lane trên chip (`RMSNorm, RoPE, Residual, SwiGLU`), khối chuyển vị nhánh Value trực tuyến và bộ điều phối tile thống nhất.
5. **Kết quả định lượng:** Trên công nghệ ASAP7 7nm và kiểm chứng RTL-in-the-Loop trên `Llama-3.2-1B` (`0.999765` logits cosine similarity), giảm `21.3%` diện tích và `25.8%` công suất MAC so với `NVFP4-FP32-FF`; giảm năng lượng toàn hệ thống `3.38×–4.51×` (Prefill `L=512`), `3.56×` (Decode) và tới `8.70×–13.92×` ở Prefill `64K` so với các kiến trúc đối chứng cùng tài nguyên.

---

## SECTION I — INTRODUCTION (~1.5 trang)

### 1. Nội dung & Mạch lập luận (Logic hình phễu 4 đoạn)
- **Đoạn 1 (Bối cảnh Edge LLM):** Sự dịch chuyển của các LLM nhỏ gọn (`Llama-3.2-1B/3B`, `Qwen2.5-1.5B`) xuống thiết bị biên đòi hỏi phần cứng phải xử lý hiệu quả cả hai pha đối nghịch: **Prefill** (nhạy về mật độ tính toán và bùng nổ lưu lượng $O(L^2)$ ở ngữ cảnh dài) và **Decode** (nghẽn tuyệt đối bởi băng thông đọc trọng số và KV-cache từ DRAM).
- **Đoạn 2 (3 khoảng trống chưa được giải quyết đồng thời bởi các nghiên cứu trước):**
  1. *Nhóm kiến trúc 16-bit/8-bit Edge (tiêu biểu `SoftEx`, `Tambe`, `FLASH-D`):* Trọng số và KV-cache kích thước lớn gây nghẽn DRAM ở pha Decode; kiến trúc dị thể kiểu `SoftEx` dùng Softmax 3 lượt truy cập SRAM tách rời không hỗ trợ FlashAttention và vẫn đẩy `RMSNorm/LayerNorm` cùng một phần `GELU` về lõi CPU.
  2. *Nhóm lượng tử hóa 4-bit / Microscaling (`MXFP4`, `NVFP4`, `MiX`, `OFQ-LLM`, `BitMoD`, `MicroScopiQ`):* `MXFP4` (`E8M0`) suy giảm chất lượng Zero-Shot PTQ do bước nhảy tỉ lệ $2^1$ quá thô; `MiX`/`OFQ-LLM` yêu cầu nhóm hỗn hợp hoặc metadata ngoại lệ bất quy tắc; `NVFP4` (`E4M3`) giữ được độ chính xác nhưng kéo theo gánh nặng mạch lớn (bộ nhân scale FP8×FP8 + bộ cộng dồn FP32 FF trong mảng MAC, cùng 17 bộ nhân + 16 barrel shifter trong bộ lượng tử hóa 1-pass). Đặc biệt, như `SageAttention3` và `FlashAttention-4` gần đây chỉ ra, khi nhân ma trận rút xuống 4-bit, chính khối `exp()` và bước lượng tử hóa xác suất lại trở thành nút cổ chai thống trị.
  3. *Nhóm tăng tốc Attention chuyên biệt (`ITA`, `ConSmax`, `FuseMax`, `FLASH-D`):* `ITA` và `ConSmax` bắt buộc QAT/fine-tuning lại mô hình (không chạy Zero-Shot PTQ); `FLASH-D` và `FuseMax` chỉ tăng tốc nhân Attention mà thiếu nén KV-cache 4-bit và thiếu khối phi tuyến đầu-cuối.
- **Đoạn 3 (Giải pháp đề xuất — Log8LLM):** Giới thiệu triết lý đồng thiết kế xoay quanh **một định dạng thống nhất 72-bit Log8-FP4**, nối liền mạch từ GEMM $\rightarrow$ Lượng tử hóa $\rightarrow$ Exp-Free FlashAttention $\rightarrow$ SFU trên nền bộ nhớ Native 72-bit.
- **Đoạn 4 (Liệt kê 4 Đóng góp cốt lõi `[C1]–[C4]`):**
  - **`[C1]` Định dạng 72-bit Log8-FP4 & Mạch MAC 3-Term CSD kết hợp Bộ tích lũy 1W2R D-Latch Phân tách Cổng Xung nhịp:** Đề xuất định dạng microscaling 72-bit (16 phần tử FP4 `E2M1` + 8-bit hệ số tỉ lệ **Log8** độ phân giải $1/8$ octave), giữ độ chính xác Zero-Shot PTQ ngang `NVFP4`. Biến phép nhân scale FP8 thành phép cộng số nguyên 8-bit + bộ nhân phần lẻ 3-term CSD + dịch bit sang `Q16.16`; thay bộ tích lũy FP32 FF bằng INT32 1W2R D-Latch tích hợp phân tách cổng xung nhịp 16b+16b theo mở rộng dấu (`-43.8%` chuyển mạch latch, bảo toàn bit tuyệt đối), xóa ảo bằng cờ trạng thái và bộ chuẩn hóa trễ sang FP16. Tổng hợp 7nm giảm `21.3%` diện tích (`8,418.6` so với `10,692.3 µm²`) và `25.8%` công suất so với `NVFP4-FP32-FF`.
  - **`[C2]` Bộ lượng tử hóa động 1-Pass Streaming không bộ nhân, không bộ chia, không barrel shifter:** Lượng tử hóa khối 16 phần tử FP16 sang 72-bit Log8-FP4 trong 1 lượt quét (2 tầng pipeline) chỉ bằng trích bit logarit 8-bit, cây so sánh max 8-bit và phép trừ so ngưỡng hằng — loại bỏ hoàn toàn 17 bộ nhân, 16 barrel shifter và LUT nghịch đảo của bộ lượng tử hóa `NVFP4` (cùng chuẩn 1-pass $B=16$), đồng thời giảm số thanh ghi đường ống từ `256` xuống `144` FF.
  - **`[C3]` Kiến trúc Exp-Free Log-Domain FlashAttention:** Loại bỏ hoàn toàn khối tính `exp()` phần cứng và bước lượng tử hóa xác suất rời bằng cách ánh xạ trực tiếp điểm $QK^T$ (`Q16.16`) sang gói xác suất 72-bit và cập nhật trực tuyến $(\Delta\ell, \Delta m)$ trong 1 lượt quét (`0` lượt ghi/đọc ma trận $S$ qua SRAM/DRAM); tái tỉ lệ ma trận đầu ra trung gian $O$ trên đường nạp bằng 8 lane Shift-CSD (không `exp()`, không nhân FP32) và trì hoãn phép chia $1/\ell$ về đúng 1 lần cuối hàng; kết hợp đồng bộ mũ 8-bit trực tuyến theo khối con (`0` chu kỳ phạt) hỗ trợ kích thước khối linh hoạt $B_K = 64/128$.
  - **`[C4]` Hệ thống đầu-cuối Native 72-bit & Luồng dữ liệu hợp nhất:** Bộ nhớ đệm `288 KB` Native 72-bit hỗ trợ double-buffering chuẩn kết hợp mạng liên kết thưa 34 cổng và DMA chuyển đổi độ rộng bus (`512b DRAM ↔ 8×72b SRAM`) triệt tiêu chi phí căn lề 4.5-bit; tích hợp khối SFU 8-lane trên chip (`RMSNorm, RoPE, Residual, SwiGLU`) nối trực tiếp qua skid FIFO, bộ chuyển vị $16\times 16$ trực tuyến cho nhánh Value, và bộ điều phối tile thống nhất tự động duyệt toàn bộ lát chiều đầu chú ý $d_h$ không ngắt CPU.

### 2. Hình ảnh
- **Fig. 1 — Motivational Energy & Memory Bottleneck Breakdown:** Biểu đồ cột chồng năng lượng (`DRAM + SRAM + Logic`) của 1 tầng `Llama-3.2-1B` ở **Decode (`N_KV=1024`)** và **Prefill ngữ cảnh dài (`L=4096`)** cho `FP16`, `FP8`, `NVFP4_Unfused` vs. `Log8LLM`.
  - *Tại sao cần:* Chứng minh ngay ở trang đầu tiên rằng Decode bị chi phối `>97%` bởi DRAM (cần 4.5-bit), còn Prefill ngữ cảnh dài bị thống trị bởi DRAM spill $O(L^2)$ của Unfused Attention (cần FlashAttention).
- **Fig. 2 — Algorithm–Circuit–System Co-Design Overview:** Sơ đồ 3 tầng liên kết `[C1]`–`[C4]` xoay quanh định dạng 72-bit Log8-FP4.
  - *Tại sao cần:* Giúp reviewer nắm trọn kiến trúc toàn bài báo trong 15 giây trước khi vào phần toán học.

### 3. Paper cần trích dẫn
- Vaswani et al. (*NeurIPS'17*), Llama-3 (Meta *2024*), Qwen2.5 (*2024*).
- `SoftEx` (*IEEE JETCAS'25*), `FLASH-D` (*2025*), `FuseMax` (*MICRO'24*), `ITA` (*ISLPED'23*), `ConSmax` (*2024*), `Softermax` (*ASPLOS'21*).
- OCP `MXFP4` (*2023*), NVIDIA `NVFP4` (*2024*), `SageAttention3` (*NeurIPS'25*), `FlashAttention-4` (*2026*), `OFQ-LLM` (*IEEE TCAS-I'25*), `BitMoD` (*2024*), `MicroScopiQ` (*2024*), `MiX` (*2025*).

---

## SECTION II — BACKGROUND & MOTIVATION (~1.5 trang)

### 1. Nội dung & Mạch lập luận
- **II-A. Đặc trưng tải Edge LLM (Prefill vs. Decode & GQA):**
  - Tóm tắt luồng tính toán 6 giai đoạn của 1 tầng Decoder (`RMSNorm`, `QKV + RoPE`, `GQA Attention`, `O_proj + Residual`, `SwiGLU FFN`, `Down + Residual`).
  - Phân tích sự đối nghịch Prefill (cường độ tính toán cao, $S$ tăng $O(L^2)$) và Decode ($M=1$, nghẽn băng thông DRAM, GQA tái sử dụng KV giữa $G = H_q / H_{kv}$ head).
- **II-B. Xung đột giữa Độ chính xác Zero-Shot PTQ và Chi phí Mạch ở 4-bit Microscaling:**
  - Phân tích vì sao `MXFP4 (E8M0)` bước nhảy $2^1$ mất độ phân giải nặng ở ngoại lệ activation, còn `NVFP4 (E4M3)` phải trả giá bằng 3 tầng mạch: bộ nhân scale FP8×FP8 + bộ cộng dồn FP32 FF trong MAC, và 17 bộ nhân + 16 barrel shifter + LUT trong bộ lượng tử hóa 1-pass (lưu ý làm rõ **cả `NVFP4` lẫn `Log8-FP4` với $B=16$ đều là 1-pass streaming, không mất 2 lượt đọc SRAM** — thắng thua nằm ở chi phí mạch số học).
- **II-C. Điểm nghẽn của Kiến trúc Softmax Tách rời (`SoftEx`-style) & Nhu cầu Đồng thiết kế:**
  - Chỉ ra cơ chế Online Softmax 2-pass của `SoftEx` vẫn đòi hỏi **3 lượt truy cập SRAM** cho mỗi phần tử ($S$ đọc 2 lần, $P$ ghi 1 lần), không hỗ trợ Online $O$-Rescaling ở phần cứng (tràn $S$ ra DRAM khi vượt `288 KB` SRAM ở $L > 384$), và phải đẩy `RMSNorm/RoPE` cùng một phần `GELU` về lõi CPU.

### 2. Công thức, Hình ảnh & Bảng biểu
- **Eq. (1):** Định nghĩa Online FlashAttention chuẩn (cập nhật $m^{(j)}$, $\ell^{(j)}$, $\alpha^{(j)} = e^{m^{(j-1)} - m^{(j)}}$, và $O^{(j)} = \text{diag}(\alpha^{(j)}) O^{(j-1)} + \tilde{P}^{(j)} V^{(j)}$).
  - *Tại sao cần:* Làm cơ sở đối chiếu trực tiếp để Section III chỉ ra cách triệt tiêu $\exp(\cdot)$ và bộ nhân FP32.
- **Eq. (2):** Công thức giải mã 3 định dạng khối: `MXFP4` ($2^{e}$), `NVFP4` ($2^{e-7}(1+m/8)$), và `Log8-FP4` ($2^{e/8}$).
  - *Tại sao cần:* Làm rõ cấu trúc toán học khác biệt dẫn đến đơn giản hóa phần cứng.
- **Fig. 3 — Scale Granularity vs. Hardware Cost Trade-off:** (a) Tổn hao chất lượng / PPL giữa `MXFP4`, `NVFP4` và `Log8-FP4`; (b) So sánh chi phí phép toán giữa `NVFP4 + SoftEx` và `Log8LLM`.
  - *Tại sao cần:* Chứng minh bước mũ $1/8$ octave nằm đúng điểm tối ưu Pareto.
- **Table I — Qualitative Architectural Comparison:** So sánh định tính theo 6 tiêu chí (`Format`, `Zero-Shot PTQ`, `Scale-Mul-Free MAC`, `Mul-Free 1-Pass Quant`, `Exp-Free FlashAttn`, `End-to-End SFU`) giữa `SoftEx`, `ITA`, `FLASH-D`, `OFQ-LLM`, `BitMoD/MicroScopiQ`, `NVFP4` và `Log8LLM`.
  - *Tại sao cần:* Khẳng định khoảng trống duy nhất mà Log8LLM lấp đầy.

### 3. Paper cần trích dẫn
- Dao et al. (*FlashAttention-2, ICLR'24*), Milakov & Gimelshein (*2018*), `SoftEx` (*JETCAS'25*), `SageAttention3` (*NeurIPS'25*), `FlashAttention-4` (*2026*), OCP MX (*2023*), `OFQ-LLM` (*TCAS-I'25*), `HiKV` (*TCAS-I'26*), `LowPowerViT` (*TCAS-I'25*), `DiP` (*TCAS-I'25*).

---

## SECTION III — LOG8-FP4 ARITHMETIC & EXP-FREE ATTENTION CO-DESIGN (~2.5 trang)

### III-A. Định dạng 72-bit Log8-FP4 & Phép nhân Tích vô hướng 3-Term CSD (`[C1]`)
- **Nội dung & Lập luận:**
  - Trình bày biểu diễn gói 72-bit (`16 × E2M1 + 8-bit signed Log8`, dải động $2^{-16}$ đến $2^{+15.875}$ với độ mịn $2^{1/8} \approx 1.0905$).
  - Chứng minh tích vô hướng khối 16 phần tử tách thành: tích nguyên $P_{\text{int}}$, cộng mũ $e_A + e_B = 8q + r$, nhân phần lẻ $2^{r/8} \approx m_r/32$ qua **3-term CSD** (tối đa 3 số hạng dịch-cộng, sai số đỉnh $1.65\%$ tại $r=4$), và dịch bit theo $q$ về lưới `Q16.16`.
- **Công thức:**
  - **Eq. (3):** Biểu diễn giải mã Log8-FP4:
    $$x_i = (-1)^{s_i} \cdot \text{E2M1}(m_i) \cdot 2^{e/8}, \qquad i \in \{0,\dots,15\},\; e \in [-128, 127]$$
  - **Eq. (4):** Tách mũ tích vô hướng khối:
    $$\sum_{k=0}^{15} a_k w_k = \left(\sum_{k=0}^{15} \hat{a}_k \hat{w}_k\right) \cdot 2^{(e_A + e_B)/8} = P_{\text{int}} \cdot 2^{q} \cdot 2^{r/8}, \qquad q = \lfloor (e_A + e_B)/8 \rfloor,\; r = (e_A + e_B) \bmod 8$$
  - **Eq. (5):** Xấp xỉ 3-Term CSD cho $2^{r/8}$:
    $$P_{\text{scaled}} = P_{\text{int}} \cdot \frac{m_r}{32}, \qquad m_r \in \{32, 35, 38, 41, 46, 49, 54, 59\} \text{ cho } r = 0,\dots,7$$
- **Bảng:**
  - **Table II — 3-Term CSD Approximation Table for $2^{r/8}$ ($r=0\dots 7$):** Giá trị chính xác $2^{r/8}$, mã $m_r/32$, biểu thức dịch-cộng 3 số hạng, và sai số tương đối `%`.
  - *Tại sao cần:* Chứng minh bằng toán học độ chính xác cao của bộ nhân scale không dùng bộ nhân phần cứng.

### III-B. Thuật toán Lượng tử hóa 1-Pass không Bộ nhân / Chia / Shifter (`[C2]`)
- **Nội dung & Lập luận:**
  - Dùng xấp xỉ logarit Mitchell trên định dạng IEEE FP16 ($|x| = 2^{E-15}(1 + M/2^{10})$): $8\log_2|x| \approx \{E, M[9:7]\} - 120$.
  - Biến phép chia chuẩn hóa $|x_i|/S$ và bước tính scale khối $x_{\max}/6$ thành **chỉ phép trừ số nguyên 8-bit** và **so sánh 7 ngưỡng hằng cố định** (chiếu trung điểm số học của E2M1 qua hàm logarit), giữ đúng chuẩn 1-pass streaming $B=16$.
- **Công thức:**
  - **Eq. (6):** Mã logarit 8-bit trích trực tiếp từ dây bit FP16 (0 cổng logic):
    $$\mu_i = \begin{cases} 0, & E_i = 0 \\ \{E_i[4:0],\, M_i[9:7]\}, & 1 \le E_i \le 30 \end{cases}$$
  - **Eq. (7):** Tính scale khối và khoảng cách lượng tử hóa:
    $$e_{\text{blk}} = \text{clip}_{[-128, 127]}(\mu_{\max} - 140), \qquad \Delta_i = \mu_{\max} - \mu_i \;\xrightarrow{\text{7 const thresholds}}\; \text{mag}_i \in \{0,\dots,7\}$$
- **Algorithm 1 — 1-Pass Multiplier-Less Streaming Log-Quantization:** Mã giả 2 giai đoạn trên 16 phần tử FP16 đầu vào đồng thời.
  - *Tại sao cần:* Làm rõ cơ chế 1-pass 0-mul/0-div/0-shifter cho cả phần mềm tham chiếu và phần cứng.

### III-C. Exp-Free FlashAttention & Đồng bộ số mũ trực tuyến cho $B_K = 64/128$ (`[C3]`)
- **Nội dung & Lập luận:**
  - Hấp thụ hằng số $\frac{\log_2 e}{\sqrt{d_h}}$ vào ma trận trọng số $W_Q$ khi lượng tử hóa offline để chuyển $\exp(S/\sqrt{d_h})$ sang $2^{\tilde{S}}$ mà vẫn tương đương toán học.
  - Chứng minh **tự triệt tiêu hoàn toàn** của cả cực đại hàng $m$ và mẫu số $\ell$ khi lượng tử hóa $P_b$ ở quy ước scale chưa chuẩn hóa $S_P = 2^{\tilde{s}_{\text{bmax}} - m}/6$, biến bước sinh xác suất `E2M1` thành chỉ phép trừ nguyên $d_t = \tilde{s}_{\text{bmax}} - \tilde{s}_t$ so với 7 ngưỡng Q16.16 cố định.
  - Đổi tái tỉ lệ $O$ và $\ell$ sang **Shift-CSD** bằng cách lượng tử hóa $\Delta m = m_{\text{old}} - m_{\text{new}}$ về bước $1/8$ octave, trì hoãn phép chia $1/\ell$ về cuối hàng.
  - Trình bày cơ chế **đồng bộ số mũ 8-bit trực tuyến**: lưu bảng dấu vết $\text{snap}[q][b]$ sau mỗi khối con $b$, khi sang pha $P \cdot V$ chỉ cần cộng bù $\Delta m_{\text{tile}}[q] - \text{snap}[q][b]$ trực tiếp vào byte mũ $e_{P,b}$ (`0` chu kỳ phạt), giúp hỗ trợ kích thước khối lớn $B_K = 64/128$ mà không cần đọc sửa SRAM.
- **Công thức:**
  - **Eq. (8):** Hấp thụ hằng số tỉ lệ vào $W_Q$: $\tilde{W}_Q = \frac{\log_2 e}{\sqrt{d_h}} W_Q \implies \exp\!\left(\frac{QK^T}{\sqrt{d_h}}\right) = 2^{\tilde{Q}K^T}$.
  - **Eq. (9):** Chứng minh triệt tiêu $m, \ell$ khi sinh mã FP4 xác suất (0 `exp()`):
    $$\frac{\tilde{p}_t}{S_P} = \frac{2^{\tilde{s}_t - m}/\ell}{2^{\tilde{s}_{\text{bmax}} - m}/(6\ell)} = 6 \cdot 2^{-(\tilde{s}_{\text{bmax}} - \tilde{s}_t)} = 6 \cdot 2^{-d_t}$$
  - **Eq. (10):** Hệ số mũ khối xác suất và đóng góp mẫu số:
    $$e_P = \text{round}\big(8(\tilde{s}_{\text{bmax}} - m)\big) - 21, \qquad \Delta \ell_b = 2^{e_P/8} \sum_{t=0}^{15} \text{E2M1}(m_t)$$
  - **Eq. (11):** Cập nhật tái tỉ lệ trực tuyến $O$ và $\ell$ bằng Shift-CSD (`8q_m + r_m = round(8·dm)`):
    $$O_{\text{new}} = \left((O_{\text{old}} \ggg |q_m|) \cdot \frac{m_{r_m}}{32}\right) + \tilde{P}_b V_b, \qquad \ell_{\text{new}} = \left((\ell_{\text{old}} \ggg |q_m|) \cdot \frac{m_{r_m}}{32}\right) + \Delta \ell_b$$
  - **Eq. (12):** Đồng bộ số mũ 8-bit trực tuyến cho khối con $b \in \{0,\dots,B_K/16 - 1\}$:
    $$e_{P,b}^{\text{eff}} = \text{clip}_{[-128, 127]}\!\Big(e_{P,b} + \big(\Delta m_{\text{tile}}[q] - \text{snap}[q][b]\big)\Big)$$
- **Fig. 4 — Exp-Free Log-Domain FlashAttention Dataflow & Multi-Sub-Block Exponent Alignment:** Minh họa trực quan dòng dữ liệu $QK^T \rightarrow$ gói 72-bit $P_b$ + bảng $\text{snap}$ $\rightarrow$ bù mũ $\Delta e_{P,b}$ trước $P\cdot V$ + tái tỉ lệ $O$ bằng Shift-CSD cho $B_K=64$.
  - *Tại sao cần:* Kết nối trực tiếp chứng minh toán học sang luồng phần cứng `[C3]`.

### 4. Paper cần trích dẫn
- Mitchell (*IRE Trans. EC, 1962*), `Softermax` (*ASPLOS'21*), `SoftEx` (*JETCAS'25*), Dao et al. (*FlashAttention-2, ICLR'24*), `FLASH-D` (*2025*).

---

## SECTION IV — HARDWARE MICROARCHITECTURE & END-TO-END SYSTEM INTEGRATION (~3.5 trang)

> **Quy tắc trình bày chuẩn TCAS-I:** Diễn đạt toàn bộ bằng khái niệm kiến trúc/mạch và độ rộng bit (`72-bit`, `Q16.16`, `256-bit`, `512-bit`, `FP20`); **không dùng tên biến/tín hiệu nội bộ RTL** trong thân bài chính.

### IV-A. Kiến trúc Tổng thể & Hệ thống Nhớ Native 72-bit (`[C4]`)
- Mô tả 5 phân hệ chính: Lõi 256-MAC (`16 lane × 16 dot-product`), Bộ nhớ đệm **288 KB Native 72-bit SRAM** (`32 banks × 1024 × 72-bit` đồng nhất hỗ trợ double-buffering chuẩn), Mạng liên kết chéo thưa 34 cổng, **DMA chuyển đổi độ rộng bus (512-bit DRAM $\leftrightarrow$ 8×72-bit SRAM)**, và cụm Ngoại vi/Phi tuyến (**SFU** 8-lane, bộ lượng tử hóa **SLQ** 16-lane, khối chuyển vị Value $16\times 16$, và **Top Controller** thống nhất).
- **Fig. 5 — Top-Level Architecture of Log8LLM Accelerator:** Sơ đồ khối toàn hệ thống có ghi rõ đầy đủ độ rộng bit từng đường bus và số bank SRAM.
  - *Tại sao cần:* Làm bản đồ phần cứng tham chiếu cho toàn bộ Section IV.

### IV-B. Mảng MAC 3-Term CSD & Bộ tích lũy 1W2R D-Latch Phân tách Cổng Xung nhịp (`[C1]`)
- Phân tích đường ống 2 tầng: (i) 16 bộ nhân LUT FP4 + cây cộng nén 4:2 song song bộ cộng mũ 8-bit + bộ nhân 3-term CSD + bộ dịch hai chiều sang `Q16.16`; (ii) Cộng dồn INT32 trên bộ đệm **1W2R D-Latch (1 KB)**.
- Chi tiết 3 kỹ thuật tiết kiệm năng lượng không mất mát: **Phân tách cổng xung nhịp 16b+16b theo mở rộng dấu** (ngắt xung 16 bit cao khi bằng bit dấu của 16 bit thấp, chỉ lưu 1 bit cờ, giảm `43.8%` chuyển mạch latch), **Xóa ảo theo hàng bằng bit cờ trạng thái**, và **Bộ chuẩn hóa trễ sang FP16** kèm đường bypass `Q16.16` cho $QK^T$ và đầu ra $O$ trung gian.
- **Fig. 6 — Microarchitecture of Log8-FP4 MAC Lane & Split 16b+16b Clock-Gated 1W2R D-Latch Accumulator:** Sơ đồ chi tiết từng tầng pipeline, cổng ICG 16b+16b, và bộ chuẩn hóa trễ.
  - *Tại sao cần:* Minh họa trực tiếp cơ sở vật lý của mức giảm `21.3%` diện tích và `25.8%` công suất.

### IV-C. Bộ lượng tử hóa 1-Pass Streaming SLQ (`[C2]`)
- Chi tiết kiến trúc 2 tầng pipeline nhận 256-bit FP16/chu kỳ (Stage 1: trích 8-bit log + cây max 4 tầng; Stage 2: trừ hằng + 16 bộ trừ 8-bit + so 7 ngưỡng hằng ra gói 72-bit).
- So sánh cấu trúc song song với bộ lượng tử hóa động `NVFP4` (cùng 1-pass $B=16$, 2 tầng pipeline) để chỉ rõ vị trí 17 bộ nhân, 16 barrel shifter và LUT nghịch đảo bị triệt tiêu.
- **Fig. 7 — Circuit Comparison: NVFP4 Dynamic Quantizer vs. Proposed Multiplier-Less SLQ Encoder:** Sơ đồ đối chiếu hai khối đặt cạnh nhau.
  - *Tại sao cần:* Khẳng định sự tinh gọn cực độ của `[C2]`.

### IV-D. Khối Exp-Free FlashAttention, Bộ tái tỉ lệ 8-Lane CSD & Bảng đồng bộ mũ (`[C3]`)
- Chi tiết 3 phân hệ nối tiếp: (1) Bộ sinh xác suất 72-bit miền Logarit (độ trễ 2 chu kỳ, vòng phản hồi cực đại khép kín 1 chu kỳ); (2) Bộ nạp lại & tái tỉ lệ trực tuyến 8-lane Shift-CSD đọc 256-bit `Q16.16`, tái tỉ lệ theo tích lũy $\Delta m$ và đóng gói 512-bit vào D-Latch, tích hợp bảng dấu vết 8 khối con xuất giá trị bù 8-bit cộng bão hòa vào byte mũ của `P_tile`; (3) Bộ tích lũy mẫu số $\ell$ và bộ tra nghịch đảo 32 mục dùng chung tính $1/\ell$ một lần ở cuối hàng.
- **Fig. 8 — Exp-Free FlashAttention Microarchitecture:** Sơ đồ chi tiết 3 phân hệ của `[C3]` cùng đường bù mũ trực tuyến cho $P\cdot V$.
  - *Tại sao cần:* Cho thấy rõ cách tái sử dụng kiến trúc dịch-CSD ở mọi phép tái tỉ lệ Attention.

### IV-E. Khối SFU trên chip, Chuyển vị Value trực tuyến & Top Controller Thống nhất (`[C4]`)
- **Khối SFU 8-lane đường ống sâu:** Dùng chung bộ nhân và bộ cộng nội bộ có độ chính xác mở rộng (8-bit mũ chống tràn, 11-bit mantissa), hỗ trợ trọn gói **RMSNorm** (2 lượt quét, tính $1/\sqrt{x}$ Newton-Raphson dùng chung ALU), **RoPE**, **Residual Addition**, và **SwiGLU** (xấp xỉ Sigmoid tuyến tính từng khúc không bộ nhân).
- **Luồng hợp nhất & Chuyển vị Value:** Nối thẳng đầu ra GEMM qua skid FIFO 16 mục (kèm bảo vệ dòng tràn 5 chu kỳ) vào **SFU** rồi lượng tử hóa về 72-bit SRAM; nhánh $V_{\text{proj}}$ đi qua bộ đệm chuyển vị $16\times 16$ trực tuyến trước khi lượng tử hóa thành KV-cache.
- **Top Controller thống nhất trên chip:** Điều phối 4 chế độ vận hành (GEMM, GEMM chia nhỏ chiều $K$, FlashAttention $QK^T$, và FlashAttention $P\cdot V$ tự động duyệt qua toàn bộ các lát chiều đầu $d_h$ và khối $B_K=64$ không ngắt CPU), ánh xạ đồng nhất cả Prefill và Decode (gom nhóm Q-head trong GQA).
- **Fig. 9 — FlashAttention Mode On-Chip Dataflow & Multi-Slice Execution Flow (Prefill & GQA Decode, $B_K = 64$):** Sơ đồ kiến trúc luồng dữ liệu **trọng tâm ở chế độ FlashAttention** (đóng góp dataflow cốt lõi ở mức hệ thống), kèm khung hợp nhất GEMM/SFU:
  - **(a) Vòng lặp FlashAttention tối thiểu hóa lưu lượng bộ nhớ (`Zero-DRAM & Score-Zero-SRAM Loop`):** Mô tả từng bước di chuyển gói tin trên chip: (1) $QK^T$ đọc $Q, K$ (`1×72b` / `16×72b`) tạo điểm $S$ (`512b`) trong `1W2R D-Latch` rồi đẩy thẳng (`512b (S)`, **0 ghi SRAM/DRAM**) sang `Exp-Free Softmax`; (2) `Exp-Free Softmax` phát gói xác suất nén `72b (P_tile)` qua `Unified Write-Out` lưu gọn vào TCDM để tái sử dụng `4×–8×` cho các lát chiều đầu $d_h$ thông qua `Act. / Q / P_tile` Streamer (**0 lưu lượng DRAM**), đồng thời cấp `11b (Δm)` sang `CSD O-Rescaler` và `32b (Δℓ)` sang `Denom. Accum. & 1/ℓ`; (3) Trong pha $P\cdot V$ đa lát chiều $d_h$ với $B_K=64$, `Shared 256b Read` tái nạp `O_32b` qua `CSD O-Rescaler` để dịch-CSD thành `512b (O_32b')` nạp lại `1W2R D-Latch` đồng thời cấp `8b (Δe_P)` lên mảng MAC 16-lane để đồng bộ số mũ khối $P$ liên lát; (4) Kết thúc hàng $K$, `21b (1/ℓ)` chuẩn hóa lần cuối tại `Lazy FP16 Drain Normalizer` (`512b → 256b FP16`) trước khi nén SLQ ghi về TCDM.
  - **(b) Đường ống GEMM $\parallel$ SFU / V-Transpose & GQA Grouping:** Tóm tắt luồng nạp DMA $\parallel$ Compute cho các lớp tuyến tính (Prefill & GQA Decode), minh họa `Top Controller` khép kín cả 6 giai đoạn Transformer không nghẽn CPU.
  - *Tại sao cần:* Làm nổi bật đúng đóng góp sáng tạo về **dataflow trong chế độ FlashAttention** — khác biệt hẳn các NPU chỉ nối tuần tự GEMM $\rightarrow$ SFU — cho thấy cách phần cứng giữ trọn $S$ và $P_{\text{tile}}$ trên chip, tái cân bằng $O_{32\text{b}}$ bằng dịch-CSD, và đồng bộ số mũ $P$ qua nhiều lát $d_h$/$B_K=64$ mà không phình dung lượng SRAM.

### 3. Paper cần trích dẫn
- `SoftEx` (*JETCAS'25*), `RedMulE` (*IEEE TC'23*), `TCASI_LowPowerViT` (*2025*), `TCASI_HiKV` (*2026*).

---

## SECTION V — EXPERIMENTAL RESULTS & COMPARISON (~3.8 trang)

### V-A. Experimental Setup, End-to-End RTL Verification & Analytical Model Calibration
- **Thiết lập EDA:** Tổng hợp trên **ASAP7 7nm** (TT, $0.7\text{ V}$, $25^\circ\text{C}$), tần số đích **600 MHz** *(chốt đúng theo tần số đóng timing sạch toàn hệ thống sau tổng hợp)*, `256 MACs/chu kỳ` (`1 MAC = 2 OPs`), `288 KB` SRAM (`0.0602 pJ/b rd`, `0.0667 pJ/b wr`, `1.60 mW` leak), **LPDDR5-6400** (`25.6 GB/s`, `9.0 pJ/bit`), công suất **SAIF-annotated** kèm clock-gating đồng nhất.
- **Kiểm chứng chức năng RTL:**
  - Hạt nhân FlashAttention đạt `64/64` gói Prefill và `4/4` gói Decode khớp bit tuyệt đối (`B_K=16`), và `53/64` khớp bit tuyệt đối ở chế độ `B_K=64` (11 gói còn lại trong sai số $\le 1$-LSB FP4).
  - **RTL-in-the-Loop trên `Llama-3.2-1B`:** Chạy trọn vẹn Layer 0 (`d=2048, d_ff=8192, H_q=32, H_kv=8, d_h=64`, trọng số thực 34.2 MB) trên mô phỏng RTL rồi nối vào 15 tầng PyTorch còn lại $\rightarrow$ **5/5 Top-5 token trùng khớp hoàn toàn FP16**, độ tương đồng cosine trên toàn bộ `128,256` logits đạt **`0.999765`**.
- **Hiệu chuẩn mô hình hệ thống với RTL:** Đối chiếu mô hình phân tích với mô phỏng RTL đầy đủ 6 giai đoạn của 1 tầng Transformer (`B_K=64`, `500 MHz, 25.6 GB/s`) và GEMM kích thước lớn (`K=2048, N=2048`).
- **Table III — RTL-to-Model Calibration Summary:** Đối chiếu số chu kỳ RTL thật (`940,124` Prefill / `43,803` Decode) vs. mô hình Python (sai số Attention `-1.29%`, Prefill tổng `-6.54%`, Decode tổng `-3.83%`).
  - *Tại sao cần:* Bảo chứng độ chính xác vật lý cho các thí nghiệm quy mô mô hình lớn `1B–8B` ở V-E.

### V-B. Algorithm & Zero-Shot PTQ Accuracy Evaluation
- Đánh giá trên `Llama-3.2-1B`, `Llama-3.2-3B`, `Llama-3.1-8B`, `Qwen2.5-1.5B` ở chế độ Zero-Shot PTQ, so sánh `FP16/BF16`, `FP8 (E4M3)`, `NVFP4 (g=16, E4M3)`, `MXFP4 (g=16, E8M0)` và **Log8-FP4 Full System** (+ đối chiếu số liệu công bố `MiX`, `OFQ-LLM`, `BitMoD`).
- **Table IV — Zero-Shot PTQ Perplexity (WikiText-2, C4) & 6-Task Commonsense Accuracy (PIQA, HellaSwag, WinoGrande, ARC-e/c, BoolQ).**
  - *Tại sao cần:* Chứng minh Log8-FP4 + 3-Term CSD + Exp-Free FlashAttention + SFU giữ chất lượng ngang `NVFP4` và vượt `MXFP4` mà không cần QAT.

### V-C. Circuit & Micro-Architecture PPA Evaluation (ASAP7 7nm)
- **Table V — Iso-256-MAC Core PPA Ablation (`[C1]`):** 6 cấu hình bóc tách từng yếu tố (`MXFP4-FP32-FF`, `NVFP4-FP32-FF`, `NVFP4-INT32-Lazy-FF`, `Log8-INT32-Lazy-FF`, **`Log8-INT32-Lazy-Latch [Ours]`**, `Log8-FP32-FF`) + `FP8-E4M3-FP32-FF` & `FP16-FP32-FF` (Area, SAIF Power, `fJ/MAC`, Critical Path).
  - *Tại sao cần:* Tách bạch chính xác lợi ích mạch của `[C1]` ngay trên cùng công nghệ 7nm.
- **Table VI — 16-Lane 1-Pass Quantizer (`[C2]`) & Non-Linear Engine (`[C3]` vs. `SoftEx` 7nm):**
  - Phần (a): **Log8 SLQ** vs. **NVFP4 Dynamic Quantizer** vs. **FP8 Quantizer** (Area, SAIF Power, Critical Path, số Mul/Shifter/LUT).
  - Phần (b): Tổng hợp mã nguồn gốc `SoftEx` (16-lane BF16, cùng ranh giới datapath tính toán, SAIF trên cùng tập điểm $S$ của `Llama-3.2-1B`), báo cáo đồng thời **`[C3]` Only vs. `SoftEx` (Softmax-only, tách nhánh GELU qua báo cáo phân cấp)** và **`[C3] + SFU` vs. `SoftEx` (Full)** (chú thích giữ `SoftEx` ở BF16 là so sánh thận trọng có lợi cho baseline).
  - *Tại sao cần:* Chứng minh trực diện bằng số tổng hợp 7nm thật cho `[C2]` và `[C3]`.

### V-D. System-Level PPA & Area/Power Breakdown
- Báo cáo diện tích tổng (`mm²`), công suất SAIF (`mW`), thông lượng hiệu dụng (`GOPS`), **On-Chip `TOPS/W` (Logic + 288 KB SRAM)** và **`TOPS/mm²`** cho `GEMM`, `FlashAttention`, `Full Layer`.
- **Fig. 10 — System-Level Area and SAIF-Annotated Power Breakdown (7 Subsystems @ ASAP7 7nm)** *(kèm ảnh Floorplan/Layout nếu hoàn tất PnR)*.
  - *Tại sao cần:* Xác nhận phần overhead hệ thống gọn nhẹ và cung cấp dữ liệu đầu vào minh bạch cho bảng SoTA.

### V-E. End-to-End System Performance & Energy Evaluation (Iso-Resource)
- **Quy tắc chuẩn hóa:** `256 MACs`, `288 KB SRAM` (chia đôi cụm), `LPDDR5 25.6 GB/s`, **Iso-SFU dùng chung (`1.35 mW` đo thật 7nm)**, double-buffering chuẩn trên tất cả các cấu hình, GQA công bằng, 1-pass streaming quant, 3D blocking tối ưu. So sánh 4 hệ thống trên cùng trục dấu phẩy động Zero-Shot PTQ: **`FP16/BF16_Unfused`**, **`FP8_Unfused`**, **`NVFP4_Unfused`**, **`Log8LLM_Full`**.
- **Eq. (13)–(16):** Mô hình tính chu kỳ chồng lấp DMA/Compute, tổng năng lượng ($E_{\text{logic}} + E_{\text{SRAM,dyn+leak}} + E_{\text{DRAM}}$), Normalized Energy và Geometric Mean.
- **4 Thí nghiệm & 4 Hình vẽ:**
  1. **Fig. 11 (Exp 1) — Multi-Model Normalized Energy (Stacked: DRAM + SRAM + Logic) & Speedup + Geomean:** 4 LLM (`Llama-3.2-1B`, `Qwen2.5-1.5B`, `Llama-3.2-3B`, `Llama-3.1-8B`), Prefill `L=512` & Decode `N_KV=1024` (kiểu `OFQ-LLM` Fig. 17). *Điểm nhấn:* Prefill giảm năng lượng **`3.38×–4.51×`** vs `FP16`, **`1.87×–2.12×`** vs `FP8`, và **`1.06×–1.15×`** vs `NVFP4_Unfused`; Decode tăng tốc **`3.45×–3.51×`** và giảm năng lượng **`3.56×`** vs `FP16` (`~2.0×` vs `FP8`).
  2. **Fig. 12 (Exp 2) — 6-Stage Runtime & Energy Breakdown (`Llama-3.2-1B`):** Tách tỷ trọng 6 giai đoạn giữa 4 hệ thống (kiểu `SoftEx` Fig. 11/13), chứng minh SFU giữ phi tuyến `< 1%`, `[C3]` cắt gần `10×` năng lượng Attention ngay từ `L=512` (`65.7 → 6.7 µJ/t`), và `[C1]+[C2]` chi phối `~80%` FFN/Down.
  3. **Fig. 13 (Exp 3) — Long-Context Scaling (`L = 128 → 64K`):** Prefill (`Log8LLM` giữ năng lượng gần phẳng `743 → 1,128 µJ/t`, giảm **`2.52× → 8.70×`** vs `NVFP4_Unfused` và **`5.93× → 13.92×`** vs `FP16`, cắt **`326× → 2,600×`** DRAM Attention) và Decode (nén DRAM/token ở `64K` từ `3.82 GB` xuống **`1.07 GB`**, giảm **`3.54×`** vs `FP16` và **`1.77×`** vs `FP8`).
  4. **Fig. 14 (Exp 4) — DRAM Bandwidth Sensitivity (`8.0 → 32.0 GB/s`):** Từ LPDDR4X đến LPDDR5-6400 cho Prefill & Decode.
- **Thảo luận ngắn (Discussion):** Trích dẫn `SageAttention3` và `FlashAttention-4` để phân tích rằng ngay cả khi `NVFP4` được bổ sung FlashAttention thì chi phí mạch `exp()`, bộ lượng tử hóa xác suất 17-mul và bộ tái tỉ lệ FP32 vẫn là nút cổ chai mạch mà `[C1]–[C3]` giải quyết triệt để.

### V-F. Comparison with State-of-the-Art
- **Table VII — Comprehensive Comparison with State-of-the-Art Edge Accelerators:** So sánh với `SoftEx` (*JETCAS'25*), `OFQ-LLM` (*TCAS-I'25*), `HiKV` (*TCAS-I'26*), `ITA` (*ISLPED'23*), `LowPowerViT` (*TCAS-I'25*), `FLASH-D` (*2025*), `Tambe` (*JSSC'23*), `BitMoD`/`MicroScopiQ`, đầy đủ 10 cột chuẩn hóa bao gồm **On-Chip `TOPS/W`** và **`TOPS/mm²`** (cả Raw lẫn Tech-Normalized).
  - *Tại sao cần:* Khẳng định vị thế học thuật tổng thể trên đúng hệ quy chiếu On-Chip của cộng đồng phần cứng.

---

## SECTION VI — CONCLUSION (~0.3 trang)

### Nội dung & Lập luận
- Tóm tắt lại đóng góp đồng thiết kế xoay quanh định dạng 72-bit Log8-FP4 (`[C1]–[C4]`), nối kết mạch số học tiết kiệm diện tích/năng lượng với hệ thống Edge LLM đầu-cuối đạt độ chính xác Zero-Shot PTQ cao và mở rộng tốt tới `64K` ngữ cảnh.
- Định hướng mở rộng tương lai: tích hợp thêm kỹ thuật chọn lọc/nén thưa KV-cache theo khối nhằm giảm tiếp băng thông DRAM cho Decode ở ngữ cảnh siêu dài (`> 64K`).

---

## PHỤ LỤC DÀNH CHO TÁC GIẢ (KHÔNG ĐƯA VÀO BẢN THẢO CHÍNH)

### A. Ánh xạ Tên Mô-đun RTL & File Hệ thống
- **`[C1]` MAC & Latch:** [log8_fp4_mac_array.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/log8_fp4_mac_array.sv), [log8_fp4_arith_units.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/log8_fp4_arith_units.sv), [log8llm_acc_buffer.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/log8llm_acc_buffer.sv), [log8llm_normalizer.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/log8llm_normalizer.sv).
- **`[C2]` SLQ vs NVFP4:** [slq_encoder.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/slq_encoder.sv) vs [nvfp4_dyn_quantizer.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/nvfp4_dyn_quantizer.sv).
- **`[C3]` Exp-Free FlashAttention:** [softmax_requantizer.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/softmax_requantizer.sv), [o32_preload_rescaler.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/o32_preload_rescaler.sv), [l_accumulator.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/l_accumulator.sv).
- **`[C4]` System & Dataflow:** [log8llm_top.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/log8llm_top.sv), [log8llm_dma.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/log8llm_dma.sv), [snax_llm_sfu_opt_pipe.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/snax_llm_sfu_opt_pipe.sv), [snax_transpose_buffer.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/snax_transpose_buffer.sv), [log8llm_tile_fsm.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/log8llm_tile_fsm.sv).
- **RTL Testbenches:** [tb_log8llm_flash_attn.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/tb_log8llm_flash_attn.sv), [tb_log8llm_full_layer.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/tb_log8llm_full_layer.sv), [tb_log8llm_llama3_1b.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/tb_log8llm_llama3_1b.sv), [tb_log8llm_llm_bench.sv](file:///c:/Users/nguyen/Desktop/NPU_LOG/01_snax_llm_fp4_subsystem/tb_log8llm_llm_bench.sv).
- **Evaluation Scripts:** [08_system_models/model_evaluation/](file:///c:/Users/nguyen/Desktop/NPU_LOG/08_system_models/model_evaluation) (`hw_params_7nm.json`, `hw_configs.py`, `sim_kernels.py`, `layer_runner.py`, `calibrate_rtl.py`, `run_experiments.py`, `plot_paper_figs.py`).

### B. Ngân hàng Tài liệu Tham khảo trong `99_refer_paper/`
- [SoftEx_2412.06321.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/SoftEx_2412.06321.pdf) (*IEEE JETCAS'25*)
- [OFQ-LLM](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/OFQ-LLM_Outlier-Flexing_Quantization_for_Efficient_Low-Bit_Large_Language_Model_Acceleration.pdf) (*IEEE TCAS-I'25*)
- [TCASI_HiKV_2607.22389.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/TCASI_HiKV_2607.22389.pdf) (*IEEE TCAS-I'26*)
- [TCASI_LowPowerViT_2510.14393.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/TCASI_LowPowerViT_2510.14393.pdf) (*IEEE TCAS-I'25*)
- [TCASI_DiP_2412.09709.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/TCASI_DiP_2412.09709.pdf) (*IEEE TCAS-I'25*)
- [TCASI_TinyFormer_2311.01759.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/TCASI_TinyFormer_2311.01759.pdf) (*IEEE TCAS-I'24*)
- [FLASH-D_2505.14201.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/FLASH-D_2505.14201.pdf), [FuseMax_2406.10491.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/FuseMax_2406.10491.pdf), [ITA_2307.03493.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/ITA_2307.03493.pdf), [ConSmax_2402.10930.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/ConSmax_2402.10930.pdf), [Softermax_2103.09301.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/Softermax_2103.09301.pdf), [BitMoD_2411.11745.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/BitMoD_2411.11745.pdf), [MicroScopiQ_2411.05282.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/MicroScopiQ_2411.05282.pdf), [Cambricon-LLM_2409.15654.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/Cambricon-LLM_2409.15654.pdf), [FlightLLM_2401.03868.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/FlightLLM_2401.03868.pdf), [Tender_2406.12930.pdf](file:///c:/Users/nguyen/Desktop/NPU_LOG/99_refer_paper/Tender_2406.12930.pdf).

### C. Checklist Việc Cần Làm Trước Khi Viết Bản Thảo
- [x] Hoàn thiện RTL `log8llm_top.sv` (`B_K=64` + đồng bộ mũ 8-bit) & xác minh Verilator (`tb_log8llm_flash_attn`, `tb_log8llm_full_layer`, `tb_log8llm_llama3_1b`).
- [x] Hiệu chuẩn bộ mô phỏng `08_system_models/model_evaluation/` (`FP16`, `FP8`, `NVFP4`, `Log8LLM`, Iso-SFU `1.35 mW`, sai số `-3.83%` Decode / `-6.54%` Prefill).
- [ ] Cập nhật `plot_paper_figs.py` để vẽ **Fig. 12 (6-Stage Breakdown từ `exp4_1_stage_breakdown.csv`)** thay cho hình `fig4_3_ablation_ladder` cũ, và mở rộng dải vẽ **Fig. 13** lên tới `64K` trong `run_experiments.py` / `plot_paper_figs.py`.
- [ ] Chạy **Synthesis ASAP7 7nm + SAIF Power** cho: `log8llm_top.sv` (chốt tần số đóng timing `500/600 MHz` + breakdown 7 phân hệ), `slq_encoder` vs. `nvfp4_dyn_quantizer` vs. `fp8_dyn_quantizer`, `[C3]` vs. `SoftEx (BF16)` (Full & tách `LANE_ACC` qua hierarchy), và `FP8` / `FP16` 256-MAC arrays $\rightarrow$ nạp vào `hw_params_7nm.json` và chạy lại `run_experiments.py`.
- [ ] Chạy **GPU Zero-Shot PTQ Evaluation** (`/home/nguyen/qenv`) lấy đầy đủ **Table IV** (WikiText-2/C4 PPL + 6 tác vụ Zero-Shot trên 4 LLM).
