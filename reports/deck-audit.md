# Kiểm tra deck "AI_Compression_Final_Project.pdf" (11 slide)

_Đối chiếu từng con số với `kaggle_out/colab3/results.csv` (5 clip, 768), `kaggle_out/conf_sweep.csv` (4 clip), `kaggle_out/bench1024/overview.csv` (6 clip, 1024), `kaggle_out/bench1024/neural_attempt.csv`._

**Kết luận ngắn: nội dung đúng về định hướng và trung thực về giới hạn, nhưng có 2 lỗi số liệu có thể bị bắt tại buổi bảo vệ, 4 chỗ thiếu, và 1 hàng trong bảng bị sai dấu.**

---

## 1. Những gì đã đúng (khớp số đo, không cần sửa)

| Slide | Nội dung | Nguồn khớp |
|---|---|---|
| 3–4 | Kiến trúc: x265 medium · GOP 8 · 3 B-frame; restorer 0.71 M; input (t, t−1); loss L1 + 0.5·MSE layer-6; detector đóng băng | đúng như code (`Restorer`, `DetFeat`) |
| 5 | 5 clip 05@1, 05@301, 09@1, 09@151, 02@1; train trên 02/04/10/11/13; T4 | đúng |
| 6 | x265 tuned CRF38 0.031/30.28/43.23/49.79/48.05/40.88; +AQ 0.033/30.42/43.76/50.41/48.56/41.12; +restorer 0.031/29.79/43.64/53.65/50.71/41.52 | khớp từng số với `colab3/results.csv` |
| 6 | "Recall +3.87, AP50 +2.66, PSNR −0.50" | khớp |
| 7 | Bảng quét conf 0.25/0.35/0.45/0.55; "restorer 46.91 @0.35 vs base 46.01 @0.25 = +0.90" | khớp `conf_sweep.csv` (nhưng xem S2) |
| 8 | ROI: plate +0.06 / +0.16; QP ±6 −3.61; QP ±3 +AQ −0.49/−0.72, kèm Recall tương ứng | khớp phân tích matched-bpp |
| 9 | Số của bảng 1024 (raw, tuned 30/34, AQ, +restorer, neural q=1.0) | khớp `bench1024/overview.csv` |
| 10 | Detection-loss restorer −13.5 HOTA / −15.0 Recall / −2.4 dB; "claims to avoid" | khớp `resD2` |
| 11 | Bốn kết luận, có ghi rõ phạm vi 576×768 và việc 1024 không tái lập | khớp |

---

## 2. Phải sửa

### S1 · bpp của neural codec không cùng đại lượng với bpp của x265 (nặng)

Slide 9 đặt "Neural codec q=1.0 → bpp 0.153" cạnh "x265 tuned → 0.049" trên cùng một trục. bpp của x265 là **số byte thật của file** chia cho (khung × cao × rộng). bpp của TA-DVC là **tốc độ ước lượng từ likelihood của entropy model** — chính repo của phương pháp đó ghi rõ đây là proxy, chưa phải bitstream thật.

Hệ quả: cột bpp của hàng neural không so được trực tiếp với các hàng còn lại. Nếu không nói ra, đó là lỗi phương pháp, và người phản biện đúng khi bắt.

**Sửa:** thêm một dòng dưới bảng: *"x265 bpp = measured file size; neural bpp = rate proxy estimated from the entropy model's likelihoods (no arithmetic coder), so the two columns are not the same quantity."* Hoặc tách hàng neural sang một khối riêng có ghi chú.

### S2 · Slide 7 và slide 6 không cùng một lần đo (nặng)

Hai slide đứng cạnh nhau nhưng số liệu từ hai cấu hình khác nhau:

| | Slide 6 | Slide 7 |
|---|---|---|
| số clip | 5 | **4** (02@1 không có track trong file quét) |
| nền x265 | **tuned** (medium/bf3) | **anchor** (veryfast/zerolatency) |
| restorer | **v2** (6000 iter) | **v1** (1500 iter) |

Vì thế base ở slide 6 là 43.23 còn base ở slide 7 là 46.01 — cùng tên "x265", khác hẳn nhau. Người chấm sẽ hỏi ngay: "vì sao cùng x265 mà 43 vs 46?". Và "+0.90 HOTA" ở slide 7 không phải là gain của bộ restorer đang trình bày ở slide 6.

**Sửa (chọn một):**
- (a) Rẻ nhất: ghi rõ dưới bảng slide 7: *"earlier restorer (1500 iters), anchor base, 4 clips — not the same run as the table on the previous slide"*. Trung thực nhưng làm yếu thông điệp.
- (b) Đúng nhất: chạy lại quét conf trên track của bộ restorer v2 (cần ~15–20 phút GPU: một lượt track 4–5 clip rồi re-score ở 4 ngưỡng). Khi đó slide 6 và 7 khớp nhau và "+0.9 HOTA" đứng cùng cặp số.

### S2 · ĐÃ GIẢI QUYẾT — quét lại trên đúng run của slide 6

Đã chạy lại: dựng restorer v2 y như slide 6 (bank 800 mẫu, 6000 iter, cùng seed), encode tuned CRF 38 trên 5 clip, track cả hai bên, rồi re-score tại 4 ngưỡng. Dòng nền trùng khít slide 6 (43.23 HOTA / 49.79 Recall / bpp 0.031), nên hai slide giờ cùng một lần đo.

| conf | x265 HOTA | +restorer HOTA | ΔHOTA | ΔRecall | ΔMOTA | FP_dist |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 43.23 | 43.79 | +0.56 | +3.82 | +1.84 | 64 → 123 |
| 0.35 | 43.04 | 43.76 | +0.72 | +3.84 | +1.96 | 47 → 94 |
| 0.45 | 42.46 | 43.17 | +0.71 | +3.35 | +1.34 | 29 → 66 |
| 0.55 | 40.99 | 41.54 | +0.55 | +2.52 | +1.38 | 13 → 35 |

**Ba điều phải sửa trên slide 7 so với bản hiện tại:**

1. Cột HOTA: 46.01 / 46.66 / +0.65 … → **43.23 / 43.79 / +0.56** (…và 43.04/43.76/+0.72 ở 0.35, 42.46/43.17/+0.71 ở 0.45, 40.99/41.54/+0.55 ở 0.55).
2. Câu "Restorer at conf 0.35: HOTA 46.91; base 46.01; difference +0.90" → **sai**. Điểm tốt nhất của cả hai đều ở conf 0.25, chênh **+0.56**. Quét ngưỡng **không** tạo ra gain: cả hai bên cùng giảm, khoảng cách giữ nguyên +0.55…+0.72.
3. Câu "Recall … increases on 4 of 5 clips" → với run này là **5/5** (tuỳ run, cả hai lần đều ≥4/5).

Và thêm một điều nên nói vì nó trung thực: **HOTA chỉ dương trên 2/5 clip** (+3.08, +2.22, −0.52, −1.00, −0.96). Hai lần train cùng công thức cho +0.41 và +0.56 mean với dấu từng clip khác nhau → hiệu ứng HOTA nằm trong nhiễu train, còn Recall mới là phần lặp lại được. Slide nên lấy Recall làm tuyên bố chính.

### S3 · Slide 8: hàng "Background blur" sai dấu và trùng nội dung (vừa)

Hàng ghi `ΔHOTA −0.06 to +0.16`. Số đo của hai cấu hình plate là **+0.06** và **+0.16** (dương). Chữ "−0.06" là lỗi dấu. Ngoài ra hàng này trùng nội dung với hai hàng "Two-stream ROI plate" ngay dưới, còn **blur thì chưa từng được đo matched-bpp bằng harness này** — nó chỉ có trong protocol cũ của notebook đầu tiên (HOTA xấp xỉ nhau, PSNR thấp hơn ~5 dB).

**Sửa:** xoá hàng "Background blur", hoặc thay bằng: *"Background blur — measured only in the earlier protocol (HOTA within noise, PSNR −5 dB); not re-measured at matched bpp"*.

### S4 · Slide 9 thiếu ba hàng anchor (vừa)

Bảng chỉ có `x265 tuned`. Nhưng chính kết luận của deck (và điểm 2 của tôi) là **hai cấu hình x265 cắt nhau quanh 0.05 bpp** — muốn thấy điều đó thì phải có anchor CRF 28/32/36. Thiếu chúng, bảng không chứng minh được câu "the −10% does not transfer to 1024", nó chỉ cho thấy tuned.

**Sửa:** thêm 3 hàng (đã đo, có sẵn):

| x265 anchor · CRF 28 | 6 | 0.118 | 35.24 | 50.47 | 64.29 | 60.30 |
| x265 anchor · CRF 32 | 6 | 0.072 | 33.36 | 50.17 | 62.85 | 59.07 |
| x265 anchor · CRF 36 | 6 | 0.045 | 31.45 | 49.44 | 60.23 | 56.83 |

Đồng thời thêm cột **MOTA** (đã có số) để bảng 1024 cùng bộ cột với bảng 5 clip.

### S5 · AP50 chưa nói là Track-AP50 (nhẹ nhưng dễ bị bắt)

AP50 trong toàn bộ deck là AP@0.5 tính trên **đầu ra tracker**, không phải AP của detector thuần. Nếu bị hỏi "AP của detector hay của tracker?" mà slide không ghi, mất điểm chính xác.

**Sửa:** một dòng chân bảng 5 clip và bảng 1024: *"AP50 = AP@0.5 of tracker output (Track-AP50), not a standalone detector pass."*

### S6 · Bảng 1024 thiếu hai thông tin bắt buộc để tái lập (nhẹ)

- Không liệt kê 6 clip là clip nào. Cần: `05@1, 05@301, 05@601, 09@1, 09@151, 09@301`.
- Không nói **vì sao** đổi sang 576×1024. Cần một dòng: *"1024 is the geometry the neural codec was trained at; all three families were measured there so the comparison is on common ground."* Không có câu này, người đọc thấy 576p ở slide 5 rồi 576×1024 ở slide 9 mà không hiểu.

### S7 · Kết luận slide 11 chưa nói lớp 1 cũng không tái lập ở 1024 (nhẹ)

Điểm 1 ghi đúng phạm vi "in the 576×768 experiment", nhưng điểm 4 chỉ nói restorer không tái lập. Thực tế **lớp 1 cũng không**: ở 1024, tuned và anchor cắt nhau quanh 0.05 bpp, tại cùng HOTA 49.5 thì anchor cần 0.046 còn tuned cần 0.050.

**Sửa:** điểm 4 thành: *"Both gains are resolution-dependent: at 1024 the restorer does not reproduce its gain, and the encoder-configuration advantage disappears (the two x265 configs cross near 0.05 bpp)."*

---

## 3. Thiếu — công việc đã làm nhưng không có trên slide

1. **Measurement protocol** (là một phần đóng góp thật, và là thứ làm các con số so sánh được): khử distractor + báo `FP_dist` riêng, PSNR tách `PSNR_in`/`PSNR_out`, so sánh tại cùng bpp bằng nội suy log-bpp, harness chạy lại được (resume theo clip), và kiểm tra lặp (dòng `roi-oracle` trùng khít giữa hai lần chạy độc lập: bpp 0.0449, HOTA 46.265). Không có slide nào nhắc, trong khi đây là lý do các số của deck khác bảng mid-term.
2. **Trần oracle**: đã đo `roi-oracle` (plate dùng hộp GT) — HOTA 46.27 ở 0.045 bpp trên 5 clip. Nó cho biết giá của lỗi detector phía encoder, và là bằng chứng phụ cho kết luận "ROI không ăn bit vì overhead, không phải vì hộp xấu". Nên có một dòng ở slide 8.
3. **Code / reproducibility**: một dòng ở slide 5 hoặc slide cuối — repo + `tad_hybrid_mot17.ipynb` (harness 16 cell, resume) + `colab/pipeline_*.py` (script tự chứa). Đồ án cuối kì thường được chấm cả phần này.
4. **Cột "n clips" ngay trong bảng**: deck hiện có hai tập clip (5 và 6) ở hai slide khác nhau, mỗi bảng nên ghi n ngay trong bảng (bản `overview.csv` đã có cột này). Slide 9 có ghi "same six clips" trong câu dẫn — tốt, nhưng một cột thì không thể đọc nhầm.

---

## 4. Thứ tự sửa (khoảng 20–30 phút nếu chỉ sửa chữ)

1. S1 (ghi chú bpp proxy) — 2 phút, quan trọng nhất.
2. S3 (xoá hàng blur sai dấu) — 2 phút.
3. S4 (thêm 3 hàng anchor + cột MOTA vào bảng 1024) — 5 phút.
4. S5, S6 (Track-AP50, danh sách clip, lý do 1024) — 5 phút.
5. S7 (sửa điểm 4 kết luận) — 2 phút.
6. S2 — hoặc ghi chú ngay (2 phút), hoặc chạy lại sweep cho restorer v2 (~20 phút GPU, khi đó slide 6 và 7 khớp nhau và "+0.9 HOTA" đứng cùng cặp).
