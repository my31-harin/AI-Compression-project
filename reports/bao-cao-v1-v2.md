# Báo cáo kết quả: chọn v1 hay v2, và kiểm chứng trên 2 clip

*Tài liệu này trả lời hai câu: (1) bản restorer nào nên đem đi trình bày; (2) kết quả trên dữ liệu cụ thể ra sao, kèm hình. Số liệu lấy từ `kaggle_out/colab3/results.csv`, `kaggle_out/sweep_v2.csv`, `kaggle_out/vis/vis_summary.csv`.*

---

## 1. Trả lời ngắn: chọn v2

**v2 (6000 iteration).** Ba lý do, theo thứ tự quan trọng:

1. **v2 là bản có giao thức đầy đủ.** Nó được đo trên 5 clip với nền `x265 tuned` (medium, GOP 8, B-frame) — đúng cấu hình nền của toàn bộ báo cáo — và có bảng quét ngưỡng conf **trên cùng lần chạy** (mục 4). v1 đo trên nền `anchor` (veryfast/zerolatency), nên con số của nó không nối được vào bảng nào khác.
2. **Hiệu ứng HOTA của v1 nằm trong nhiễu train, không phải bằng chứng mạnh hơn.** v1 cho +0.96 HOTA nhưng trên nền khác; hai lần train v2 cùng công thức cho +0.41 và +0.56 với dấu từng clip khác nhau. Chênh lệch giữa v1 và v2 nhỏ hơn biên độ nhiễu giữa hai lần train cùng một cấu hình.
3. **Recall — phần lặp lại được — của v2 cao hơn và ổn định hơn:** +3.82 và +3.87 ở hai lần train, dương trên 5/5 clip. v1 +3.36, dương trên 4/5.

Nói cách khác: chọn v2 vì nó **chặt chẽ hơn**, không phải vì nó đẹp hơn. Nếu ai hỏi "v1 có vẻ tốt hơn?", câu trả lời đúng là: v1 đo trên nền khác nên không so được, và khoảng cách đó nằm trong nhiễu.

### Bảng đối chiếu hai bản

| | v1 | v2 |
|---|---|---|
| Số iteration | 1500 | 6000 |
| Nền khi đo | x265 anchor (veryfast, zerolatency) | x265 tuned (medium, GOP 8, BF3) |
| Số clip | 5 | 5 |
| ΔHOTA | +0.96 [−0.85, +2.20] | +0.41 (lần 1) · +0.56 (lần 2) |
| ΔRecall | +3.36 [+1.26, +6.82] | +3.87 (lần 1) · +3.82 (lần 2) |
| ΔAP50 | +2.85 [+1.47, +6.12] | +2.66 |
| ΔPSNR | −0.02 dB | −0.50 dB |
| Số clip HOTA dương | 3/5 | 2/5 (lần 2) |
| Có quét conf cùng run | không | **có** |
| Chẩn đoán đã ghi lại | không | có (FP_dist tăng, Recall vs HOTA) |

Điểm cần nói khi trình bày: **v1 là bản thí điểm, v2 là bản chốt.** Hai bản không khác nhau về cơ chế, chỉ khác thời gian train; cái đổi là độ tin của kết luận.

---

## 2. Kiểm chứng định tính: 2 clip, một thắng và một thua

Chọn đúng hai clip theo kết quả đã đo: **02@1** (clip mà restorer cải thiện HOTA nhiều nhất, +3.08) và **09@1** (clip mà nó làm HOTA giảm, −1.00). Cả hai mã hoá ở CRF 38, nền tuned.

| clip | bpp | PSNR giải mã | PSNR +restorer | detection/khung (giải mã → restorer) |
|---|---:|---:|---:|---:|
| 02@1 | 0.0265 | 30.41 dB | 30.08 dB (−0.33) | **10.05 → 13.69 (+36%)** |
| 09@1 | 0.0284 | 29.31 dB | 28.68 dB (−0.63) | 6.86 → 7.64 (+11%) |

Hai điều đọc được:

- Restorer **luôn** đổi PSNR xuống (0.3–0.6 dB) và **luôn** làm detector thấy nhiều người hơn. Đó là cùng một cơ chế, không phải hai hiệu ứng.
- Mức tăng detection khác nhau rất nhiều giữa hai clip: +36% ở 02@1 (clip khó, nhiều người nhỏ) so với +11% ở 09@1 (clip dễ, người to rõ). Đây chính là lý do HOTA tăng ở clip này và giảm ở clip kia — chỗ nào nền đã detect tốt thì box thêm vào chủ yếu là dương tính giả.

### Hình 1 — 02@1, khung 146

![02@1 khung 146: gốc / giải mã / giải mã + restorer, kèm 2 vùng phóng to](figs/fig_frames_02_1.png)

Hàng 1 là ảnh gốc (có hộp GT), hàng 2 là khung giải mã ở CRF 38, hàng 3 là sau restorer. Cột 2 và 3 phóng to hai người khác nhau. Ở cột 3 thấy rõ nhất: mặt và mép áo ở hàng 2 bị nhoè thành mảng, hàng 3 lấy lại được đường biên — đó là phần "feature" mà detector cần.

### Hình 2 — 02@1, theo từng khung

![02@1: PSNR từng khung và số detection từng khung](figs/fig_trace_02_1.png)

Biểu đồ phải là phần quan trọng nhất của cả báo cáo: từ khung ~75 đến ~95, khung giải mã tụt xuống còn 6–7 detection trong khi bản khôi phục giữ 11–12. Đó là chỗ restorer lấy lại được người bị nén làm mất. Trung bình 10.05 → 13.69.

### Hình 3 và 4 — 09@1, cùng phép đo

![09@1 khung có nhiều người nhất](figs/fig_frames_09_1.png)

![09@1: PSNR và detection theo khung](figs/fig_trace_09_1.png)

Ở 09@1 khoảng cách giữa hai đường detection hẹp hơn nhiều (6.86 → 7.64), trong khi PSNR lại tụt nhiều hơn (−0.63 so với −0.33). Đây là mặt trái: khi nền đã tốt, restorer trả giá PSNR mà gần như không thêm detection — và đó là lý do HOTA của clip này giảm.

---

## 3. Cảnh báo phải nói cùng hình

Nhiều detection hơn **không** đồng nghĩa HOTA cao hơn. Trên 5 clip, `FP_dist` (box rơi vào vùng distractor) tăng từ 64 lên 123 khi bật restorer. Vì vậy:

- **Recall** là tuyên bố an toàn: +3.8 điểm, dương 5/5 clip, ở cả hai lần train.
- **AP50** cũng dương: +2.7 điểm.
- **HOTA** chỉ +0.4…+0.6 trung bình và dương 2/5 clip — nên trình bày là "không đủ ổn định", không phải "cải thiện".

Trên hình 2, điều này hiện ra trực tiếp: đường cam cao hơn đường xanh ở gần như mọi khung, nhưng phần cao hơn đó gồm cả người thật lẫn box sai ở rìa đám đông.

---

## 4. Cách đưa vào bài trình bày (2 slide)

**Slide A — "vì sao chốt v2"**: bảng đối chiếu ở mục 1, ba dòng kết luận: v1 là thí điểm · khác biệt nằm trong nhiễu · v2 có giao thức đầy đủ và quét conf cùng run.

**Slide B — "restorer làm gì với ảnh"**: hình 1 (3 hàng × 3 cột) bên trái, hình 2 bên phải, câu chốt: *PSNR −0.3…−0.6 dB, detection +11…+36%, và phần tăng tập trung đúng ở các khung bị nén làm mất người (75–95)*.

Nếu chỉ được giữ một hình, giữ **hình 2** — nó cho thấy cơ chế, không chỉ kết quả.

---

## 5. Giới hạn của phần kiểm chứng này

- Chỉ 2 clip, chọn theo kết quả đã biết (một thắng, một thua) — đây là minh hoạ cơ chế, không phải bằng chứng thống kê.
- Detection đếm ở ngưỡng conf 0.25 trên `YOLO.predict` (detector thuần), không phải đầu ra tracker; vì vậy số ở bảng này không trùng với Recall trong báo cáo chính (Recall tính trên track, sau ByteTrack).
- Restorer dùng cho hình được train lại từ cùng công thức (bank 800 mẫu, 6000 iter, seed 0); HOTA của nó lệch ±0.15 so với lần train trước — đó là nhiễu train, không phải nhiễu đo.
