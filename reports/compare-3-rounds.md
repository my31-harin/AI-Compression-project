# So sánh nhanh ba thế hệ pipeline (MOT17, 5 chunk)

_Nguồn số: `kaggle_out/colab/results.csv` (vòng 2, T4), `kaggle_out/colab3/results.csv` (vòng 3, T4), bảng output của `roi-x265 (1).ipynb` (vòng 1). Viết lại bằng `report.py` chứ không chép tay._

## 0. Giao thức từng vòng — đọc trước khi so số

| | Vòng 1 (notebook gốc) | Vòng 2 | Vòng 3 |
|---|---|---|---|
| codec nền | veryfast, zerolatency, keyint 8, bf 0 | như vòng 1 | **medium, keyint 8, bf 3** |
| ROI phía encoder | làm mờ nền (σ=3/6/10), huỷ biến thể `roi-gt` | plate 2 stream + `zones` ±6 QP | bỏ plate; **AQ mạnh** + QP theo khung (dq=3) |
| decoder | không có | restorer 1500 iter (L1+feature) | v2 6000 iter; v3 = +detection loss |
| chunk đánh giá | 6: 05@1,301,601 + 09@1,151,301 | 5: 05@1,301 + 09@1,151 + 02@1 | như vòng 2 |
| ngưỡng tracker | conf 0.25 | conf 0.05, lọc 0.25 khi tính MOT | như vòng 2 |
| distractor | không xử lý, không đếm | khử trùng vùng bỏ qua + đếm `FP_dist` | như vòng 2 |
| PSNR | một con số toàn khung | tách `PSNR_in` / `PSNR_out` | như vòng 2 |

Vì chunk và ngưỡng conf khác nhau, **chỉ so Δ trong từng vòng**, không so trị tuyệt đối giữa vòng 1 và vòng 2/3. Kiểm tra tính lặp: dòng `roi-oracle` của vòng 2 và vòng 3 trùng khít (bpp 0.0449, HOTA 46.265) — cùng code, cùng dữ liệu, chạy lại cho cùng số.

## 1. Vòng 2 → vòng 3 trên đúng 5 chunk (so sánh sạch)

### 1a. Codec nền (lớp 1) — thay đổi có lợi chắc chắn

| CRF | bpp vòng 2 | bpp vòng 3 | Δbpp | ΔHOTA | ΔRecall |
|---|---:|---:|---:|---:|---:|
| 30 | 0.0896 | 0.0782 | −12.7% | +0.21 | −0.25 |
| 34 | 0.0556 | 0.0494 | −11.1% | +0.23 | +0.10 |
| 38 | 0.0347 | 0.0311 | −10.4% | −0.10 | −0.99 |
| 42 | 0.0213 | 0.0193 | −9.5% | −0.42 | −0.39 |

Đổi preset và bật B-frame (vẫn GOP=8) lấy đi ~10% bit mà chất lượng tracking gần như đứng yên. Đây là thay đổi duy nhất trong ba vòng mà tôi coi là đã chốt.

### 1b. ROI phía encoder — ba thế hệ, cùng một kết luận

Δ tại cùng bpp so với nền của chính vòng đó (nội suy log-log):

| vòng | phương pháp | bpp | n | ΔHOTA | ΔRecall |
|---|---|---:|---:|---:|---:|
| 2 | roi-plate (2 stream) | 0.03 | 4 | +0.06 | −1.46 |
| 2 | roi-plate (2 stream) | 0.04 | 5 | +0.16 | −1.17 |
| 2 | roi-zone (±6 QP) | 0.04 | 3 | −3.61 | −3.71 |
| 3 | roi-qp (AQ + ±3 QP) | 0.03 | 4 | −0.49 | −1.52 |
| 3 | roi-qp (AQ + ±3 QP) | 0.04 | 5 | −0.72 | −1.63 |

Ba cách cài ROI khác nhau (làm mờ nền ở vòng 1, plate 2 stream ở vòng 2, một stream + AQ + QP theo khung ở vòng 3) đều cho cùng một kết quả: **không tiết kiệm bit ở cùng HOTA/Recall**.

Phần duy nhất có ích, tách riêng được ở vòng 3: `roi-aq` (chỉ `aq-mode=3:aq-strength=1.2`, không zones). Chunk 05@1: +2.68 HOTA; 05@301: −0.85; 09@1: +0.74; 09@151: −0.39; 02@1: +0.50 → trung bình +0.54 HOTA, đổi lại bpp tăng 3.8–9.5%. Tức AQ (bản đồ quan trọng do chính encoder dựng, không cần side info) là phần tử có tác dụng; QP-theo-khung là phần tử phá.

### 1c. Decoder restorer — chỗ duy nhất thắng, và train lâu hơn không cải thiện HOTA

Δ so với chính nó ở cùng điểm, 0 bit phụ, n=5 chunk:

| phiên bản | ΔHOTA | ΔRecall | ΔAP50 | ΔFP_dist |
|---|---:|---:|---:|---:|
| vòng 2: v1, 1500 iter | **+0.96** [−0.85,+2.20] | +3.36 [+1.26,+6.82] | +2.85 [+1.47,+6.12] | +36 |
| vòng 3: v2, 6000 iter | +0.41 [−1.30,+3.18] | +3.87 [−0.18,+6.52] | +2.66 [−1.29,+4.61] | +58 |
| vòng 3: v3, +det loss | −0.37 [−2.55,+3.63] | **+4.05** [+0.45,+6.20] | +2.70 [−1.20,+4.76] | +61 |

Train 4× lâu hơn **không** nâng HOTA; nó đổi HOTA lấy Recall (+0.5 Recall, −0.55 HOTA). Detection loss cũng chỉ dịch tiếp theo hướng đó. Nguyên nhân nằm ở cột cuối: số box rơi vào vùng distractor tăng từ 64 (nền) lên 122–129 khi qua restorer. Restorer làm detector nhạy hơn ở mọi nơi, kể cả chỗ không có người thật, và HOTA bị phạt đúng ở đó.

## 2. Vòng 1 và vòng 3: cái gì còn đứng, cái gì đã đổi

| Kết luận của vòng 1 | Còn đúng ở vòng 3? |
|---|---|
| Làm mờ nền trước khi encode không cải thiện tracking | **Đúng**, và vẫn đúng sau khi thay bằng hai cách ROI khác |
| Hộp GT (`roi-gt`) là cận trên rõ rệt: +3.86 MOTA / +1.28 HOTA | **Đúng nhưng hẹp lại**: +1.52 MOTA / +1.36 HOTA ở vòng 2, +0.38 / +0.85 ở vòng 3 — vì nền tốt hơn nên khoảng cách tới trần ngắn đi |
| `PSNR` tụt mạnh ở biến thể ROI (27.6 so với 35.0 của x265) nghĩa là ROI tệ | **Không còn hợp lý**: PSNR gộp toàn khung phạt phần nền bị bỏ bit. Tách vùng: `roi-oracle` có `PSNR_in` 30.59 trong khi PSNR toàn khung chỉ 25.48 |
| Chưa có thành phần nào ở phía decoder | **Đã có, và là phần thắng**: +3.4…+4.1 Recall, +2.7 AP50 với 0 bit |

Nói cách khác: vòng 1 kết luận đúng về ROI encoder nhưng bằng một phép đo sai một nửa (PSNR gộp), và chưa thử phía decoder. Vòng 3 giữ nguyên kết luận về encoder, sửa phép đo, và tìm ra chỗ có lợi thật.

## 3. Ba câu chốt

1. **Lớp 1 đã chốt**: medium + B-frame, GOP=8, −10% bpp, HOTA không đổi. Dùng làm nền cho mọi so sánh sau.
2. **Lớp 2 chốt là không ăn bit**: ba cách cài đặt, cùng kết quả. Giữ lại đúng một thứ — `aq-mode=3:aq-strength=1.2` — vì nó dương nhẹ và không cần side info. Bỏ `zones`/QP-theo-khung và bỏ plate 2 stream (overhead cấu trúc ăn hết phần tiết kiệm).
3. **Lớp 3 là nơi đáng đầu tư, nhưng nút thắt không phải training**: recall đã tăng đều +4 điểm với 0 bit; HOTA không lên vì FP trong vùng distractor tăng gần gấp đôi. Việc tiếp theo là hiệu chỉnh ngưỡng conf cho khung đã khôi phục (hoặc khử distractor trước tracker), không phải train thêm.

## 4. Giới hạn của báo cáo này

- n = 5 chunk / 3 chuỗi; CI bootstrap theo clip chỉ là chỉ báo, không đủ để tuyên bố "tiết kiệm X% bit".
- `AP50` là AP của đầu ra tracker (Track-AP50), không phải AP thuần detector.
- Restorer v3 (detection loss, bản sửa hinge) đã train xong (det loss 1.8–1.9 so với 2.9–3.0 trên ảnh gốc) nhưng VM Colab bị thu hồi trước bước đo, nên **chưa có dòng số cho nó**.
- Kernel Kaggle (9 chunk, 7 chuỗi) không được cấp GPU trong 5 giờ xếp hàng; toàn bộ số ở đây là T4 qua Colab.

## 5. Bổ sung: quét ngưỡng conf trên track đã lưu (CPU, không cần GPU)

Nghi vấn "HOTA không lên vì FP distractor" kiểm được bằng cách chấm lại track đã lưu ở các ngưỡng conf khác nhau (4 chunk có track: 05@1, 05@301, 09@1, 09@151; 02@1 thiếu vì track vòng 2 không có):

| conf | x265 HOTA | +res HOTA | ΔHOTA | ΔRecall | ΔMOTA |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 46.01 | 46.66 | +0.65 | +2.50 | +1.44 |
| 0.35 | 45.89 | **46.91** | +1.01 | +2.73 | +2.86 |
| 0.45 | 45.14 | 46.67 | +1.53 | +3.20 | +3.22 |
| 0.55 | 43.90 | 45.48 | +1.58 | +3.08 | +3.11 |

Kết luận phải sửa lại so với mục 1c: HOTA của bản khôi phục **cao hơn nền ở mọi ngưỡng**, và mức chênh tăng theo ngưỡng. Con số "HOTA đi ngang" ở mục 1c là hệ quả của việc áp cùng một ngưỡng conf 0.25 cho cả hai bên, đúng lúc `FP_dist` của bản khôi phục tăng mạnh nhất. Điểm vận hành tốt nhất của bản khôi phục là conf 0.35: HOTA 46.91 / Recall 55.09 / MOTA 47.20, so với điểm tốt nhất của nền (conf 0.25) là 46.01 / 53.76 / 44.87 — **+0.90 HOTA, +1.33 Recall, +2.33 MOTA ở cùng bpp**.

Số liệu: `kaggle_out/conf_sweep.csv`.

### 1c-bis. Bản sửa hinge (`resD2`) — kết quả âm, và nó là kết quả đúng

Hinge `relu((ld − ld0)/ld0)` luôn bằng 0 (ảnh khôi phục vốn đã có det loss thấp hơn ảnh gốc) nên `resD` thực chất không có gradient từ detection loss. Bản sửa dùng tỉ lệ trực tiếp `lam_det · ld/ld0` với λ=0.3. Trong lúc train, chỉ số này giảm đẹp (det/box 1.93 so với 3.02 trên ảnh gốc, tức −36%). Đo ra thì ngược lại:

| tại CRF 38 | bpp | PSNR | HOTA | Recall | AP50 | MOTA | FP_dist |
|---|---:|---:|---:|---:|---:|---:|---:|
| x265 (nền) | 0.0311 | 30.28 | 43.23 | 49.79 | 48.05 | 40.88 | 64.2 |
| + res (L1+feature, 6000) | 0.0311 | 29.79 | **43.64** | **53.65** | **50.71** | 41.52 | 121.8 |
| + resD (hinge, inert) | 0.0311 | 29.79 | 42.86 | 53.84 | 50.74 | 42.06 | 125.6 |
| + resD2 (tỉ lệ, λ=0.3) | 0.0311 | **27.88** | **30.14** | **34.78** | **33.10** | 26.96 | 20.4 |

`resD2` mất 1.9 dB PSNR và 13.5 HOTA. Chẩn đoán: tối ưu `ld/ld0` trên detector đóng băng có cực tiểu suy biến — mạng học cách làm detector **bớt phát hiện** (FP_dist 64 → 20, Recall 49.8 → 34.8), vì loss chuẩn hoá theo số hộp GT nên "khớp được ít hộp hơn" cũng làm loss giảm. Chỉ số train giảm trong khi chất lượng sụp: đúng dấu hiệu loss bị game.

Kết luận cho lớp 3: **giữ v2 (L1 + feature loss, 6000 iter)**. Detection loss chỉ đáng thử lại nếu (a) λ ≤ 0.02–0.05, (b) chuẩn hoá theo số positive được gán chứ không theo số hộp GT, (c) có guard PSNR để dừng khi ảnh bắt đầu bị bóp méo.

Số liệu: `kaggle_out/colab4/results.csv`, `kaggle_out/colab4/table_main.csv`.
