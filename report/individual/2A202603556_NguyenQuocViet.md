# Day 23 · Báo cáo cá nhân · nhánh AV

- Họ tên: Nguyen Quoc Viet
- MSSV: 2A202603556
- Nhánh chính: AV
- Dùng AI thế nào: Dùng trợ lý AI để triển khai và rà soát các hàm TODO, gỡ lỗi theo kết quả kiểm tra, chạy quy trình thí nghiệm, tổng hợp kết quả và soạn báo cáo. Tôi cần tự giải thích được các công thức, lựa chọn và số liệu trong bài.

## 1. TODO

Kết quả `python -m pytest -q tests`: **24 passed**.

Phần khó nhất là gán hai tầng ByteTrack vì phải giữ đúng chỉ số detection gốc sau khi chia detection điểm cao và thấp. Lần đầu tôi dùng nhầm tên biến ngưỡng so với chữ ký hàm; kiểm tra phát hiện `NameError`, sau đó tôi dùng đúng `gate_1` và `gate_2`.

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu:** “Tôi dự đoán cấu hình tăng nhiễu quá trình vừa phải và tăng nhiễu đo sẽ cải thiện HOTA vì bộ lọc cần bám được xe máy đổi hướng và không quá tin LiDAR; tôi so HOTA tuning và NIS eval trên normal.”

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | σa 1 · σR×1 | 0.4333 | 0.4326 | 2.6987 |
| chọn | σa 4 · σR×3 | 0.5938 | 0.5999 | 0.5262 |

Cấu hình chọn có NIS trung bình thấp hơn nhiều so với 2 chiều đo, nên bộ lọc đang **thận trọng quá mức** (khai báo độ bất định lớn). Tăng σR làm phép đo bớt chi phối cập nhật; tracker bám được quỹ đạo vận động thất thường tốt hơn, nhưng NIS không còn được hiệu chỉnh gần 2.

Dự đoán đúng về chiều cải thiện HOTA: cấu hình σa 4 · σR×3 đứng đầu lưới tuning và HOTA eval tăng từ 0.4326 lên 0.5999. NIS cho thấy đánh đổi hiệu chỉnh bất định rõ hơn dự kiến. Hai cấu hình có cùng tỉ lệ σa/σR vẫn có thể cho kết quả khác: thay đồng thời hai mức nhiễu làm đổi cả độ lớn hiệp phương sai dự báo và độ tin cậy phép đo, đồng thời gate χ² tác động đến số cặp được ghép.

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu:** “Tôi dự đoán thêm Mahalanobis và gán toàn cục sẽ nâng HOTA so với Euclid do nhiễu LiDAR thay đổi theo khoảng cách; tầng ByteTrack có thể giảm mất dấu khi xe bị xe buýt che. So sánh HOTA, IDF1, IDSW ở normal và dense.”

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| Euclid 2 m · greedy · 1 tầng | 0.5557 | 0.6320 | 10.50 | 0.4961 |
| Mahalanobis · greedy · 1 tầng | 0.5617 | 0.6556 | 9.00 | 0.5121 |
| Mahalanobis · Hungarian · 1 tầng | 0.5726 | 0.6562 | 5.75 | 0.5138 |
| ByteTrack hai tầng | 0.5999 | 0.6940 | 5.25 | 0.5396 |
| Euclid 2 m · Hungarian · 2 tầng | 0.5912 | 0.6715 | 6.50 | 0.5282 |

Trên normal, thay Mahalanobis greedy bằng Mahalanobis Hungarian tăng HOTA nhiều nhất giữa các cặp liên tiếp khác một thành phần: +0.0109. ByteTrack hai tầng vượt Mahalanobis Hungarian thêm 0.0273, phù hợp với việc tận dụng phép đo điểm thấp lúc bị che. Hungarian hơn greedy 0.0109 HOTA trong bậc Mahalanobis 1 tầng; gate và ma trận chi phí đã thu hẹp tập ứng viên, nên lợi ích tối ưu toàn cục có giới hạn. Ở dense, thứ hạng chính được giữ: ByteTrack tốt nhất (0.5396), còn Mahalanobis Hungarian hơn greedy rất ít (0.0017). Dự đoán đúng về lợi ích Mahalanobis và ByteTrack.

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu:** “Tôi dự đoán n_init cao hơn sẽ giảm track giả nhưng tăng FN lúc khởi tạo, còn max_age dài hơn giúp giữ ID qua thời gian xe buýt che nhưng có nguy cơ FP; HOTA tuning sẽ cân bằng hai tác động này.”

Cấu hình được chọn là `n_init=3`, `max_age=10`, với HOTA eval 0.5999, FP 3.25 và IDSW 5.25 trung bình 4 seed. Dự đoán về đánh đổi được ủng hộ bởi lưới: `n_init=1, max_age=10` cho FP 29.50, trong khi `n_init=5, max_age=10` giảm số track khởi tạo nhưng HOTA tuning giảm còn 0.565. Tăng `max_age` lên 40 làm FP tuning lên 30.75; giữ track lâu không tự động bảo toàn ID đúng.

## 5. Lỗi còn lại · diagnose

Tổng trên bốn seed tuning ở cấu hình C:

| swap_0gap | gap_2_10 | gap_11plus | bike | car_bus | pair_bikes | after_occlusion |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 12 | 19 | 34 | 5 | 14 | 7 |

Nhóm `gap_11plus` nhiều nhất (19), kế đến là khoảng mất dấu ngắn `gap_2_10` (12). Xe máy chiếm phần lớn các lần đổi ID. Một ví dụ là seed 78791, giây 7.2, xe `car`, ID 7 → 21 sau 65 bước mất dấu. Tracker cần thêm đặc trưng nhận dạng ổn định theo thời gian hoặc mô hình chuyển động có thể biểu diễn hành vi xe máy, cùng thông tin che khuất/quan sát được để phân biệt vật cũ quay lại với vật mới.

## 6. Thí nghiệm D

**Giả thuyết ban đầu:** “Tôi dự đoán tăng max_age từ 10 lên 20 khung sẽ giảm IDSW khi xe bị xe buýt che mà không làm FP tăng nhiều; chọn theo HOTA tuning normal và dense rồi đánh giá đúng một lần.”

Chỉ thử nhãn `tuoi20`: đổi `max_age` từ 10 thành 20, giữ các khóa khác theo C. Vì HOTA tuning giảm ở cả normal (0.5938 → 0.5913) và dense (0.5352 → 0.5270), thay đổi không được chọn theo tiêu chí tuning; tuy vậy tôi đã chốt và chạy eval duy nhất một lần theo yêu cầu D để kiểm chứng giả thuyết đã ghi trước.

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | 0.5938 | 0.5352 | 0.5999 | 0.5396 | 5.25 |
| tuoi20 (`max_age=20`) | 0.5913 | 0.5270 | 0.6024 | 0.5346 | 5.75 |

Tệp cấu hình dùng cho lần chốt: `configs/D-example.json`, nội dung `{"max_age": 20}`. Trên eval normal HOTA nhích lên 0.0025 nhưng IDSW tăng 0.50 và FP tăng từ 3.25 lên 6.25; trên dense HOTA giảm 0.0050, IDSW tăng từ 9.75 lên 11.75 và FP tăng từ 8.75 lên 10.50. Kết quả không ủng hộ giả thuyết giảm đổi ID. Track sống lâu hơn có thể nối nhầm một phép đo về sau hoặc tồn tại như track giả, nhất là khi mật độ cao.

## 7. Metric

Ở thí nghiệm D dense, cấu hình `tuoi20` có MOTA 0.5300, cao hơn C-chosen 0.5205, trong khi HOTA giảm 0.5396 → 0.5346 và IDF1 giảm 0.6153 → 0.6087. MOTA chủ yếu đếm TP/FN/FP ở một ngưỡng và mỗi lần đổi ID chỉ bị trừ một; HOTA và IDF1 nhạy hơn với chất lượng liên kết ID xuyên thời gian. Vì vậy cải thiện phát hiện tổng thể không đồng nghĩa với liên kết danh tính tốt hơn.

## 8. Bonus · ORU

Đã triển khai hàm `oru_reupdate` theo quy trình predict rồi cập nhật bằng các phép đo nội suy từ `z_last` tới `z_new`. Không bật ORU trong thí nghiệm D; kết quả báo cáo không đưa ra kết luận về hiệu quả bonus.
