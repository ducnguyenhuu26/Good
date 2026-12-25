# Thí nghiệm dữ liệu thật: 10 đột biến nấm men — kế hoạch chốt trước

Viết ngày 25/12/2026, **trước khi mở bảng số liệu**. Nguồn: Bakerlee và cộng sự, Science 2022 (PMC10124986), Data Table S2, S3.
Mọi thay đổi sau khi đã nhìn số phải ghi ở mục "Thay đổi", kèm lý do.

## Ánh xạ sang bài toán
- **Luật** `f`: vector tốc độ sinh trưởng của một kiểu gen ở các điều kiện đo (môi trường × đơn bội/lưỡng bội), chuẩn hoá theo từng điều kiện.
- **Thế giới**: nền gen. **Thay đổi**: một đột biến. **Quá khứ không ghi lại**: một đột biến đã có sẵn trong nền.
- Mỗi cách chia: 5 locus làm nền (32 thế giới), 5 locus làm thay đổi. Dùng cả 252 cách chia.
- **Sạch**: cặp (b, b+i). **Bẩn**: cặp (b+p, b+p+i), với p là một locus thay đổi khác.
- 24 nền để học, 8 nền để kiểm tra. Hai bên có cùng số cặp học; bên bẩn thay 8 trong 24 cặp sạch.
- Kiểu gen thiếu thì bỏ cặp đó ở cả hai bên.

## Mô hình
Toán tử affine `T_i`, ridge kéo về "không đổi", lambda chọn bằng kiểm tra chéo trên tập học. Bên sạch có ba ứng viên: tác động hằng số, ridge thường, ridge đã sửa nhiễu; lấy ứng viên **tốt nhất trên tập kiểm tra** (thiên vị cho bên sạch). Bên bẩn chọn bằng kiểm tra chéo.

## Tiêu chí
Đơn vị thống kê là 10 locus quá khứ, không phải 252 cách chia (các cách chia chồng lên nhau).
- **H1, nghịch lý**: trên cặp có quá khứ, bên bẩn giảm lỗi ít nhất 10%, khoảng tin cậy 95% nằm trên 0.
- **H2, lý thuyết đoán đúng chỗ**: điểm mở, tính chỉ từ dữ liệu sạch, tương quan hạng dương với lợi ích của từng quá khứ; hoán vị một phía p < 0,05.
- **H3, giá phải trả**: trên cặp sạch, bên bẩn tăng lỗi không quá 5%.
- **H4, nhiễu**: lỗi của bên sạch trên cặp có quá khứ phải lớn hơn 1,5 lần mức nhiễu đo; nếu không thì **không kết luận được**.

Kết luận "có nghịch lý trong dữ liệu thật" cần H1 và H4. "Lý thuyết giải thích được" cần thêm H2. Không đạt thì ghi là không đạt; không đổi cách chia để tìm kết quả đẹp.

## Hạn chế biết trước
- H1 một mình không đặc trưng cho lý thuyết: tương tác riêng của từng cặp đột biến cũng tạo ra lợi ích. H2 mới phân biệt được.
- Chỉ có 10 locus nên H2 yếu về thống kê.
- Dữ liệu này đo kiểu gen đã dựng sẵn, thứ tự đột biến không có ý nghĩa.

## Thay đổi
**25/12/2026, vẫn chưa mở số liệu thật**, sau khi thử mã trên dữ liệu giả (chỉ cộng tính: seed 0-5; có tương tác từng cặp: seed 0-4):
- H1: báo động giả 0/6, phát hiện đúng 5/5. Giữ nguyên.
- H2: tương quan âm ở 4/5 seed có nghịch lý (+0,95; -0,87; -0,56; -0,71; -0,89). Vậy H2 không phải phép thử hợp lệ cho cơ chế: khi tương tác không phụ thuộc cỡ tác động của p, điểm mở không xếp hạng được lợi ích. **Hạ H2 xuống mức thăm dò**, không dùng để ủng hộ hay bác bỏ lý thuyết. Nguyên nhân chính xác của dấu âm chưa rõ.
- H3: trượt ở 5/5 seed có nghịch lý (lỗi trên cặp sạch tăng 12-25%), do chỉ có 24 cặp học. Giữ ngưỡng, báo cáo đúng con số.
- Hệ quả: thí nghiệm này chỉ có thể kết luận về H1, tức hiện tượng, không về cơ chế. Bài gốc đã cho thấy có tương tác giữa các đột biến, nên H1 đạt cũng chỉ là bằng chứng minh hoạ.

**25/12/2026, đã thấy tên cột và vài dòng đầu, chưa tính kết quả.** Quy tắc đọc số liệu:
- Chỉ dùng S2 (đo trực tiếp). S3 là hệ số đã qua LASSO của tác giả, không dùng.
- Kiểu gen lấy từ bảng `passedfilter` (chuỗi 10 bit, bù số 0 ở đầu). Giá trị của kiểu gen là trung bình đơn giản các dòng mang kiểu gen đó, ở từng điều kiện; không loại dòng ngoại lai.
- Hiệp phương sai nhiễu ước lượng từ chênh lệch giữa các dòng cùng kiểu gen, nhân trung bình của 1/số dòng.
- Kết quả chính: 12 điều kiện. Kiểm tra độ bền: chỉ đơn bội, chỉ lưỡng bội.

## Kết quả (25/12/2026)
Lỗi chuẩn hoá trên cặp có quá khứ; khoảng tin cậy theo 10 locus.

| Bản chạy | sạch | bẩn | mức giảm | lợi ích | giá trên cặp sạch | mức nhiễu | H1 | H4 |
|---|---|---|---|---|---|---|---|---|
| **chính, 12 điều kiện** | 0,423 | 0,397 | 6,3% | 0,026 ± 0,010 | +4,8% | 0,57 | không đạt | không đạt |
| đơn bội | 0,410 | 0,385 | 6,3% | 0,026 ± 0,011 | +4,9% | 0,66 | không đạt | không đạt |
| lưỡng bội | 0,453 | 0,436 | 3,6% | 0,016 ± 0,015 | +4,3% | 1,21 | không đạt | không đạt |
| thăm dò, bỏ muối và axit axetic | 0,413 | 0,369 | 10,7% | 0,044 ± 0,018 | +5,4% | 0,73 | đạt | không đạt |

**Kết luận theo kế hoạch: không kết luận được** (H4 không đạt), và H1 cũng không đạt ngưỡng 10% ở bản chính.
- Lợi ích dương ở 10/10 locus (bản chính), nên hướng đúng với dự đoán nhưng nhỏ.
- Bản thăm dò được nghĩ ra sau khi thấy bản chính; không dùng làm bằng chứng.
- Mức nhiễu lớn hơn cả lỗi dự đoán: ước lượng bị vài dòng ngoại lai kéo lên (thêm 8 dòng làm nhiễu hap_4NQO đổi từ 0,013 lên 0,044). Quy tắc "không loại ngoại lai" đã chốt trước nên giữ nguyên.
- H2 (thăm dò): tương quan hạng -0,05, không có tín hiệu.
