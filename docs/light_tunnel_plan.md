# Đường hầm ánh sáng (Causal Chambers): thiết kế và tiêu chí

Viết ngày 25/12/2026, trước khi chạy mô phỏng. Mô phỏng tự viết; dạng phương trình theo tài liệu công khai (cảm biến gần tuyến tính theo R, G, B; định luật Malus có truyền qua dư; đèn phụ cộng thêm; diode và thời gian phơi nhân tín hiệu; bão hoà). **Các hằng số và mức nhiễu là giả định của tôi**, chưa khớp với máy thật.

## Ánh xạ
- **Luật**: hàm từ (R, G, B, góc kính 1) sang hai số đo `ir_3`, `vis_3`; 24 hệ số trên cơ sở [1, R, G, B] x [1, cos 2θ, sin 2θ].
- **Thế giới**: độ nhạy ban đầu (đổi nhiều), góc kính 2 và đèn phụ ban đầu (gần như không đổi; `w` là độ đa dạng của thế giới sạch).
- **6 thay đổi**: xoay kính 2 thêm 35 độ, bật đèn IR, bật đèn UV (dự đoán: mở); giảm phơi IR, giảm phơi VIS, thu nhỏ diode IR (dự đoán: đóng).
- Cùng số thế giới hai bên; bên bẩn thay 1/4 số cặp bằng cặp có một quá khứ không ghi lại.

## Tiêu chí để đáng đo thật (cấu hình mặc định: w = 0,1; 16 cặp mỗi thay đổi)
Bên sạch được chọn mô hình và lambda **tốt nhất trên tập kiểm tra**; bên bẩn chọn bằng kiểm tra chéo.
- **D1**: trên chuỗi có quá khứ mở, giảm lỗi ít nhất 20%, đúng ở ít nhất 18/20 seed.
- **D2**: điểm mở (ngưỡng 10, chỉ từ dữ liệu sạch) xếp đúng cả 6 thay đổi ở ít nhất 18/20 seed; quá khứ đóng có lợi ích dưới 1/5 quá khứ mở.
- **D3**: khi tăng `w`, điểm mở và lợi ích cùng giảm (phản ứng theo liều).
- **D4**: tổng thời gian đo ước tính dưới 6000 giây.
- **D5**: D1 vẫn đúng khi nhiễu gấp 3.
Trượt D1 hoặc D2 thì không đăng ký đo thật với thiết kế này.

## Kết quả mô phỏng (25/12/2026, 20 seed mỗi dòng)
"Rải đều": quá khứ bẩn chọn đều trong mọi thay đổi (thiết kế ban đầu). "Có hướng dẫn": chỉ lấy quá khứ có điểm mở > 10; **thêm vào sau khi D5 trượt**, theo đúng thiết kế quá khứ của lý thuyết.
Lỗi trên chuỗi có quá khứ mở; "sạch" là bản tốt nhất trên tập kiểm tra.

| w | cặp | nhiễu | rải đều: sạch / bẩn / giảm / seed đạt 20% | có hướng dẫn: bẩn / giảm / seed đạt 20% |
|---|---|---|---|---|
| 0,1 | 8 | x1 | 0,210 / 0,207 / 2% / 0% | 0,181 / 14% / 25% |
| 0,1 | 12 | x1 | 0,197 / 0,181 / 8% / 0% | 0,133 / 33% / 85% |
| **0,1** | **16** | **x1** | **0,188 / 0,123-0,126 / 33-34% / 85-95%** | **0,112 / 41% / 100%** |
| 0,1 | 24 | x1 | 0,175 / 0,106 / 39% / 100% | chưa chạy |
| 0,1 | 16 | x3 | 0,263 / 0,238 / 10% / 10% | 0,229 / 12% / 10% |
| 0,1 | 24 | x3 | 0,248 / 0,208 / 16% / 30% | 0,186 / 25% / 85% |
| 0,1 | 32 | x3 | 0,231 / 0,181 / 21% / 65% | 0,156 / 33% / 100% |

Độ sạch (rải đều, 16 cặp, x1): w = 0; 0,1; 0,2; 0,4; 0,7; 1 cho mức giảm 44%; 33%; 19%; -4%; -22%; -34%. Điểm mở của góc xoay 625; 106; 60; 20; 6; 3.

- **D1**: ở ngưỡng với bản rải đều (17-19/20 tuỳ dãy ngẫu nhiên), đạt 20/20 với bản có hướng dẫn.
- **D2**: đạt, 20/20; quá khứ đóng lợi ích khoảng -0,004.
- **D3**: đạt. Nhưng ngưỡng 10 không trùng điểm hoà vốn: ở w = 0,4 góc xoay còn 20 điểm mà lợi ích đã hết.
- **D4**: số giây ở đây bị tính thiếu, xem mục sửa ở cuối trang.
- **D5**: **trượt** ở 16 cặp, cả hai bản. Muốn chịu nhiễu x3 cần khoảng 24-32 cặp và bản có hướng dẫn.
- **Giá phải trả**: khi thế giới sạch đã đa dạng (w từ 0,4) dữ liệu bẩn không còn lợi, một phần vì bên sạch được chọn lambda trên tập kiểm tra. Lỗi trên chuỗi không có quá khứ tăng khoảng 5-15%.

Chưa biết: mức nhiễu, tỉ lệ truyền qua, thời gian xoay kính của máy thật; cường độ đèn phụ quyết định phần lớn cỡ hiệu ứng.

## Hiệu chỉnh bằng số đo thật (25/12/2026; ghi trước khi chạy lại)
Nguồn: `lt_malus_v1`, `lt_interventions_standard_v1` (máy đời đầu Mk1, cảm biến 3), CC BY 4.0. Mã: `experiments/theories_of_change/light_calibrate.py`.
- Nhiễu nhân 12-13% khi đèn ở mức 64, 9-10% ở mức 128, 2-3% ở mức 255. Vì vậy mỗi màu chỉ dùng mức 0 hoặc 255.
- Đèn phụ chỉ thêm 52-61 đơn vị IR và 4-6 đơn vị VIS ở mức cao nhất, tức khoảng 2% IR và 0,6% VIS so với nguồn sáng trắng tối đa: thiết kế cũ (đèn phụ là thay đổi mở) không dùng được trên Mk1. Tài liệu Mk2 nói đèn IR có thể làm bão hoà cảm biến, nên Mk2 khác, nhưng không có số.
- **Thiết kế mới "xoay"**: 6 thay đổi = xoay +35 độ, xoay -50 độ (dự đoán mở); giảm phơi IR, giảm phơi VIS, thu nhỏ diode IR, thu nhỏ diode VIS (dự đoán đóng). Mọi hằng số lấy từ số đo.
- Thời gian: 0,16 giây mỗi lần đo + 1,0 giây cho mỗi 90 độ xoay (Mk1).
- Cấu hình chính: w = 0,1; 16 cặp; quá khứ có hướng dẫn. Tiêu chí D1-D5 giữ nguyên. Nhiễu "x1" giờ là nhiễu đo được.

### Kết quả sau hiệu chỉnh (20 seed mỗi dòng, quá khứ có hướng dẫn trừ khi ghi khác)
| Thiết kế | w | cặp | nhiễu | sạch (tốt nhất) | bẩn | giảm | seed đạt 20% |
|---|---|---|---|---|---|---|---|
| **xoay** | **0,1** | **16** | **x1** | **0,390** | **0,103** | **73%** | **100%** |
| xoay, rải đều | 0,1 | 16 | x1 | 0,390 | 0,254 | 35% | 100% |
| xoay | 0,1 | 8 / 12 / 32 | x1 | 0,452 / 0,425 / 0,366 | 0,192 / 0,146 / 0,057 | 57% / 66% / 85% | 100% |
| xoay | 0,1 | 16 / 24 | x3 | 0,492 / 0,487 | 0,211 / 0,176 | 57% / 64% | 100% |
| đèn phụ như đo trên Mk1 | 0,1 | 16 | x1 | 0,076 | 0,045 | 40% | 100% |
| đèn phụ mạnh như giả định cũ | 0,1 | 16 | x1 / x3 | 0,167 / 0,232 | 0,096 / 0,201 | 42% / 13% | 100% / 15% |

Độ sạch, thiết kế xoay: w = 0; 0,1; 0,2; 0,4; 0,7; 1 cho mức giảm 81; 73; 70; 63; 36; 4%, điểm mở (xoay +35 / -50) 689/1481; 278/882; 163/508; 37/83; 7/13; 3/4.

- D1, D2, D3, D5 đạt với thiết kế xoay; 20/20 seed phân loại đúng cả 6 thay đổi ở w từ 0 đến 0,4.
- **Sửa D4**: công thức thời gian cũ quên 2 x 6 x (số cặp bẩn) luật phải đo thêm. Bản xoay 16 cặp cần khoảng 2282 giây, 24 cặp 3043, 32 cặp 3804 (vẫn đạt). Bảng trước hiệu chỉnh bị tính thiếu; đúng ra là 3636 / 4848 / 6060 giây cho 16 / 24 / 32 cặp, tức 32 cặp **vượt** giới hạn 6000.
- Đèn phụ Mk1: điểm mở chỉ 4-6, bị xếp "đóng", và lợi ích đúng là bằng 0: ngưỡng xử lý đúng trường hợp này.
- Lưu ý: bản có hướng dẫn chỉ có hai quá khứ mở, nên bên bẩn được học đúng các cặp (quá khứ, thay đổi) có trong bài kiểm tra, trên thế giới khác. Người biết trước định luật Malus thì không cần dữ liệu bẩn.
- Vẫn là mô phỏng. Chưa biết Mk2 (máy đang cho thuê) khác Mk1 bao nhiêu; hiệu ứng nhấp nháy, trễ góc, trôi nhiệt chưa có trong mô phỏng, trừ nhiễu góc 0,4 độ là tôi chọn.

## Đo thật: quy trình và tiêu chí (chốt 25/12/2026, trước khi có bất kỳ số đo nào từ máy cho thuê)
Mã: `experiments/theories_of_change/light_lab.py`. Hai cỡ:
- **free**: 4 thay đổi (2 xoay, 2 giảm phơi), 8 cặp mỗi thay đổi, trong đó 2 cặp bẩn; 18 thế giới kiểm tra. Ước tính 772 giây, nhằm nằm trong 1000 giây miễn phí.
- **full**: 6 thay đổi, 16 cặp, 4 cặp bẩn; thêm nhóm đối chứng "bẩn nhưng quá khứ đóng". Ước tính 2456 giây.

Ba chặng: `pilot` (kiểm tra máy) -> `clean` (tính điểm mở) -> `final` (cặp bẩn chọn theo điểm mở, và bài kiểm tra). Mỗi chặng chạy `plan`, `quote`, `submit`, `fetch`, `report`. Chỉ `submit` tiêu tín dụng; nó từ chối khi thiếu hoặc vượt `--max-credits`, và không gửi một chặng hai lần. Mỗi cỡ có hạt giống và kế hoạch cố định.

**Tiêu chí:**
- L1: pilot báo "go" (R2 > 0,95 ở cả hai kênh, độ tương phản > 0,6, mỗi nấc nhạy giảm ít nhất 20%, không bão hoà).
- L2: hai phép xoay có điểm mở > 10, các thay đổi còn lại < 10.
- L3 (chính): lỗi trên quá khứ mở giảm >= 20% so với bên sạch tốt nhất (được chỉnh trên chính bài kiểm tra), và khoảng 95% nằm trên 0.
- L4: trên quá khứ đóng, lỗi bên bẩn không cao hơn bên sạch quá 10%.
- L5 (chỉ full): nhóm đối chứng không giảm lỗi được 10%.
- Bản free là đo thăm dò; báo cáo nó dù kết quả thế nào. Nếu L3 trượt thì không đổi ngưỡng rồi đo lại.

**Diễn tập trên máy giả** (độ nhạy, độ lọt sáng, lệch góc, trộn màu rút ngẫu nhiên; có sai số động cơ, trôi đèn, làm tròn số đếm):
| Cỡ | nhiễu | lần | sạch tốt nhất | bẩn | đối chứng | giảm (nhỏ nhất) | phân loại đúng |
|---|---|---|---|---|---|---|---|
| free | x1 | 40 | 0,487 | 0,202 | - | 59% (39%) | 100% |
| free | x3 | 20 | 0,628 | 0,366 | - | 42% (26%) | 100% |
| full | x1 | 20 | 0,391 | 0,132 | 0,459 | 66% (53%) | 100% |

Khoảng 95% chỉ lấy lại mẫu thế giới kiểm tra, chưa tính ngẫu nhiên của các cặp học.

**Sửa chi phí:** công thức `cost` của `light_tunnel.py` giả định 60 thế giới kiểm tra, còn mô phỏng ở đó dùng 432 và thêm 300 luật đo lặp để ước lượng nhiễu. Vì vậy các con số độ chính xác ở đó không ứng với số giây ghi kèm. `light_lab.py` tính đúng mọi phép đo, và ước lượng nhiễu từ phần dư của phép khớp cộng vài lần đo lặp.
