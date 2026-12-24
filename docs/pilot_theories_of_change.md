# Pilot: học toán tử thay đổi từ thay đổi đơn (23/12/2026)

**Kết luận: qua cổng đi-hay-dừng, ở mức pilot.** Học từng thay đổi riêng lẻ, không biết phương trình, là đủ để suy ra chuỗi 2–3 thay đổi chưa từng thấy và mang sang thế giới mới. Mô hình không có chương trình, học trên cùng dữ liệu, thất bại.

## Thiết lập
- Quy luật 2D ngẫu nhiên: lực bão hoà qua ma trận ngẫu nhiên, cản tuyến tính, bậc hai và Coulomb, lò xo, Magnus, độ lệch. Mô hình chỉ thấy cặp `(x,y)` nhiễu `σ=0,01`, 64 mẫu trước và 64 mẫu sau.
- Sáu thay đổi: xoay lực, độ lợi, bão hoà đầu vào, khối lượng, cản, gió. 21/36 cặp có thứ tự tương tác. Nhãn mờ, huấn luyện **chỉ trên một thay đổi**.
- Kiểm tra: demo ở thế giới `f`, dự đoán ở thế giới khác `g`. Suy luận tìm trên 259 chuỗi (132 lớp khác nhau).
- Lỗi chia cho độ lớn của thay đổi: 1 = "coi như không có gì xảy ra".
- Mỗi mô hình 20 phút CPU (2 luồng); transformer 45 phút (3 luồng).

Phương pháp chính: biểu diễn quy luật bằng hệ số trên cơ sở học được (ridge), mỗi thay đổi là một ánh xạ affine trên hệ số, ghép chuỗi bằng nhân ma trận, suy luận đồng thời quy luật và chương trình.

## Kết quả chính: lỗi khi mang sang thế giới mới

| Phương pháp | Học từ | 1 thay đổi | 2 | 3 | Seed |
|---|---|---|---|---|---|
| **Toán tử affine** | thay đổi đơn | **0,069** | **0,070** | **0,068** | 3 |
| Toán tử MLP | thay đổi đơn | 0,078 | 0,073 | 0,075 | 3 |
| Ghép cộng (cùng toán tử affine) | thay đổi đơn | 0,069 | 0,141 | 0,202 | 3 |
| Một mã, không chương trình | thay đổi đơn | 0,143 | 0,462 | 0,589 | 3 |
| In-context transformer | thay đổi đơn | 0,223 | 0,440 | 0,553 | 1 |
| Một mã, học thẳng trên chuỗi | chuỗi 1–3 | 0,188 | 0,133 | 0,163 | 1 |

100 thế giới mỗi độ dài; các seed dùng chung tập kiểm tra. Độ chính xác chương trình của toán tử affine: 0,94–1,00.

- **Dự đoán khác với hiểu:** tại chỗ, ở độ dài 3, khớp lại dữ liệu sau đạt 0,048, ngang toán tử affine 0,050. Khớp lại không cho cách nào để mang sang.
- **Độ sâu** (biết trước chuỗi, trung vị): từ 1 lên 8 thay đổi, lỗi chỉ tăng 0,072→0,086, 0,056→0,083, 0,058→0,081 ở ba seed.
- **Chuỗi dài 4** (60 thế giới, seed 0): affine 0,091 ± 0,029; một mã học trên chuỗi 1–3 là 0,165 ± 0,021; transformer học trên chuỗi 1–3 là 0,235 ± 0,025.

## RQ1: thế giới "mù" thì không dạy được
Demo ở thế giới có cơ cấu chấp hành yếu dần; chuỗi luôn chứa thay đổi của cơ cấu chấp hành. Lỗi tuyệt đối, seed 0/1/2:

| Độ mạnh | Tại chỗ | Thế giới mới | Đúng chương trình |
|---|---|---|---|
| 0 | 0,014 / 0,011 / 0,012 | **0,174 / 0,161 / 0,170** | 0,05 / 0,17 / 0,13 |
| 0,03 | 0,015 / 0,011 / 0,012 | 0,137 / 0,102 / 0,118 | 0,20 / 0,38 / 0,32 |
| 0,1 | 0,015 / 0,011 / 0,012 | 0,046 / 0,023 / 0,026 | 0,70 / 0,90 / 0,88 |
| 1 | 0,021 / 0,016 / 0,017 | 0,027 / 0,021 / 0,022 | 1,00 / 1,00 / 1,00 |

Lỗi tại chỗ không cảnh báo gì, trong khi lỗi mang sang lớn hơn 6,6–7,8 lần so với demo tốt.

## RQ2: phải mở rộng định luật
- Chấm bằng phần dư đơn thuần cho kết quả sai: cùng `n_eff = 32`, độ chính xác chạy từ 0,67 đến 0,98. Dùng prior đúng trên không gian quy luật thì còn 0,96–0,99 (nhiễu 0,15).
- Với thay đổi không bảo toàn chuẩn, đại lượng đúng là độ tách `S = min_{f'} [ n‖f−f'‖² + m‖O_P f − O_Q f'‖² + prior ]/σ²`. Khi bảo toàn chuẩn và bỏ prior, nó trở về `n_eff Δ²/σ²`.
- Ở nhiễu 0,5 (13 ngân sách, 200 thế giới), độ chính xác tăng 0,3 → 0,99 theo `S`. Hai phía "nhiều trước" và "nhiều sau" gần nhau (0,58/0,59; 0,70/0,69; 0,99/0,98) nhưng lệch ở khoảng giữa (0,73/0,86 và 0,86/0,94). **Chưa phải một đường cong chung.** Chỉ có seed 0.

## Điều pilot chưa chứng minh
1. **Tính affine có cần thiết không.** Toán tử MLP gần ngang. Lợi thế rõ nhất đến từ việc có chương trình ghép được, chưa phải từ dạng affine.
2. **Vai trò của độ phủ (Định lý 3).** Với nền hẹp, lỗi tăng nhanh hơn theo độ sâu (0,040→0,095 so với khoảng 0,06–0,07→0,08 ở nền rộng), đúng hướng nhưng yếu và chỉ 1 seed.
3. **Bão hoà rồi tăng độ lợi** còn kém: 0,24–0,42 lỗi tương đối, một phần vì hiệu ứng gộp nhỏ.
4. **Baseline chưa hội tụ.** Transformer được ít bước, loss còn giảm. Mô hình một mã học trên chuỗi đạt 0,13–0,16, nên phát biểu đúng là "cấu trúc thay được dữ liệu chuỗi", không phải "mạng nơ-ron không làm được".
5. Mọi thay đổi ở đây đều affine trên không gian quy luật, có lợi cho ta. Cần thêm thay đổi không affine (ví dụ giới hạn lực tổng).
6. Mẫu độc lập thay vì quỹ đạo; chưa có CoDA/GEPS, NEO, NOS/SPLICE bản gốc; chưa có MuJoCo.

## Chạy lại
Trong `experiments/theories_of_change`: `train.py METHOD SEED PHÚT wide 2`, sau đó `evaluate.py 0 wide 100`, `evaluate_theory.py 0 rq1`, `evaluate_budget.py 0 200 0.5`, `evaluate_depth.py wide 0 1 2`, `evaluate_long.py 60`. Checkpoint nằm ở `results/toc` (không đưa vào git). Ngân sách tính bằng phút nên số bước phụ thuộc máy.

---

# Vòng 2: ba phép thử vào chỗ yếu (23–24/12/2026)

## A. Cần bao nhiêu thế giới cho mỗi thay đổi?
**Kiểm tra chính xác** (`scripts/formulation_coverage_check.py`, không gian `D` chiều, không nhiễu, chỉ học thay đổi đơn): lỗi ở `D` thế giới là 0,09–0,26, ở `D+1` rơi xuống 1e−14, cho mọi độ dài chuỗi 1/3/8, với `D` = 12 và 48. Đúng Định lý 4. Có nhiễu 1% thì ngay tại `D+1` lỗi còn lớn (0,11–0,23) và cần thêm thế giới: 0,010–0,017 ở `2D`.

**Hệ đã học** (`evaluate_worlds.py`; cố định cơ sở của baseline *mono*, vốn không dùng toán tử nào, học lại toán tử từ `W` thế giới; trung vị lỗi ở chuỗi 3; seed 0/1/2):

| Số thế giới | Affine | MLP |
|---|---|---|
| 16 | 0,678 / 0,685 / 0,639 | **0,580 / 0,521 / 0,540** |
| 48 | **0,393 / 0,360 / 0,371** | 0,450 / 0,439 / 0,442 |
| 64 | **0,252 / 0,193 / 0,251** | 0,424 / 0,383 / 0,380 |
| 128 | **0,130 / 0,111 / 0,122** | 0,289 / 0,237 / 0,261 |
| 512 | **0,115 / 0,098 / 0,110** | 0,155 / 0,141 / 0,149 |

- Affine cải thiện nhanh quanh `d+1 = 49` (cơ sở có 48 hệ số) và chỉ còn khoảng một nửa lỗi của MLP ở 64–128 thế giới. Dưới ngưỡng đó MLP nhỉnh hơn. Đây là lợi thế về **hiệu quả dữ liệu**; ở vòng 1 nó bị che vì có vô hạn thế giới.
- Lưu ý: cơ sở được học từ rất nhiều thế giới, chỉ toán tử bị giới hạn. MLP dùng một cấu hình cố định, chưa dò siêu tham số.

## B. Thay đổi không affine trên không gian quy luật
Thêm *cap* (giới hạn lực tổng) và *stick* (lực tổng yếu bị triệt tiêu); 8 thay đổi, 47/64 cặp tương tác, 2 seed.

| Mang sang thế giới mới (seed 0 / 1) | 1 | 2 | 3 |
|---|---|---|---|
| Affine | 0,104 / 0,133 | 0,126 / 0,153 | 0,134 / 0,158 |
| MLP | 0,118 / 0,151 | 0,135 / 0,162 | 0,144 / 0,161 |
| Ghép cộng | 0,103 / 0,136 | 0,165 / 0,187 | 0,200 / 0,208 |
| Một mã (seed 0) | 0,180 | 0,325 | 0,372 |

- Lỗi khoảng gấp đôi vòng 1 nhưng không vỡ, và MLP **không** tốt hơn affine dù giả định affine sai.
- Lý do (`evaluate_floor.py`): ở *cap*, toán tử affine sai 0,107 / 0,129, còn khớp **trực tiếp** quy luật sau thay đổi vào cùng cơ sở sai 0,108 / 0,133. Toán tử đã chạm sàn; nút thắt là **cơ sở hàm**, không phải tính affine. *Stick* có lỗi tương đối 0,70–0,77 vì thay đổi quá nhỏ (0,064) so với sàn 0,05: phép thử này chưa nói được gì về nó.
- Độ chính xác chương trình giảm còn khoảng 0,6 ở chuỗi 3.
- Seed 1 có khoảng một nửa số bước do máy bận.

## C. Dữ liệu là quỹ đạo
Mỗi ngữ cảnh là một quỹ đạo 64 hoặc 256 bước, hành động ngẫu nhiên giữ 4 bước; đo trên trạng thái của một quỹ đạo mới. Seed 0.

1. **Mô hình học từ điểm độc lập, kiểm tra bằng quỹ đạo:** chương trình vẫn đúng 0,90–0,98, nhưng lỗi tại điểm bất kỳ tăng từ 0,06–0,08 lên 0,39–0,45. Trên trạng thái mà quỹ đạo đi qua, lỗi là 0,12–0,20. Một quỹ đạo không cho biết quy luật ở nơi nó không đến, kể cả khi biết trước chuỗi.
2. **Học hoàn toàn từ quỹ đạo** (6.000 thế giới, mỗi thế giới một thay đổi, 4.000 bước huấn luyện, 60 thế giới kiểm tra, ngữ cảnh 256):

| | 1 | 2 | 3 |
|---|---|---|---|
| MLP | 0,215 | 0,185 | 0,178 |
| Affine, khớp đồng thời | 0,332 | 0,301 | 0,265 |
| Một mã | 0,284 | 0,487 | 0,538 |

3. **MLP thắng ở đây là do cách chấm chương trình, không do toán tử.** Biết trước chuỗi, hai toán tử gần bằng nhau (200 thế giới: 0,205/0,192; 0,186/0,177; 0,177/0,170). Khi affine dùng cùng cách chấm một chiều như MLP, lỗi còn 0,206 / 0,194 / 0,185. Khớp đồng thời không có prior bị quá khớp khi quỹ đạo phủ kém, cùng bệnh với RQ2 ở vòng 1. Cách chấm này được chọn sau khi thấy kết quả, nên phải xác nhận trên seed mới.

## Điều này đổi gì trong bài
- Luận điểm cho affine: **ít thế giới hơn**, có định lý và ngưỡng rõ; không phải "chính xác hơn khi dữ liệu vô hạn". *(Đã thu hẹp ở vòng 3, mục D: chỉ đúng khi cơ sở được cho trước.)*
- Suy luận mặc định phải là chấm Bayes với prior trên không gian quy luật; bỏ khớp đồng thời thô.
- Định lý 1 nên dùng chuẩn theo **vùng được ghé thăm**. Câu hỏi mới: chọn hành động nào để quỹ đạo dạy được thay đổi? Đây là nối tự nhiên với phần *active* của V5.
- Cơ sở hàm mạnh hơn là việc kỹ thuật ưu tiên trước MuJoCo.

**Còn thiếu:** thêm seed cho phần C; suy luận có prior trên quỹ đạo; giới hạn cả số thế giới dùng học cơ sở; baseline đã công bố; MuJoCo.

**Ghi chú chạy lại:** `TOC_EXTRA=1` bật thay đổi không affine, `TOC_TRAJ=1` bật quỹ đạo, `TOC_STEPS=N` đặt ngân sách theo số bước (dùng khi máy có thể ngủ). Bản quỹ đạo đầu tiên trong `results/toc_traj` hỏng vì máy ngủ giữa chừng (427–695 bước); kết quả ở trên lấy từ `results/toc_rollout`.

---

# Vòng 3: sửa suy luận và thu hẹp luận điểm (24/12/2026)

## D. Học cả hệ thống từ ít thế giới (seed 0)
| Lỗi mang sang ở độ dài 1 / 2 / 3 | 300 thế giới | 1.200 thế giới |
|---|---|---|
| Affine | 0,111 / 0,110 / 0,112 | 0,100 / 0,093 / 0,096 |
| MLP | 0,118 / 0,125 / 0,122 | 0,101 / 0,094 / 0,096 |
| Ghép cộng | 0,111 / 0,151 / 0,184 | 0,100 / 0,140 / 0,176 |
| Một mã | 0,246 / 0,496 / 0,562 | – |
| Khớp thẳng thế giới đích sau thay đổi | 0,096 / 0,074 / 0,063 | 0,093 / 0,073 / 0,063 |

**Bác bỏ luận điểm "affine cần ít thế giới hơn hẳn"** của vòng 2 cho trường hợp học cả hệ thống. Nó chỉ đúng với cơ sở cố định. Điều còn đứng vững: thay đổi là toán tử trên quy luật và ghép được theo thứ tự.

## E. Suy luận có mô hình lỗi học được
Phần dư được chuẩn hoá bằng hiệp phương sai lỗi, ước lượng từ thay đổi **đơn** trong thế giới huấn luyện. 400 thế giới, quỹ đạo, so theo cặp với cách chấm một chiều:

| | Trước | Sau | Chênh |
|---|---|---|---|
| Affine, seed 0 | 0,808 | 0,882 | +0,075 ± 0,037 |
| Affine, seed 1 | 0,808 | 0,870 | +0,062 ± 0,039 |
| MLP, seed 1 | 0,817 | 0,873 | +0,055 ± 0,039 |

Con số 0,92 từng thấy ở chuỗi 3 là do tập kiểm tra 100 thế giới may mắn (0,73–0,92 giữa các tập). Đã thử và bỏ: prior/evidence Bayes chuẩn, lỗi tăng theo độ dài, prior theo độ dài; đều kém hơn.

## F. Chứng chỉ: tự biết demo không dạy được gì
Demo ở thế giới gần mù, 3 seed. Dự báo "lỗi mang sang > 0,1" (AUROC): mức bất đồng của các chuỗi còn khả dĩ **tại thế giới đích** 0,83 / 0,89 / 0,89; entropy hậu nghiệm 0,73–0,80; phần dư trong demo 0,45–0,48, tức như đoán mò. Chỉ trả lời 25% ca chắc nhất giảm lỗi từ khoảng 0,086 xuống 0,028.

## G. Thu thập dữ liệu
- Cùng 128 bước, chia thành 1 / 4 / 16 / 128 quỹ đạo: lỗi quy luật 0,08 / 0,037 / 0,016 / 0,013 (3 seed). Khớp Mệnh đề 5.
- Hành động theo tò mò hơn ngẫu nhiên ở quỹ đạo ngắn: 0,20–0,25 so với 0,32–0,35 (32 bước); còn 0,16–0,18 so với 0,20–0,22 ở 128 bước.
- **Giả thuyết bị bác bỏ:** "lý thuyết đã suy ra giúp chọn nơi khám phá". Dùng đúng chương trình, sai chương trình hay chỉ tò mò cho kết quả gần như nhau.
