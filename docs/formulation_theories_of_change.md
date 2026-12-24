# Theories of Change: formulate bài toán cho NeurIPS 2027

Bản nháp 2, 23/12/2026. Tên tạm: *Theories of Change: Learning How Laws Change Without Knowing the Laws*.

## 1. Câu hỏi khoa học

> **Khi một thế giới thay đổi, ta có thể biết gì về *sự thay đổi* đó, và khi nào hiểu biết ấy mang sang được thế giới khác, nếu ta không bao giờ biết phương trình của thế giới nào cả?**

NEO học chương trình tác động lên **trạng thái**: ảnh trước → ảnh sau. Ở đây chương trình tác động lên **quy luật**: động lực học trước → động lực học sau. Quy luật không quan sát được, chỉ thấy các chuyển động do nó sinh ra. Vì vậy phải suy ra chương trình khi cả đầu vào lẫn đầu ra của nó đều ẩn.

Ví dụ: kỹ sư thấy robot A trước và sau sự cố, kết luận "trục bị lệch, rồi tải tăng", và dự đoán được robot B khác hẳn sẽ ra sao nếu gặp đúng sự cố đó. Mô hình chỉ khớp lại robot A sau sự cố thì không làm được việc này, dù dự đoán robot A hoàn hảo.

**Luận điểm trung tâm: dự đoán đúng không có nghĩa là hiểu đúng.** Hai cách giải thích có thể cho cùng một thế giới sau thay đổi mà lại khác nhau ở thế giới khác. Bài báo cho biết chính xác khi nào điều đó xảy ra, tốn bao nhiêu dữ liệu để tránh, và cách học được lý thuyết mang đi được.

## 2. Bài toán

- **Quy luật** `f ∈ F`, với `y = f(x,a) + ε`, `ε ~ N(0,σ²I)`. Không biết dạng của `f`.
- **Thay đổi** `O_i : F → F` biến một quy luật thành quy luật khác. Không biết `O_i`.
- **Chương trình** `P = (i₁,…,i_L)`, `O_P = O_{i_L} ∘ … ∘ O_{i₁}`. Thứ tự có ý nghĩa vì `O_j O_i ≠ O_i O_j` nói chung.
- **Huấn luyện:** nhiều thế giới, mỗi thế giới có dữ liệu trước và sau **một** thay đổi, kèm nhãn mờ (biết hai lần thay đổi cùng loại, không biết loại gì).
- **Kiểm tra:** thế giới mới `f` với `n` mẫu trước, `m` mẫu sau một **chuỗi** thay đổi chưa từng thấy. Yêu cầu:
  1. suy ra chương trình (tới mức tương đương);
  2. dự đoán thế giới `f` sau thay đổi;
  3. **mang sang thế giới khác `g`**: dự đoán `O_P g` khi chỉ có dữ liệu trước thay đổi của `g`.

Nhiệm vụ 3 là phép thử chính. Nhiệm vụ 2 có thể giải bằng cách khớp lại dữ liệu sau thay đổi, không cần hiểu gì.

## 3. Lý thuyết

> Bản thống nhất, dùng cho bài: [theory_theories_of_change.md](theory_theories_of_change.md).

Ký hiệu `Stab(f) = {S : O_S f = f}`: các thay đổi mà thế giới `f` không để lộ ra.

### Định lý 1. Đối xứng của thế giới là sự mơ hồ của lý thuyết
Giả sử các thay đổi tạo thành nhóm. Quan sát hoàn hảo trước/sau của cùng chương trình `P` trên các thế giới `f₁,…,f_K`. Khi đó `O_P g` xác định được với mọi `P` **khi và chỉ khi**

`Stab(f₁) ∩ … ∩ Stab(f_K) ⊆ Stab(g)`.

*Chứng minh.* `Q` khớp mọi quan sát ⇔ `O_Q f_k = O_P f_k` ∀k ⇔ `S = P⁻¹Q ∈ ∩Stab(f_k)`. Với `Q = PS`: `O_Q g = O_P g` ⇔ `O_S g = g`. ∎

Ý nghĩa: thế giới càng đối xứng càng ít dạy ta về sự thay đổi, dù dự đoán trong chính nó là hoàn hảo. Hệ quả dùng được ngay: chọn thế giới (hoặc thí nghiệm) **phá đối xứng** để hiểu thay đổi. Với thay đổi không khả nghịch như bão hoà, thay nhóm con bằng quan hệ `P ~_f Q ⇔ O_P f = O_Q f`; điều kiện trở thành `∩ ~_{f_k} ⊆ ~_g`.

### Định lý 2. Định luật trung bình điều hoà: "trước" và "sau" không thay thế được nhau
Giả sử `F` lồi và bất biến với các thay đổi, `O` tuyến tính và bảo toàn chuẩn `L²(ρ)`, mẫu trước/sau lấy từ `ρ`. Đặt `Δ² = ‖O_P f − O_Q f‖²`. Với hai giả thuyết đồng khả năng, `f` chưa biết, mọi phương pháp có sai số trong trường hợp xấu nhất ít nhất

`¼ · exp( − n_eff Δ² / 2σ² )`,  với **`n_eff = nm/(n+m) ≤ min(n,m)`**.

*Chứng minh.* So `(f,P)` với `(f',Q)`. KL bằng `[n‖f−f'‖² + m‖O_P f − O_Q f'‖²]/2σ²`. Do bảo toàn chuẩn, số hạng hai là `m‖h−f'‖²` với `h = O_Q⁻¹O_P f`. Lấy `f' = (nf+mh)/(n+m) ∈ F`, KL nhỏ nhất là `nm/(n+m)·‖f−h‖²/2σ²`, và `‖f−h‖ = Δ`. Áp dụng Bretagnolle–Huber. ∎

- Đây là dạng tổng quát của Định lý 5 trong [ghi chú V5](q1_v5_prechange_theory.md): `AC/(A+C)` chính là luật này trong trường hợp hai toạ độ.
- **Hệ quả về thứ tự:** đặt `Δ = ‖(O_jO_i − O_iO_j) f‖`. Biết được cái nào xảy ra trước hay không phụ thuộc vào mức không giao hoán *trên thế giới đó*, so với nhiễu.
- **Chiều đạt được (cần viết chứng minh đủ):** với `F` tuyến tính `d` chiều và `K` chương trình, bình phương tối thiểu đồng thời dự kiến đúng khi `n_eff Δ²/σ² ≳ log K + √(d log K)`.
- **Mở rộng cho thay đổi không bảo toàn chuẩn:** thay `n_eff Δ²` bằng độ tách `S = min_{f'} [n‖f−f'‖² + m‖O_P f − O_Q f'‖²]`. Cùng lập luận cho cận dưới `¼exp(−S/2σ²)`. [Pilot](pilot_theories_of_change.md) cho thấy `n_eff` đơn thuần không đủ ở trường hợp này.
- **Phần khó còn mở:** dữ liệu là quỹ đạo thay vì mẫu độc lập, và thay đổi không affine trên không gian quy luật.

### Định lý 3. Học từ thay đổi đơn, ghép thành chuỗi
Đặt `f_j` là quy luật thật sau `j` thay đổi, `ε_j(f) = ‖Ô_j f − O_j f‖`, `Λ_l` là hằng số Lipschitz của `Ô_l`. Khi đó

`‖Ô_P f − O_P f‖ ≤ Σ_j (Π_{l>j} Λ_l) · ε_j(f_{j−1})`.

*Chứng minh.* Thay lần lượt từng toán tử thật bằng toán tử học. ∎

Điều quan trọng là sai số được đo tại **thế giới đã bị thay đổi** `f_{j−1}`, không phải thế giới gốc. Nếu lúc huấn luyện chưa gặp thế giới giống vậy thì ghép chuỗi hỏng, dù từng thay đổi đơn được học tốt. Bài cần thêm cận dưới tương ứng và số thế giới tối thiểu theo cấu trúc của `O`.

### Định lý 4. Phi tuyến với trạng thái, affine với quy luật
Mọi thay đổi dạng `(O f)(x) = M(x) f(φ(x)) + b(x)`, với `φ` phi tuyến tuỳ ý, là ánh xạ **affine** trên không gian quy luật. Gọi `T_i` là tập thế giới huấn luyện có dữ liệu (không nhiễu) cho thay đổi `i`. Trong lớp toán tử affine, dãy quy luật `f_0,f_1,…,f_L` của một chuỗi được xác định duy nhất từ dữ liệu thay đổi đơn **khi và chỉ khi** `f_{j−1} ∈ aff(T_{i_j})` ở mọi bước `j`.

*Chứng minh.* (⇐) Ánh xạ affine được xác định trên bao affine của các điểm đã biết; quy nạp theo `j`. (⇒) Lấy bước đầu tiên có `f_{j−1} ∉ aff(T_{i_j})`: tồn tại ánh xạ affine khớp mọi dữ liệu huấn luyện nhưng nhận giá trị tuỳ ý tại `f_{j−1}`; các bước trước không đổi vì đều nằm trong bao affine. Vậy `f_j` không xác định. ∎

*Hệ quả.* Nếu các quy luật nằm trong một không gian affine `D` chiều bất biến với mọi thay đổi, thì `D+1` thế giới ở vị trí tổng quát cho mỗi thay đổi là đủ cho **mọi chuỗi, mọi độ dài, mọi thế giới** trong không gian đó, dù chưa từng thấy chuỗi nào. Khi không gian chỉ bất biến gần đúng, sai số theo Định lý 3.

*Kiểm tra:* `scripts/formulation_coverage_check.py` cho lỗi 0,09–0,26 ở `D` thế giới và 1e−14 ở `D+1`, với chuỗi dài 1, 3 và 8. Ở hệ đã học, affine vượt MLP từ khoảng 48 thế giới **chỉ khi cơ sở hàm được cho trước**; khi học cả hệ thống từ 300 hoặc 1.200 thế giới, hai loại toán tử gần ngang nhau ([pilot, vòng 3](pilot_theories_of_change.md)).

### Mệnh đề 5. Lặp lại không thay được tình huống mới
Mô hình học được luôn lệch một ít so với quy luật thật. Giả sử độ lệch tại `R` tình huống (đầu vào khác nhau) là nhiễu Gauss **tương quan** có hiệp phương sai `C ≻ 0`, mỗi tình huống được đo lặp `n` lần với nhiễu `σ²`. Gọi `δ` là chênh lệch dự đoán của hai lý thuyết tại `R` tình huống đó. Độ tách giữa hai lý thuyết là

`S = δᵀ (C + σ²/n · I)⁻¹ δ ≤ δᵀ C⁻¹ δ`,

và mọi phép kiểm định sai ít nhất `Φ(−√S/2)` (tiên nghiệm đều). Nói riêng, khi `C = s²I` thì `S ≤ R·max δ²/s²`, dù `n → ∞`.

*Chứng minh.* Trung bình theo tình huống là thống kê đủ, có phân phối `N(μ, C + σ²/n·I)` với `μ` lệch nhau `δ`; kiểm định tối ưu giữa hai Gauss cùng hiệp phương sai sai `Φ(−√S/2)`. Vì `C + σ²/n·I ⪰ C` nên nghịch đảo nhỏ hơn. ∎

Ý nghĩa: hệ đã ổn định và cứ quay lại các trạng thái cũ thì quan sát thêm gần như vô ích; phải **đặt lại hệ** hoặc đẩy nó tới trạng thái mới. Kiểm tra (`scripts/formulation_saturation_check.py`): cùng 4.096 mẫu, 1 tình huống đạt độ chính xác 0,69, còn 64 tình huống đạt 1,00; mô phỏng khớp công thức trong ±0,002.

### Mệnh đề 6. Tính khép kín: khi nào thay đổi đơn là đủ cho cả chuỗi

Giả sử mỗi thay đổi là ánh xạ affine `T_i` trên hệ số quy luật (Định lý 4). Gọi `V_0` là bao affine của họ quy luật gốc, `V_h` là bao affine của mọi quy luật đạt được từ họ gốc sau tối đa `h` thay đổi. Người học chỉ thấy các cặp trước/sau của *một* thay đổi, ở những thế giới đã trải qua 0 đến `h` thay đổi không được ghi lại.

1. Dữ liệu không nhiễu xác định `T_i` trên `V_h` và không xác định gì thêm: hai ánh xạ affine trùng nhau trên `V_h` cho cùng dữ liệu, dù khác nhau tuỳ ý ngoài `V_h`.
2. Vì vậy mọi chuỗi dài tới `h+1` đều dự đoán được. Nếu `V_{h+1} = V_h` thì **mọi độ dài** đều dự đoán được.
3. Nếu có `f` trong họ gốc và chuỗi `w` dài `h+1` mà `T_w f` nằm ngoài `V_h`, thì tồn tại toán tử khớp hoàn hảo dữ liệu nhưng sai ở chuỗi `w` nối thêm một thay đổi `T_i`. Thêm bao nhiêu thế giới cùng loại cũng không sửa được.

*Chứng minh.* (1) Ánh xạ affine được quyết định bởi giá trị trên một tập sinh affine, và tự do ở phần bù. (2) Chuỗi dài `L` chỉ áp dụng toán tử lên các quy luật trung gian thuộc `V_{L-1}`. Với `L ≤ h+1` thì `V_{L-1} ⊆ V_h`. Nếu `V_{h+1}=V_h` thì mỗi `T_i` đưa `V_h` vào chính nó, nên `V_k=V_h` với mọi `k ≥ h`. (3) Cộng vào `T_i` một ánh xạ affine bằng 0 trên `V_h` và khác 0 tại `T_w f`. ∎

Dãy `V_0 ⊆ V_1 ⊆ …` tăng trong không gian hữu hạn chiều nên luôn dừng, chậm nhất sau `d - dim V_0` bước. Mệnh đề nói về khả năng xác định khi không nhiễu và *biết đúng chương trình*; nó chưa cho cận sai số khi `T_i` chỉ xấp xỉ affine.

Kiểm tra: `scripts/formulation_closure_check.py` (sai số 0,5-0,6 ở mọi chuỗi dài hơn 1 khi `h=0`; cỡ 1e-15 ở mọi độ dài khi họ khép kín sau một bước).

### Kiểm tra bằng số
Hệ đồ chơi: quy luật là hàm trên đường tròn (13 hệ số chưa biết), 24 thay đổi không giao hoán. Toán tử cho trước, quy luật phải ước lượng.

| Định lý 1: đối xứng của `f` | Đúng ở thế giới cũ | Đúng ở thế giới mới | Lý thuyết |
|---|---|---|---|
| không có | 1,00 | 1,00 | 1 |
| bậc 2 | 1,00 | 0,51 | 1/2 |
| bậc 3 | 1,00 | 0,36 | 1/3 |

| Định lý 2: cùng `n_eff = 100` | Tổng mẫu | Độ chính xác |
|---|---|---|
| 200 / 200 | 400 | 0,892 |
| 125 / 500 | 625 | 0,902 |
| 500 / 125 | 625 | 0,870 |
| 110 / 1100 | 1210 | 0,877 |
| 1100 / 110 | 1210 | 0,900 |

Giữ `n = 50` và tăng `m` từ 800 lên 3200 chỉ đưa độ chính xác từ 0,627 lên 0,660; trong khi 800/800 đạt 1,000. Chạy lại: `python scripts/formulation_theory_check.py` (khoảng 1,5 phút). Định lý 3 chưa kiểm tra bằng số.

## 4. Câu hỏi nghiên cứu

> Bản chốt của RQ và phương pháp nằm ở [methodology](methodology_theories_of_change.md); bảng dưới là bản nháp ban đầu, giữ lại để đối chiếu dự đoán.

| RQ | Câu hỏi | Dự đoán có thể sai được | Hình chính |
|---|---|---|---|
| **RQ1 Biết được** | Khi nào quan sát một thế giới đủ để hiểu thay đổi? | Lỗi khi mang sang tăng theo đối xứng của thế giới, dù lỗi tại chỗ bằng 0 | Lỗi tại chỗ và lỗi mang sang theo mức đối xứng |
| **RQ2 Giá phải trả** | Cần bao nhiêu dữ liệu trước và sau? | Mọi đường cong (thế giới, chương trình, ngân sách) chập về một trục độ tách `S/σ²` (bằng `n_eff Δ²/σ²` khi bảo toàn chuẩn) | Một đường cong chung |
| **RQ3 Ghép chuỗi** | Chỉ học thay đổi đơn có hiểu được chuỗi tương tác chưa từng thấy không? | Độ sâu ghép được quyết định bởi `ε_j(f_{j−1})`, không phải lỗi trên thay đổi đơn | Lỗi theo độ dài chuỗi và mức tương tác |
| **RQ4 Hiểu hay khớp** | Lý thuyết tường minh có hơn mô hình dự đoán mạnh không? | Ngang nhau tại chỗ, tách nhau khi mang sang | Hai cột: tại chỗ, thế giới mới |
| **RQ5 Dùng được** | Các quy luật trên có còn đúng khi giả định bị vi phạm, và có giúp chọn thí nghiệm không? | Chọn thế giới/hành động phá đối xứng cần ít mẫu hơn chọn theo sai số dự đoán | Số mẫu cần để đạt cùng độ chính xác |

RQ4 cũng là phép thử sống còn: nếu in-context transformer mang sang tốt ngang phương pháp có cấu trúc thì luận điểm phải viết lại.

## 5. Phương pháp (khung, chưa tune)

1. **Bộ mã hoá quy luật:** dữ liệu → biểu diễn của hàm `f̂` (function encoder hoặc neural process), không dùng phương trình.
2. **Thay đổi là toán tử trên biểu diễn đó**, dùng chung cho mọi thế giới. Huấn luyện từ thay đổi đơn.
3. **Suy luận đồng thời** quy luật và chương trình từ cả dữ liệu trước lẫn sau, tìm trên các chuỗi, trả về mọi chuỗi còn khớp.
4. **Nhất quán khi ghép:** cho toán tử gặp cả các thế giới đã bị thay đổi, nhắm thẳng vào `ε_j(f_{j−1})` của Định lý 3.

## 6. Các cửa thực nghiệm

| Môi trường | Thay đổi | Trả lời | Vai trò |
|---|---|---|---|
| A. Hệ đồ chơi có nhóm đối xứng | xoay, phản xạ | RQ1, RQ2 | Kiểm tra định lý chính xác |
| B. Động lực học 2D (kế thừa Q1) | xoay lực, độ lợi, bão hoà, khối lượng, cản, gió | RQ1–RQ4 | Môi trường chính, có đáp án đúng |
| C. MuJoCo | tải, cản khớp, đấu nhầm/lệch cơ cấu chấp hành, trọng lực | RQ3–RQ5 | Quy luật phức tạp, không viết tay được |
| D. PDE | hệ số khuếch tán, hướng gió, nguồn | RQ3, RQ4 | So trực tiếp với NOS/SPLICE |
| E. Dữ liệu thật (tuỳ chọn) | tổ hợp can thiệp gen, hoặc robot trước/sau sự cố | RQ4 | Tăng ý nghĩa; chỉ làm khi A–C xong |

Phép kiểm tra bổ sung: bỏ từng thành phần, nhiễu và nhãn sai, lực chưa mô hình hoá, thay đổi ngoài tập đã học, độ dài chuỗi 1–4, số thế giới huấn luyện, chi phí tính.

Baseline: khớp lại từ đầu trên dữ liệu sau; in-context transformer; CoDA/GEPS; NEO; NOS/SPLICE; ghép cộng; CSA; oracle biết phương trình.

## 7. Đóng góp dự kiến

1. Một bài toán mới: học chương trình trên quy luật, đánh giá bằng khả năng mang sang thế giới khác.
2. Lý thuyết về cái gì biết được và giá của nó (Định lý 1, 2), và khi nào ghép chuỗi được (Định lý 3, 4).
3. Phương pháp suy ra từ lý thuyết, không cần phương trình.
4. Bằng chứng trên nhiều loại hệ rằng dự đoán tốt và hiểu được sự thay đổi là hai việc khác nhau.

## 8. Rủi ro

- Định lý 1 có chứng minh ngắn. Sức nặng nằm ở kết hợp với Định lý 2, phần thay đổi không khả nghịch và bằng chứng thực nghiệm; cần làm sâu thêm chiều đạt được và trường hợp phi tuyến.
- Đối xứng *gần đúng* quan trọng hơn đối xứng tuyệt đối trên hệ thật; Định lý 2 xử lý qua `Δ` nhỏ, nhưng cần đo được `Δ` trên MuJoCo.
- Học toán tử từ thay đổi đơn đã đạt ở [pilot 2D](pilot_theories_of_change.md); chưa thử trên MuJoCo, quỹ đạo, và thay đổi không affine.
