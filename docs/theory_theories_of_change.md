# Lý thuyết: khi nào hiểu được một sự thay đổi

**Trục của bài nay ở [bản lý thuyết chính](theory_clean_paradox.md); file này giữ các kết quả nền.** Bản 24/12/2026. Gồm bảy định lý phục vụ ba câu hỏi nghiên cứu; sau khảo sát, trục đề xuất là Định lý G (mục 5), Định lý A là nền. Các kết quả cũ (đối xứng, trung bình điều hoà, bão hoà) vẫn nằm trong [bản formulate](formulation_theories_of_change.md) và được dùng làm phụ lục.

## 1. Thiết lập

- **Quy luật** `f` thuộc không gian hữu hạn chiều `R^d`. **Thay đổi** `T_1..T_K` là ánh xạ affine trên không gian đó. Mọi thay đổi dạng `(Tf)(x) = M(x) f(φ(x)) + b(x)`, `φ` phi tuyến tuỳ ý, đều thuộc loại này; hữu hạn chiều là xấp xỉ.
- **Chương trình** `P = (i_1..i_L)`, `T_P = T_{i_L} ∘ … ∘ T_{i_1}`.
- **Họ gốc:** quy luật ban đầu có phân phối `μ_0`, liên tục tuyệt đối trên bao affine `V_0`.
- **Quá khứ `h`:** `V_h` là bao affine của mọi `T_w f`, `f ∈ V_0`, `|w| ≤ h`.
- **Dữ liệu `D_h`:** các bộ `(f, i, T_i f)`, trong đó `f` đã trải qua tối đa `h` thay đổi mà người học không được báo. Mỗi bộ chỉ có **một** thay đổi quan sát được.
- **Khép kín:** `V_{h+1} = V_h`, tức không thay đổi nào đưa quy luật ra khỏi `V_h`.
- **Hiểu:** từ một demo `(f, T_P f)` với `P` không biết, xác định được `T_P g` ở thế giới khác `g`.

Hai loại người học, cùng dữ liệu:

- **Không chương trình:** hàm bất kỳ `Ψ(f, f', g)`, ràng buộc duy nhất là khớp dữ liệu: `Ψ(f, T_i f, g) = T_i g`.
- **Có chương trình:** toán tử affine `T̂_1..T̂_K` khớp dữ liệu; giải thích demo bằng một chuỗi `Q`, `|Q| ≤ L`, với `T̂_Q f = f'`; trả lời `T̂_Q g`.

## 2. Định lý chính (RQ1, RQ2)

**Định lý A.** Với dữ liệu không nhiễu, dù nhiều vô hạn:

1. **Không chương trình thì không hiểu chuỗi.** Hai loại người học dự đoán giống hệt nhau ở mọi thay đổi đơn. Nhưng nếu `(f, T_P f)` không trùng một cặp thay đổi đơn nào thì có những hàm `Ψ` khớp hoàn hảo dữ liệu mà sai tuỳ ý tại demo đó, với mọi `h`.
2. **Có chương trình và khép kín thì một demo là đủ.** Nếu `V_h` khép kín, hoặc `L ≤ h+1`, thì với hầu hết `f` theo `μ_0`, mọi lời giải thích khớp dữ liệu và khớp demo đều cho cùng `T_P g`, với **mọi** `g ∈ V_0`.
3. **Không khép kín thì hỏng đúng tại độ dài `h+2`.** Nếu `V_{h+1} ≠ V_h` thì có chuỗi dài `h+2` mà với hầu hết `f`, kể cả khi *được cho biết đúng chương trình*, có toán tử khớp hoàn hảo dữ liệu nhưng sai tuỳ ý. Thêm bao nhiêu thế giới cùng loại cũng không đổi điều này.

*Chứng minh.*
(1) Dữ liệu chỉ quy định `Ψ` tại các cặp `(f, T_i f)`. Giá trị tại cặp khác không bị ràng buộc.
(2) `T̂_i = T_i` tại mọi quy luật trong dữ liệu, mà chúng sinh ra `V_h`, nên `T̂_i = T_i` trên `V_h`. Chuỗi dài `≤ L` từ `f ∈ V_0` chỉ áp toán tử lên quy luật thuộc `V_{L-1} ⊆ V_h`, nên `T̂_Q = T_Q` trên `V_0`. Giả sử `T̂_Q f = T_P f`. Nếu `T_Q ≠ T_P` trên `V_0` thì `{f ∈ V_0 : T_Q f = T_P f}` là không gian con affine thực sự, hoặc rỗng, nên có độ đo 0. Có hữu hạn `Q` nên hợp của chúng có độ đo 0. Ngoài tập đó, `T_Q = T_P` trên cả `V_0`, nên `T̂_Q g = T_P g`.
(3) `V_{h+1} ≠ V_h` nên có `|w| = h+1` với `T_w V_0 ⊄ V_h`. Tập `{f ∈ V_0 : T_w f ∈ V_h}` là không gian con affine thực sự, có độ đo 0. Lấy hàm affine `ℓ` bằng 0 trên `V_h` và `ℓ(T_w f) ≠ 0`. Với `i` và `v` tuỳ ý, `T̂_i = T_i + ℓ(·)v` khớp mọi dữ liệu. Nếu `w` không chứa bước nào áp `T̂_i` ngoài `V_h` (đúng, vì các tiền tố của `w` ngắn hơn `h+1` nên nằm trong `V_h`) thì chuỗi `(w, i)` dài `h+2` sai đúng `ℓ(T_w f)·v`. ∎

*Đọc thế nào.*
- Dữ liệu và độ chính xác ở thay đổi đơn **không phân biệt được** người hiểu và người không hiểu. Khác biệt nằm ở giả thuyết "thay đổi là thứ lặp lại được trên quy luật".
- Có một ngưỡng rõ: hoặc hiểu mọi chuỗi, hoặc hỏng ngay ở độ dài `h+2`. Dãy `V_0 ⊆ V_1 ⊆ …` dừng sau tối đa `d - dim V_0` bước.
- Mỗi loại thay đổi cần `dim V_h + 1` thế giới ở vị trí tổng quát.
- Phần 1 nói về lớp hàm không giới hạn. Mạng thật có độ trơn nên có thể nội suy; đó là lý do cần thí nghiệm, không chỉ định lý.

**Định lý B (giá của việc chưa khép kín).** Dùng toạ độ `(1, f)` để `T_i` thành tuyến tính, `Π` là phép chiếu lên không gian tuyến tính sinh bởi `V_h`. Giả sử mọi toán tử khả dĩ có `‖T_i(I-Π)‖ ≤ R`. Với `u = T_w f`, sai số xấu nhất tối thiểu của bước kế tiếp là đúng

`R · dist(u, span V_h)`, đạt được bởi `T̂_i = T_iΠ`.

Với cả chuỗi, nếu `‖T̂_i‖ ≤ Λ` thì sai số không quá `2R Σ_j Λ^{L-j} dist(f_{j-1}, span V_h)`.

*Chứng minh.* Dữ liệu cho `T_iΠu`; phần còn lại `T_i(I-Π)u` có thể là vectơ bất kỳ dài tối đa `R‖(I-Π)u‖`. Tâm quả cầu là lựa chọn minimax. Phần chuỗi: áp Định lý 3 (telescoping) với sai số từng bước `‖(T̂_i - T_i)(I-Π)f_{j-1}‖ ≤ 2R·dist`. ∎

*Dùng được ngay:* khoảng cách này đo được **chỉ từ thay đổi đơn**, nên báo trước chuỗi nào sẽ hỏng.

## 3. Khi nào một demo không dạy được gì (RQ1)

**Định lý C (luật hạng).** Gọi `r` là hạng của phần tuyến tính của `T_P - T_Q` trên `V_0`, `s_1..s_r > 0` là các giá trị kỳ dị. Giả sử `μ_0` có mật độ không quá `κ`, giá nằm trong quả cầu bán kính `B`, `D = dim V_0`, `v_k` là thể tích quả cầu đơn vị `k` chiều. Khi đó

`P( ‖T_P f - T_Q f‖ ≤ δ ) ≤ κ · v_r v_{D-r} B^{D-r} · δ^r / (s_1 … s_r)`.

*Chứng minh.* Điều kiện buộc toạ độ của `f` dọc `r` hướng kỳ dị nằm trong elip thể tích `v_r δ^r/Πs_i`; `D-r` hướng còn lại nằm trong quả cầu bán kính `B`. Nhân với mật độ. ∎

Thế giới *mù hoàn toàn* có xác suất 0, nhưng *gần mù* thì không, và hai lời giải thích chỉ khác nhau ở ít hướng (hạng thấp) thì dễ bị lẫn hơn nhiều. Tập mù `{f : T_P f = T_Q f}` là nghiệm của một hệ tuyến tính nên **tính được từ toán tử đã học**.

## 4. Lời giải thích có phải là ảo giác của toạ độ không (RQ3)

**Định lý D (đọc được là thật).** Hai người học có cơ sở hàm khác nhau, cùng khớp hoàn hảo `D_h`, và hệ số của mỗi quy luật là duy nhất trong từng cơ sở. Khi đó có ánh xạ affine khả nghịch `G` với `T̂'_i = G T̂_i G⁻¹` trên `V_h`. Vì vậy mọi đại lượng tính từ *hàm* `x ↦ (T_Q f)(x)`, với `f ∈ V_0` và các quy luật trung gian thuộc `V_h`, là như nhau ở hai người học và bằng sự thật.

*Hệ quả.* Công thức của từng thay đổi đọc được với mọi `h`. **Toàn bộ bảng tương tác và thứ tự của các cặp đọc được ngay khi `h ≥ 1`**, kể cả khi họ chưa khép kín. Đại số ở mọi độ dài đọc được khi khép kín.

*Chứng minh.* Với `f` trong dữ liệu, hai người học biểu diễn cùng một hàm, `Φc = Φ'c'`. Hệ số duy nhất nên `c' = Gc` với `G` affine, khả nghịch trên `V_h`. Áp cho cả `f` và `T_i f` được quan hệ liên hợp. Cặp `(i,j)` chỉ cần `T_i f ∈ V_1`. ∎

**Định lý E (đọc ra chỗ sẽ sai).** Dữ liệu sau thay đổi là `y ~ N(μ, σ²I)`. Người học dự đoán `a` cho chương trình đúng `P` và `b` cho `Q`; đặt `D̂ = a - b`, `e = μ - a`. Xác suất chọn nhầm `Q` thay vì `P` theo khoảng cách là

`Φ( -[ ‖D̂‖/2 + ⟨D̂, e⟩/‖D̂‖ ] / σ )`.

*Chứng minh.* Chọn nhầm khi `‖y-b‖ < ‖y-a‖`, tức `2⟨D̂, y-a⟩ + ‖D̂‖² < 0`; vế trái là Gauss với trung bình `2⟨D̂,e⟩ + ‖D̂‖²` và độ lệch chuẩn `2σ‖D̂‖`. ∎

Khi sai số mô hình `e` vuông góc với `D̂`, xác suất lẫn chỉ phụ thuộc `‖D̂‖`, là ảnh hưởng thứ tự mà mô hình **tin là có**. Mô hình đánh giá thấp một tương tác sẽ lẫn hai chương trình, dù thế giới phân biệt chúng rất rõ. Số hạng `⟨D̂,e⟩` làm lệch về một phía.

## 5. Có nhiễu, dữ liệu hữu hạn (trục mới, 24/12)

**Định lý G (nghịch lý thí nghiệm sạch).** Toạ độ `(1, f)`; mỗi thay đổi có `n` thế giới, đo sau thay đổi có nhiễu `τ²` trên mỗi trong `d` toạ độ; toán tử ước lượng bằng bình phương tối thiểu. Tỷ lệ `ε` thế giới đã trải qua một thay đổi trước đó mà không ai ghi lại; phần còn lại là thế giới gốc. `S_0`, `S_1` là ma trận moment bậc hai của quy luật gốc và của quy luật đã qua một thay đổi, hạng `p_0`, `p_1`. Tính theo đơn vị `τ²d/n`, khi `n → ∞` với `ε` cố định:

- sai số một bước trên thế giới gốc: `tr(S_0 M_ε⁺) ≤ p_0 / (1-ε)`;
- sai số bước thứ hai của chuỗi: `tr(S_1 M_ε⁺) ≤ p_1 / ε`;

với `M_ε = (1-ε)S_0 + εS_1`. Còn khi `ε = 0` và `V_1 ⊄ V_0`, sai số bước thứ hai **không giảm về 0 với mọi `n`** (Định lý B).

*Chứng minh.* Hiệp phương sai của ước lượng là `(τ²/n) M_ε⁺` cho mỗi toạ độ đầu ra. Vì `M_ε ⪰ (1-ε)S_0` và ảnh của `S_0` nằm trong ảnh của `M_ε`, ta có `tr(S_0 M_ε⁺) ≤ rank(S_0)/(1-ε)`. Bước hai làm tương tự với `M_ε ⪰ εS_1`. ∎

*Hệ quả.*
- Chọn `ε = n^{-1/2}`: hiểu được (sai số bước hai cỡ `n^{-1/2}`, về 0) trong khi giá phải trả ở một bước có tỷ lệ tiến về 0. Dữ liệu hoàn toàn sạch thì không bao giờ hiểu được.
- Điểm số một bước **không báo** sự khác nhau này: hai bộ dữ liệu có điểm gần bằng nhau, một bộ dạy được chuỗi, một bộ thì không.
- Nếu tối thiểu hoá cận `p_0/(1-ε) + λp_1/ε` thì `ε* = √(λp_1)/(√p_0 + √(λp_1))`.
- Điều kiện dùng: `nε` phải lớn hơn hẳn `p_1`.

**Định lý F (hiểu chậm hơn dự đoán đúng một bậc).** Biết các toán tử, chưa biết chương trình trong một tập hữu hạn. Demo ở `k` thế giới độc lập, nhiễu `σ` trên mỗi toạ độ. Quy luật có giá compact, mật độ liên tục. Gọi `r` là hạng nhỏ nhất của `T_P - T_Q` trên các cặp có tập mù đi qua phần trong của miền có mật độ dương. Sai số Bayes (tiên nghiệm đều), khi `σ → 0`:

- đoán kết quả không nhiễu ở chính thế giới demo: cỡ `σ^{kr+2}`;
- đoán ở thế giới khác: cỡ `σ^{kr}`.

Tỷ số luôn là `σ^{-2}`, không phụ thuộc `k` và `r`. Với `m` mẫu mỗi thế giới, `σ² ∝ 1/m`: thêm **mẫu** chỉ đổi cơ số, thêm **thế giới** thì tăng số mũ.

*Chứng minh.* Đặt `S² = Σ_j ‖(T_P-T_Q)f_j‖²`. Như Định lý C, cộng thêm mật độ dương ở gần tập mù, `P(S ≤ δ) ≍ δ^{kr}`. *Cận trên:* chọn chương trình gần dữ liệu nhất; xác suất chọn nhầm `Q` không quá `Φ(-S/2σ)`; chọn nhầm tốn `O(1)` ở thế giới khác nhưng chỉ tốn `‖(T_P-T_Q)f_1‖² ≤ S²` ở thế giới demo. Lấy kỳ vọng được `σ^{kr}` và `σ^{kr+2}`. Cặp không có tập mù góp phần nhỏ theo hàm mũ. *Cận dưới:* cho người học biết chương trình là `P` hoặc `Q`; rủi ro Bayes bằng `E[π(1-π)·(khoảng cách hai câu trả lời)²]`, và `π(1-π)` bị chặn dưới trên một biến cố có xác suất hằng số khi `S ≤ σ`. ∎

*Khi toán tử cũng phải học,* với sai số chuỗi không quá `η`: xác suất nhầm không quá cỡ `(σ+η)^{kr}` (thay `S` bằng `S/2 - O(η)` trong cận trên), và sai số ở thế giới khác không quá cỡ `η² + (σ+η)^{kr}`. Định lý G cho biết `η`.

## 6. Kiểm tra

**F và G trên hệ chính xác** (`scripts/formulation_rates_check.py`). Số mũ đo được, dự đoán / thế giới khác: `(r,k)=(1,1)`: 3,00 / 1,00; `(1,2)`: 4,01 / 2,00; `(2,1)`: 4,00 / 2,00; `(3,1)`: 5,00 / 3,00; `(1,3)`: 4,98 / 2,99. G khớp công thức trong khoảng 5% khi `nε ≥ 120`; ở `nε = 12` thì công thức tiệm cận thấp hơn thật 3 lần.

**G trên quy luật thật** (`rates.py 0 dirty`, seed 0, cho biết chương trình đúng, toán tử ước lượng lại trên cơ sở hàm đã học; sai số ở độ dài 1 / 3):

| Tỷ lệ thế giới có quá khứ | Hệ điểm | Phản ứng-khuếch tán | Cánh tay |
|---|---|---|---|
| 0 | 0,023 / 0,071 | 0,016 / 0,067 | 0,050 / 0,138 |
| 1% | 0,023 / 0,043 | 0,016 / 0,044 | 0,050 / 0,138 |
| 5% | 0,023 / 0,033 | 0,016 / 0,034 | 0,050 / 0,132 |
| 10% | 0,023 / 0,032 | 0,016 / 0,028 | 0,050 / 0,112 |
| 50% | 0,023 / 0,031 | 0,016 / 0,025 | 0,053 / 0,101 |

- Hệ điểm dùng 1000 thế giới mỗi thay đổi, hai hệ kia 600.
- *Đối chứng:* dùng cơ sở hàm của mô hình **chưa từng thấy** quá khứ, kết quả gần như vậy (điểm: 0,021/0,073 khi 0%, 0,035 khi 10%; phản ứng-khuếch tán: 0,017/0,068 và 0,030). Vậy lợi ích đến từ toán tử, không phải từ cơ sở hàm.
- *Chưa kiểm:* huấn luyện lại cả mạng ở từng tỷ lệ; các seed khác; Swimmer. Cánh tay cần tỷ lệ cao hơn hẳn và vẫn còn sai số xấp xỉ lớn.

**F trên mô hình đã học: chưa thấy được** (`rates.py 0 worlds`). Cùng tổng số mẫu, chia ra 4 thế giới giảm sai số ở thế giới mới so với dồn vào một thế giới, phần lớn trường hợp chỉ khoảng 0-35%. Tỷ số giữa hai loại sai số chỉ là 1,0-1,6, không tăng khi nhiễu giảm. Nghĩa là các mức nhiễu này chưa vào vùng tiệm cận, hoặc các cặp hay bị lẫn khác nhau gần như ở mọi thế giới. F hiện chỉ là kết quả lý thuyết; **không dùng làm khẳng định thực nghiệm**.

**Hệ đại số chính xác** (`scripts/formulation_main_theorem_check.py`, vài giây):

| Định lý | Kết quả |
|---|---|
| A: một demo, chuỗi dài 3 chưa biết, 200 hệ | lỗi trung vị 0,40 khi `h=0`; 9e-16 khi `h=1` (lớn nhất 5e-15) |
| C: số mũ của xác suất gần mù, hạng 1 / 2 / 3 | đo được 0,96 / 1,96 / 2,94 |
| D: bảng tương tác của hai người học khác toạ độ | trùng nhau và trùng sự thật tới 6 chữ số |
| E: xác suất nhầm, ba mức sai số mô hình | mô phỏng lệch công thức không quá 0,0002 |

**Mô hình đã học** (`theory_vs_learned.py`, seed 0):

- *Định lý B.* Đo mức mỗi thay đổi đẩy quy luật ra khỏi vùng huấn luyện, chỉ dùng thay đổi đơn; so với sai số thêm của chuỗi bắt đầu bằng thay đổi đó, ở mô hình *không* có quá khứ. Tương quan: hệ điểm 0,67-0,80; cánh tay 0,61-0,77; phản ứng-khuếch tán 0,95-0,96; Swimmer 0,93-0,95 (khoảng ứng với hai cách chọn số chiều). Mỗi tương quan chỉ có 6 điểm; ở Swimmer nó chủ yếu do `mix`, thay đổi vừa rò nhiều nhất vừa gây lỗi lớn nhất.
- *Định lý E.* 30 cặp có thứ tự thật sự quan trọng, bốn môi trường. Ở 22 cặp được dự báo không lẫn, tỷ lệ lẫn đo được không quá 1%. Cả 8 cặp được dự báo có thể lẫn (7-25%) đều là `mix/sat` hoặc `gear/sat` ở cánh tay và Swimmer; tỷ lệ đo được 0-63%. Bảng chỉ dùng `D̂` nên không đoán được lệch về phía nào.

## 7. Giới hạn và việc còn thiếu

1. **Công cụ chứng minh là đại số tuyến tính cơ bản.** Giá trị nằm ở câu hỏi, ngưỡng khép kín và việc nó dự báo được mô hình học, không ở độ khó. Reviewer có thể nói định lý "đơn giản".
2. **Tính mới của từng định lý** (chi tiết ở [khảo sát, mục bổ sung 24/12](survey_novelty_2026-12.md)). Phần 2 và 3 của Định lý A **không đủ mới để làm trục**: hệ con nhìn thấy được thì xác định duy nhất đã có ở [2605.12010](https://arxiv.org/abs/2605.12010), và việc huấn luyện trên trạng thái đã biến đổi giúp ghép hai thay đổi đã được đo ở [2611.38023](https://arxiv.org/abs/2611.38023). Trục nên là Định lý G.
3. **Nhiễu và hữu hạn mẫu:** F và G là tiệm cận; G coi quy luật trước thay đổi là quan sát chính xác. Chưa có cận không tiệm cận cho cả đường ống.
4. **Chỉ gần affine:** các thay đổi vật lý của MuJoCo không chính xác affine trên cơ sở hữu hạn chiều. Cần thêm số hạng sai số xấp xỉ.
5. **Nhãn thay đổi** vẫn được giả định là biết.
