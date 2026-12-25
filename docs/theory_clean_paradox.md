# Nghịch lý thí nghiệm sạch: bản lý thuyết chính

Bản 24/12/2026. Đây là trục của bài. Các kết quả nền (Định lý A-F) nằm ở [bản lý thuyết trước](theory_theories_of_change.md).

> **Một câu.** Muốn biết một thay đổi làm gì, thí nghiệm càng sạch càng tốt; muốn biết các thay đổi ghép với nhau ra sao, thí nghiệm sạch là vô dụng, và chỉ cần một *số lượng cố định* thế giới "bẩn" là đủ.

## 1. Thiết lập

- **Quy luật** là vectơ `f` (kèm toạ độ hằng 1). **Thay đổi** `T_1..T_K` là ánh xạ tuyến tính trên không gian đó.
- **Quá khứ** `w` là chuỗi thay đổi đã xảy ra trước khi ta tới; `w = ∅` là thế giới sạch. `S_w = E[(T_w f)(T_w f)ᵀ]`, `V_w` là ảnh của `S_w`, `p_0 = dim V_∅`.
- **Thiết kế** `π`: xác suất gặp từng quá khứ `w`, `|w| ≤ h`. `M = Σ_w π_w S_w`.
- **Dữ liệu** cho mỗi thay đổi `i`: `n` bộ độc lập `(g, y)`, `g = T_w f`, `y = T_i g + τξ`, `ξ ~ N(0, I_d)`. Người học thấy `g` và `y`, **không** thấy `w`. Không bộ nào chứa hai thay đổi quan sát được.
- **Rủi ro tại quá khứ `w`:** `Risk_w = E‖(T̂_i - T_i) T_w f‖²`. `Risk_∅` là điểm một bước quen thuộc. `Risk_w` với `w ≠ ∅` là sai số của bước tiếp theo trong chuỗi `(w, i)`.
- `p` là số chiều của không gian sinh bởi mọi `V_w`, `|w| ≤ h`.

## 2. Sạch thì mù

**Định lý 1.** Giả sử `π` chỉ có thế giới sạch, và `T_i` chỉ được biết là có chuẩn ngoài `V_∅` không quá `R`. Với mọi người học, mọi `n`, kể cả `τ = 0`:

`sup Risk_w ≥ R² · E dist²(T_w f, V_∅)`.

*Hằng số `R`* là khoảng cách giữa toán tử thật và phỏng đoán mặc định trên các hướng chưa thấy. Nếu thay đổi gần với "không đổi gì" ở đó thì `R` nhỏ và nghịch lý nhẹ.

Hơn nữa, không phép kiểm định nào dựa trên thay đổi đơn ở thế giới sạch phát hiện được rằng mình đang sai.

*Chứng minh.* Đặt `Π` là phép chiếu lên `V_∅` và xét hai hệ `T^± = T_iΠ ± R·C(I-Π)`, `C` là ánh xạ đẳng cự (cần `d ≥ dim` phần bù cần xét). Hai hệ trùng nhau trên `V_∅` nên sinh cùng một phân phối dữ liệu; người học trả lời giống nhau. Với mọi câu trả lời `a`, trung bình của `‖a - T^+g‖²` và `‖a - T^-g‖²` ít nhất là `‖(T^+ - T^-)g/2‖² = R²‖(I-Π)g‖²`. Lấy kỳ vọng theo `g = T_w f`. Phần cuối: hai phân phối dữ liệu trùng nhau nên mọi phép kiểm có lực bằng mức ý nghĩa. ∎

**Hệ quả 1b (không biết mình sai gì, nhưng biết mình mù ở đâu).** Với quá khứ một bước `w = (j)`, cận dưới của Định lý 1 là `R²·E dist²(T_j f, V_∅)`. Đại lượng `E dist²(T_j f, V_∅)` xác định được từ dữ liệu sạch, vì `T_j f` chính là quy luật *sau* của thay đổi `j`. Gọi nó là **độ mở cửa** của `j`.

*Chứng minh.* `V_∅` là ảnh của mômen bậc hai của quy luật trước; phân phối của `T_j f` quan sát được (với nhiễu trung bình 0 đã biết hiệp phương sai thì trừ đi được). ∎

*Đọc thế nào.* Độ mở cửa bằng 0 với mọi `j` thì dữ liệu sạch đã đủ cho chuỗi hai bước. Nếu lớn ở vài `j`, chỉ cần tạo thế giới có quá khứ là các `j` đó.

**Mệnh đề 2 (không cần sổ ghi chép).** Với hồi quy `y` theo `g`, biết thêm `w` không giúp gì cho việc ước lượng `T_i`.

*Chứng minh.* Phân phối của `y` khi biết `(g, i)` không phụ thuộc `w`. Vậy hàm hợp lý của `T_i` có điều kiện theo các `g` là như nhau dù biết hay không biết `w`. ∎

*Phạm vi:* điều này chỉ nói về suy luận có điều kiện theo `g`. Bản thân phân phối của `g` khi biết `w` có chứa thông tin về các `T`, nếu người học còn biết phân phối quy luật gốc; ta không dùng thông tin đó. Nếu người học còn được đo thế giới *trước cả quá khứ* thì đó là dữ liệu thêm, không nằm trong mệnh đề.

## 3. Định luật bảo toàn và thiết kế tối ưu

Đặt `r_w(π) = tr(S_w M⁺)` nếu `V_w` nằm trong ảnh của `M`, và `r_w = ∞` nếu không.

**Định lý 3.**
1. *Cận dưới, mọi người học, mọi `n`:* `sup_T Risk_w ≥ (τ²d/n) · r_w(π)`.
2. *Bảo toàn:* với **mọi** thiết kế, `Σ_w π_w r_w(π) = dim(ảnh của M)`.
3. *Hệ quả:* với mọi thiết kế và mọi người học, có một quá khứ `w` mà `sup_T Risk_w ≥ τ²dp/n`.
4. *Đạt được:* có thiết kế `π*`, dùng không quá `p(p+1)/2` quá khứ khác nhau, với `r_w(π*) ≤ p` cho mọi `|w| ≤ h`. Nếu `‖M^{-1/2}g‖² ≤ κp` hầu chắc chắn thì với xác suất ít nhất `1 - p·0,86^{n/(κp)}`, bình phương tối thiểu có rủi ro (theo nhiễu) không quá `2τ²dp/n` tại **mọi** quá khứ.

*Chứng minh.* (1) Cố định các `g`, ghép thành `X`. Đặt tiên nghiệm Gauss lên các phần tử của `T_i` và cho phương sai tới vô hạn; rủi ro Bayes tới `τ²d·tr(S_w(XᵀX)⁺)`, hoặc vô hạn nếu `V_w` không nằm trong ảnh của `XᵀX`. Hàm `A ↦ tr(S A⁻¹)` lồi trên ma trận xác định dương nên theo Jensen kỳ vọng ít nhất là `tr(S_w (nM)⁻¹)`. (2) `Σπ_w tr(S_w M⁺) = tr(MM⁺)`. (3) Nếu `rank M < p` thì có `r_w = ∞`; nếu bằng `p` thì trung bình là `p`, nên giá trị lớn nhất ít nhất là `p`. (4) Lấy `π*` cực đại hoá `log det M` trên không gian `p` chiều. Đạo hàm theo hướng `S_w` là `tr(S_w M⁻¹) - p`, phải không dương tại điểm cực đại (định lý Kiefer-Wolfowitz). Số điểm theo Carathéodory. Chernoff ma trận cho `XᵀX/n ⪰ M/2` với xác suất đã nêu; khi đó `tr(S_w (XᵀX)⁻¹) ≤ 2r_w/n`. ∎

*Đọc thế nào.*
- **Hiểu và dự đoán chia nhau một ngân sách cố định `p`.** Thiết kế sạch dồn cả vào một bước: `r_∅ = p_0`, mọi quá khứ dẫn ra ngoài có `r_w = ∞`.
- **Giá của việc hiểu mọi chuỗi dài tới `h+1`** là tối đa tỷ số `p/p_0` ở điểm một bước: số chiều của mọi thứ có thể xảy ra, chia cho số chiều của thế giới gốc.
- Trường hợp hai loại thế giới, tỷ lệ bẩn `ε`: `r_∅ ≤ p_0/(1-ε)` và `r_w ≤ p_w/ε`. Nếu `V_∅ ∩ V_w = {0}` thì cả hai là đẳng thức, và biên đánh đổi là `p_0/r_∅ + p_w/r_w = 1`.

## 4. Một số lượng, không phải một tỷ lệ

**Định lý 4.** Cho vô hạn thế giới sạch và `k` thế giới đã qua `w`. Đặt `q = dim(V_∅ + V_w) - p_0`.
1. `k < q`: vẫn còn hướng không ai thấy, Định lý 1 áp dụng trên hướng đó.
2. `k ≥ q`, vị trí tổng quát, `τ = 0`: `T_i` được xác định chính xác trên `V_∅ + V_w`.
3. Có nhiễu, phần của `T_w f` nằm ngoài `V_∅` là Gauss trung bình 0 không suy biến: `Risk_w = τ²d · q/(k-q-1)` khi `k > q+1`, và vô hạn khi `q ≤ k ≤ q+1`.

*Chứng minh.* `T_i` đã biết trên `V_∅`. Tách `g = a + b`, `a ∈ V_∅`, `b` thuộc phần bù cố định `q` chiều. `y - T_i a = T_i b + τξ` là hồi quy `q` chiều với `k` mẫu. (1), (2) là điều kiện hạng. (3) Rủi ro là `τ²d·E tr(Σ_b (BᵀB)⁻¹)`, và `E(BᵀB)⁻¹ = Σ_b⁻¹/(k-q-1)` cho phân phối Wishart. ∎

*Đọc thế nào.* Có một triệu thế giới sạch cũng cần đúng ngần ấy thế giới bẩn như khi có một nghìn, **khi quy luật được đo chính xác** (nếu không, xem mục 6). **Tỷ lệ bẩn cần thiết tiến về 0** khi dữ liệu lớn lên.

**Định lý 5 (sai số cả chuỗi).** Với bình phương tối thiểu, `P = (i_1..i_L)` không lặp thay đổi nào, `Π` là phép chiếu lên không gian đã thấy và bất biến với các `T_i`. Khi `n → ∞`:

`E‖(T̂_P - T_P)f‖² = (τ²/n) Σ_j ‖T_{i_L}Π … T_{i_{j+1}}Π‖²_F · r_{(i_1..i_{j-1})}(π) + o(1/n)`,

trong đó thừa số ở `j = L` là `‖I‖²_F = d`.

*Chứng minh.* Khai triển bậc nhất `T̂_P - T_P = Σ_j T̂_{>j}(T̂_{i_j} - T_{i_j})T_{<j}`. Các `T̂_i` khác nhau dùng dữ liệu độc lập nên các số hạng không tương quan. Mỗi số hạng có nhiễu đẳng hướng ở đầu ra, hiệp phương sai `(τ²/n)M⁺` ở đầu vào. Ngoài không gian đã thấy `T̂_i` bằng 0, nên có `Π`. ∎

## 5. Mọi lớp mô hình, kể cả mạng nơ-ron

Phần này không cần tuyến tính. `L_0(A)`, `L_1(A)` là mất mát một bước của mô hình `A` trên thế giới sạch và thế giới bẩn, `A` thuộc một lớp **bất kỳ**. `A_ε` là một cực tiểu toàn cục của `(1-ε)L_0 + εL_1`.

**Định lý 6.** Với `0 < ε < ε' < 1`:
1. *Đơn điệu:* `L_1(A_ε') ≤ L_1(A_ε)` và `L_0(A_ε') ≥ L_0(A_ε)`.
2. *Giá:* `L_0(A_ε) - min L_0 ≤ ε/(1-ε) · [L_1(A°) - min L_1]`, với `A°` là cực tiểu bất kỳ của `L_0`.
3. Nếu có một mô hình tốt nhất cho cả hai thì giá bằng 0 với mọi `ε < 1`.

*Chứng minh.* Đặt `ρ = ε/(1-ε)`. Tính cực tiểu cho `L_0(A_ε) + ρL_1(A_ε) ≤ L_0(A_ε') + ρL_1(A_ε')` và bất đẳng thức đối xứng với `ρ'`. Cộng lại: `(ρ'-ρ)(L_1(A_ε') - L_1(A_ε)) ≤ 0`. Thay vào bất đẳng thức đầu được phần về `L_0`. (2) So `A_ε` với `A°`. (3) Lấy `A°` là mô hình chung đó. ∎

**Hệ quả 7 (thêm dữ liệu sạch có thể làm hiểu kém đi).** Giữ `k` thế giới bẩn, tăng số thế giới sạch `n`, và coi `L_0` đã ổn định: đó là giảm `ε = k/(n+k)`. Khi đó điểm một bước trên thế giới sạch không xấu đi, còn sai số ở bước tiếp theo của chuỗi **không tốt lên**; nó xấu đi thật sự khi mô hình không khớp hoàn hảo cả hai.

*Giới hạn:* nói về cực tiểu toàn cục của mất mát huấn luyện. Mạng thật chỉ tối ưu gần đúng, và `L_0` thực nghiệm thay đổi theo `n`.

## 6. Khi quy luật được đo có nhiễu

Các mục trên coi `g` là quan sát chính xác. Thật ra ta chỉ có `g̃ = g + e`, với `e` độc lập, trung bình 0, hiệp phương sai `νI`; đo bằng `m` điểm thì `ν` cỡ `1/m`.

**Định lý 8 (dữ liệu sạch nhấn chìm dữ liệu bẩn).** Có `n` thế giới sạch và `k` thế giới bẩn. Ở thế giới bẩn, `g = a + b`, `a ∈ V_∅`, `b` thuộc `q` hướng mới, không tương quan với `a`, hiệp phương sai `sI_q`. Khi số mẫu lớn với tỷ lệ `k/(n+k)` cố định, bình phương tối thiểu chỉ giữ lại trên các hướng mới một phần

`α = ks / (ks + (n+k)ν)`

của toán tử thật, nên sai số do lệch ở bước tiếp theo là `(1-α)² E‖T_i b‖²`. Muốn `α` không về 0, phải có `k ≳ nν/s`: một **tỷ lệ**, không còn là một số lượng.

*Chứng minh.* `E[y g̃ᵀ] = T_iM`, `E[g̃g̃ᵀ] = M + νI`, nên giới hạn là `T_iM(M+νI)⁻¹`. `M` là khối chéo trên `V_∅` và các hướng mới, khối sau bằng `ks/(n+k)·I_q`. ∎

*Đọc thế nào.* Định lý 4 đúng khi `n ≪ ks/ν`. Vượt mốc đó, mỗi thế giới sạch thêm vào chỉ dạy một điều sai: "theo hướng này không có gì xảy ra". Điểm một bước trên thế giới sạch không cho thấy điều đó.

**Định lý 9 (trọng số thiết kế giữ lại mọi điều đã thấy).** Cho các vectơ bất kỳ `x_1..x_N` trong `R^d` (gồm cả nhiễu) và `Λ ≻ 0`. Gọi `w*` là trọng số cực đại hoá `log det(Σ w_i x_i x_iᵀ + Λ)` trên đơn hình, `M* = Σ w*_i x_i x_iᵀ`. Khi đó với mọi thế giới `i` và mọi hướng `u`:

`uᵀ(M* + Λ)u ≥ (uᵀx_i)² / d`.

Cận này không phụ thuộc số thế giới sạch. Lặp lại một thế giới đã có không làm `M*` thay đổi.

*Chứng minh.* Đặt `A = M* + Λ`. Điều kiện tối ưu cho `x_iᵀA⁻¹x_i ≤ tr(M*A⁻¹) ≤ d` với mọi `i`. Cauchy-Schwarz cho `(uᵀx_i)² ≤ (uᵀAu)(x_iᵀA⁻¹x_i)`. Tập `{Σ w_i x_i x_iᵀ}` không đổi khi lặp lại một điểm, và hàm mục tiêu lõm chặt theo ma trận này. ∎

**Thuật toán.** Đo mỗi quy luật hai lần để ước lượng hiệp phương sai nhiễu `Z`; lấy `Λ = 10Z`; tính `w*` bằng phép lặp nhân; dùng nửa `w*`, nửa trọng số đều (cận trên giảm một nửa). **Không cần biết thế giới nào bẩn.**

*Chưa chứng minh:* cận rủi ro đầy đủ cho ước lượng dùng trọng số này, vì trọng số phụ thuộc chính nhiễu của dữ liệu. Định lý 9 chỉ nói các hướng còn thấy được.

## 7. Dự báo và kiểm tra

> **Đọc trước, 24/12 tối.** Các bảng trên quy luật thật trong mục này dùng bình phương tối thiểu gần như không ràng buộc. Ở hướng chưa thấy, nó đoán toán tử bằng 0 ("xoá sạch"), một phỏng đoán rất tệ. So với phỏng đoán "không đổi gì", lợi ích của thế giới bẩn **nhỏ hơn nhiều**:
>
> | 9.600 thế giới, sai số độ dài 3 | 0 thế giới bẩn | 240 thế giới bẩn | giảm |
> |---|---|---|---|
> | Điểm, bảng cũ | 0,113 | 0,080 | 29% |
> | Điểm, kéo về "không đổi gì" | 0,083 | 0,074 | 11% |
> | Phản ứng-khuếch tán, bảng cũ | 0,080 | 0,039 | 51% |
> | Phản ứng-khuếch tán, kéo về "không đổi gì" | 0,047 | 0,037 | 21% |
> | Cánh tay, bảng cũ | 0,181 | 0,142 | 22% |
> | Cánh tay, kéo về "không đổi gì" | 0,172 | 0,143 | 17% |
>
> (`pool_refit.py`, cùng độ mạnh ridge bằng 1 ở cả ba; 2 lần rút; một seed; môi trường phản ứng-khuếch tán dùng mạng huấn luyện với 0 thế giới bẩn nên khác nhẹ với bảng bên dưới.)
>
> **Huấn luyện cả mạng không cho thấy hiệu ứng** ở phản ứng-khuếch tán (một seed, 4000 bước): 0 thế giới bẩn 0,037 / 0,044, 240 thế giới bẩn 0,038 / 0,047 (độ dài 1 / 3). Huấn luyện dần xuất phát từ "không đổi gì", và nó cũng không tận dụng được 240 thế giới bẩn: ước lượng lại toán tử trên chính mạng đó cho 0,039 thay vì 0,050 khi biết chương trình.
>
> Bằng chứng trên cả mạng hiện chỉ có ở Swimmer: 0,267 → 0,234 và 0,269 → 0,237 (hai seed, một nửa số thế giới là bẩn).
>
> *Điều còn đúng:* Định lý 1-9; điểm một bước không phân biệt được các mô hình có sai số chuỗi rất khác nhau (0,042 / 0,080 so với 0,043 / 0,047 trên cùng dữ liệu). *Điều phải bỏ:* mọi câu nói 2,5% thế giới bẩn làm giảm một nửa sai số.

**Hệ chính xác** (`scripts/formulation_paradox_check.py`):

| Định lý | Dự báo | Đo được |
|---|---|---|
| 3.2 | tổng bằng `p = 8` với mọi thiết kế | 8,000000 ở ba thiết kế ngẫu nhiên |
| 3.4 | quá khứ xấu nhất bằng `p` | 8,0000; thiết kế ngẫu nhiên: 12,8-19,7 |
| 4.3 (`q = 3`) | `k = 5, 7, 10, 18, 60`: 3 / 1 / 0,5 / 0,214 / 0,054 | 2,89 / 1,00 / 0,50 / 0,215 / 0,054 |
| 5 | tỷ số đo trên dự báo bằng 1 | 0,95-1,05 ở năm chuỗi, sai số chuẩn 0,03-0,05 |
| 6 | giá không vượt cận | đúng ở cả bốn `ε` |

**Quy luật thật, cơ sở hàm đã học** (`rates.py 0 number`; seed 0; chương trình đúng được cho biết; sai số chuỗi dài 3, trung bình 3 lần rút thế giới bẩn; tập thế giới sạch chỉ rút một lần):

| Môi trường | thế giới sạch `n` | `k=0` | `k=10` | `k=40` | `k=160` |
|---|---|---|---|---|---|
| Điểm | 200 | 0,072 | 0,059 | 0,036 | 0,032 |
| | 1600 | 0,067 | 0,062 | 0,043 | 0,032 |
| Phản ứng-khuếch tán | 200 | 0,069 | 0,036 | 0,028 | 0,023 |
| | 1600 | 0,064 | 0,039 | 0,030 | 0,024 |
| Cánh tay | 200 | 0,147 | 0,118 | 0,106 | 0,098 |
| | 1600 | 0,180 | 0,143 | 0,130 | 0,101 |

- *Định lý 4:* tăng thế giới sạch 8 lần gần như không thay được thế giới bẩn; thêm 40 thế giới bẩn thì có. Sai số đi theo `k`, không theo tỷ lệ.
- *Đính chính 24/12:* bản trước nói thêm thế giới sạch làm chuỗi xấu đi rõ ở cánh tay (0,147 → 0,180 khi `k = 0`). Đó là may rủi của một lần rút tập sạch. Rút lại 6 lần: 0,146 ± 0,005 → 0,145 ± 0,003 khi `k = 0`; 0,102 ± 0,001 → 0,107 ± 0,002 khi `k = 40`. Ở cỡ dữ liệu này tác hại nhỏ; nó chỉ lớn khi `n` vượt mốc của Định lý 8.

**Nhiễu đầu vào, hệ chính xác** (`scripts/formulation_noisy_input_check.py`, `k = 40`, `ν = 0,003`; sai số tương đối ở bước tiếp theo):

| thế giới sạch `n` | dự báo Định lý 8 | bình phương tối thiểu | trọng số thiết kế |
|---|---|---|---|
| 100 | 0,000 | 0,002 | 0,010 |
| 1.000 | 0,005 | 0,007 | 0,009 |
| 10.000 | 0,185 | 0,209 | 0,011 |
| 60.000 | 0,670 | 0,659 | 0,005 |

**Nhiễu đầu vào, quy luật thật** (`rates.py 0 noise 64 4 many`; 40 thế giới bẩn; seed huấn luyện 0, 4 lần rút dữ liệu, sai số chuẩn không quá 0,005; sai số chuỗi dài 3). Từ 16.000 trở lên là **mô phỏng**: 1600 thế giới sạch khác nhau, mỗi cái tính lặp 10-1000 lần.

| Môi trường | cách ước lượng | `n` = 1.600 | 16.000 | 160.000 | 1.600.000 | chưa thấy thế giới bẩn |
|---|---|---|---|---|---|---|
| Điểm | bình phương tối thiểu | 0,035 | 0,052 | 0,064 | 0,066 | 0,067 |
| | trọng số thiết kế | 0,032 | 0,032 | 0,032 | 0,032 | 0,071 |
| Phản ứng-khuếch tán | bình phương tối thiểu | 0,029 | 0,041 | 0,058 | 0,064 | 0,065 |
| | trọng số thiết kế | 0,027 | 0,027 | 0,027 | 0,028 | 0,073 |
| Cánh tay | bình phương tối thiểu | 0,105 | 0,134 | 0,158 | 0,162 | 0,163 |
| | trọng số thiết kế | 0,106 | 0,106 | 0,106 | 0,107 | 0,184 |

- Sai số một bước gần như không đổi trong cả bảng (ví dụ môi trường điểm luôn 0,021-0,022): **sự lãng quên không hiện ra ở điểm một bước.**
- Đo mỗi quy luật bằng 256 điểm thay vì 64 làm sự nhấn chìm đến muộn hơn (điểm, `n` = 160.000: 0,056 thay vì 0,064; phản ứng-khuếch tán: 0,045 thay vì 0,058), đúng chiều dự báo của `ν ~ 1/m`.
- *Giá:* trọng số thiết kế không có lợi rõ khi `n ≤ 1.600`, hơi hại ở `n = 200`, và hại khi không có thế giới bẩn nào (cột cuối). Nó là bảo hiểm cho dữ liệu lớn, không phải cải tiến miễn phí.

**9.600 thế giới khác nhau, mỗi thế giới chỉ cho thấy một thay đổi** (`pool_refit.py`; bình phương tối thiểu trên cơ sở hàm đã học, seed 0; sai số tương đối ở độ dài 1 / 3; sai số chuẩn ở độ dài 3 không quá 0,003):

| Thế giới bẩn (mỗi thay đổi) | Điểm | Phản ứng-khuếch tán | Cánh tay |
|---|---|---|---|
| 0 | 0,096 / 0,113 | 0,043 / 0,080 | 0,135 / 0,181 |
| 48 (8) | 0,096 / 0,099 | 0,043 / 0,067 | 0,135 / 0,165 |
| 240 (40) | 0,096 / 0,076 | 0,043 / 0,039 | 0,136 / 0,143 |
| 960 (160) | 0,096 / 0,071 | 0,044 / 0,033 | 0,138 / 0,128 |

- 2,5% thế giới bẩn đã lấy lại phần lớn lợi ích của 10%, trong khi điểm một bước đổi không quá 0,001.
- **Trọng số thiết kế ở cỡ này không giúp:** tại 240 thế giới bẩn là 0,079 / 0,040 / 0,145 ở độ dài 3, bằng hoặc hơi kém bình phương tối thiểu. Chỗ dùng của nó là chế độ cực nhiều dữ liệu sạch, hiện mới thấy bằng mô phỏng lặp.
- **Huấn luyện cả mạng** (môi trường điểm, 48 thế giới bẩn trong 9.600, một seed): 0,100 ở độ dài 3, khớp bình phương tối thiểu cùng số thế giới bẩn (0,099). Có trọng số thiết kế: sai số chuỗi dài 3 giảm 0,008 ± 0,004, nhưng điểm một bước cũng giảm, nên **không** tính là bằng chứng cho việc hiểu chuỗi tốt hơn.
- *Chưa kiểm:* huấn luyện cả mạng khi đổi số thế giới bẩn (kịch bản C1, C2) và khi có 96.000 thế giới thật (X1).

### 7b. Hiệu ứng nằm ở đâu: thay đổi mở cửa

`refit.py`: mạng huấn luyện chỉ với thế giới sạch, sau đó ước lượng lại toán tử trên 6.000 thế giới (ridge về "không đổi gì", độ mạnh chọn bằng thay đổi **đơn** để riêng ra). Hai seed huấn luyện cho mỗi môi trường. Đây là phép so công bằng; dùng bảng này thay cho các bảng 0/240/960 ở trên.

| Môi trường | seed | độ mở cửa lớn nhất, nhì (chỉ từ dữ liệu sạch) | lợi ích đo được sau quá khứ đó | cặp lợi nhất |
|---|---|---|---|---|
| Điểm | 0 | wind 90; sat 3 | 0,087; 0,002 | wind→wind 0,234 → 0,117 |
| | 1 | wind 112; sat 3 | 0,053; 0,004 | wind→wind 0,216 → 0,109 |
| Phản ứng-khuếch tán | 0 | inhibit 185; catalyst 52 | 0,117; 0,056 | inhibit→catalyst 0,226 → 0,076 |
| | 1 | inhibit 175; catalyst 53 | 0,123; 0,059 | inhibit→catalyst 0,236 → 0,084 |
| Cánh tay | 0 | mix 24; sat 6 | 0,104; 0,011 | mix→damp 0,567 → 0,093 |
| | 1 | mix 25; sat 5 | 0,117; 0,014 | mix→damp 0,741 → 0,122 |
| Swimmer | 0 | mix 43; wind 4 | 0,153; 0,000 | mix→wind 0,526 → 0,272 |
| | 1 | mix 41; wind 4 | 0,176; 0,001 | mix→mix 0,591 → 0,330 |

Lợi ích = sai số (tương đối, độ dài 2, biết chương trình) khi không có thế giới bẩn trừ khi có khoảng 3.000. Thay đổi đứng đầu khớp ở 8/8 lượt; các thay đổi còn lại có độ mở cửa dưới 7 và lợi ích trong khoảng ±0,015.

**Chuỗi dài 3, phải tự suy ra chuỗi** (240 thế giới bẩn trong 6.000):

| Môi trường, seed | mạng như đã huấn luyện | ước lượng lại, chỉ sạch | ước lượng lại, có 240 bẩn |
|---|---|---|---|
| Điểm, 1 | 0,064 | 0,055 | 0,047 |
| Phản ứng-khuếch tán, 1 | 0,046 | 0,043 | 0,036 |
| Cánh tay, 1 | 0,158 | 0,137 | 0,139 |
| Swimmer, 0 | 0,265 | 0,264 | 0,249 |
| Swimmer, 1 | 0,267 | 0,267 | 0,251 |

- Ở cánh tay, khi phải tự suy ra chuỗi, thế giới bẩn không thêm lợi ích so với chỉ ước lượng lại.
- *Gieo đúng quá khứ:* cho cả 240 thế giới bẩn cùng một quá khứ là thay đổi đứng đầu thì bằng hoặc hơi hơn gieo ngẫu nhiên ở điểm, cánh tay, Swimmer (độ dài 3: tốt hơn 0,001-0,012), nhưng **kém** ở phản ứng-khuếch tán (+0,004), nơi có hai thay đổi mở cửa. Cách chữa: thiết kế tối ưu, bảng dưới.

**Chọn quá khứ bằng thiết kế tối ưu.** Mômen `S_j` của quy luật sau thay đổi `j` có sẵn trong dữ liệu sạch, nên tỷ lệ gieo `π` cực đại hoá `log det((1-k/N)S_∅ + (k/N)Σπ_jS_j)` tính được **trước** khi tạo thế giới bẩn nào, không cần ngưỡng. 240 thế giới bẩn trong 6.000, một seed, 3 lần rút; sai số độ dài 3, biết chương trình:

| Môi trường | thiết kế chọn | chỉ sạch | gieo ngẫu nhiên | gieo theo thiết kế | hiệu (khoảng 95%) |
|---|---|---|---|---|---|
| Điểm | wind 100% | 0,089 | 0,064 | 0,058 | -0,005 ± 0,001 |
| Phản ứng-khuếch tán | inhibit 73%, catalyst 27% | 0,082 | 0,040 | 0,037 | -0,003 ± 0,001 |
| Cánh tay | sat 78%, mix 22% | 0,167 | 0,149 | 0,149 | -0,000 ± 0,001 |
| Swimmer | mix 56%, wind 44% | 0,288 | 0,250 | 0,248 | -0,003 ± 0,001 |

Hơn gieo ngẫu nhiên ở ba môi trường, ngang ở cánh tay; mức hơn nhỏ so với lợi ích của việc có thế giới bẩn. Khoảng tin cậy chỉ tính trên các thế giới kiểm tra, không tính dao động giữa các seed huấn luyện.

**Kiểm trên môi trường để dành: HalfCheetah** (có va chạm; một seed, 8.000 bước; không dùng khi phát triển độ mở cửa và cách gieo). Độ mở cửa: mix 184, các thay đổi khác dưới 3; thiết kế chọn mix 100%. Lợi ích đo được sau mix: 0,418; sau mọi thay đổi khác không quá 0,013. Ví dụ mix→mix 0,975 → 0,481; mix→damp 0,653 → 0,247. Điểm một bước 0,368 và 0,370.

- Chuỗi dài 3 phải tự suy ra: mạng ban đầu 0,290; ước lượng lại chỉ với dữ liệu sạch 0,302 (kém hơn); có 240 thế giới bẩn theo thiết kế 0,272 (-0,018 ± 0,013).
- So với gieo ngẫu nhiên, thiết kế chỉ hơn 0,003 ± 0,003 ở độ dài 3.
- *Dè dặt:* mix cũng là thay đổi mở cửa ở cánh tay và Swimmer, nên đây chưa phải một loại thay đổi hoàn toàn mới. Sai số một bước còn cao.

**Lần chạy GPU đầu tiên** (phản ứng-khuếch tán, seed 0, mạng `gated`, 20.000 bước, lô gấp 4). Chuỗi dài 3 phải tự suy ra, cùng 200 thế giới kiểm tra với bản CPU:

| | mạng ban đầu | ước lượng lại, chỉ sạch | ước lượng lại, 240 thế giới bẩn theo thiết kế |
|---|---|---|---|
| CPU, 4.000 bước | 0,045 | 0,051 | 0,034 |
| GPU, 20.000 bước | 0,026 | 0,032 | 0,010 |

Mạng tốt hơn không xoá được khoảng cách: lợi ích tương đối tăng từ 24% lên 61%. Độ mở cửa vẫn chỉ inhibit (227); thiết kế chọn inhibit 57%, catalyst 43%. Theo cặp (biết chương trình, một nửa thế giới bẩn): inhibit→catalyst 0,224 → 0,017. Bảng này là seed 0.

Đủ 3 seed trên GPU, cùng môi trường:

| seed | mạng ban đầu | ước lượng lại, chỉ sạch | 240 thế giới bẩn theo thiết kế | độ mở cửa của inhibit | inhibit→catalyst |
|---|---|---|---|---|---|
| 0 | 0,026 | 0,032 | 0,010 | 227 | 0,224 → 0,017 |
| 1 | 0,023 | 0,031 | 0,010 | 232 | 0,242 → 0,020 |
| 2 | 0,026 | 0,032 | 0,010 | 232 | 0,202 → 0,016 |

Cả 5 cặp cải thiện nhiều nhất ở mỗi seed đều bắt đầu bằng inhibit (15/15). Mô hình không có chương trình, cùng dữ liệu một thay đổi (`mono`): 0,016 ở độ dài 1 nhưng 0,656 ở độ dài 3. *Dè dặt:* ba seed dùng chung thế giới kiểm tra; mới một môi trường; `mono` chưa từng thấy chuỗi khi học nên không phải đối thủ mạnh.

**Cả 5 môi trường trên GPU, trung bình 3 seed.** Chuỗi dài 3 phải tự suy ra (200 thế giới kiểm tra, MuJoCo 100):

| Môi trường | mạng ban đầu | ước lượng lại, chỉ sạch | 240 thế giới bẩn theo thiết kế | giảm so với mạng ban đầu | thiết kế chọn (seed 0) |
|---|---|---|---|---|---|
| Phản ứng-khuếch tán | 0,025 | 0,032 | 0,010 | 60% | inhibit 57%, catalyst 43% |
| Điểm | 0,041 | 0,041 | 0,028 | 32% | wind 100% |
| Cánh tay | 0,090 | 0,100 | 0,077 | 14% | sat 56%, mix 44% |
| Swimmer | 0,213 | 0,210 | 0,190 | 11% | mix 40%, wind 40%, sat 20% |
| HalfCheetah | 0,269 | 0,273 | 0,237 | 12% | mix 91%, sat 9% |

Tốt hơn cả hai cột sạch ở 15/15 mô hình. Trong 75 cặp cải thiện nhiều nhất (5 cặp mỗi mô hình), cả 75 đều bắt đầu bằng một thay đổi mà thiết kế chọn. Ở cánh tay, điểm cao nhất thuộc về sat nhưng cặp cải thiện nhiều nhất là mix→damp, nên thứ hạng của độ mở cửa không phải lúc nào cũng trùng thứ hạng lợi ích.

**Đối thủ được học trên chuỗi thật (`monochain`) thắng mạng ban đầu của ta trên MuJoCo** (400 thế giới, độ dài 3): Swimmer 0,152 so với 0,208; HalfCheetah 0,206 so với 0,280. Nó cũng dưới mốc tham chiếu (0,178 và 0,236), vì mốc này ước lượng quy luật từ dữ liệu có nhiễu. Kết quả CPU "ngang monochain" không còn đúng khi mạng lớn. Monochain dùng 24.000 thế giới có chuỗi; so ở cùng ngân sách 240 thế giới thì chưa làm. Phần sai số còn lại của ta trên MuJoCo phần lớn nằm ở bước ước lượng quy luật: ở độ dài 1, ta 0,236 và 0,314, mốc 0,241 và 0,324.

- *Chưa kiểm:* thiết kế so với gieo ngẫu nhiên trên GPU, và chuỗi dài 4-5 (số có trong thư mục `eval`, chưa đọc); so với monochain ở cùng ngân sách.

### Thiết kế thí nghiệm của bài (25/12/2026)

Bài không hứa mô hình tốt nhất trên mọi môi trường. Bài hứa ba điều kiểm được, tính từ dữ liệu sạch trước khi xem chuỗi nào:

1. **Ở đâu có điểm mù:** cặp nào hỏng, và cặp nào *không* hỏng.
2. **Giá:** cần bao nhiêu thế giới bẩn, và quá khứ nào đáng giá.
3. **Khi nào không cần:** thế giới bẩn có quá khứ "đóng" (độ mở cửa thấp) không giúp gì, dù nhiều.

**Đối chứng và giá** (CPU, seed 0, 2 lần rút, biết chương trình, chuỗi dài 3; "đóng" = ba thay đổi có độ mở cửa thấp nhất):

| Môi trường | chỉ sạch | thiết kế, 30 | thiết kế, 240 | ngẫu nhiên, 30 | ngẫu nhiên, 240 | **đóng, 960** |
|---|---|---|---|---|---|---|
| Phản ứng-khuếch tán | 0,084 | 0,045 | 0,036 | 0,058 | 0,038 | **0,085** |
| Điểm | 0,086 | 0,065 | 0,061 | 0,083 | 0,065 | **0,087** |
| Swimmer | 0,292 | 0,257 | 0,245 | 0,284 | 0,249 | **0,291** |
| HalfCheetah | 0,361 | 0,278 | 0,270 | 0,301 | 0,275 | **0,355** |
| Cánh tay | 0,176 | 0,167 | 0,141 | 0,169 | 0,144 | **0,164** |

- 960 thế giới "đóng" gần như vô giá trị ở bốn môi trường; ở cánh tay vẫn giúp khoảng một phần ba (0,012 so với 0,036 của 240 thế giới theo thiết kế). Đây là chỗ dự đoán chưa khớp, phải nêu trong bài.
- 60 thế giới theo thiết kế ngang khoảng 120-480 thế giới ngẫu nhiên. Từ 480 trở lên hai cách ngang nhau: thiết kế giảm **giá**, không giảm sai số cuối.
- Đối thủ cùng ngân sách: `mono240`, `mono2400` (mô hình không chương trình, 24.000 thế giới, trong đó 240 hoặc 2.400 có chuỗi) và `monochain` (24.000, tất cả có chuỗi). Chưa huấn luyện trên GPU.

**Chọn môi trường.** Tiêu chí theo bài toán, không theo kết quả: (a) thay đổi ghép được và có thứ tự; (b) có thể mô phỏng trạng thái trước và sau; (c) có loại động lực khác nhau (chất điểm, phương trình đạo hàm riêng, robot, chất lưu, va chạm). Cả 5 môi trường đạt tiêu chí nên giữ cả 5. Hình minh hoạ dùng điểm, phản ứng-khuếch tán và HalfCheetah; bảng chính báo đủ 5, kể cả chỗ monochain thắng và chỗ cánh tay lệch.

## 8. Tính mới và chỗ dễ bị đánh

- **Công cụ là cổ điển, phải nói rõ:** Kiefer-Wolfowitz (thiết kế tối ưu), Wishart nghịch đảo, Chernoff ma trận, lập luận đổi chỗ kiểu đơn điệu của tham số phạt. Hồi quy khi phân phối đầu vào thay đổi đã được nghiên cứu nhiều (ví dụ [2208.01857](https://arxiv.org/abs/2208.01857)).
- **Phần chưa thấy ai có** trong các đợt tra ngày 24/12: đặt câu hỏi "dữ liệu nào dạy được cách các thay đổi ghép với nhau" thành bài toán thiết kế trên *quá khứ không ghi lại*; định luật bảo toàn giữa điểm một bước và chuỗi; ngưỡng là một số lượng `q`; và việc thêm dữ liệu sạch có hại. Gần nhất vẫn là [2611.38023](https://arxiv.org/abs/2611.38023), có hiện tượng độ phủ nhưng, trong các đoạn đã đọc, không có định lượng.
- **Nhiễu ở đầu vào:** Định lý 8 xử lý bình phương tối thiểu. Còn thiếu: cận rủi ro cho trọng số thiết kế, và cận dưới cho mọi người học khi đầu vào có nhiễu.
- **Định lý 8, 9 cũng dùng công cụ cổ điển:** hệ số suy giảm khi biến giải thích có sai số, và điểm đòn bẩy của thiết kế D-tối ưu.
- **Phải trích và so sánh:** "thêm dữ liệu có thể hại" đã có trong hồi quy tuyến tính, theo cơ chế khác ([1912.07242](https://arxiv.org/abs/1912.07242)); nhóm đa số lấn át nhóm thiểu số cũng là đề tài quen (Sagawa 2020, JTT, Group DRO; tôi mới đọc qua trích dẫn, chưa đọc bản gốc). Khác biệt của ta: nhóm hiếm không có nhãn, không lộ ra ở điểm một bước, và được dùng để *ghép* thay đổi chứ không để đúng trên chính nhóm đó. Cần thêm JTT (tăng trọng số mẫu có lỗi cao) làm đối chứng cho trọng số thiết kế. Đợt tra cho Định lý 8, 9 mới có hai truy vấn, chưa đủ để khẳng định tính mới.
- **Gần nhất với độ mở cửa và cách gieo:** [2605.09545](https://arxiv.org/abs/2605.09545) có chứng chỉ chất lượng dữ liệu, phần bù Schur và thiết kế D-tối ưu cho nhận dạng Koopman; phải so sánh kỹ. Trong các đoạn đã đọc, bài đó chọn đoạn quỹ đạo để hồi quy ổn định, không xét ghép các thay đổi học riêng, và không suy ra từ dữ liệu một bước rằng thay đổi nào sẽ làm chuỗi hỏng. [2611.38023](https://arxiv.org/abs/2611.38023) chữa bằng cách trộn trạng thái đã biến đổi, không dự báo cần trộn cái nào. [2607.29687](https://arxiv.org/abs/2607.29687) phân tích độ phủ khi ghép chỉ thị cho robot (mới đọc tóm tắt).
- **`h` hữu hạn:** Định lý 3 bảo đảm cho chuỗi dài tới `h+1`. Dài hơn cần khép kín, và hằng số có thể tăng theo độ dài.

## 9. Ba câu hỏi nghiên cứu theo trục mới (đề xuất)

1. **Khi nào** dữ liệu cho điểm dự đoán hoàn hảo mà không dạy được cách các thay đổi ghép với nhau? (Định lý 1, 6)
2. **Cần bao nhiêu** thế giới có quá khứ, và phải trả giá gì? Khi dữ liệu sạch quá nhiều thì giữ chúng khỏi bị nhấn chìm bằng cách nào? (Định lý 3, 4, 5, 8, 9)
3. **Đọc được gì** từ mô hình đã hiểu: công thức, thứ tự, và chính số `q` cần thêm? (Định lý D, E ở bản trước)
