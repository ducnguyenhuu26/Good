# Theories of Change: phương pháp và kịch bản thực nghiệm

Bản chốt 1, 24/12/2026. Lý thuyết và chứng minh: [formulation](formulation_theories_of_change.md). Nhật ký thử nghiệm: [pilot](pilot_theories_of_change.md).

## 1. Luận điểm

> **Dự đoán đúng một thế giới sau khi nó thay đổi không có nghĩa là hiểu sự thay đổi. Hiểu tức là nói được thế giới *khác* sẽ ra sao nếu gặp cùng sự thay đổi đó, và biết khi nào mình chưa hiểu.**

Muốn vậy, sự thay đổi phải được biểu diễn như một **chương trình tác động lên quy luật**, không phải lên trạng thái hay đầu ra. Người học không biết phương trình, không biết tên các thay đổi, và chỉ từng thấy mỗi lần một thay đổi.

## 2. Phương pháp

**Đầu vào lúc học:** nhiều thế giới; mỗi thế giới có dữ liệu trước và sau **một** thay đổi, kèm nhãn mờ.
**Đầu vào lúc dùng:** dữ liệu trước/sau của thế giới demo `f` (một chuỗi thay đổi chưa biết), và dữ liệu trước của thế giới đích `g`.

| Bước | Làm gì | Vì sao |
|---|---|---|
| 1. Mã hoá quy luật | Quy luật = vector hệ số `c`, khớp ridge trên cơ sở hàm học được | Không cần phương trình; hỏi được quy luật cũ tại đầu vào bất kỳ |
| 2. Thay đổi là toán tử | `c ← c + A_i c + b_i`, dùng chung cho mọi thế giới | Định lý 4: nhiều thay đổi phi tuyến theo trạng thái vẫn affine theo quy luật |
| 3. Học | Chỉ từ thay đổi đơn: khớp trước, khớp sau, và dự đoán sau từ trước | Định lý 3: lỗi của chuỗi bị chặn bởi lỗi từng bước |
| 4. Suy luận chương trình | Đẩy quy luật trước qua mọi chuỗi, so với dữ liệu sau; phần dư chuẩn hoá bằng hiệp phương sai lỗi `F D Fᵀ + vI` | Định lý 2, Mệnh đề 5: mô hình luôn lệch một ít và độ lệch có tương quan |
| 5. Mang sang | Áp chuỗi tốt nhất lên quy luật của `g` | Nhiệm vụ chính |
| 6. Chứng chỉ | Mức bất đồng **tại `g`** của các chuỗi còn khả dĩ | Định lý 1: thứ `f` không phân biệt được chỉ có hại nếu `g` phân biệt được |

`D`, `v` và nhiệt độ được ước lượng từ thay đổi **đơn** trong thế giới huấn luyện, nên không dùng chuỗi nào ở bất kỳ khâu nào. Cài đặt: `experiments/theories_of_change/method.py` và lớp `Affine` trong `models.py`.

**Khi tự thu thập dữ liệu:** đặt lại hệ nhiều lần thay vì chạy một quỹ đạo dài, và chọn hành động theo tò mò nếu quỹ đạo ngắn.

### Các quyết định và bằng chứng
| Quyết định | Bằng chứng |
|---|---|
| Tác động lên quy luật, không lên đầu ra | Lỗi 0,05–0,15 so với 0,22–0,47 ở chuỗi 3, cả ba môi trường |
| Affine thay vì MLP | Hai loại **ngang nhau**. Chọn affine vì đơn giản hơn và có Định lý 4, không phải vì chính xác hơn |
| Giữ mô hình lỗi | Trên quỹ đạo: +5,5 đến +7,5 điểm % đúng chương trình. Trên điểm độc lập: không lợi, ở cánh tay robot có thể hơi hại (0,150 so với 0,142) |
| Bỏ khớp lại đồng thời quy luật và chuỗi | Ngang ở điểm độc lập, kém rõ ở quỹ đạo |
| Cơ sở 48 hàm, bề rộng 128 | Rộng gấp đôi không cho lợi ích rõ (1 seed) |

## 3. Kết quả hiện có

Lỗi khi mang sang thế giới mới; 1 = "coi như không có gì xảy ra". 100 thế giới mỗi độ dài, 2 seed, 4.000 bước huấn luyện mỗi mô hình (chất điểm: affine, MLP, một mã, transformer seed 0 và bản học trên chuỗi dùng checkpoint cũ theo thời gian, số bước khác nhau).

**Chuỗi 3 thay đổi, chưa từng thấy:**

| Phương pháp | Học từ | Chất điểm 2D | Cánh tay robot | Phản ứng–khuếch tán |
|---|---|---|---|---|
| **Toán tử trên quy luật, affine** | thay đổi đơn | **0,067** | 0,150 | **0,046** |
| Toán tử trên quy luật, MLP | thay đổi đơn | 0,074 | 0,153 | 0,049 |
| Ghép cộng, không biết thứ tự | thay đổi đơn | 0,165 | 0,216 | 0,196 |
| Toán tử trên đầu ra (kiểu NEO) | thay đổi đơn | 0,461 | 0,471 | 0,222 |
| Một mã, không chương trình | thay đổi đơn | 0,541 | 0,491 | 0,642 |
| In-context transformer | thay đổi đơn | 0,509 | 0,443 | 0,600 |
| Một mã, **học thẳng trên chuỗi 1–3** | chuỗi | 0,132* | 0,153 | 0,065 |
| *Cận tham khảo: khớp thẳng thế giới đích sau thay đổi* | – | 0,043 | 0,100 | 0,033 |

\* 1 seed.

**Chuỗi dài hơn mọi chuỗi huấn luyện** (tập kiểm tra khác bảng trên; seed 0 / seed 1):

| | Phương pháp | 3 | 4 | 5 |
|---|---|---|---|---|
| Phản ứng–khuếch tán | Affine | 0,047 / 0,048 | 0,052 / 0,055 | **0,056 / 0,059** |
| | Học trên chuỗi 1–3 | 0,061 / 0,063 | 0,106 / 0,111 | 0,183 / 0,182 |
| Cánh tay robot | Affine | 0,171 / 0,171 | 0,184 / 0,181 | **0,196 / 0,202** |
| | Học trên chuỗi 1–3 | 0,175 / 0,171 | 0,201 / 0,190 | 0,232 / 0,224 |
| Chất điểm (seed 0) | Affine | 0,072 | 0,075 | **0,098** |
| | Học trên chuỗi 1–3 | 0,157 | 0,157 | 0,197 |

Chênh lệch theo cặp ở độ dài 5: +0,127 ± 0,025 và +0,123 ± 0,024 (phản ứng–khuếch tán); +0,036 ± 0,023 và +0,022 ± 0,019 (cánh tay robot, nhỏ); +0,099 ± 0,021 (chất điểm).

**Tự biết mình chưa hiểu** (AUROC khi dự báo lỗi mang sang > 0,1; demo ở thế giới gần mù):

| | Chất điểm (3 seed) | Cánh tay robot (2 seed) |
|---|---|---|
| **Chứng chỉ tại thế giới đích** | 0,83 / 0,89 / 0,89 | 0,76 / 0,77 |
| Entropy hậu nghiệm | 0,73–0,80 | 0,62 / 0,64 |
| Phần dư trong demo | 0,45–0,48 | 0,61 / 0,55 |

### MuJoCo Swimmer (1 seed, 100 thế giới, bản CPU 8.000 bước)

Lỗi mang sang thế giới mới; 1 = coi như không có gì thay đổi. Cơ sở hàm ở đây là mạng có cổng nhân (`TOC_NET=gated`); bộ tích phân là implicitfast, khác RK4 của Gymnasium.

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Của ta (affine) | 0,341 | 0,285 | 0,273 | 0,246 | 0,267 |
| Toán tử MLP | 0,341 | 0,287 | 0,277 | 0,251 | 0,272 |
| Ghép cộng | 0,341 | 0,335 | 0,334 | | |
| Toán tử trên từng điểm | 0,411 | 0,409 | 0,403 | | |
| Nguyên khối, học trên thay đổi đơn | 0,337 | 0,540 | 0,617 | | |
| Transformer | 0,540 | 0,579 | 0,618 | | |
| **Nguyên khối, học trên chuỗi 1-3** | 0,348 | 0,268 | **0,230** | **0,203** | **0,210** |
| Khớp thẳng trên đích đã thay đổi | 0,354 | 0,281 | 0,254 | | |

Cột 4-5 dùng tập kiểm tra khác cột 1-3.

- Giữ được: cùng dữ liệu thay đổi đơn, ta ghép được chuỗi còn mạng nguyên khối thì không.
- **Không giữ được:** mô hình học trên chuỗi thắng ta ở mọi độ dài từ 2 trở lên, kể cả 4-5 mà nó chưa thấy. Ở ba môi trường trước thì ngược lại.
- **Chứng chỉ không hoạt động:** tương quan hạng với lỗi là -0,15 / -0,18 / -0,36 (cần dương).
- Phân tích khoảng cách ở độ dài 3 (mẫu kiểm tra riêng): khớp thẳng bằng cơ sở của ta 0,245, bằng cơ sở học trên chuỗi 0,225; ta mang sang với chương trình *đúng* 0,286, mô hình học trên chuỗi 0,227. Vậy khoảng 1/3 khoảng cách đến từ cơ sở hàm chưa thấy quy luật sau nhiều thay đổi, 2/3 từ sai số toán tử tích lũy khi ghép.

#### Sửa: thế giới huấn luyện có quá khứ không ghi lại (`TOC_HIST=1`, 1 seed)

Khoảng một nửa thế giới huấn luyện từng trải qua một thay đổi mà mô hình không được biết. Dữ liệu vẫn chỉ gồm các thay đổi đơn. Lý do: Mệnh đề 6 trong tài liệu formulation.

| Lỗi mang sang | 1 | 2 | 3 | 3* | 4* | 5* |
|---|---|---|---|---|---|---|
| Của ta, thế giới gốc | 0,341 | 0,285 | 0,273 | 0,264 | 0,246 | 0,267 |
| **Của ta, có quá khứ** | 0,340 | 0,267 | **0,236** | 0,227 | 0,210 | 0,219 |
| Nguyên khối, có quá khứ | 0,337 | 0,539 | 0,614 | 0,617 | 0,673 | 0,702 |
| Nguyên khối, học trên chuỗi 1-3 | 0,348 | 0,268 | 0,230 | 0,223 | 0,203 | 0,210 |

(*) tập kiểm tra của phép thử chuỗi dài. Đã loại trừ: lỗi định nghĩa của `thick` (ảnh hưởng khoảng 0,003), và khớp lại toán tử bằng 12.000 thế giới gốc mới (ghép chuỗi tệ hơn).

- Chứng chỉ: bớt tự tin quá mức (báo 0,004, hậu quả thật của chọn sai chương trình 0,008; trước là 0,003 và 0,019), nhưng vẫn xếp hạng kém (AUROC khoảng 0,6). Trên Swimmer chọn sai chương trình ít gây hại, lỗi chủ yếu do biểu diễn quy luật.
- Hai bảng Swimmer trên dùng định nghĩa cũ của `thick` (nhân `1+0,6c`), vốn không phải ánh xạ trên quy luật khi lặp lại. Đã sửa `thick` và `damp` của HalfCheetah thành cộng hằng số, có kiểm thử. Kết quả cũ nằm ở `results/toc_swimmer*_oldthick`; đang chạy lại, **chưa dùng số cũ cho bài**.

**Swimmer, định nghĩa đã sửa** (seed 0, 100 thế giới; seed 1 đang chạy):

| Lỗi mang sang | 1 | 2 | 3 | 3* | 4* | 5* |
|---|---|---|---|---|---|---|
| Của ta, thế giới gốc | 0,337 | 0,285 | 0,267 | 0,257 | 0,244 | 0,259 |
| **Của ta, có quá khứ** | 0,338 | 0,267 | **0,234** | 0,225 | 0,210 | 0,218 |
| Nguyên khối, có quá khứ | 0,334 | 0,555 | 0,624 | 0,622 | 0,681 | 0,713 |
| Nguyên khối, học trên chuỗi 1-3 | 0,348 | 0,270 | 0,232 | 0,222 | 0,203 | 0,214 |
| Khớp thẳng | 0,344 | 0,265 | 0,234 | | | |

Chênh lệch ghép cặp của mô hình học trên chuỗi so với ta: -0,002±0,005; -0,007±0,005; -0,004±0,005 ở độ dài 3, 4, 5.

Ba môi trường cũ (seed 0, 100 thế giới), chuỗi dài 3, "gốc → có quá khứ":

| | Lỗi khi suy ra chương trình | Lỗi khi biết đúng chương trình | Đúng chương trình | Khớp thẳng | Nguyên khối, có quá khứ |
|---|---|---|---|---|---|
| Hệ điểm | 0,074 → 0,070 | 0,079 → 0,072 | 1,00 → 1,00 | 0,047 | 0,509 |
| Cánh tay robot | 0,143 → 0,136 | 0,162 → 0,128 | 0,75 → 0,89 | 0,094 | 0,490 |
| Phản ứng-khuếch tán | 0,045 → 0,041 | 0,051 → 0,043 | 0,97 → 1,00 | 0,031 | 0,638 |

Lợi ích nhỏ hơn Swimmer. Giá phải trả: ở hệ điểm và cánh tay, lỗi với *một* thay đổi tăng nhẹ (0,076 → 0,089 và 0,136 → 0,149), vì cùng ngân sách huấn luyện phải phủ nhiều quy luật hơn.

### Đọc điều mô hình đã hiểu (`explain.py`, seed 0, bản có quá khứ)

**Công thức** (hệ điểm). Chỉ dùng toán tử đã học, không dùng bộ mô phỏng; khớp mẫu `y' = M f(Wx+s) + Bx + b`, đo trên quy luật không dùng để khớp:

| Nhãn (tên bị giấu) | Đọc ra | Sự thật | R² |
|---|---|---|---|
| 0 (xoay) | ax ← 0,87ax - 0,49ay; ay ← 0,49ax + 0,87ay | xoay 30° (0,866; 0,5) | 0,991 |
| 1 (khuếch đại) | ax ← 1,48ax | 1,5 | 0,985 |
| 2 (bão hoà) | a ← 0,71a | 0,5·tanh(a/0,5), ngoài mẫu | **0,900** |
| 3 (khối lượng) | f ← 0,72f | 1/1,4 = 0,714 | 0,999 |
| 4 (cản) | f ← f - 0,39v | 0,4 | 0,999 |
| 5 (gió) | v ← v - (0,40; -0,25) | (0,4; -0,25) | 0,998 |

Giới hạn: mẫu công thức do ta chọn và chứa 5/6 dạng đúng. Bão hoà nằm ngoài mẫu và R² thấp hơn hẳn báo điều đó.

**Đại số của các thay đổi.** Tương tác và ảnh hưởng thứ tự của mọi cặp, tính từ toán tử, dù mô hình chưa từng được báo là đã thấy một cặp nào:

| Tương quan với bộ mô phỏng | Hệ điểm | Cánh tay | Phản ứng-khuếch tán | Swimmer |
|---|---|---|---|---|
| Tương tác | 0,983 | 0,957 | 0,999 | 0,924 |
| Ảnh hưởng thứ tự | 0,985 | 0,855 | 0,988 | 0,826 |

**Đọc ra được cả chỗ hiểu sai.** Ở Swimmer và cánh tay, mô hình đánh giá thấp ảnh hưởng thứ tự của `mix/sat` (0,03 so với 0,26-0,27) và `gear/sat`. Tỷ lệ nhận sai chương trình khi chuỗi (dài 2-3) có cặp này: 40/97 và 42/97; khi không có: 14/503 và 8/503. Phần này tìm thấy sau khi xem bảng, 1 seed; cần xác nhận trên seed mới.

## 4. Câu hỏi nghiên cứu (đã chốt 24/12)

Lý thuyết đầy đủ: [theory_theories_of_change.md](theory_theories_of_change.md).

Bài hẹp lại còn ba câu, mỗi câu có một định lý và một phép thử có thể bác bỏ nó.

| RQ | Câu hỏi | Lý thuyết | Phép thử chính | Điều sẽ bác bỏ |
|---|---|---|---|---|
| **RQ1 Dự đoán khác hiểu ở đâu?** | Khi nào hai mô hình dự đoán ngang nhau nhưng chỉ một cái hiểu? | Định lý 1 | Cùng dữ liệu, bằng nhau ở một thay đổi, tách nhau ở chuỗi và ở thế giới mới | Mô hình không có chương trình cũng ghép được chuỗi |
| **RQ2 Khi nào từng thay đổi là đủ?** | Thế giới huấn luyện phải đa dạng kiểu gì để thay đổi đơn quyết định cả chuỗi? | Mệnh đề 6, Định lý 4 | Bật/tắt quá khứ không ghi lại; thêm thế giới cùng loại | Thêm thế giới cùng loại cũng sửa được, hoặc có quá khứ mà không giúp |
| **RQ3 Mô hình đã hiểu gì?** | Có đọc được nội dung và đại số của các thay đổi, và đoán trước chỗ sai không? | Toán tử tường minh | Công thức, bảng tương tác, dự báo lỗi từ bảng | Bảng đọc ra không liên quan đến lỗi thật |

Đóng góp dự kiến: (1) bài toán và phép đo tách "dự đoán" khỏi "hiểu"; (2) điều kiện khép kín cho việc học từ thay đổi đơn; (3) phương pháp mà lời giải thích *là* mô hình, đọc được và chẩn đoán được. Chứng chỉ, ngân sách trước/sau và khám phá chuyển thành kết quả phụ.

Bản năm câu hỏi trước đó, để đối chiếu:

| RQ | Câu hỏi | Trả lời hiện tại | Độ chắc |
|---|---|---|---|
| **RQ1 Hiểu hay khớp** | Khi nào dự đoán hoàn hảo tại chỗ mà vẫn không hiểu? Người học có tự biết không? | Khi thế giới demo đối xứng hoặc mù (Định lý 1). Phần dư gần như không cảnh báo; chứng chỉ thì có | Tốt ở 2 môi trường |
| **RQ2 Giá của hiểu biết** | Cần dữ liệu gì, ở đâu? | Trước và sau không thay thế nhau (Định lý 2); lặp lại không thay được tình huống mới (Mệnh đề 5) | Lý thuyết chặt; chưa có một đường cong chung trên hệ đã học |
| **RQ3 Nơi đặt sự thay đổi** | Thay đổi nên tác động lên quy luật hay đầu ra? | Quy luật, ở cả ba môi trường | Tốt, 2 seed |
| **RQ4 Từ đơn đến chuỗi** | Chỉ thấy từng thay đổi có hiểu được chuỗi dài không? | Có, và đi xa hơn mô hình được học trên chuỗi | Rất rõ ở 2 môi trường, nhỏ ở cánh tay robot, **ngược lại ở Swimmer** (1 seed) |
| **RQ5 Ra khỏi phòng thí nghiệm** | Còn đúng với quỹ đạo, thay đổi không affine, hệ phức tạp? | Còn, nhưng lỗi lớn hơn; nút thắt là ước lượng quy luật đích | Swimmer: ghép được, nhưng thua mô hình học trên chuỗi; chứng chỉ hỏng |

**Giả thuyết đã bị bác bỏ, không đưa vào bài:** affine cần ít thế giới hơn hẳn khi học cả hệ thống; lý thuyết đã suy ra giúp chọn nơi khám phá.

## 5. Kịch bản thực nghiệm

Khai báo trong `experiments/theories_of_change/suite.yaml`, chạy bằng `suite.py` ngay trong thư mục đó:

```
python suite.py plan                                  # còn thiếu gì
python suite.py train --only M2_arm --seeds 0,1       # bỏ qua mô hình đã có, dừng và chạy tiếp được
python suite.py eval  --only M2_arm --seeds 0,1
python suite.py report
```

| Nhóm | Kịch bản | Trả lời |
|---|---|---|
| Bảng chính | `M1_point`, `M2_arm`, `M3_rd`, `M4_nonaffine` | RQ3, RQ5 |
| Baseline có dữ liệu chuỗi | `B1_chain_data`, `B1_chain_arm`, `B1_chain_rd` | RQ4 |
| Thế giới mù, chứng chỉ | `R1_blind`, `R1_blind_arm` | RQ1 |
| Ngân sách trước/sau | `R2_budget` | RQ2 |
| Số thế giới | `R3_worlds_120/300/1200`, `R3_operators` | Độ nhạy |
| Độ dài chuỗi | `R4_depth`, `R4_long_point/arm/rd` | RQ4 |
| Quỹ đạo, đặt lại hệ | `R5_rollouts`, `R5_restarts` | RQ2, RQ5 |
| Bề rộng cơ sở | `A1_basis` | Ablation |

Ablation ghép cộng, bỏ mô hình lỗi và khớp lại đồng thời nằm sẵn trong mọi bảng chính. Cấu hình `cpu` dùng 2 seed, 4.000 bước. Cấu hình `full` dùng 5 seed, 30.000 bước (transformer 100.000), 500 thế giới; cần máy mạnh hơn và **chưa chạy lần nào**.

## 6. Còn thiếu để nộp

1. **Baseline đã công bố, bản gốc:** NEO, CoDA/GEPS, NOS/SPLICE. "Kiểu NEO" ở trên là bản tôi tự viết lại theo ý tưởng, chưa phải so với NEO.
2. **Transformer được huấn luyện đủ lâu.** 4.000 bước là quá ít; chưa được kết luận transformer không làm được.
3. **Hệ chuẩn mà reviewer quen:** MuJoCo (Swimmer mới có 1 seed bản CPU, HalfCheetah chưa chạy) và PDE theo trường đầy đủ. Bản phản ứng–khuếch tán hiện tại học quy luật *cục bộ*, chưa phải giải cả trường.
4. **Cánh tay robot còn yếu:** đúng chương trình 75% ở chuỗi 3. Kể cả khớp thẳng cũng sai 0,100, nên phần lớn là do cơ sở hàm và lượng dữ liệu.
5. **Lý thuyết:** chiều đạt được của Định lý 2, và cận cho toán tử học từ dữ liệu có nhiễu.
6. **Tìm trên mọi chuỗi** tăng theo `6^L` (9.331 chuỗi ở độ dài 5); thư viện lớn hơn cần tìm kiếm có cắt tỉa.
7. **Nhãn thay đổi:** hiện giả định biết hai thế giới gặp cùng loại thay đổi. Bỏ được giả định này sẽ làm bài mạnh hơn nhiều.
