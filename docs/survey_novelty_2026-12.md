# Khảo sát tính mới cho NeurIPS 2027 (chốt ngày 23/12/2026)

## 1. Kết luận

**Bài toán như repo đang phát biểu chưa đủ mới. Phiên bản thu hẹp dưới đây còn trống, và đáng đi tiếp có điều kiện (mục 7).**

> Cho dữ liệu của các thay đổi **đơn lẻ** trên nhiều hệ nền mà ta **không biết phương trình**. Gặp một hệ nền mới và một ít dữ liệu trước/sau, hãy suy ra **chuỗi thay đổi có thứ tự** đã xảy ra khi các thay đổi **tương tác với nhau** (hiệu ứng gộp khác tổng các hiệu ứng riêng), dự đoán chuỗi chưa từng thấy, và báo cả lớp tương đương khi dữ liệu không phân biệt được.

Trong phạm vi đã quét, chưa thấy bài nào làm đủ bốn phần cùng lúc: (1) chuỗi có thứ tự, (2) thay đổi tương tác, (3) suy ra từ ít dữ liệu trên nền mới, (4) không được cho phương trình. Từng phần riêng lẻ thì **đều đã có người làm**. Đây là kết luận "chưa tìm thấy", không phải chứng minh là không tồn tại.

## 2. Phạm vi đã quét

| Nguồn | Cách quét | Số lượng |
|---|---|---|
| OpenReview: ICML 2025, NeurIPS 2025, ICLR 2026, ICML 2026, NeurIPS 2026, ICLR 2027 (đang bình duyệt) | 168 lượt truy vấn theo 8 cụm chủ đề, thêm 65 lượt cố ý tìm bài bác bỏ luận điểm | 5.126 bài khác nhau, lọc bằng từ khoá rồi đọc tiêu đề/tóm tắt |
| arXiv, bioRxiv, PubMed | tìm theo cụm chủ đề, theo bài trích dẫn NOS và các bài lý thuyết gần nhất | xem mục 3 |

Giới hạn:
- **AAAI 2027:** chưa tìm được danh sách bài nhận công khai; chỉ phủ gián tiếp qua arXiv. Phải quét lại khi có kỷ yếu.
- **CoRL:** không lấy được qua OpenReview. ICML 2027 chưa có.
- Tìm theo truy vấn nên có thể sót bài dùng thuật ngữ khác. Bài đánh dấu (TT) mới đọc tóm tắt, chưa đọc thân bài.
- Bài ICLR 2027 đang bình duyệt; trạng thái có thể đổi.

## 3. Các bài gần nhất

| Bài | Đã làm | Khoảng trống so với ta |
|---|---|---|
| **NEO**, Learning to Theorize, [2605.03413](https://arxiv.org/abs/2605.03413), ICML 2026 | Suy ra chương trình tiềm ẩn từ cặp trước/sau | Tập nguyên thuỷ rời rạc, nhỏ; tác giả nêu giới hạn với động lực học liên tục và nhiễu |
| **NOS**, [2602.00884](https://arxiv.org/abs/2602.00884), ICML 2026 | Thư viện toán tử học sẵn, tìm tổ hợp lúc kiểm tra cho PDE lạ | Trường vectơ là **tổng** cơ chế; không có trước/sau hay thứ tự thay đổi |
| **SPLICE**, [2610.17029](https://arxiv.org/abs/2610.17029), nộp ICLR 2027 | Mở rộng NOS: phân rã hỗn hợp, kiểm định và trả lời "không có", tự thêm cơ chế | Vẫn là hỗn hợp cộng; không có thứ tự, không có định lý nhận dạng |
| **Outgrow a Theory**, [2610.07627](https://arxiv.org/abs/2610.07627), nộp ICLR 2027 | Chuỗi chỉnh sửa cấu trúc, chọn thí nghiệm, tập tương đương, phát hiện "thư viện không đủ" | **Được cho sẵn ngữ pháp phương trình**; chỉnh sửa mô hình của nhà khoa học, không phải thay đổi xảy ra trong hệ |
| **CSA**, [2609.13651](https://arxiv.org/abs/2609.13651) | Toán tử dịch chuyển cho robot, ghép hỗn hợp chưa thấy, có thử nghiệm về thứ tự | Thành phần hỗn hợp do oracle/phép dò cho biết; chủ yếu cộng; không có lý thuyết |
| **CCE**, [OpenReview](https://openreview.net/forum?id=gKiIP6IzKV), nộp ICLR 2027 (TT) | Huấn luyện từng cơ chế riêng, kiểm tra nhiều cơ chế cùng đổi | Các cơ chế tách rời; dùng tham số oracle khi huấn luyện |
| **CMM**, [2606.18509](https://arxiv.org/abs/2606.18509), NeurIPS 2026; **von Kügelgen**, [2504.18522](https://arxiv.org/abs/2504.18522) | Định lý nhận dạng và ngoại suy cho tổ hợp chưa thấy | Phân phối tĩnh; cấu trúc cộng/affine; không có thứ tự |
| **Sequential interventions**, [2406.05745](https://arxiv.org/abs/2406.05745), NeurIPS 2024 | Định lý khi thứ tự can thiệp có ảnh hưởng | Nhãn can thiệp **đã biết**; chuỗi vô hướng |
| **Module coverage**, [2611.13498](https://arxiv.org/abs/2611.13498) | Độ phủ module và tương đương chương trình quyết định khả năng ghép | Chương trình rời rạc cho Transformer |
| **ChronoSync**, [OpenReview](https://openreview.net/forum?id=lcLydt914P), nộp ICLR 2027 (TT) | Dùng Lie bracket để chặn sai số ghép | Ghép các trường vật lý trong PDE, không suy ra thay đổi |
| **EG-MPT**, [2609.20304](https://arxiv.org/abs/2609.20304); **QOED**, [2605.12084](https://arxiv.org/abs/2605.12084) | Định vị một hỏng hóc, có từ chối; thiết kế thí nghiệm bằng Fisher khử nhiễu nền | Một thay đổi; cần tham số hoá vật lý |
| **scAion**, [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.12.16.774672v1) (TT) | Mỗi can thiệp là một toán tử trên động lực học tế bào | Tóm tắt không nói đến ghép có thứ tự hay suy luận chuỗi |

## 4. Định vị so với các bài liên quan

Bảng này dùng để chọn cách viết related work và baseline, **không** phải thước đo tính mới. Tính mới nằm ở câu hỏi khoa học và đóng góp tổng thể: xem [bản formulate](formulation_theories_of_change.md).

| Tuyên bố có thể đưa vào bài | Phán quyết | Bài chặn |
|---|---|---|
| Ghép toán tử đã học để dự đoán động lực học lạ | **Không mới** | NOS, SPLICE, CSA |
| Biết từ chối khi ngoài thư viện | **Không mới** | SPLICE, EG-MPT, Outgrow |
| Trả về lớp tương đương | **Không mới** nếu đứng riêng | Outgrow, 2611.13498 |
| Fisher khử tham số nền để thiết kế dữ liệu trước thay đổi | **Không mới** | QOED |
| Sai phương trình làm lệch suy luận tham số | **Không mới** | Kennedy–O'Hagan và các bài kế tiếp |
| Điều kiện "độ phủ" cho phép ghép | **Yếu nếu đứng riêng**: gần như hiển nhiên, đã có bản rời rạc | 2611.13498, [2402.04875](https://arxiv.org/abs/2402.04875) |
| Dùng giao hoán tử để đo sai số ghép | **Đã có ý tưởng** | ChronoSync |
| Suy ra **chuỗi có thứ tự** của thay đổi **tương tác** trên nền mới, không cho phương trình | **Chưa thấy ai làm** | — |
| Khi nào **thứ tự** phân biệt được từ N mẫu, khi nền cũng phải ước lượng | **Chưa thấy** cho động lực học | gần: 2406.05745 (nhãn đã biết) |
| Benchmark tách riêng tương tác/thứ tự khỏi phần cộng được | **Chưa thấy** | gần: thử nghiệm delay của CSA |

## 5. Vì sao phải đổi benchmark

Hai phép thử dưới đây cho trước nền và toán tử đúng, nên là **trần trên**, không phải kết quả của phương pháp học. Mỗi ô ghi ID / nền OOD.

| | Q1 hiện tại (U1–U4) | Bộ thử tương tác (6 thay đổi) |
|---|---|---|
| Cặp có thứ tự không cộng được | 6/16 | 21/36 |
| Cặp khác nhau không giao hoán | 1/6 | 5/15 |
| Độ chính xác lớp, độ dài 2, ghép toán tử | 0,974 / 0,997 | 1,000 / 1,000 |
| Độ chính xác lớp, độ dài 2, ghép cộng | 0,911 / 0,935 | 0,781 / 0,793 |

- Ở Q1, 10/16 cặp cộng được **chính xác**, nên một phương pháp kiểu NOS/SPLICE có thể đạt gần trần. Con số 1,000 của V5 không chứng minh được luận điểm mới; V5 còn được viết sẵn phương trình.
- Bộ thử mới gồm xoay lực, đổi độ lợi, bão hoà, khối lượng, lực cản, gió. Mỗi thay đổi là toán tử trên luật *bất kỳ* `f(v,q,a)`, nên định nghĩa không cần biết phương trình.
- Hai cột khác số nền (24 và 16 mỗi vùng), khác tập thay đổi và cách mô phỏng; chỉ so được khoảng cách trong từng cột.
- Chênh lệch do thứ tự lớn (7–13σ mỗi toạ độ) trừ cặp khối lượng–lực cản (1,3σ). Với nền đã biết, thứ tự luôn đọc đúng (160/160 mỗi vùng). Phần khó còn lại là **học toán tử và ước lượng nền**, chưa được kiểm tra.

Chạy lại: `python scripts/survey_additive_probe.py` và `python scripts/survey_interaction_probe.py 16`.

## 6. Đóng góp đề xuất

1. **Bài toán và benchmark:** trục tương tác/thứ tự tách khỏi trục sai mô hình; thêm hệ MuJoCo.
2. **Lý thuyết:** số mẫu cần để phân biệt hai thứ tự, theo độ lớn của `O_j O_i f − O_i O_j f` sau khi loại phần mà nền chưa biết giải thích được; chặn sai số khi toán tử thứ hai phải áp lên luật nằm ngoài vùng đã học. Định lý độ phủ chỉ nên là bổ đề.
3. **Phương pháp:** học mỗi thay đổi như toán tử biến một *hàm* động lực học thành hàm khác; tìm trên chuỗi; trả về lớp tương đương. Từ chối là tính năng phụ, không phải đóng góp.

Baseline bắt buộc, huấn luyện lại trên **cùng dữ liệu và ngân sách**: NOS/SPLICE (phiên bản có hành động), ghép cộng, CSA có thứ tự, CCE, CoDA/GEPS, NEO, in-context transformer, và oracle biết phương trình.

## 7. Điều kiện đi tiếp hay dừng (ngưỡng đề xuất)

| Cổng | Đi tiếp khi | Dừng hoặc đổi hướng khi |
|---|---|---|
| G1 Benchmark | Oracle ≥ 0,95 và hơn ghép cộng ≥ 20 điểm ở độ dài 2 | Không tạo được khoảng cách nếu thiếu thay đổi gượng ép |
| G2 Học được | Toán tử **học từ thay đổi đơn** hơn ghép cộng và in-context transformer, khoảng tin cậy 95% không chứa 0, ≥ 10 seed | In-context transformer đạt ngang: bài toán không cần cấu trúc này |
| G3 Độ thực | Kết quả giữ được với lực chưa mô hình hoá và trên ít nhất một hệ MuJoCo | Chỉ đúng trên hệ 2D |

G2 là rủi ro lớn nhất và nên thử sớm nhất. NeurIPS 2027 chưa công bố hạn; theo lịch 2026 thì vào đầu tháng 5, tức còn khoảng 19 tuần.

Theo dõi: SPLICE, Outgrow, CCE và CSA là các nhóm dễ mở rộng sang hướng này nhất. Quét lại arXiv mỗi tháng, và quét AAAI 2027 khi có danh sách.


## Bổ sung 24/12: khảo sát đối kháng cho bài toán và lý thuyết

Mục tiêu là tìm bài làm hỏng khẳng định của ta. Đã đọc các đoạn liên quan trong toàn văn sáu bài đầu; các bài còn lại chỉ đọc tóm tắt. Không tìm thấy không có nghĩa là không có.

| Bài | Họ đã có | Ta phải nhường | Còn khác ở |
|---|---|---|---|
| [BabyTheorist, 2611.08177](https://arxiv.org/abs/2611.08177) | Chương trình ẩn từ cặp trước-sau, không nhãn; đo bằng cách mang chương trình sang đầu vào khác | Khung "suy ra chương trình rồi mang sang chỗ khác" và thước đo đó | Họ biến đổi ảnh và là benchmark; ta biến đổi quy luật, và có lý thuyết về dữ liệu nào đủ. Họ khó hơn ở chỗ không có nhãn |
| [Order effects, 2611.38023](https://arxiv.org/abs/2611.38023) | Ghép ánh xạ affine học riêng từng hành động thì sai thứ tự; học thêm trên trạng thái đã biến đổi thì khá hơn | Hiện tượng "thiếu độ phủ khi ghép" và cách chữa | Biểu diễn ảnh, hành động đã biết. Trong các đoạn đã đọc không có tỷ lệ cần thiết hay giá phải trả |
| [Limits of Learning Linear Dynamics, 2605.12010](https://arxiv.org/abs/2605.12010) | Phần động lực trên không gian con thí nghiệm chạm tới được xác định duy nhất | Lõi đại số của Định lý A.2 và A.3 | Một hệ, không có chuỗi thay đổi hay chương trình ẩn |
| [Li, 2505.02627](https://arxiv.org/abs/2505.02627) | Điều kiện cần và đủ cho khái quát hoá hợp thành; giả định mọi đầu vào của từng thành phần đã thấy khi huấn luyện | Nguyên lý "phải thấy đầu vào của thành phần" | Rời rạc, không nhiễu, không có chương trình ẩn hay định lượng |
| [When Can World Models Recover Physical Laws, 2610.06877](https://arxiv.org/abs/2610.06877) | Dự đoán đúng không kéo theo tìm ra quy luật; cận minimax theo ngân sách đo | Câu "dự đoán không phải là hiểu" ở mức một quy luật | Trong các đoạn đã đọc không xét thay đổi của quy luật, chuỗi hay chuyển sang thế giới khác |
| [ARC tasks, 2502.08991](https://arxiv.org/abs/2502.08991) | Học D việc, suy ra chuỗi ẩn, khái quát ra D^T việc | Lợi ích hàm mũ của cấu trúc hợp thành | Quan sát được các bước giữa và giả định khoảng cách tối thiểu; ta nghiên cứu đúng chỗ khoảng cách đó mất |

Cũng cần trích: Somalwar (2504.01766, 2603.23465, một bước so với nhiều bước), Do World Models Learn Global Understanding (2609.34058), EbC (2510.21706, biểu diễn nhóm từ cặp), Order-Sensitive Interventions (2604.26472), Compositional Sequential Interventions (2406.05745), Schickore và cộng sự (2026, triết học về việc kiểm soát thí nghiệm quá chặt), nhận dạng hệ tuyến tính chuyển mạch và điều kiện kích thích đủ (Mu và cộng sự).

**Kết luận.**
- *Không còn đứng vững làm trục:* "dự đoán khác với hiểu" nói chung; ngưỡng khép kín nói riêng; thước đo mang sang thế giới khác.
- *Chưa thấy ai có:* **nghịch lý thí nghiệm sạch** (Định lý G). Thí nghiệm sạch cho điểm một bước tốt nhất nhưng không bao giờ dạy được cách các thay đổi ghép với nhau; một tỷ lệ nhỏ thế giới có quá khứ không ghi lại thì dạy được, với giá tiến về 0, và điểm một bước không báo điều đó. Bài gần nhất là 2611.38023.
- *Chưa thấy ai có, nhưng mới là lý thuyết:* khoảng cách đúng một bậc `σ²` giữa dự đoán và hiểu (Định lý F).
- *Rủi ro:* reviewer có thể gọi G là "điều kiện kích thích đủ" quen thuộc. Câu trả lời phải là phần định lượng và thí nghiệm, không phải bản thân điều kiện.
