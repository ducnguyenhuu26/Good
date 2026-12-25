# Theories of Change: chạy thí nghiệm

Phương pháp và các câu hỏi: [docs/methodology_theories_of_change.md](../../docs/methodology_theories_of_change.md). Danh sách kịch bản: [suite.yaml](suite.yaml).

## Trên GPU
Cần Python 3.10 trở lên và một bản PyTorch có CUDA hợp với máy. Trong môi trường đó, từ gốc repo:

```
pip install numpy pyyaml gymnasium mujoco pytest
cd experiments/theories_of_change
python -c "import torch; print(torch.cuda.is_available())"      # phải in True
python -m pytest -q test_method.py
python suite.py train --profile gpu --only M5_swimmer --seeds 0  # thử trước một kịch bản
```

Khi ổn, chạy phần chính:

```
python suite.py train  --profile gpu --only M5_swimmer,M6_cheetah,A2_cheetah_96
python suite.py eval   --profile gpu --only M5_swimmer,M6_cheetah,A2_cheetah_96
python suite.py report --profile gpu --only M5_swimmer,M6_cheetah,A2_cheetah_96
```

Trục "nghịch lý thí nghiệm sạch" ([lý thuyết](../../docs/theory_clean_paradox.md)): GPU chỉ huấn luyện mạng trên thế giới sạch. Phần chấm `refit` (CPU) tính độ mở cửa, chọn quá khứ cần gieo bằng thiết kế tối ưu, ước lượng lại toán tử và báo sai số theo từng cặp thay đổi.

```
python suite.py train  --profile gpu --only M1_point,M2_arm,M3_rd,M5_swimmer,M6_cheetah --methods affine,mono,monochain
python suite.py eval   --profile gpu --only M1_point,M2_arm,M3_rd,M5_swimmer,M6_cheetah
python suite.py report --profile gpu --only M1_point,M2_arm,M3_rd,M5_swimmer,M6_cheetah
```

Phép thử giá và đối thủ cùng ngân sách, sau khi đã có mạng của lô trên:

```
python suite.py train --profile gpu --only P1_rd,P1_cheetah,P1_point,P1_swimmer,P1_arm
python suite.py eval  --profile gpu --only P1_rd,P1_cheetah,P1_point,P1_swimmer,P1_arm
```

- Kết quả vào `results/gpu/`, tách khỏi bản CPU. Mô hình đã xong được bỏ qua, nên dừng rồi chạy lại lệnh cũ là được.
- Bỏ `--only` để chạy mọi kịch bản. Lỗi của từng lượt nằm trong `results/gpu/toc_*/TÊN.SEED.log`.
- Huấn luyện trên GPU; mô phỏng và chấm điểm trên CPU. Lượt đầu ở mỗi môi trường MuJoCo phải mô phỏng dữ liệu vài phút, các lượt sau dùng lại file `pool_*.pt`.
- Hết bộ nhớ GPU: giảm `TOC_BATCH` hoặc `jobs` của `gpu` trong `suite.yaml`.
- Phần GPU **chưa được chạy trên GPU thật**; mới kiểm tra được việc đặt dữ liệu đúng thiết bị.

## Trên CPU
Như trên nhưng bỏ `--profile gpu`. Cấu hình này chạy từng việc một và chờ đủ bộ nhớ.
