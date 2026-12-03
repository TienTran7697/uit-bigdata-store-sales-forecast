# Dự báo nhu cầu bán lẻ phân cấp – Store Sales (Favorita)

**Pipeline PySpark và mô hình lai LightGBM – TFT – Chronos-2 cho dự báo nhu cầu bán lẻ phân cấp**

Đồ án cuối kỳ môn **Phân tích dữ liệu lớn** – Trường Đại học Công nghệ Thông tin, ĐHQG-HCM
Giảng viên hướng dẫn: **TS. Hà Minh Tân** – **Nhóm 10**

| Thành viên | MSSV |
|---|---|
| Ngô Gia Bảo | 25210061 |
| Phan Minh Nhân | 25210153 |
| Trần Đình Tiễn | 25210216 |

---

## 1. Tổng quan

Dự báo doanh số **16 ngày** (16/08 – 31/08/2017) cho **1.782 chuỗi thời gian** (54 cửa hàng × 33 nhóm hàng) của chuỗi siêu thị Corporación Favorita (Ecuador).

- **PySpark** xử lý dữ liệu lớn: ingest CSV → Parquet, EDA, làm sạch, tích hợp 6 nguồn, tạo 48 đặc trưng chống rò rỉ (độ trễ ≥ 16 ngày).
- **3 trường phái mô hình**: LightGBM (học máy), Temporal Fusion Transformer (học sâu), Chronos-2 zero-shot và fine-tune LoRA (mô hình nền tảng).
- **Ensemble lai** có trọng số học trên cửa sổ val1, đánh giá trên val2.
- **Điều hoà phân cấp** (Bottom-Up, MinT) cho 1.870 chuỗi ở 4 cấp.

### Kết quả trên val2 (31/07 – 15/08/2017)

| Mô hình | RMSLE | WAPE | MASE |
|---|---|---|---|
| LightGBM | 0,408 | 12,66% | 0,853 |
| TFT | 0,434 | 14,50% | 0,873 |
| Chronos-2 (zero-shot) | 0,422 | 14,36% | 0,876 |
| Chronos-2 (fine-tune) | 0,419 | 15,01% | 0,858 |
| **Ensemble lai** | **0,405** | 12,82% | **0,823** |

Trọng số ensemble: LightGBM 0,45 · Chronos-2 zero-shot 0,35 · TFT 0,15 · Chronos-2 fine-tune 0,05.
Pipeline Spark tăng tốc 3,5 lần (85,4 s → 24,5 s từ 1 đến 20 luồng); Parquet nén `train.csv` 5,7 lần.

---

## 2. Cấu trúc thư mục

```
uit-bigdata-store-sales-forecast/
├── data/
│   ├── raw/                      # 7 file CSV tải từ Kaggle (KHÔNG có trên Git, tự tải – mục 4)
│   └── processed/                # Parquet do Spark tạo ra khi chạy (KHÔNG có trên Git)
├── models/                       # dự báo đã lưu của từng mô hình (có trên Git)
│   ├── preds_lgb.parquet, preds_tft.parquet, preds_chronos_zs.parquet,
│   │   preds_chronos_ft.parquet, preds_ensemble.parquet, preds_ensemble_mint.parquet
│   ├── reconciled.parquet        # kết quả điều hoà phân cấp
│   ├── tft/                      # trọng số TFT đã train
│   └── chronos2_ft/              # adapter LoRA của Chronos-2
├── outputs/                      # bảng metric, biểu đồ, submission.csv
├── bao_cao/                      # quyển báo cáo (Word, PDF), slide, kịch bản thuyết trình
├── tools/hadoop/bin/             # winutils.exe + hadoop.dll (để Spark ghi file trên Windows)
├── store_sales_forecast.ipynb    # TOÀN BỘ pipeline trong 1 notebook
├── test_pyspark.py               # kiểm tra nhanh môi trường Spark
├── requirements.txt
└── README.md
```

---

## 3. Yêu cầu môi trường

| Thành phần | Phiên bản đã kiểm thử | Ghi chú |
|---|---|---|
| Hệ điều hành | Windows 11 | Linux / macOS chạy được, bỏ qua phần winutils |
| Python | 3.12 | |
| Java (JDK) | 17 trở lên | bắt buộc cho Spark 4.x |
| PySpark | 4.0 | |
| GPU | NVIDIA RTX 3050 Ti 4 GB | **chỉ cần khi train lại**; chế độ đọc kết quả chạy được bằng CPU |
| RAM | 16 GB | Spark dùng 6 GB cho driver |

---

## 4. Cài đặt (làm một lần)

### Bước 1 – Clone repo

```bash
git clone https://github.com/TienTran7697/uit-bigdata-store-sales-forecast.git
cd uit-bigdata-store-sales-forecast
```

### Bước 2 – Cài Java 17

Tải JDK 17 (ví dụ Eclipse Temurin: https://adoptium.net), cài đặt và chọn tuỳ chọn **Set JAVA_HOME**. Kiểm tra:

```bash
java -version      # phải in ra version "17..." hoặc mới hơn
```

### Bước 3 – Tạo môi trường Python và cài thư viện

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)

# Có GPU NVIDIA:
pip install torch --index-url https://download.pytorch.org/whl/cu128
# Không có GPU (đủ cho chế độ đọc kết quả):
# pip install torch

pip install -r requirements.txt
```

### Bước 4 – Tải dữ liệu từ Kaggle

Dữ liệu thuộc cuộc thi **Store Sales – Time Series Forecasting** nên không được đưa lên Git (`train.csv` 122 MB cũng vượt giới hạn 100 MB/file của GitHub).

1. Đăng nhập Kaggle, mở trang cuộc thi: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
2. Vào tab **Data**, bấm **I Understand and Accept** để đồng ý luật cuộc thi (bắt buộc trước khi tải).
3. Bấm **Download All**, giải nén file zip vào thư mục `data/raw/`.

*Cách khác – dùng Kaggle CLI* (cần file `kaggle.json` lấy từ Kaggle → Settings → API → Create New Token, đặt ở `C:\Users\<tên>\.kaggle\`):

```bash
pip install kaggle
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
cd data/raw && tar -xf store-sales-time-series-forecasting.zip && del store-sales-time-series-forecasting.zip
```

Sau bước này `data/raw/` phải có đủ 7 file:

```
holidays_events.csv  oil.csv  sample_submission.csv  stores.csv  test.csv  train.csv  transactions.csv
```

> Không đưa `kaggle.json` vào thư mục dự án; file này đã nằm trong `.gitignore`.

### Bước 5 – Kiểm tra Spark

```bash
python test_pyspark.py
```

Kết quả đúng: in ra số dòng của 6 bảng và dòng `Ghi Parquet OK`.

---

## 5. Chạy notebook

Mở `store_sales_forecast.ipynb` bằng Jupyter hoặc VS Code, chọn kernel là môi trường `.venv` vừa tạo, **thư mục làm việc phải là thư mục gốc của repo**, rồi bấm **Run All**.

### Các cờ cấu hình (ô "0. Cấu hình")

| Cờ | Giá trị trên Git | Ý nghĩa |
|---|---|---|
| `RUN_ETL` | `True` | Chạy pipeline PySpark tạo `data/processed/features.parquet` từ CSV (~1–2 phút) |
| `RETRAIN` | `False` | `False`: đọc dự báo đã lưu trong `models/`. `True`: train lại toàn bộ mô hình |
| `RUN_SCALABILITY` | `False` | Đo thời gian Spark với 1/2/4/8/n lõi (thêm ~4 phút) |
| `USE_CHRONOS` | `True` | Bật phần Chronos-2 (khi `RETRAIN=False` chỉ hiển thị kết quả đã lưu) |
| `CHRONOS_FINETUNE` | `True` | Bật phần fine-tune LoRA (tương tự) |

### Chế độ 1 – Xem lại kết quả (mặc định, dùng cho team và demo)

Giữ nguyên các cờ như trên Git và Run All. Notebook sẽ chạy Spark tạo đặc trưng, đọc dự báo đã lưu, tính lại ensemble, bảng so sánh, biểu đồ và ghi `outputs/submission.csv`.

- Thời gian: khoảng **3–5 phút**, không cần GPU, không cần Internet.
- Yêu cầu: đã có `data/raw/` (mục 4) và các file trong `models/` (có sẵn trên Git).

### Chế độ 2 – Train lại toàn bộ

Đặt `RETRAIN = True` (có thể thêm `RUN_SCALABILITY = True`) rồi Run All. Cần GPU và Internet (lần đầu tải mô hình `amazon/chronos-2` từ HuggingFace, khoảng 500 MB).

Thời gian đo được trên i7-12700H + RTX 3050 Ti:

| Bước | Thời gian |
|---|---|
| Spark: ingest + làm sạch + đặc trưng | ~1 phút |
| Thí nghiệm scalability | ~4 phút |
| LightGBM (chọn số vòng + 3 cửa sổ) | ~2,5 phút |
| TFT | ~13 phút |
| Chronos-2 zero-shot | ~3 phút |
| Chronos-2 fine-tune LoRA | ~3 phút + dự báo |
| Ensemble + điều hoà phân cấp + đánh giá | ~2 phút |

> Train lại sẽ ghi đè các file trong `models/` và `outputs/`. Kết quả có thể lệch nhẹ so với bảng ở mục 1 do tính ngẫu nhiên của GPU.

### Chạy nhanh để kiểm tra code

Đặt biến môi trường `QUICK_TEST=1` trước khi mở Jupyter: các mô hình chỉ chạy vài vòng lặp để kiểm tra code không lỗi (kết quả không có ý nghĩa).

---

## 6. Bản đồ notebook

| Phần | Nội dung | Công cụ |
|---|---|---|
| 0 | Cấu hình đường dẫn, biến môi trường Spark, cờ điều khiển, cell magic `%%run_if` | |
| 1 | Ingest: đọc CSV với schema khai báo, ghi Parquet (train phân vùng theo năm) | PySpark |
| 2 | EDA: tổng quan, giá trị thiếu, xu hướng, mùa vụ, nhóm hàng, giá dầu, ngày lễ | PySpark |
| 3 | Làm sạch và tích hợp: lưới đầy đủ 3.036.528 dòng, cờ cửa hàng đóng/chưa mở, forward fill giá dầu, ngày lễ 3 cấp | PySpark |
| 4 | Tạo đặc trưng (lag ≥ 16, rolling 7–112 ngày, chéo chuỗi, lịch) + thí nghiệm scalability | PySpark |
| 5 | Chuẩn bị dữ liệu, hàm đánh giá (RMSLE, WAPE, MASE), LightGBM | pandas, LightGBM |
| 6 | Temporal Fusion Transformer | neuralforecast |
| 7 | Chronos-2 zero-shot và fine-tune LoRA | chronos-forecasting |
| 8 | Ensemble có trọng số + điều hoà phân cấp | hierarchicalforecast |
| 9 | So sánh mô hình, phân tích sai số, biểu đồ, xuất `submission.csv` | |

### Thiết kế đánh giá

| Cửa sổ | Ngày | Dùng để |
|---|---|---|
| val1 | 15/07 – 30/07/2017 | học trọng số ensemble |
| val2 | 31/07 – 15/08/2017 | đánh giá và so sánh mô hình |
| test | 16/08 – 31/08/2017 | dự báo nộp Kaggle (không có nhãn) |

Ở mỗi cửa sổ, mô hình chỉ học từ dữ liệu **trước** ngày bắt đầu cửa sổ.

---

## 7. Kết quả đầu ra (`outputs/`)

| File | Nội dung |
|---|---|
| `ingest_report.csv`, `data_quality.csv` | số dòng, dung lượng CSV/Parquet, các vấn đề chất lượng dữ liệu |
| `eda_*.png`, `eda_family_stats.csv` | biểu đồ và thống kê phân tích khám phá |
| `spark_scalability.csv/.png` | thời gian và tăng tốc theo số lõi |
| `lgb_feature_importance.*`, `tft_feature_importance.*` | mức độ quan trọng của đặc trưng |
| `ensemble_weights.json/.png` | trọng số ensemble |
| `metrics_all.csv`, `metrics_val2.csv` | bảng chỉ số các mô hình |
| `reconciliation_metrics_val2.csv` | WAPE theo cấp của các phương pháp điều hoà |
| `wape_by_volume_segment.csv`, `compare_*.png` | sai số theo quy mô chuỗi và nhóm hàng |
| `forecast_examples.png`, `forecast_total.png` | biểu đồ dự báo |
| `submission.csv` | file nộp Kaggle (`id,sales`, 28.512 dòng) |
| `forecast_test.csv` | dự báo test kèm khoảng P10–P90 |

Báo cáo, slide và kịch bản thuyết trình nằm trong `bao_cao/`.

---

## 8. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `HADOOP_HOME and hadoop.home.dir are unset` / `winutils.exe` | Kiểm tra `tools/hadoop/bin/` có `winutils.exe` và `hadoop.dll`; notebook tự trỏ `HADOOP_HOME` vào đó |
| `JAVA_HOME is not set` / `Java gateway process exited` | Cài JDK 17, đặt biến `JAVA_HOME`, mở lại terminal / VS Code |
| `Python worker failed to connect back` | Đảm bảo chạy notebook bằng kernel của `.venv`; notebook đã đặt `PYSPARK_PYTHON` theo Python đang chạy |
| `ModuleNotFoundError: neuralforecast` (hoặc `hierarchicalforecast`, `chronos`) | Cài vào đúng kernel: chạy `%pip install -r requirements.txt` ngay trong notebook rồi Restart kernel |
| `FileNotFoundError: data/raw/...csv` | Chưa tải dữ liệu Kaggle (mục 4, bước 4) |
| `FileNotFoundError: features.parquet` | Đang để `RUN_ETL = False` nhưng chưa có file; đặt lại `RUN_ETL = True` |
| Spark báo hết bộ nhớ / JVM crash | Đóng bớt ứng dụng; giảm `memory="6g"` trong `get_spark()`; với scalability đặt biến môi trường `SCAL_MEMORY=3g` |
| Cảnh báo `unauthenticated requests to the HF Hub` | Bỏ qua được; chỉ xuất hiện khi train lại Chronos-2 |

---

## 9. Quy ước làm việc với Git

- Nhánh `main`: bản ổn định để nộp. Sửa đổi làm trên nhánh riêng: `feature/...`, `fix/...`, `docs/...`, rồi tạo Pull Request vào `main`.
- Commit message theo dạng `loại: nội dung`, ví dụ `feat: thêm backtest nhiều mốc`, `fix: sửa lỗi đường dẫn Windows`, `docs: cập nhật README`.
- Trước khi commit notebook: Save sau khi Run All để output khớp code; **không** commit dữ liệu, `features.parquet` hay `kaggle.json` (đã có trong `.gitignore`).
- Cập nhật code mới nhất: `git pull` trước khi bắt đầu làm.

---

## 10. Tài liệu tham khảo chính

- Kaggle – Store Sales: Time Series Forecasting: https://www.kaggle.com/competitions/store-sales-time-series-forecasting
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017
- Lim et al., *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting*, IJF 2021
- Ansari et al., *Chronos-2: From Univariate to Universal Forecasting*, arXiv:2510.15821, 2025
- Wickramasuriya et al., *Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization*, JASA 2019
- Makridakis et al., *M5 Accuracy Competition: Results, Findings, and Conclusions*, IJF 2022

Danh sách đầy đủ 23 tài liệu nằm trong quyển báo cáo (`bao_cao/`).

> Dữ liệu thuộc quyền của Corporación Favorita / Kaggle và chỉ dùng cho mục đích học tập theo luật cuộc thi.
