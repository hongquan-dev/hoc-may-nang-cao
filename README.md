# Dự báo vỡ nợ và chấm điểm tín dụng – Đề 2 (G = 12, SEED = 2038)

## Cài đặt

Python 3.12, máy có Internet (để tải dữ liệu).

```
pip install numpy==2.4.1 pandas==3.0.1 scipy==1.17.0 scikit-learn==1.8.0 matplotlib==3.10.8 xlrd==2.0.2
```

## Chạy

Chạy lần lượt trong thư mục `src/` (PowerShell):

```
$env:PYTHONIOENCODING="utf-8"
foreach ($f in "download_data","preprocess","eda","features","linear_models","mlp","evaluate") { python "$f.py" }
```

Chạy hết mất khoảng 7 phút. Mỗi tệp in ra số liệu của chương tương ứng; bảng số liệu trong báo cáo lấy từ phần in này.

| Tệp | Báo cáo |
|---|---|
| `download_data.py`, `preprocess.py`, `eda.py` | Chương 1 |
| `features.py` | Chương 3 |
| `linear_models.py` | Chương 4 |
| `mlp.py` | Chương 5 |
| `evaluate.py` | Chương 6 |

Kết quả trung gian lưu ở `src/data/`, hình lưu ở `src/hinh/`.

## Dữ liệu

UCI mã 350, giấy phép CC BY 4.0, tải ngày 23/12/2026. Tệp `default of credit card clients.xls` nặng 5.539.328 byte, SHA-256:
`30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`
