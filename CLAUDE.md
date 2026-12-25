# Dự báo vỡ nợ và chấm điểm tín dụng – đồ án Học máy nâng cao

Trả lời người dùng bằng tiếng Việt.

## QUY TẮC SỐ 1: giữ nguyên mã nguồn gốc

Bảy tệp sau trong `src/` là mã nguồn của báo cáo. Người dùng học chính các tệp này để trả lời giáo viên "đoạn code này làm gì", nên chúng phải giữ nguyên từng dòng:

`download_data.py`, `preprocess.py`, `eda.py`, `features.py`, `linear_models.py`, `mlp.py`, `evaluate.py`

- **Không sửa, xóa, đổi tên, tách hay gộp nội dung**, kể cả thay đổi "vô hại": format, lint, sắp xếp import, thêm chú thích, thêm `if __name__ == "__main__"`, sửa lỗi chính tả.
- **Nếu thấy cần sửa thì dừng lại và báo người dùng trước**, gồm: tệp và dòng nào, vì sao, sửa thành gì, có cách nào không phải sửa không. Chỉ sửa khi người dùng đồng ý rõ ràng cho đúng thay đổi đó.
- Phát hiện lỗi trong các tệp này cũng chỉ báo, không tự sửa.
- Mã mới (web, API, script phụ) luôn nằm ở tệp và thư mục riêng, không viết thêm vào bảy tệp trên.
- `src/` chỉ chứa mã gốc cùng `data/` và `hinh/` của nó; mã web, API không đặt trong `src/`. Không tách `data/` và `hinh/` khỏi bảy tệp, vì mã tìm chúng qua `Path(__file__).parent`.

Trước khi báo xong việc, chạy `git status --short` và `git diff HEAD --stat` để chắc bảy tệp không bị đổi nội dung.

## Cẩn thận khi import hoặc chạy

Chỉ `preprocess.py` import an toàn (có `if __name__ == "__main__"`). Sáu tệp còn lại là script: **chỉ cần `import` là chạy toàn bộ**, có thể mất vài phút và ghi đè dữ liệu hoặc hình.

- API không được import trực tiếp sáu tệp đó, kể cả chỉ để lấy một hàm như `mlp_forward` trong `evaluate.py`.
- `src/data/` và `src/hinh/` là kết quả khớp với báo cáo: không ghi đè. Cần chạy lại script thì hỏi người dùng, hoặc chạy trên một bản sao ngoài repo.

## Báo cáo tham khảo

`docs/Học máy nâng cao.docx` là báo cáo Word của đề tài. Cần bối cảnh, công thức, số liệu hay cách diễn giải thì lấy từ đây, không tự đoán. Đây là tài liệu chỉ đọc. Tệp dài: trích văn bản ra tệp tạm rồi tìm đúng mục cần đọc.

| Chương | Nội dung | Mã nguồn |
|---|---|---|
| 1 | Bài toán, dữ liệu, tiền xử lý | `download_data.py`, `preprocess.py`, `eda.py` |
| 2 | Cơ sở lý thuyết | – |
| 3 | Đặc trưng, PCA, LDA, chọn đặc trưng | `features.py` |
| 4 | Logistic với GD, PLA, Pocket | `linear_models.py` |
| 5 | MLP tự cài bằng NumPy | `mlp.py` |
| 6 | Đánh giá, thẻ điểm (R1), độ chính xác PD (R2), chính sách chi phí (R3), giải thích và công bằng (R4) | `evaluate.py` |

Mọi tệp mã ở bảng trên nằm trong `src/`. Cách cài thư viện và thứ tự chạy: xem `README.md`.

## Việc sắp làm: giao diện web

Người dùng muốn thêm giao diện web; chỗ nào cần kết nối tới mã nguồn thì viết API. **Chưa bắt đầu code**: chờ người dùng yêu cầu, và chốt chức năng cùng công nghệ trước khi viết.

Những gì API dùng lại được mà không đụng tới mã gốc:

- `src/preprocess.py`: import `clean`, `transform` và các hằng số.
- `src/data/preprocess_params.json`, `src/data/features_params.json`: tham số chuẩn hóa đã học trên tập huấn luyện.
- `src/data/mlp_best.npz` (`W0..W2`, `b0..b2`) và `src/data/linear_models.npz` (`w_lr`, `b_lr`, `w_pocket`): trọng số đã huấn luyện. Cả hai nhận 32 đặc trưng "gốc + mới", thứ tự cột theo `f_goc_moi` trong `src/data/features.npz`.
- `src/hinh/*.png`: các hình trong báo cáo.

Điểm vướng đã biết:

- Thẻ điểm WoE (nhóm, WoE, điểm thành phần) chỉ được tính trong bộ nhớ khi chạy `evaluate.py`, không lưu ra `src/data/`.
- Hàm tạo sáu đặc trưng mới, `new_features`, nằm trong `features.py` nên không import riêng được.

Với hai điểm này, viết lại phần tính toán cần thiết trong mã của web, ghi rõ lấy từ tệp và dòng nào, rồi đối chiếu kết quả với mã gốc.

Số trên web phải khớp báo cáo. Mốc kiểm tra trên tập kiểm tra (Bảng 6.1): AUC của MLP 32–16 là 0,7804, thẻ điểm WoE 0,7655, logistic (ii) 0,7585. Ngưỡng can thiệp τ* = 1/6.
