"""Mục 1.2 – Tải dữ liệu UCI mã 350, lưu data/credit_default.csv. Chạy:  python download_data.py"""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd 

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
DATA = Path(__file__).parent / "data"
ZIP = DATA / "default_of_credit_card_clients.zip"
XLS = DATA / "default of credit card clients.xls"

DATA.mkdir(exist_ok=True)
if not ZIP.exists():
    urllib.request.urlretrieve(URL, ZIP)
zipfile.ZipFile(ZIP).extractall(DATA)

# Dòng 1 của tệp Excel là X1..X23, Y; dòng 2 mới là tên biến -> header=1
df = pd.read_excel(XLS, header=1).rename(columns={"default payment next month": "DEFAULT"})
df.to_csv(DATA / "credit_default.csv", index=False)

# Kích thước và mã băm SHA-256 để kiểm tra đúng dữ liệu (ghi vào README.md)
print(XLS.stat().st_size, "byte | SHA-256:", hashlib.sha256(XLS.read_bytes()).hexdigest())