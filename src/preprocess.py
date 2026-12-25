"""Mục 1.4 – Tiền xử lý và chia dữ liệu. Chạy sau download_data.py:  python preprocess.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

G = 12
SEED = 2026 + G                                         # = 2038
DATA = Path(__file__).parent / "data"

PAYST = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]
MONEY = ["LIMIT_BAL"] + BILL + PAYAMT                   # 13 biến tiền: kẹp P1–P99 rồi lấy log
NUMERIC = ["LIMIT_BAL", "AGE"] + PAYST + BILL + PAYAMT  # 20 biến số: chuẩn hóa z-score
ONEHOT = ["SEX_NU", "EDU_DAI_HOC", "EDU_TRUNG_HOC", "EDU_KHAC", "MAR_DOC_THAN", "MAR_KHAC"]
FEATURES = NUMERIC + ONEHOT                             # 26 đặc trưng


def clean(df):                                          # Bước 1: gộp mã lạ, one-hot (bỏ mức gốc)
    edu = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})   # mã lạ -> 4 "khác"
    mar = df["MARRIAGE"].replace({0: 3})                # mã lạ -> 3 "khác"
    onehot = [df["SEX"] == 2, edu == 2, edu == 3, edu == 4, mar == 2, mar == 3]
    return df.drop(columns=["SEX", "EDUCATION", "MARRIAGE"]).assign(
        **{c: v.astype(int) for c, v in zip(ONEHOT, onehot)})


def clip_log(df, p):                                    # kẹp [P1; P99] rồi log có dấu
    df = df.copy()
    for c, (lo, hi) in p["clip"].items():
        x = df[c].clip(lo, hi)
        df[c] = np.sign(x) * np.log1p(np.abs(x))
    return df


def fit_params(train):                                  # Bước 3: học tham số CHỈ trên tập huấn luyện
    p = {"clip": {c: list(train[c].quantile([0.01, 0.99])) for c in MONEY}}
    t = clip_log(train, p)[NUMERIC]
    p["mean"], p["std"] = t.mean().to_dict(), t.std(ddof=0).to_dict()
    return p


def transform(df, p):                                   # áp tham số đã học, trả về (X, y)
    t = clip_log(df, p)
    t[NUMERIC] = (t[NUMERIC] - pd.Series(p["mean"])) / pd.Series(p["std"])
    return t[FEATURES].to_numpy(float), t["DEFAULT"].to_numpy(int)


if __name__ == "__main__":
    df = clean(pd.read_csv(DATA / "credit_default.csv"))
    # Bước 2: chia phân tầng 60/20/20 (tách 60% huấn luyện, 40% còn lại chia đôi)
    train, rest = train_test_split(df, test_size=0.4, stratify=df["DEFAULT"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["DEFAULT"], random_state=SEED)
    for name, d in [("Huấn luyện", train), ("Kiểm định", val), ("Kiểm tra", test)]:   # Bảng 1.4
        print(f"{name:11} {len(d):6} dòng | vỡ nợ {d['DEFAULT'].sum():5} | tỉ lệ {d['DEFAULT'].mean():.2%}")

    p = fit_params(train)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = [transform(d, p) for d in (train, val, test)]
    np.savez(DATA / "split_ids.npz", train=train["ID"].values, val=val["ID"].values, test=test["ID"].values)
    np.savez(DATA / "processed.npz", X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
             X_test=X_te, y_test=y_te, features=np.array(FEATURES))
    (DATA / "preprocess_params.json").write_text(json.dumps({"G": G, "SEED": SEED, **p}, indent=1), encoding="utf-8")
