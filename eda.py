"""Mục 1.3 – Phân tích khám phá: in số liệu cho báo cáo, vẽ Hình 1.1–1.4 vào hinh/. Chạy:  python eda.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from preprocess import BILL, MONEY, PAYAMT, PAYST

HERE = Path(__file__).parent
OUT = HERE / "hinh"
OUT.mkdir(exist_ok=True)
df = pd.read_csv(HERE / "data" / "credit_default.csv")
y = df["DEFAULT"]

# Kiểu hình chung: chữ Times New Roman như báo cáo, lưới mờ, bỏ khung trên/phải
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": "#444444", "ytick.color": "#444444",
    "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GRAY, TEXT = "#257de0", "#f47230", "#8a8a8a", "#191919"


def vn(x, nd=0):                                        # số kiểu Việt Nam: 1.234,5
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


# ---- Thống kê mô tả (Bảng 1.3)
print("Ô thiếu:", df.isna().sum().sum(), "| dòng trùng (bỏ ID):", df.drop(columns="ID").duplicated().sum())
print(df[["AGE"] + MONEY].agg(["min", "median", "mean", "std", "max", "skew"]).T.round(2))

# ---- Hình 1.1: phân bố nhãn
n0, n1 = (y == 0).sum(), (y == 1).sum()
print(f"Vỡ nợ: {n1} khách ({y.mean():.2%}); cứ {n0 / n1:.2f} khách tốt có 1 khách vỡ nợ")
fig, ax = plt.subplots(figsize=(5.2, 3.0))
bars = ax.bar(["Không vỡ nợ (y = 0)", "Vỡ nợ (y = 1)"], [n0, n1], color=[BLUE, ORANGE], width=0.5)
ax.bar_label(bars, [f"{vn(n)} khách ({vn(100 * n / len(y), 2)}%)" for n in (n0, n1)], padding=2, color=TEXT)
ax.set(ylabel="Số khách hàng", ylim=(0, n0 * 1.15))
ax.yaxis.set_major_formatter(lambda v, p: vn(v))
ax.grid(axis="x", visible=False)
save(fig, "hinh_1_1_phan_bo_nhan")

# ---- Hình 1.2: tỉ lệ vỡ nợ theo PAY_0 (gộp PAY_0 ≥ 4 vì quá ít khách)
g = df.groupby(df["PAY_0"].clip(upper=4))["DEFAULT"].agg(["size", "mean"])
print("Tỉ lệ vỡ nợ theo PAY_0 (4 = gộp 4…8):\n", g.round(3))
fig, ax = plt.subplots(figsize=(6.0, 3.2))
bars = ax.bar([str(k).replace("-", "−") for k in g.index[:-1]] + ["≥ 4"], 100 * g["mean"], color=ORANGE, width=0.6)
ax.bar_label(bars, [vn(v, 1) + "%" for v in 100 * g["mean"]], padding=3, color=TEXT, fontsize=10)
ax.axhline(100 * y.mean(), color=GRAY, linestyle="--", linewidth=1, label=f"Tỉ lệ vỡ nợ chung {vn(100 * y.mean(), 2)}%")
ax.legend(loc="upper left", frameon=False)
ax.set(xlabel="PAY_0 – tình trạng trả nợ tháng 9/2005 (1, 2, …: số tháng chậm trả)", ylabel="Tỉ lệ vỡ nợ (%)",
       ylim=(0, 100))
ax.grid(axis="x", visible=False)
save(fig, "hinh_1_2_vo_no_theo_pay0")

# ---- Hình 1.3: hạn mức LIMIT_BAL theo nhãn (nghìn Đài tệ)
lim = [df.loc[y == k, "LIMIT_BAL"] / 1000 for k in (0, 1)]
q1, q3 = df["LIMIT_BAL"].quantile([0.25, 0.75])
print(f"Trung vị LIMIT_BAL (nghìn): không vỡ nợ {lim[0].median():.0f} | vỡ nợ {lim[1].median():.0f}")
print(f"Tỉ lệ vỡ nợ: hạn mức ≤ {q1:.0f}: {y[df['LIMIT_BAL'] <= q1].mean():.1%} | > {q3:.0f}: {y[df['LIMIT_BAL'] > q3].mean():.1%}")
fig, ax = plt.subplots(figsize=(6.0, 2.6))
bp = ax.boxplot(lim, vert=False, widths=0.5, patch_artist=True, tick_labels=["Không vỡ nợ", "Vỡ nợ"],
                flierprops=dict(marker="o", markersize=2.5, alpha=0.35, markeredgecolor=GRAY),
                medianprops=dict(color=TEXT, linewidth=1.5))
for i, (box, c, s) in enumerate(zip(bp["boxes"], [BLUE, ORANGE], lim), start=1):
    box.set(facecolor=c, edgecolor=c, alpha=0.85)
    ax.text(s.median(), i + 0.33, f"trung vị {vn(s.median())}", ha="center", fontsize=10, color=TEXT)
ax.set_xlabel("Hạn mức tín dụng LIMIT_BAL (nghìn Đài tệ)")
ax.grid(axis="y", visible=False)
save(fig, "hinh_1_3_limit_bal_theo_nhan")

# ---- Hình 1.4: ma trận tương quan Pearson
cols = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAYST + BILL + PAYAMT + ["DEFAULT"]
C = df[cols].corr()
r_bill = C.loc[BILL, BILL].values[np.triu_indices(6, 1)]
n_high = (np.abs(C.values[np.triu_indices(len(cols), 1)]) > 0.9).sum()
print("r với DEFAULT:", C["DEFAULT"].drop("DEFAULT").round(2).to_dict())
print(f"r giữa các BILL_AMT: {r_bill.min():.2f}–{r_bill.max():.2f} | số cặp |r| > 0,9: {n_high}")
fig, ax = plt.subplots(figsize=(6.3, 5.6))
im = ax.imshow(C.values, cmap=LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#ec4647"]),
               vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=8)
ax.set_yticks(range(len(cols)), cols, fontsize=8)
ax.grid(False)
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Hệ số tương quan Pearson r")
cb.ax.yaxis.set_major_formatter(lambda v, p: vn(v, 2))
cb.outline.set_visible(False)
save(fig, "hinh_1_4_ma_tran_tuong_quan")

# ---- Ngoại lai và các vấn đề dữ liệu
out = pd.concat([~df[c].between(*df[c].quantile([0.01, 0.99])) for c in MONEY], axis=1).any(axis=1)
print(f"Ngoài [P1; P99] ở ít nhất một biến tiền: {out.sum()} khách ({out.mean():.1%}), tỉ lệ vỡ nợ {y[out].mean():.1%}")
print("EDUCATION = 0, 5, 6:", df["EDUCATION"].isin([0, 5, 6]).sum(), "khách | MARRIAGE = 0:", (df["MARRIAGE"] == 0).sum(), "khách")
for k in (-2, 0):
    d = df[df["PAY_0"] == k]
    print(f"PAY_0 = {k}: không dư nợ hoặc trả đủ {((d.BILL_AMT2 <= 0) | (d.PAY_AMT1 >= d.BILL_AMT2)).mean():.1%}"
          f" | trả một phần {((d.PAY_AMT1 > 0) & (d.PAY_AMT1 < d.BILL_AMT2)).mean():.1%}")
print("Số khách có BILL_AMT âm:", (df[BILL] < 0).any(axis=1).sum())
print(f"Độ lệch PAY_AMT1: gốc {df['PAY_AMT1'].skew():.2f} -> sau log {np.log1p(df['PAY_AMT1']).skew():.2f}")
