"""Chương 3 – Đặc trưng và giảm chiều. Chạy sau preprocess.py:  python features.py  (3–5 phút, lâu nhất là SFS)
Mọi tham số (kẹp, chuẩn hóa, nhóm IV, PCA, LDA, chọn đặc trưng) chỉ học trên tập huấn luyện."""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

from preprocess import BILL, PAYAMT, PAYST, NUMERIC, FEATURES, SEED, clean, fit_params, transform

warnings.filterwarnings("ignore")                       # bỏ cảnh báo hội tụ của sklearn
HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "hinh"
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": "#444444", "ytick.color": "#444444",
    "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GRAY, TEXT = "#257de0", "#f47230", "#8a8a8a", "#191919"


def vn(x, nd=0):                                        # số kiểu Việt Nam trên hình: 1.234,5
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


# ---- Dữ liệu theo đúng cách chia của mục 1.4; bộ (i) = 26 đặc trưng gốc đã chuẩn hóa
raw = pd.read_csv(DATA / "credit_default.csv").set_index("ID")
ids = np.load(DATA / "split_ids.npz")
part = {k: raw.loc[ids[k]].reset_index() for k in ["train", "val", "test"]}
y_tr, y_va = part["train"]["DEFAULT"].to_numpy(), part["val"]["DEFAULT"].to_numpy()
params = fit_params(clean(part["train"]))
X0 = {k: transform(clean(part[k]), params)[0] for k in part}


def fisher(x, y):                                       # tiêu chí Fisher (2.15)
    a, b = x[y == 1], x[y == 0]
    return (a.mean() - b.mean()) ** 2 / (a.var() + b.var())


def woe_iv(x, y):                                       # IV (2.16): biến ≤ 12 giá trị giữ nguyên, còn lại chia 10 nhóm phân vị
    if len(np.unique(x)) > 12:
        x = np.searchsorted(np.unique(np.quantile(x, np.linspace(0, 1, 11)))[1:-1], x, side="right")
    g = np.array([max(((x == v) & (y == 0)).sum(), 0.5) for v in np.unique(x)]) / (y == 0).sum()   # gₖ
    b = np.array([max(((x == v) & (y == 1)).sum(), 0.5) for v in np.unique(x)]) / (y == 1).sum()   # bₖ
    return sum((g - b) * np.log(g / b))


def iv_level(v):                                        # thang IV của [6]
    return ("Không có giá trị" if v < 0.02 else "Yếu" if v < 0.1 else "Trung bình" if v < 0.3
            else "Mạnh, cần soát rò rỉ" if v > 0.5 else "Mạnh")


def ivx(df, c):                                         # IV tính trên giá trị gốc; PAY_x, MAX_LATE gộp mức ≥ 3
    return np.clip(df[c].to_numpy(), None, 3) if c in PAYST + ["MAX_LATE"] else df[c].to_numpy()


# =========================================================== 3.1 Đặc trưng gốc (Bảng 3.1)
SCALE = {"LIMIT_BAL": "Tỉ lệ", "SEX": "Định danh", "EDUCATION": "Định danh", "MARRIAGE": "Định danh",
         "AGE": "Tỉ lệ", **{c: "Thứ bậc" for c in PAYST}, **{c: "Tỉ lệ" for c in BILL + PAYAMT}}
IV_RAW = {c: woe_iv(ivx(part["train"], c), y_tr) for c in SCALE}
print("3.1  Biến | thang đo | Fisher | IV | mức IV")
for c in sorted(SCALE, key=lambda c: -IV_RAW[c]):
    f = f"{fisher(X0['train'][:, FEATURES.index(c)], y_tr):.4f}" if c in NUMERIC else "–"
    print(f"     {c:10} {SCALE[c]:10} {f:>7} {IV_RAW[c]:.3f}  {iv_level(IV_RAW[c])}")
C = pd.DataFrame(X0["train"][:, :len(NUMERIC)], columns=NUMERIC).corr()
for cols in (BILL, PAYST):
    r = C.loc[cols, cols].to_numpy()[np.triu_indices(6, 1)]
    print(f"     Tương quan trong nhóm {cols[0]}…: {r.min():.2f} – {r.max():.2f}")


# =========================================================== 3.2 Sáu đặc trưng mới (Bảng 3.2)
def new_features(df):                                   # chỉ dùng dữ liệu tháng 4–9 của chính khách đó
    bill, pay = df[BILL].to_numpy(float), df[PAYAMT].to_numpy(float)     # cột 0 = tháng 9, cột 5 = tháng 4
    st, lim = df[PAYST].to_numpy(float), df["LIMIT_BAL"].to_numpy(float)
    prev = bill[:, 1]                                                   # sao kê tháng 8 (BILL_AMT2)
    t = np.arange(6) - 2.5                                              # h − h̄, tháng 4 -> tháng 9
    return pd.DataFrame({
        "UTIL_1": bill[:, 0] / lim,                                     # tỉ lệ dùng hạn mức tháng 9
        "UTIL_MEAN6": bill.mean(1) / lim,                               # trung bình 6 tháng
        "PAY_RATIO_1": np.where(prev > 0, np.clip(pay[:, 0] / np.where(prev > 0, prev, 1), 0, 1), 1.0),
        "N_LATE": (st >= 1).sum(1),                                     # số tháng chậm trả
        "MAX_LATE": np.clip(st.max(1), 0, None),                        # mức chậm trả nặng nhất
        "BILL_SLOPE": (bill[:, ::-1] * t).sum(1) / (t ** 2).sum() / lim}, index=df.index)   # công thức (3.1)


NEW = ["UTIL_1", "UTIL_MEAN6", "PAY_RATIO_1", "N_LATE", "MAX_LATE", "BILL_SLOPE"]
NF = {k: new_features(part[k]) for k in part}
# Kẹp P1–P99 ba tỉ lệ có đuôi dài, rồi chuẩn hóa z-score – tham số học trên train
nparams = {"clip": {c: list(NF["train"][c].quantile([0.01, 0.99])) for c in ["UTIL_1", "UTIL_MEAN6", "BILL_SLOPE"]}}
clip_new = lambda d: d.assign(**{c: d[c].clip(lo, hi) for c, (lo, hi) in nparams["clip"].items()})
nparams["mean"], nparams["std"] = clip_new(NF["train"]).mean().to_dict(), clip_new(NF["train"]).std(ddof=0).to_dict()
XN = {k: ((clip_new(NF[k]) - pd.Series(nparams["mean"])) / pd.Series(nparams["std"]))[NEW].to_numpy() for k in part}
X2 = {k: np.hstack([X0[k], XN[k]]) for k in part}     # bộ (ii): gốc + mới
F2 = FEATURES + NEW

SRC = {"UTIL_1": ["BILL_AMT1", "LIMIT_BAL"], "UTIL_MEAN6": BILL + ["LIMIT_BAL"], "PAY_RATIO_1": ["PAY_AMT1", "BILL_AMT2"],
       "N_LATE": PAYST, "MAX_LATE": PAYST, "BILL_SLOPE": BILL + ["LIMIT_BAL"]}
IV_NEW = {c: woe_iv(ivx(NF["train"], c), y_tr) for c in NEW}
print("3.2  Đặc trưng | Fisher | IV | biến gốc mạnh nhất (IV)")
for j, c in enumerate(NEW):
    best = max(SRC[c], key=IV_RAW.get)
    print(f"     {c:12} {fisher(XN['train'][:, j], y_tr):.4f} {IV_NEW[c]:.3f} | {best} {IV_RAW[best]:.3f}")
tr, slog = part["train"], lambda x: np.sign(x) * np.log1p(np.abs(x))
for b in ("BILL_AMT2", "BILL_AMT1"):                    # kiểm chứng: khoản trả tháng 9 thanh toán sao kê tháng 8
    print(f"     PAY_AMT1 với {b}: r = {np.corrcoef(slog(tr.PAY_AMT1), slog(tr[b]))[0, 1]:.3f}")


# =========================================================== 3.3 PCA tự cài đặt (Hình 3.1)
def pca_fit(X):
    mu = X.mean(0)
    S = (X - mu).T @ (X - mu) / (len(X) - 1)            # ma trận hiệp phương sai (2.17)
    lam, V = np.linalg.eigh(S)                          # trị riêng tăng dần -> đảo lại giảm dần
    lam, V = lam[::-1], V[:, ::-1]
    return mu, lam, V * np.sign(V.sum(0))               # cố định dấu: tổng hệ số tải dương


def recon_err(X, mu, V, k):                             # sai số tái tạo khi giữ k thành phần
    U = (X - mu) @ V[:, :k]                             # u = V_kᵀ (x − μ)
    return ((X - mu - U @ V[:, :k].T) ** 2).sum(1).mean()


PCA_RES = {}
for name, cols in [("BILL_AMT", BILL), ("PAY_AMT", PAYAMT)]:
    idx = [FEATURES.index(c) for c in cols]
    mu, lam, V = pca_fit(X0["train"][:, idx])
    ratio = lam / lam.sum()
    k = int(np.argmax(np.cumsum(ratio) >= 0.90) + 1)   # k nhỏ nhất giữ ≥ 90% phương sai
    PCA_RES[name] = dict(idx=idx, mu=mu, V=V, ratio=ratio, cum=np.cumsum(ratio), k=k)
    print(f"3.3  [{name}] lệch so với sklearn {np.abs(lam - PCA().fit(X0['train'][:, idx]).explained_variance_).max():.1e}"
          f" | phương sai (%) {np.round(100 * ratio, 2)} | tích lũy (%) {np.round(100 * np.cumsum(ratio), 2)}")
    print(f"     k = {k}, sai số tái tạo train {recon_err(X0['train'][:, idx], mu, V, k):.3f}"
          f" | val {recon_err(X0['val'][:, idx], mu, V, k):.3f} | PC1 {V[:, 0].round(3)} | PC2 {V[:, 1].round(3)}")

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
for ax, (name, r) in zip(axes, PCA_RES.items()):
    x = np.arange(1, 7)
    ax.bar(x, 100 * r["ratio"], color=BLUE, width=0.55, label="Phương sai giải thích")
    ax.plot(x, 100 * r["cum"], color=ORANGE, marker="o", ms=5, lw=2, label="Tích lũy")
    ax.axhline(90, color=GRAY, ls="--", lw=1)
    ax.text(0.55, 91.5, "90%", color=GRAY, ha="left", va="bottom")
    ax.set_title(f"Khối {name} (chọn k = {r['k']})", color=TEXT)
    ax.set(xlabel="Thành phần chính", xticks=x, ylim=(0, 108))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Phần trăm phương sai (%)")
axes[0].yaxis.set_major_formatter(lambda v, p: vn(v))
axes[1].legend(loc="center right", frameon=False)
fig.savefig(OUT / "hinh_3_1_pca_phuong_sai.png")
plt.close(fig)


def pca_block(X):                                       # bộ (iii): thay 12 cột tiền bằng k thành phần của mỗi khối
    keep = [i for i in range(X.shape[1]) if i not in PCA_RES["BILL_AMT"]["idx"] + PCA_RES["PAY_AMT"]["idx"]]
    return np.hstack([X[:, keep]] + [(X[:, r["idx"]] - r["mu"]) @ r["V"][:, :r["k"]] for r in PCA_RES.values()])


X3 = {k: pca_block(X0[k]) for k in part}
F3 = [f for f in FEATURES if f not in BILL + PAYAMT] + [f"{n}_PC{i + 1}" for n, r in PCA_RES.items() for i in range(r["k"])]


# =========================================================== 3.4 LDA tự cài đặt trên bộ (ii)
Xa, ya = X2["train"], y_tr
m1, m0 = Xa[ya == 1].mean(0), Xa[ya == 0].mean(0)
SW = sum((Xa[ya == c] - m).T @ (Xa[ya == c] - m) for c, m in [(1, m1), (0, m0)])   # tán xạ trong lớp (3.2)
SB = np.outer(m1 - m0, m1 - m0)                                                    # tán xạ giữa lớp
p_eig = eigh(SB, SW)[1][:, -1]                          # trị riêng tổng quát S_B p = λ S_W p
p_closed = np.linalg.solve(SW, m1 - m0)                 # nghiệm đóng p* ∝ S_W⁻¹(m₁ − m₀) (2.18)
cos = abs(p_eig @ p_closed) / np.linalg.norm(p_eig) / np.linalg.norm(p_closed)
print(f"3.4  cos(trị riêng, nghiệm đóng) = {cos:.8f} | AUC kiểm định {roc_auc_score(y_va, X2['val'] @ p_closed):.4f}")


# =========================================================== 3.5 Chọn đặc trưng trên bộ (ii), chỉ dùng train
# (a) Lọc: giữ biến có IV ≥ 0,02 (biến one-hot lấy IV của biến định danh gốc)
PARENT = {"SEX_NU": "SEX", "EDU_DAI_HOC": "EDUCATION", "EDU_TRUNG_HOC": "EDUCATION", "EDU_KHAC": "EDUCATION",
          "MAR_DOC_THAN": "MARRIAGE", "MAR_KHAC": "MARRIAGE"}
IV_ALL = {f: IV_RAW.get(PARENT.get(f, f), IV_NEW.get(f)) for f in F2}
F_FILTER = [f for f in F2 if IV_ALL[f] >= 0.02]
print(f"3.5  Lọc giữ {len(F_FILTER)}/{len(F2)}, bỏ:", ", ".join(f for f in F2 if f not in F_FILTER))

# (b) Bọc – SFS: mỗi bước thêm biến làm AUC kiểm định chéo 5 phần (trên train) tăng nhiều nhất
skf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xa, ya))
def cv_auc(cols):
    return np.mean([roc_auc_score(ya[b], LogisticRegression(max_iter=1000).fit(Xa[a][:, cols], ya[a])
                                  .decision_function(Xa[b][:, cols])) for a, b in skf])


chosen, remain, path = [], list(range(len(F2))), []
while remain:
    best = max(remain, key=lambda j: cv_auc(chosen + [j]))
    chosen.append(best)
    remain.remove(best)
    path.append(cv_auc(chosen))
path = np.array(path)
k_sfs = int(np.argmax(path >= path.max() - 0.001) + 1)   # ít biến nhất mà AUC kém mức cao nhất ≤ 0,001
F_SFS = [F2[j] for j in chosen[:k_sfs]]
X4 = {k: X2[k][:, [F2.index(f) for f in F_SFS]] for k in part}
print(f"     SFS: AUC theo số biến {path.round(4)}")
print(f"     cao nhất {path.max():.4f} tại {path.argmax() + 1} biến; chọn {k_sfs} biến:", ", ".join(F_SFS))


# =========================================================== 3.6 So sánh bốn bộ đặc trưng (Bảng 3.3, Hình 3.2)
def fit_logreg(X, y, alpha=1e-3, eta=0.5, iters=1000):  # logistic + L2, GD theo lô tự viết (2.3)
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= eta * (X.T @ (p - y) / len(y) + alpha * w)
        b -= eta * (p - y).mean()
    return w, b


def mlp(seed, early=True):                              # MLP 32 nút ReLU của sklearn (Chương 5 mới tự cài)
    return MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, early_stopping=early,
                         max_iter=300 if early else 150, random_state=seed)


rs = np.random.RandomState(SEED)
i1, i0 = np.where(y_tr == 1)[0], np.where(y_tr == 0)[0]
subs = [np.concatenate([rs.choice(i1, int(0.8 * len(i1)), replace=False),   # 5 mẫu con phân tầng 80% train
                        rs.choice(i0, int(0.8 * len(i0)), replace=False)]) for _ in range(5)]
print("3.6  Bộ | số biến | AUC logistic | AUC MLP (trung bình ± độ lệch chuẩn, 5 lần)")
for name, X in {"(i) Gốc": X0, "(ii) Gốc + mới": X2, "(iii) PCA": X3, "(iv) Sau chọn": X4}.items():
    a_lr = [roc_auc_score(y_va, X["val"] @ w + b) for w, b in (fit_logreg(X["train"][s], y_tr[s]) for s in subs)]
    a_mlp = [roc_auc_score(y_va, mlp(SEED + r).fit(X["train"][s], y_tr[s]).predict_proba(X["val"])[:, 1])
             for r, s in enumerate(subs)]
    print(f"     {name:15} {X['train'].shape[1]:2} | {np.mean(a_lr):.4f} ± {np.std(a_lr):.4f}"
          f" | {np.mean(a_mlp):.4f} ± {np.std(a_mlp):.4f}")

# Đường cong học trên bộ (ii): MLP không dừng sớm để thấy khoảng cách train – kiểm định; trung bình 3 lần
sizes = [500, 1000, 2000, 5000, 10000, len(y_tr)]
LC = []                                                 # mỗi dòng: AUC logistic train, val, MLP train, val
for n in sizes:
    acc = np.zeros(4)
    reps = 3 if n < len(y_tr) else 1
    for r in range(reps):
        sub = rs.choice(len(y_tr), n, replace=False) if n < len(y_tr) else np.arange(len(y_tr))
        Xs, ys = X2["train"][sub], y_tr[sub]
        w, b = fit_logreg(Xs, ys)
        m = mlp(SEED + r, early=False).fit(Xs, ys)
        acc += [roc_auc_score(ys, Xs @ w + b), roc_auc_score(y_va, X2["val"] @ w + b),
                roc_auc_score(ys, m.predict_proba(Xs)[:, 1]), roc_auc_score(y_va, m.predict_proba(X2["val"])[:, 1])]
    LC.append(acc / reps)
LC = np.array(LC)
print("     Đường cong học – số mẫu | logistic train / val | MLP train / val")
for n, a in zip(sizes, LC):
    print(f"     {n:5} | {a[0]:.4f} / {a[1]:.4f} | {a[2]:.4f} / {a[3]:.4f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.7))
k = np.arange(1, len(path) + 1)
a1.plot(k, path, color=BLUE, lw=2)
a1.scatter([k_sfs], [path[k_sfs - 1]], color=ORANGE, s=40, zorder=3)
a1.annotate(f"chọn {k_sfs} đặc trưng", (k_sfs, path[k_sfs - 1]), xytext=(8, -16), textcoords="offset points", color=TEXT)
a1.set(xlabel="Số đặc trưng (SFS)", ylabel="AUC kiểm định chéo")
a1.set_title("(a) AUC theo số đặc trưng", color=TEXT)
a1.yaxis.set_major_formatter(lambda v, p: vn(v, 3))
for j, col, lab in [(0, BLUE, "Logistic"), (2, ORANGE, "MLP")]:
    a2.plot(sizes, LC[:, j + 1], color=col, lw=2, marker="o", ms=4, label=lab + " – kiểm định")
    a2.plot(sizes, LC[:, j], color=col, lw=1.5, ls="--", label=lab + " – huấn luyện")
a2.set_xscale("log")
a2.set_xticks(sizes, [vn(v) for v in sizes], fontsize=9)
a2.minorticks_off()
a2.set(xlabel="Số mẫu huấn luyện (thang log)", ylabel="AUC")
a2.set_title("(b) Đường cong học, bộ gốc + mới", color=TEXT)
a2.yaxis.set_major_formatter(lambda v, p: vn(v, 2))
a2.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
fig.tight_layout(w_pad=2.5)
fig.savefig(OUT / "hinh_3_3_sfs_duong_cong_hoc.png")
plt.close(fig)

# ---- Lưu cho các chương sau
np.savez(DATA / "features.npz", y_train=y_tr, y_val=y_va, y_test=part["test"]["DEFAULT"].to_numpy(),
         **{f"{tag}_{k}": X[k] for tag, X in [("goc", X0), ("goc_moi", X2), ("pca", X3), ("chon", X4)] for k in part},
         f_goc=np.array(FEATURES), f_goc_moi=np.array(F2), f_pca=np.array(F3), f_chon=np.array(F_SFS))
(DATA / "features_params.json").write_text(json.dumps(
    {"new_features": nparams, "pca_k": {n: r["k"] for n, r in PCA_RES.items()}, "filter_iv": F_FILTER, "sfs": F_SFS},
    ensure_ascii=False, indent=1), encoding="utf-8")
