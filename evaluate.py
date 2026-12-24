"""Chương 6 – Đánh giá trên tập kiểm tra (dùng một lần) và R1–R4. Chạy sau features.py, linear_models.py, mlp.py:
    python evaluate.py   (1–2 phút). Mọi ngưỡng chọn trên tập kiểm định."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve

from preprocess import BILL, PAYST, SEED

HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "hinh"
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": "#444444", "ytick.color": "#444444",
    "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, GRAY, TEXT = "#257de0", "#f47230", "#1f9d6b", "#8a8a8a", "#191919"
C_FN, C_FP = 5.0, 1.0                                   # R3: bỏ sót tốn 5, can thiệp nhầm tốn 1
TAU_STAR = C_FP / (C_FP + C_FN)                         # τ* = 1/6 (6.5)
vn = lambda x, nd=0: f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")
sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def train_logreg(X, y, alpha=1e-3, eta=0.5, iters=3000, beta=0.9):   # GD momentum theo lô, như Chương 4
    w, b, vw, vb = np.zeros(X.shape[1]), 0.0, np.zeros(X.shape[1]), 0.0
    for _ in range(iters):
        p = sigmoid(X @ w + b)
        vw, vb = beta * vw + eta * (X.T @ (p - y) / len(y) + alpha * w), beta * vb + eta * np.mean(p - y)
        w, b = w - vw, b - vb
    return w, b


def auc(y, s):                                          # AUC theo hạng (Mann–Whitney)
    r, n1 = rankdata(s), y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def ks(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return np.max(tpr - fpr)


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


brier = lambda y, p: np.mean((p - y) ** 2)


def cost(y, p, tau):                                    # chi phí trung bình mỗi khách tại ngưỡng τ
    flag = p >= tau
    return (C_FN * ((~flag) & (y == 1)).sum() + C_FP * (flag & (y == 0)).sum()) / len(y)


def flag_miss(y, p, t):                                 # tỉ lệ bị can thiệp, tỉ lệ vỡ nợ bị bỏ sót
    f = p >= t
    return f.mean(), ((~f) & (y == 1)).sum() / y.sum()


# =========================================================== Dữ liệu và các mô hình đã chốt
F = np.load(DATA / "features.npz", allow_pickle=True)
NAMES = list(F["f_goc_moi"])
SPLITS = ["train", "val", "test"]
X, X1 = {k: F["goc_moi_" + k] for k in SPLITS}, {k: F["goc_" + k] for k in SPLITS}
y = {k: F["y_" + k].astype(float) for k in SPLITS}
ytr, yt = y["train"], y["test"]
raw = pd.read_csv(DATA / "credit_default.csv").set_index("ID")
ids = np.load(DATA / "split_ids.npz")
part = {k: raw.loc[ids[k]].reset_index() for k in SPLITS}
L = np.load(DATA / "linear_models.npz", allow_pickle=True)
w_lr, b_lr, w_pk = L["w_lr"], float(L["b_lr"]), L["w_pocket"]
M = np.load(DATA / "mlp_best.npz")
MW, MB = [M[f"W{l}"] for l in range(len(M["sizes"]) - 1)], [M[f"b{l}"] for l in range(len(M["sizes"]) - 1)]


def mlp_forward(Xm):                                    # trả về logit z⁽ᴸ⁾ và các Z của tầng ẩn
    A, Zs = Xm, []
    for l, (W, b) in enumerate(zip(MW, MB)):
        Z = A @ W.T + b
        Zs.append(Z)
        A = np.maximum(Z, 0) if l < len(MW) - 1 else Z
    return A[:, 0], Zs


def mlp_grad_input(Xm):                                 # ∂z⁽ᴸ⁾/∂x: lan truyền ngược tới đầu vào (ReLU)
    _, Zs = mlp_forward(Xm)
    delta = np.ones((len(Xm), 1))
    for l in range(len(MW) - 1, -1, -1):
        delta = delta @ MW[l]
        if l > 0:
            delta = delta * (Zs[l - 1] > 0)
    return delta


# =========================================================== 6.2 Thẻ điểm (R1)
dfw = {}
for k in part:                                          # 4 đặc trưng mới dùng trong thẻ điểm (như features.py, mục 3.2)
    d, bill, st = part[k], part[k][BILL].to_numpy(float), part[k][PAYST].to_numpy(float)
    lim, t = d["LIMIT_BAL"].to_numpy(float), np.arange(6) - 2.5
    d = d.assign(UTIL_MEAN6=bill.mean(1) / lim, N_LATE=(st >= 1).sum(1), MAX_LATE=np.clip(st.max(1), 0, None),
                 BILL_SLOPE=(bill[:, ::-1] * t).sum(1) / (t ** 2).sum() / lim)
    dfw[k] = d.assign(EDUCATION=d["EDUCATION"].replace({0: 4, 5: 4, 6: 4}), **{c: d[c].clip(upper=3) for c in PAYST + ["MAX_LATE"]})

# cat: mỗi giá trị một nhóm; ord: chia phân vị rồi gộp nhóm kề nhau đến khi WoE đơn điệu; u: cho phép dạng chữ U (AGE)
SC_VARS = [("PAY_0", "cat"), ("N_LATE", "ord"), ("MAX_LATE", "ord"), ("LIMIT_BAL", "ord"), ("PAY_AMT1", "ord"),
           ("PAY_AMT2", "ord"), ("UTIL_MEAN6", "ord"), ("BILL_SLOPE", "ord"), ("EDUCATION", "cat"), ("AGE", "u")]
NBIN = 8


def bin_stats(key, yy, nb):                             # WoE (2.16) của từng nhóm
    g = np.array([max(((key == v) & (yy == 0)).sum(), 0.5) for v in range(nb)]) / (yy == 0).sum()
    b = np.array([max(((key == v) & (yy == 1)).sum(), 0.5) for v in range(nb)]) / (yy == 1).sum()
    return np.log(g / b), g, b


def fit_bins(x, yy, kind):
    vals = np.unique(x)
    if kind == "cat":
        return {"kind": kind, "cats": vals.tolist()}
    edges = vals[1:].astype(float) if len(vals) <= NBIN else \
        np.unique(np.quantile(x, np.linspace(0, 1, (6 if kind == "u" else NBIN) + 1)))[1:-1]
    if kind == "ord":
        sign = np.sign(np.corrcoef(x, yy)[0, 1])        # rủi ro tăng (+) hay giảm (−) theo x
        while len(edges) > 0:
            woe = bin_stats(np.searchsorted(edges, x, side="right"), yy, len(edges) + 1)[0]
            bad = np.where(np.diff(woe) * sign > 0)[0]  # WoE phải giảm khi rủi ro tăng
            if len(bad) == 0:
                break
            edges = np.delete(edges, bad[0])
    return {"kind": kind, "edges": np.asarray(edges, float).tolist()}


def bin_key(x, p):
    if p["kind"] == "cat":
        return np.searchsorted(np.array(p["cats"]), x).clip(0, len(p["cats"]) - 1)
    return np.searchsorted(np.array(p["edges"]), x, side="right")


SC = {}
for c, kind in SC_VARS:
    xtr = dfw["train"][c].to_numpy(float)
    SC[c] = p = fit_bins(xtr, ytr, kind)
    woe, g, b = bin_stats(bin_key(xtr, p), ytr, len(p["cats"]) if kind == "cat" else len(p["edges"]) + 1)
    p.update(woe=woe, iv=((g - b) * woe).sum())

table = lambda k, key: np.column_stack([SC[c][key][bin_key(dfw[k][c].to_numpy(float), SC[c])] for c, _ in SC_VARS])
Wm = {k: table(k, "woe") for k in part}
w_sc, b_sc = train_logreg(Wm["train"], ytr)             # logistic trên WoE bằng GD tự viết
FACTOR, K = 20 / np.log(2), len(SC_VARS)                # (6.1): PDO = 20
OFFSET = 600 - FACTOR * np.log(50)                      # 600 điểm tại odds 50:1
for j, (c, _) in enumerate(SC_VARS):
    SC[c]["points"] = -FACTOR * w_sc[j] * SC[c]["woe"] + (OFFSET - FACTOR * b_sc) / K   # điểm thành phần (6.3)
    SC[c]["pts_round"] = np.round(SC[c]["points"])

print(f"6.2 Factor = {FACTOR:.3f}, Offset = {OFFSET:.2f}, b = {b_sc:.4f}")
for j, (c, _) in enumerate(SC_VARS):                    # Bảng 6.2
    p = SC[c]
    fmt = lambda v: vn(v, 0) if float(v).is_integer() or abs(v) >= 100 else vn(v, 3)
    groups = [fmt(v) for v in p["cats"]] if p["kind"] == "cat" else ["< " + fmt(p["edges"][0])] + [f"≥ {fmt(e)}" for e in p["edges"]]
    print(f"    {c:10} IV {p['iv']:.3f} | hệ số {w_sc[j]:+.3f} | "
          + " ; ".join(f"{gname}: {w:+.2f} → {pt:.0f}" for gname, w, pt in zip(groups, p["woe"], p["points"])))
parts_te, z_te = table("test", "points"), Wm["test"] @ w_sc + b_sc
score_te, score_model = parts_te.sum(1), OFFSET - FACTOR * z_te          # Score = Offset + Factor·ln(odds tốt/xấu)
print(f"    max|tổng điểm thành phần − điểm từ mô hình| = {np.abs(score_te - score_model).max():.1e}")
order, pts_round = np.argsort(score_te), table("test", "pts_round")
for q in [0.05, 0.50, 0.95]:                            # Bảng 6.3: 3 khách ở phân vị 5%, 50%, 95% của điểm
    i = order[int(q * (len(order) - 1))]
    print(f"    ID {part['test']['ID'][i]}: " + "; ".join(
        f"{vn(dfw['test'][c][i], 3 if c in ('UTIL_MEAN6', 'BILL_SLOPE') else 0)} → {pts_round[i, j]:.0f}" for j, (c, _) in enumerate(SC_VARS))
        + f" | tổng {pts_round[i].sum():.0f} | điểm mô hình {score_model[i]:.2f} | PD {sigmoid(z_te[i]):.3f}")

# =========================================================== 6.1 Bảng tổng hợp trên tập kiểm tra (Bảng 6.1)
w1, b1 = train_logreg(X1["train"], ytr)                 # mô hình cơ sở: logistic trên 26 biến gốc
p_mlp = sigmoid(mlp_forward(X["test"])[0])
PRED = {"Đoán lớp đông nhất": np.full(len(yt), ytr.mean()), "Logistic (i)": sigmoid(X1["test"] @ w1 + b1),
        "Pocket (ii)": np.hstack([X["test"], np.ones((len(yt), 1))]) @ w_pk, "Logistic (ii)": sigmoid(X["test"] @ w_lr + b_lr),
        "Thẻ điểm WoE": sigmoid(z_te), "MLP 32–16": p_mlp}
rng = np.random.RandomState(SEED)
BOOT = [rng.randint(0, len(yt), len(yt)) for _ in range(1000)]          # 1.000 mẫu bootstrap của tập kiểm tra
AUCB = {}
for k, s in PRED.items():
    a = auc(yt, s)
    AUCB[k] = np.full(1000, 0.5) if k == "Đoán lớp đông nhất" else np.array([auc(yt[i], s[i]) for i in BOOT])
    lo, hi = np.percentile(AUCB[k], [2.5, 97.5])
    prob = "—" if k == "Pocket (ii)" else f"{logloss(yt, s):.4f} | Brier {brier(yt, s):.4f}"   # Pocket không cho xác suất
    print(f"6.1 {k:18} AUC {a:.4f} [{lo:.4f}; {hi:.4f}] | Gini {2 * a - 1:.4f} | KS {ks(yt, s) if a > 0.5 else 0:.4f} | log-loss {prob}")
for a_, b_ in [("Logistic (ii)", "Logistic (i)"), ("MLP 32–16", "Logistic (ii)"), ("MLP 32–16", "Thẻ điểm WoE")]:
    lo, hi = np.percentile(AUCB[a_] - AUCB[b_], [2.5, 97.5])            # bootstrap ghép cặp: cùng mẫu cho hai mô hình
    print(f"    {a_} − {b_}: {auc(yt, PRED[a_]) - auc(yt, PRED[b_]):+.4f} [{lo:+.4f}; {hi:+.4f}]")

# =========================================================== 6.3 Độ chính xác của PD – SSM (R2, Bảng 6.4, Hình 6.1)
CAL = [("Logistic (ii)", BLUE), ("Thẻ điểm WoE", GREEN), ("MLP 32–16", ORANGE)]


def ssm(yy, p, n=50):                                   # (6.4): PD "thực" = trung bình nhãn của 2n + 1 khách lân cận
    o = np.argsort(p)
    P = np.convolve(yy[o], np.ones(2 * n + 1) / (2 * n + 1), mode="valid")
    x = p[o][n:len(p) - n]
    B, A = np.polyfit(x, P, 1)
    return x, P, A, B, 1 - ((P - (A + B * x)) ** 2).sum() / ((P - P.mean()) ** 2).sum()


SSM, REL = {}, {}
for k, _ in CAL:
    p = PRED[k]
    SSM[k] = ssm(yt, p)
    print(f"6.3 {k:14} R² = {SSM[k][4]:.4f} | A = {SSM[k][2]:+.4f} | B = {SSM[k][3]:.4f} | Brier = {brier(yt, p):.4f}")
    key = np.clip(np.searchsorted(np.quantile(p, np.linspace(0, 1, 11))[1:-1], p, side="right"), 0, 9)
    REL[k] = (np.array([p[key == i].mean() for i in range(10)]), np.array([yt[key == i].mean() for i in range(10)]))  # 10 nhóm

fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.8))
for ax, (k, col), title in zip(axes, [CAL[0], CAL[2]], ["(a) Logistic (ii)", "(b) MLP"]):
    x, P, A, B, r2 = SSM[k]
    ax.scatter(x, P, s=2, color=col, alpha=0.35, linewidths=0)
    ax.plot([0, 1], A + B * np.array([0, 1]), color=TEXT, lw=1.2)
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
    ax.text(0.04, 0.93, f"R² = {vn(r2, 3)}\nA = {vn(A, 3)}, B = {vn(B, 3)}", transform=ax.transAxes, fontsize=9, va="top", color=TEXT)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="PD dự báo")
    ax.set_title(title, color=TEXT)
axes[0].set_ylabel("PD “thực” ước lượng")
for (k, col), lab in zip(CAL, ["Logistic (ii)", "Thẻ điểm", "MLP"]):
    axes[2].plot(*REL[k], marker="o", ms=4, lw=1.5, color=col, label=lab)
axes[2].plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
axes[2].set(xlim=(0, 0.9), ylim=(0, 0.9), xlabel="PD dự báo trung bình", ylabel="Tỉ lệ vỡ nợ thực tế")
axes[2].set_title("(c) Biểu đồ độ tin cậy", color=TEXT)
axes[2].legend(frameon=False, fontsize=9, loc="upper left")
for a in axes:
    a.xaxis.set_major_formatter(lambda v, p: vn(v, 1))
    a.yaxis.set_major_formatter(lambda v, p: vn(v, 1))
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT / "hinh_6_1_ssm_hieu_chinh.png")
plt.close(fig)

# =========================================================== 6.4 Chính sách can thiệp theo chi phí (R3, Bảng 6.5, Hình 6.2)
VAL = {"Logistic (ii)": sigmoid(X["val"] @ w_lr + b_lr), "Thẻ điểm WoE": sigmoid(Wm["val"] @ w_sc + b_sc),
       "MLP 32–16": sigmoid(mlp_forward(X["val"])[0])}
grid = np.round(np.arange(0.02, 0.81, 0.005), 3)
print(f"6.4 không can thiệp ai {C_FN * yt.mean():.3f} | can thiệp tất cả {C_FP * (1 - yt.mean()):.3f} (đơn vị/khách)")
TAU = {}
for k, _ in CAL:
    TAU[k] = grid[np.argmin([cost(y["val"], VAL[k], t) for t in grid])]  # ngưỡng thực nghiệm τᵥ: chọn trên tập kiểm định
    for t, nm in [(TAU_STAR, "τ* = 0,167"), (TAU[k], f"τᵥ = {TAU[k]:.3f}")]:
        f, m = flag_miss(yt, PRED[k], t)
        print(f"    {k:14} {nm:12} chi phí {cost(yt, PRED[k], t):.4f} | bị can thiệp {f:.2%} | vỡ nợ bị bỏ sót {m:.2%}")

fig, ax = plt.subplots(figsize=(5.6, 3.3))
for (k, col), lab in zip(CAL, ["Logistic (ii)", "Thẻ điểm", "MLP"]):
    fm = np.array([flag_miss(yt, PRED[k], t) for t in np.quantile(PRED[k], np.linspace(0, 1, 400))])
    ax.plot(100 * fm[:, 0], 100 * fm[:, 1], color=col, lw=1.8, label=lab)
for t, mk, nm in [(TAU_STAR, "o", "τ* = 1/6"), (TAU["MLP 32–16"], "s", "τ kiểm định")]:
    f, m = flag_miss(yt, p_mlp, t)
    ax.plot(100 * f, 100 * m, mk, color=TEXT, ms=6, label="MLP tại " + nm)
ax.set(xlabel="Tỉ lệ khách hàng bị can thiệp (%)", ylabel="Tỉ lệ vỡ nợ bị bỏ sót (%)", xlim=(0, 100), ylim=(0, 100))
ax.legend(frameon=False, fontsize=9)
fig.savefig(OUT / "hinh_6_2_duong_chien_luoc.png")
plt.close(fig)

# =========================================================== 6.5 Giải thích và công bằng (R4)
# (a) 5 khách điểm thấp nhất: lý do từ thẻ điểm (điểm bị mất so với điểm cao nhất của biến) và từ MLP (gradient × đầu vào)
maxpts = np.array([SC[c]["points"].max() for c, _ in SC_VARS])
gx = mlp_grad_input(X["test"]) * X["test"]             # đóng góp vào logit, so với khách trung bình (x = 0 sau z-score)
for i in order[:5]:
    lost = maxpts - parts_te[i]
    print(f"6.5 ID {part['test']['ID'][i]} | điểm {score_te[i]:.0f}; PD MLP {p_mlp[i]:.3f}; thực tế {yt[i]:.0f} | thẻ điểm: "
          + "; ".join(f"{SC_VARS[j][0]} {lost[j]:.0f}" for j in np.argsort(-lost)[:3]) + " | MLP: "
          + "; ".join(f"{NAMES[j]} {gx[i, j]:.2f}" for j in np.argsort(-gx[i])[:3]))
# (b) logistic (ii) có và không có thuộc tính nhạy cảm, ngưỡng τ* (Bảng 6.7)
keep = [j for j, n in enumerate(NAMES) if n not in ["AGE", "SEX_NU", "MAR_DOC_THAN", "MAR_KHAC"]]
w_ns, b_ns = train_logreg(X["train"][:, keep], ytr)
FAIR = {"có": PRED["Logistic (ii)"], "không": sigmoid(X["test"][:, keep] @ w_ns + b_ns)}
sex = part["test"]["SEX"].to_numpy()
print(f"    tỉ lệ vỡ nợ thực tế: nam {yt[sex == 1].mean():.2%} | nữ {yt[sex == 2].mean():.2%}")
for k, p in FAIR.items():
    fm = [flag_miss(yt[sex == g], p[sex == g], TAU_STAR) for g in (1, 2)]
    print(f"    {k} SEX, MARRIAGE, AGE: AUC {auc(yt, p):.4f} | gắn cờ nam/nữ {fm[0][0]:.2%} / {fm[1][0]:.2%}"
          f" | bỏ sót nam/nữ {fm[0][1]:.2%} / {fm[1][1]:.2%}")
dlt = np.array([auc(yt[i], FAIR["có"][i]) - auc(yt[i], FAIR["không"][i]) for i in BOOT])
print(f"    chênh AUC (có − không): {dlt.mean():+.4f} [{np.percentile(dlt, 2.5):+.4f}; {np.percentile(dlt, 97.5):+.4f}]")

# =========================================================== 6.6 Phân tích lỗi của MLP tại τᵥ (Bảng 6.8)
flag = p_mlp >= TAU["MLP 32–16"]
FN, FP = np.where((~flag) & (yt == 1))[0], np.where(flag & (yt == 0))[0]
d = dfw["test"]
print(f"6.6 FN {len(FN)} | FP {len(FP)}")
for nm, sel in [("FN", FN[np.argsort(p_mlp[FN])[:5]]), ("FP", FP[np.argsort(-p_mlp[FP])[:5]])]:   # 5 FN PD thấp nhất, 5 FP PD cao nhất
    for i in sel:
        print(f"    {d['ID'][i]} {nm} PD {p_mlp[i]:.3f} | " + " ".join(
            f"{c}={vn(d[c][i], 2 if c == 'UTIL_MEAN6' else 0)}" for c in ["PAY_0", "N_LATE", "UTIL_MEAN6", "LIMIT_BAL", "PAY_AMT1"]))
dn, p0 = d["N_LATE"].to_numpy(), d["PAY_0"].to_numpy()
print(f"    FN chưa từng chậm (N_LATE = 0): {(dn[FN] == 0).mean():.1%} | trong mọi khách vỡ nợ: {(dn[yt == 1] == 0).mean():.1%}")
print(f"    FP đang chậm từ 2 tháng: {(p0[FP] >= 2).mean():.1%} (tỉ lệ vỡ nợ thực của nhóm {yt[p0 >= 2].mean():.1%})"
      f" | đang chậm 1 tháng hoặc từng chậm: {((p0[FP] < 2) & (dn[FP] >= 1)).mean():.1%} | chưa từng chậm: {(dn[FP] == 0).mean():.1%}")

# =========================================================== 6.7 Giám sát: PSI của điểm thẻ (tập huấn luyện làm mốc)
s_tr = table("train", "points").sum(1)
q = np.quantile(s_tr, np.linspace(0, 1, 11))[1:-1]                      # 10 nhóm điểm theo tập huấn luyện
e, a = [np.clip(np.bincount(np.searchsorted(q, s, side="right"), minlength=10) / len(s), 1e-6, None) for s in (s_tr, score_te)]
print(f"6.7 PSI kiểm tra so với huấn luyện: {((a - e) * np.log(a / e)).sum():.4f}")
