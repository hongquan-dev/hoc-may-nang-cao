"""Chương 4 – Hồi quy logistic huấn luyện bằng GD, perceptron (PLA, Pocket). Chạy sau features.py:
    python linear_models.py   (5–8 phút, lâu nhất là PLA/Pocket). Chỉ dùng tập huấn luyện và kiểm định."""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from preprocess import BILL, PAYAMT, PAYST, FEATURES, SEED, clean

warnings.filterwarnings("ignore")                       # bỏ cảnh báo hội tụ của sklearn
HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "hinh"
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": "#444444", "ytick.color": "#444444",
    "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, PURPLE, GRAY, TEXT = "#257de0", "#f47230", "#1f9d6b", "#8a5cd1", "#8a8a8a", "#191919"


def vn(x, nd=0):                                        # số kiểu Việt Nam trên hình: 1.234,5
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


# ---- Dữ liệu: bộ (ii) gốc + mới của Chương 3
F = np.load(DATA / "features.npz", allow_pickle=True)
X_tr, X_va = F["goc_moi_train"], F["goc_moi_val"]
y_tr, y_va = F["y_train"].astype(float), F["y_val"].astype(float)
N, D = X_tr.shape
ALPHA = 1e-3                                            # hệ số L2 dùng cho cả chương


# =========================================================== Hồi quy logistic + L2: công thức (2.1)–(2.3)
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def loss(X, y, w, b, alpha=ALPHA):                      # BCE + L2 (2.2)
    p = np.clip(sigmoid(X @ w + b), 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + alpha / 2 * w @ w


def grad(X, y, w, b, alpha=ALPHA):                      # gradient (2.3)
    p = sigmoid(X @ w + b)
    return X.T @ (p - y) / len(y) + alpha * w, np.mean(p - y)


def train_gd(X, y, eta, epochs, batch=None, method="gd", beta=0.9, seed=SEED, log_every="epoch"):
    """batch=None: GD theo lô, 1: SGD, m: mini-batch; method: gd | momentum | nesterov | adam.
    Trả về w, b và mất mát trên toàn tập huấn luyện sau mỗi epoch (hoặc mỗi lần cập nhật)."""
    rng = np.random.RandomState(seed)
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    vw, vb, mw, mb, sw, sb, k = np.zeros(d), 0.0, np.zeros(d), 0.0, np.zeros(d), 0.0, 0
    hist, bs = [loss(X, y, w, b)], n if batch is None else batch
    for _ in range(epochs):
        idx = rng.permutation(n) if bs < n else np.arange(n)
        for s in range(0, n, bs):
            j, k = idx[s:s + bs], k + 1
            ahead = (beta * vw, beta * vb) if method == "nesterov" else (0, 0)   # Nesterov: gradient ở điểm nhìn trước
            gw, gb = grad(X[j], y[j], w - ahead[0], b - ahead[1])
            if method == "gd":                                                  # (2.4)
                w, b = w - eta * gw, b - eta * gb
            elif method in ("momentum", "nesterov"):                            # (2.5)
                vw, vb = beta * vw + eta * gw, beta * vb + eta * gb
                w, b = w - vw, b - vb
            else:                                                               # Adam
                mw, mb = 0.9 * mw + 0.1 * gw, 0.9 * mb + 0.1 * gb
                sw, sb = 0.999 * sw + 0.001 * gw ** 2, 0.999 * sb + 0.001 * gb ** 2
                c1, c2 = 1 - 0.9 ** k, 1 - 0.999 ** k
                w = w - eta * (mw / c1) / (np.sqrt(sw / c2) + 1e-8)
                b = b - eta * (mb / c1) / (np.sqrt(sb / c2) + 1e-8)
            if log_every == "update":
                hist.append(loss(X, y, w, b))
        if log_every == "epoch":
            hist.append(loss(X, y, w, b))
    return w, b, np.array(hist)


auc = lambda X, y, w, b: roc_auc_score(y, X @ w + b)

# Nghiệm tham chiếu J* (sklearn, cùng L2 khi C = 1/(αN)) để đo khoảng cách J − J*
ref = LogisticRegression(C=1 / (ALPHA * N), tol=1e-12, max_iter=20000).fit(X_tr, y_tr)
w_ref, b_ref = ref.coef_[0], ref.intercept_[0]
J_STAR = loss(X_tr, y_tr, w_ref, b_ref)
print(f"J* = {J_STAR:.4f}")

# =========================================================== 4.1.1 GD theo lô, SGD, mini-batch (Bảng 4.1, Hình 4.1)
VARIANTS = [("GD theo lô", None, 0.5), ("SGD", 1, 0.01), ("Mini-batch (m = 64)", 64, 0.1)]
H1 = {}
for name, bs, eta in VARIANTS:
    w, b, H1[name] = train_gd(X_tr, y_tr, eta, 30, batch=bs)
    h = H1[name]
    print(f"4.1.1 {name:20} η = {eta:<5} | {30 * (1 if bs is None else int(np.ceil(N / bs))):6} lần cập nhật"
          f" | J epoch 1: {h[1]:.4f}, epoch 30: {h[-1]:.4f}"
          f" | AUC kiểm định {auc(X_va, y_va, w, b):.4f}")

fig, ax = plt.subplots(figsize=(6.0, 3.0))
for (name, _, eta), col in zip(VARIANTS, [BLUE, ORANGE, GREEN]):
    ax.plot(range(31), H1[name], color=col, lw=2, label=f"{name}, η = {vn(eta, 2 if eta < 0.1 else 1)}")
ax.axhline(J_STAR, color=GRAY, ls="--", lw=1)
ax.text(30, J_STAR - 0.007, f"J* = {vn(J_STAR, 4)}", color=GRAY, ha="right", va="top")
ax.set(xlabel="Epoch", ylabel="Mất mát J trên tập huấn luyện", ylim=(J_STAR - 0.02, 0.70))
ax.yaxis.set_major_formatter(lambda v, p: vn(v, 2))
ax.legend(frameon=False)
save(fig, "hinh_4_1_gd_sgd_minibatch")

# =========================================================== 4.1.2 Momentum, Nesterov, Adam (Bảng 4.2, Hình 4.2)
OPT = [("GD thường", "gd", 0.1), ("Momentum (β = 0,9)", "momentum", 0.1),
       ("Nesterov (β = 0,9)", "nesterov", 0.1), ("Adam", "adam", 0.01)]
H2 = {name: train_gd(X_tr, y_tr, eta, 1000, method=m)[2] for name, m, eta in OPT}
for name, gap in ((n, h - J_STAR) for n, h in H2.items()):
    hit = [str(np.argmax(gap <= tol)) if (gap <= tol).any() else "chưa đạt" for tol in (1e-2, 1e-3, 1e-4)]
    print(f"4.1.2 {name:20} số cập nhật để J − J* ≤ 1e-2, 1e-3, 1e-4: {' / '.join(hit)}")

fig, ax = plt.subplots(figsize=(6.0, 3.0))
for (name, _, eta), col in zip(OPT, [BLUE, ORANGE, GREEN, PURPLE]):
    ax.plot(np.maximum(H2[name] - J_STAR, 1e-8), color=col, lw=2, label=f"{name}, η = {vn(eta, 2)}")
ax.set_yscale("log")
ax.set(xlabel="Số lần cập nhật", ylabel="J − J* (thang log)")
ax.legend(frameon=False)
save(fig, "hinh_4_2_momentum")


# =========================================================== 4.1.3 Tốc độ học và chuẩn hóa (Bảng 4.3, Hình 4.3)
def lam_max(X):                                         # λmax của Hessian tại w = 0: H = ¼ X̃ᵀX̃ / N (+ αI)
    Xt = np.hstack([X, np.ones((len(X), 1))])
    H = 0.25 * Xt.T @ Xt / len(X)
    H[:-1, :-1] += ALPHA * np.eye(X.shape[1])
    return np.linalg.eigvalsh(H).max()


print(f"4.1.3 λmax = {lam_max(X_tr):.2f}, ngưỡng ổn định 2/λmax = {2 / lam_max(X_tr):.2f}")
ETAS = [0.001, 0.01, 0.1, 1, 10]
H3 = {eta: train_gd(X_tr, y_tr, eta, 200)[2] for eta in ETAS}
for eta, h in H3.items():
    print(f"      η = {eta:<6} J sau 10, 50, 200 lần: {h[10]:.4f} {h[50]:.4f} {h[-1]:.4f}")

# Dữ liệu thô (chưa kẹp, log, chuẩn hóa) so với z-score – cùng 26 đặc trưng gốc
raw = pd.read_csv(DATA / "credit_default.csv").set_index("ID")
ids = np.load(DATA / "split_ids.npz")
part = {k: raw.loc[ids[k]].reset_index() for k in ["train", "val"]}
R_tr, Z_tr = clean(part["train"])[FEATURES].to_numpy(float), F["goc_train"]
kappa = lambda X: np.linalg.cond(np.hstack([X, np.ones((N, 1))])) ** 2           # κ của X̃ᵀX̃
h_raw = train_gd(R_tr, y_tr, 1 / lam_max(R_tr), 200)[2]
h_z = train_gd(Z_tr, y_tr, 1 / lam_max(Z_tr), 200)[2]
print(f"      κ: thô {kappa(R_tr):.1e} | z-score {kappa(Z_tr):.0f}; cùng η = 1/λmax, J sau 200 lần:"
      f" thô {h_raw[-1]:.4f} (η = {1 / lam_max(R_tr):.1e}) | z-score {h_z[-1]:.4f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.5))
for eta, col in zip(ETAS, [GRAY, BLUE, GREEN, ORANGE, PURPLE]):
    a1.plot(H3[eta], color=col, lw=1.8, label="η = " + vn(eta, 3).rstrip("0").rstrip(","))
a1.set_xlabel("Số lần cập nhật")
a1.set_title("(a) Năm tốc độ học, dữ liệu z-score", color=TEXT)
a1.set_yscale("log")
a1.set_ylim(0.40, 12)
a1.set_yticks([0.5, 1, 2, 5, 10])
a1.minorticks_off()
a1.yaxis.set_major_formatter(lambda v, p: vn(v, 1) if v < 1 else vn(v))
a1.set_ylabel("Mất mát J (thang log)")
a1.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
a2.plot(h_raw, color=ORANGE, lw=2, label="Dữ liệu thô")
a2.plot(h_z, color=BLUE, lw=2, label="Dữ liệu z-score")
a2.set_xlabel("Số lần cập nhật")
a2.set_title("(b) Cùng η = 1/λmax", color=TEXT)
a2.yaxis.set_major_formatter(lambda v, p: vn(v, 2))
a2.legend(frameon=False)
fig.tight_layout(w_pad=2.5)
save(fig, "hinh_4_3_toc_do_hoc")

# =========================================================== 4.1.4 Kiểm tra tính đúng
# (a) Kiểm tra gradient bằng sai phân trung tâm (2.14) trên 50 mẫu, tại w ngẫu nhiên
rng = np.random.RandomState(SEED)
sub = rng.choice(N, 50, replace=False)
Xs, ys, w0, b0, eps = X_tr[sub], y_tr[sub], rng.randn(D) * 0.1, 0.1, 1e-6
ga = np.append(*grad(Xs, ys, w0, b0))
gn = np.array([(loss(Xs, ys, w0 + e[:-1], b0 + e[-1]) - loss(Xs, ys, w0 - e[:-1], b0 - e[-1])) / (2 * eps)
               for e in np.eye(D + 1) * eps])
print(f"4.1.4 Kiểm tra gradient: sai số tương đối {np.linalg.norm(ga - gn) / (np.linalg.norm(ga) + np.linalg.norm(gn)):.1e}")
# (b) So với sklearn: mô hình logistic chính = GD momentum 3.000 lần
w_lr, b_lr, _ = train_gd(X_tr, y_tr, 0.5, 3000, method="momentum")
a_own, a_sk = auc(X_va, y_va, w_lr, b_lr), auc(X_va, y_va, w_ref, b_ref)
print(f"      max|w − w_sklearn| = {np.abs(np.append(w_lr, b_lr) - np.append(w_ref, b_ref)).max():.1e}"
      f" | C = {1 / (ALPHA * N):.3f} | AUC tự viết {a_own:.6f}, sklearn {a_sk:.6f}, chênh {abs(a_own - a_sk):.1e}")


def new_features(df):                                   # 6 đặc trưng mới, giống features.py (mục 3.2), cho Pocket trên dữ liệu thô
    bill, pay = df[BILL].to_numpy(float), df[PAYAMT].to_numpy(float)
    st, lim, prev, t = df[PAYST].to_numpy(float), df["LIMIT_BAL"].to_numpy(float), df["BILL_AMT2"].to_numpy(float), np.arange(6) - 2.5
    return pd.DataFrame({
        "UTIL_1": bill[:, 0] / lim, "UTIL_MEAN6": bill.mean(1) / lim,
        "PAY_RATIO_1": np.where(prev > 0, np.clip(pay[:, 0] / np.where(prev > 0, prev, 1), 0, 1), 1.0),
        "N_LATE": (st >= 1).sum(1), "MAX_LATE": np.clip(st.max(1), 0, None),
        "BILL_SLOPE": (bill[:, ::-1] * t).sum(1) / (t ** 2).sum() / lim}, index=df.index)


# =========================================================== 4.2 Perceptron: PLA và Pocket
T_tr, T_va = 2 * y_tr - 1, 2 * y_va - 1                 # nhãn ±1: +1 = vỡ nợ
add1 = lambda X, dt=np.float32: np.hstack([X, np.ones((len(X), 1))]).astype(dt)   # x̃ = (x, 1)


def pla_pocket(X, t, epochs=20, seed=SEED, eta=1.0, dt=np.float32):
    """PLA (2.9) kèm Pocket: w̃₀ = 0; mẫu có t·g ≤ 0 là sai; mỗi epoch duyệt theo một hoán vị ngẫu nhiên; dừng khi hết lỗi hoặc hết epoch. Pocket giữ w̃ ít lỗi nhất, kiểm tra sau mỗi lần cập nhật."""
    Xt, t = add1(X, dt), t.astype(dt)                   # float32 cho nhanh; float64 khi cần so khớp chính xác
    rng = np.random.RandomState(seed)
    w, marg = np.zeros(Xt.shape[1], dtype=dt), np.zeros(len(t), dtype=dt)   # marg = t·g của mọi mẫu
    best_w, best_err, e_pla, e_pocket, n_upd = w.copy(), len(t), [], [], 0
    for _ in range(epochs):
        upd = 0
        for i in rng.permutation(len(t)):
            if t[i] * (Xt[i] @ w) <= 0:                 # mẫu sai -> cập nhật
                step = eta * t[i] * Xt[i]
                w += step
                marg += t * (Xt @ step)
                upd += 1
                if (err := int((marg <= 0).sum())) < best_err:
                    best_err, best_w = err, w.copy()
        n_upd += upd
        e_pla.append(100 * (marg <= 0).mean())
        e_pocket.append(100 * best_err / len(t))
        if upd == 0:
            break
    return w, best_w, np.array(e_pla), np.array(e_pocket), n_upd


# 4.2.1 Kiểm tra khả tách: bài toán khả thi tᵢ w̃ᵀx̃ᵢ ≥ 1 (4.1)
lp = linprog(np.zeros(D + 1), A_ub=-(T_tr[:, None] * add1(X_tr, float)), b_ub=-np.ones(N),
             bounds=[(None, None)] * (D + 1), method="highs")
print(f"4.2.1 linprog: status = {lp.status} ({lp.message})")

# 4.2.2 PLA và Pocket, 5 thứ tự duyệt, dữ liệu z-score và dữ liệu thô (Bảng 4.4, Hình 4.4)
R_va = clean(part["val"])[FEATURES].to_numpy(float)
for tag, Xa, Xv in [("z-score", X_tr, X_va), ("thô", np.hstack([R_tr, new_features(part["train"]).to_numpy(float)]),
                                              np.hstack([R_va, new_features(part["val"]).to_numpy(float)]))]:
    rows = []
    for r in range(5):
        _, wp, e_pla, e_pk, _ = pla_pocket(Xa, T_tr, seed=SEED + r)
        g = add1(Xv) @ wp
        rows.append([e_pla[-1], e_pk[-1], 100 * (T_va * g <= 0).mean(), roc_auc_score(y_va, g)])
        if tag == "z-score" and r == 0:
            CURVE, W_POCKET = (e_pla, e_pk), wp
    m, s = np.mean(rows, 0), np.std(rows, 0)
    print(f"4.2.2 {tag:8} lỗi PLA cuối {m[0]:.2f} ± {s[0]:.2f}% | Pocket train {m[1]:.2f} ± {s[1]:.2f}%"
          f" | Pocket kiểm định {m[2]:.2f} ± {s[2]:.2f}% | AUC Pocket {m[3]:.4f} ± {s[3]:.4f}")
w1, _, e1, _, u1 = pla_pocket(X_tr, T_tr, epochs=3, eta=1.0, dt=np.float64)       # bất biến theo η
w2, _, e2, _, u2 = pla_pocket(X_tr, T_tr, epochs=3, eta=0.01, dt=np.float64)
print(f"      bất biến theo η: lệch tương đối {np.abs(w1 - w2 / 0.01).max() / np.abs(w1).max():.1e},"
      f" số cập nhật {u1} và {u2}, chuỗi lỗi giống nhau: {np.array_equal(e1, e2)}")

fig, ax = plt.subplots(figsize=(6.0, 3.0))
ep = np.arange(1, len(CURVE[0]) + 1)
ax.plot(ep, CURVE[0], color=BLUE, lw=2, marker="o", ms=4, label="PLA (w̃ cuối epoch)")
ax.plot(ep, CURVE[1], color=ORANGE, lw=2, marker="o", ms=4, label="Pocket (w̃ tốt nhất)")
ax.axhline(100 * y_tr.mean(), color=GRAY, ls="--", lw=1, label=f"Luôn đoán “không vỡ nợ” ({vn(100 * y_tr.mean(), 2)}%)")
ax.set(xlabel="Epoch", ylabel="Tỉ lệ lỗi trên tập huấn luyện (%)", xticks=ep[::2])
ax.yaxis.set_major_formatter(lambda v, p: vn(v))
ax.legend(frameon=False, loc="upper right", fontsize=10)
save(fig, "hinh_4_4_pla_pocket")

# =========================================================== 4.2.3 So sánh với logistic và MLP (Bảng 4.5, Hình 4.5)
mlp = lambda: MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=SEED)
scores = [("Perceptron (Pocket)", add1(X_va) @ W_POCKET, 0.0), ("Hồi quy logistic", sigmoid(X_va @ w_lr + b_lr), 0.5),
          ("MLP (sklearn)", mlp().fit(X_tr, y_tr).predict_proba(X_va)[:, 1], 0.5)]
for name, s, thr in scores:                             # ngưỡng mặc định: g = 0, ŷ = 0,5
    pred = (s > thr).astype(int)
    print(f"4.2.3 {name:20} AUC {roc_auc_score(y_va, s):.4f} | lỗi {(pred != y_va).mean():.2%}"
          f" | recall vỡ nợ {pred[y_va == 1].mean():.2%} | bị gắn cờ {pred.mean():.2%}")

# Vùng quyết định trên mặt phẳng hai thành phần chính của bộ (ii)
mu = X_tr.mean(0)
V2 = np.linalg.eigh(np.cov((X_tr - mu).T))[1][:, ::-1][:, :2]
P_tr, P_va = (X_tr - mu) @ V2, (X_va - mu) @ V2
wp2d = pla_pocket(P_tr, T_tr, epochs=10)[1]
w2d, b2d, _ = train_gd(P_tr, y_tr, 0.5, 2000, method="momentum")
m2d = mlp().fit(P_tr, y_tr)
print(f"      AUC trên 2 thành phần chính: Pocket {roc_auc_score(y_va, add1(P_va) @ wp2d):.4f}"
      f" | logistic {auc(P_va, y_va, w2d, b2d):.4f} | MLP {roc_auc_score(y_va, m2d.predict_proba(P_va)[:, 1]):.4f}")

lo, hi = np.percentile(P_va, 1, axis=0), np.percentile(P_va, 99, axis=0)
gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
G2 = np.c_[gx.ravel(), gy.ravel()]
pred_maps = [("(a) Perceptron (Pocket)", add1(G2) @ wp2d > 0), ("(b) Hồi quy logistic", sigmoid(G2 @ w2d + b2d) > 0.5),
             ("(c) MLP", m2d.predict_proba(G2)[:, 1] > 0.5)]
sel = np.random.RandomState(SEED).choice(len(P_va), 1500, replace=False)
fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.9), sharey=True)
for ax, (title, pm) in zip(axes, pred_maps):
    Z = pm.reshape(gx.shape).astype(float)
    ax.contourf(gx, gy, Z, levels=[-0.5, 0.5, 1.5], cmap=ListedColormap(["#dbe9fa", "#fde3d4"]))
    ax.contour(gx, gy, Z, levels=[0.5], colors=TEXT, linewidths=1)
    for c, col, lab in [(0, BLUE, "Không vỡ nợ"), (1, ORANGE, "Vỡ nợ")]:
        k = sel[y_va[sel] == c]
        ax.scatter(P_va[k, 0], P_va[k, 1], s=4, color=col, alpha=0.55, lw=0, label=lab)
    ax.set_title(title, color=TEXT)
    ax.set(xlabel="PC1", xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
    ax.grid(False)
    ax.xaxis.set_major_formatter(lambda v, p: vn(v, 0))
    ax.yaxis.set_major_formatter(lambda v, p: vn(v, 1))
axes[0].set_ylabel("PC2")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, markerscale=3, loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(w_pad=1.0, rect=(0, 0.06, 1, 1))
save(fig, "hinh_4_5_vung_quyet_dinh")

np.savez(DATA / "linear_models.npz", w_lr=w_lr, b_lr=b_lr, w_pocket=W_POCKET, names=F["f_goc_moi"])
