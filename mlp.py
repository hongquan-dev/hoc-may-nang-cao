"""Chương 5 – MLP tự cài đặt bằng NumPy. Chạy sau features.py:  python mlp.py  (5–10 phút)
Siêu tham số chọn trên tập kiểm định; tập kiểm tra không dùng ở chương này."""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from preprocess import SEED

warnings.filterwarnings("ignore")                       # bỏ cảnh báo hội tụ của sklearn
HERE = Path(__file__).parent
DATA, OUT = HERE / "data", HERE / "hinh"
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 11, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": "#444444", "ytick.color": "#444444",
    "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, TEXT = "#257de0", "#f47230", "#1f9d6b", "#191919"
vn = lambda x, nd=0: f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")   # số kiểu VN trên hình

F = np.load(DATA / "features.npz", allow_pickle=True)
X_tr, X_va = F["goc_moi_train"], F["goc_moi_val"]       # bộ (ii) gốc + mới, 32 đặc trưng
y_tr, y_va = F["y_train"].astype(float), F["y_val"].astype(float)
N, D = X_tr.shape

# =========================================================== 5.1 Cài đặt MLP
ACT = {"sigmoid": (lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500))), lambda z, a: a * (1 - a)),   # (φ, φ')
       "tanh": (np.tanh, lambda z, a: 1 - a ** 2),
       "relu": (lambda z: np.maximum(z, 0), lambda z, a: (z > 0).astype(z.dtype))}


class MLP:
    """Tầng ẩn φ (sigmoid / tanh / ReLU), tầng ra sigmoid, J = BCE + (α/2)·Σ‖W⁽ˡ⁾‖².
    W[l] có kích thước (n_l, n_{l−1}); lô B mẫu xếp theo hàng: Z = A Wᵀ + b, A = φ(Z), ŷ = σ(Z⁽ᴸ⁾)  (5.1)."""

    def __init__(self, sizes, act="relu", init="he", alpha=1e-4, seed=SEED, const=0.1):
        rng = np.random.RandomState(seed)
        self.act, self.alpha, self.W, self.b = act, alpha, [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            self.W.append(np.zeros((n_out, n_in)) if init == "zero" else
                          np.full((n_out, n_in), const) if init == "const" else
                          rng.randn(n_out, n_in) * np.sqrt(2 / (n_in + n_out) if init == "xavier" else 2 / n_in))  # Xavier / He
            self.b.append(np.zeros(n_out))

    def forward(self, X):                               # lan truyền thuận (5.1)
        A, Zs, As = X, [], [X]
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            Z = A @ W.T + b
            A = ACT["sigmoid" if l == len(self.W) - 1 else self.act][0](Z)
            Zs.append(Z)
            As.append(A)
        return Zs, As

    def predict(self, X):
        return self.forward(X)[1][-1][:, 0]

    def bce(self, X, y):
        p = np.clip(self.predict(X), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def loss(self, X, y):                               # J = BCE + phạt L2
        return self.bce(X, y) + self.alpha / 2 * sum((W ** 2).sum() for W in self.W)

    def backward(self, X, y):                           # lan truyền ngược BP1–BP4 (5.2), (5.3)
        Zs, As = self.forward(X)
        df = ACT[self.act][1]
        delta = (As[-1] - y[:, None]) / len(y)          # BP1: δ⁽ᴸ⁾ = (ŷ − y) / B
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            gW[l] = delta.T @ As[l] + self.alpha * self.W[l]                # BP3 (+ đạo hàm L2)
            gb[l] = delta.sum(0)                                            # BP4
            if l > 0:
                delta = (delta @ self.W[l]) * df(Zs[l - 1], As[l])          # BP2
        return gW, gb

    def params(self):
        return self.W + self.b


def train(model, X, y, Xv=None, yv=None, eta=0.01, epochs=100, batch=64, opt="momentum", beta=0.9, patience=None, seed=SEED):
    """Mini-batch SGD hoặc momentum (2.5); dừng sớm theo BCE kiểm định nếu có patience, rồi khôi phục trọng số tốt nhất.
    Trả về BCE (không gồm phạt L2) trên train, val theo epoch và epoch tốt nhất."""
    rng = np.random.RandomState(seed)
    vel = [np.zeros_like(p) for p in model.params()]
    hist_tr, hist_va = [model.bce(X, y)], [model.bce(Xv, yv)] if Xv is not None else []
    best, best_ep, wait, best_params = np.inf, 0, 0, None
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            j = idx[s:s + batch]
            gW, gb = model.backward(X[j], y[j])
            for k, (p, g) in enumerate(zip(model.params(), gW + gb)):
                if opt == "momentum":
                    vel[k] = beta * vel[k] + eta * g
                    p -= vel[k]
                else:
                    p -= eta * g
        hist_tr.append(model.bce(X, y))
        if Xv is not None:
            hist_va.append(model.bce(Xv, yv))
            if patience is not None:
                if hist_va[-1] < best - 1e-5:
                    best, best_ep, wait, best_params = hist_va[-1], ep, 0, [p.copy() for p in model.params()]
                elif (wait := wait + 1) >= patience:
                    break
    for p, q in zip(model.params(), best_params or []):
        p[...] = q
    return np.array(hist_tr), np.array(hist_va), (best_ep if patience else ep)


auc = lambda model, X, y: roc_auc_score(y, model.predict(X))
name_of = lambda h: "–".join(map(str, h))

# =========================================================== 5.2 Kiểm tra gradient (Bảng 5.2)
rng = np.random.RandomState(SEED)
sub = rng.choice(N, 20, replace=False)
Xs, ys = X_tr[sub], y_tr[sub]
for name, sizes, act in [("32–16–1, tanh", [D, 16, 1], "tanh"), ("32–16–8–1, ReLU", [D, 16, 8, 1], "relu")]:
    m = MLP(sizes, act=act, init="xavier", alpha=1e-3)
    for b in m.b:
        b += rng.randn(*b.shape) * 0.1                  # hệ số chặn khác 0 để kiểm tra cả b
    gW, gb = m.backward(Xs, ys)
    rows = []
    for nm, P, G in [(f"W{l + 1}", m.W[l], gW[l]) for l in range(len(m.W))] + [(f"b{l + 1}", m.b[l], gb[l]) for l in range(len(m.b))]:
        num = np.zeros_like(P)
        for i in np.ndindex(P.shape):                   # sai phân trung tâm (2.14), ε = 1e-6
            old = P[i]
            P[i] = old + 1e-6; lp = m.loss(Xs, ys)
            P[i] = old - 1e-6; lm = m.loss(Xs, ys)
            P[i], num[i] = old, (lp - lm) / 2e-6
        rows.append(f"{nm} ({P.size}): {np.linalg.norm(G - num) / (np.linalg.norm(G) + np.linalg.norm(num) + 1e-30):.1e}")
    print(f"5.2 {name:20}", " | ".join(rows))

# =========================================================== 5.3 Kiến trúc, khởi tạo, hàm kích hoạt
ETA, EPOCHS, PAT = 0.01, 200, 10                        # momentum η, β = 0,9, lô 64; dừng sớm sau 10 epoch không giảm
for h in [[32], [32, 16], [64, 32, 16]]:               # Bảng 5.3: 1, 2, 3 tầng ẩn (ReLU, He, α = 1e-4)
    m = MLP([D] + h + [1], act="relu", init="he", alpha=1e-4)
    _, hva, ep = train(m, X_tr, y_tr, X_va, y_va, eta=ETA, epochs=EPOCHS, patience=PAT)
    print(f"5.3 {name_of(h):10} {sum(p.size for p in m.params()):5} tham số | epoch tốt nhất {ep:3} | AUC train"
          f" {auc(m, X_tr, y_tr):.4f} | AUC kiểm định {auc(m, X_va, y_va):.4f} | BCE kiểm định {hva.min():.4f}")

for act, inits in [("tanh", ["zero", "const", "xavier"]), ("relu", ["he"]), ("sigmoid", ["xavier"])]:
    for ini in inits:                                   # Bảng 5.4 (32–16)
        m = MLP([D, 32, 16, 1], act=act, init=ini, alpha=1e-4)
        _, _, ep = train(m, X_tr, y_tr, X_va, y_va, eta=ETA, epochs=EPOCHS, patience=PAT)
        print(f"5.3 {act:8} {ini:7} | epoch tốt nhất {ep:3} | AUC kiểm định {auc(m, X_va, y_va):.4f}"
              f" | số nút khác nhau ở tầng ẩn 1: {len(np.unique(np.round(m.W[0], 8), axis=0))}/32")

GN = {}                                                 # gradient biến mất: mạng 5 tầng ẩn × 32 nút lúc khởi tạo (Hình 5.1)
for act, ini in [("sigmoid", "xavier"), ("tanh", "xavier"), ("relu", "he")]:
    GN[act] = [np.linalg.norm(g) for g in MLP([D] + [32] * 5 + [1], act=act, init=ini, alpha=0).backward(X_tr[:2000], y_tr[:2000])[0]]
    print(f"5.3 {act:8} chuẩn gradient W1…W6: {' '.join(f'{v:.2e}' for v in GN[act])} | tầng 1 / tầng ra {GN[act][0] / GN[act][-1]:.1e}")

fig, ax = plt.subplots(figsize=(6.0, 2.9))
L = np.arange(1, 7)
for k, (act, col, lab) in enumerate([("sigmoid", ORANGE, "sigmoid (Xavier)"), ("tanh", GREEN, "tanh (Xavier)"),
                                     ("relu", BLUE, "ReLU (He)")]):
    ax.bar(L + (k - 1) * 0.27, GN[act], width=0.25, color=col, label=lab)
ax.set_yscale("log")
ax.set_xticks(L, [rf"$W^{{({l})}}$" for l in L])
ax.set_xlabel(r"Ma trận trọng số ($W^{(1)}$ gần đầu vào, $W^{(6)}$ là tầng ra)")
ax.set_ylabel(r"Chuẩn gradient $\|\partial J/\partial W^{(l)}\|$")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
fig.savefig(OUT / "hinh_5_1_gradient_theo_tang.png")
plt.close(fig)

# =========================================================== 5.4 Tối ưu và chính quy hóa
OPT = {}                                                # SGD mini-batch và momentum, 32–16, 60 epoch, không dừng sớm
for opt in ["sgd", "momentum"]:
    m = MLP([D, 32, 16, 1], act="relu", init="he", alpha=1e-4)
    htr, hva, _ = train(m, X_tr, y_tr, X_va, y_va, eta=ETA, epochs=60, opt=opt)
    OPT[opt] = htr
    print(f"5.4 {opt:9} BCE kiểm định nhỏ nhất {hva.min():.4f} tại epoch {hva.argmin()} | AUC kiểm định cuối {auc(m, X_va, y_va):.4f}")
print(f"    momentum đạt BCE train của SGD sau 60 epoch ({OPT['sgd'][60]:.4f}) ở epoch {np.argmax(OPT['momentum'] <= OPT['sgd'][60])}")

DIAG = []                                               # ba đường cong học điển hình (Hình 5.2)
for tag, h, alpha, pat in [("Thiếu khớp: 32–16, α = 0,05", [32, 16], 0.05, None), ("Quá khớp: 32–256–128, α = 0", [256, 128], 0.0, None),
                           ("32–256–128, α = 1e-3 + dừng sớm", [256, 128], 1e-3, PAT)]:
    m = MLP([D] + h + [1], act="relu", init="he", alpha=alpha)
    htr, hva, _ = train(m, X_tr, y_tr, X_va, y_va, eta=ETA, epochs=100, patience=pat)
    DIAG.append((htr, hva))
    print(f"5.4 {tag:32} | BCE train cuối {htr[-1]:.4f} | BCE kiểm định nhỏ nhất {hva.min():.4f} (epoch {hva.argmin()}),"
          f" cuối {hva[-1]:.4f} | AUC train {auc(m, X_tr, y_tr):.4f}, kiểm định {auc(m, X_va, y_va):.4f}")

fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.8), sharey=True)
for ax, (htr, hva), title in zip(axes, DIAG, ["(a) Thiếu khớp", "(b) Quá khớp", "(c) L2 + dừng sớm"]):
    ax.plot(htr, color=BLUE, lw=1.8, ls="--", label="Huấn luyện")
    ax.plot(hva, color=ORANGE, lw=1.8, label="Kiểm định")
    ax.set_title(title, color=TEXT)
    ax.set_xlabel("Epoch")
axes[0].set_ylabel("Mất mát BCE")
axes[0].set_ylim(0.25, 0.60)
axes[0].yaxis.set_major_formatter(lambda v, p: vn(v, 2))
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout(w_pad=1.0)
fig.savefig(OUT / "hinh_5_3_qua_khop_thieu_khop.png")
plt.close(fig)

GRID = []                                               # lưới siêu tham số (Bảng 5.5)
for h in [[32, 16], [64, 32]]:
    for alpha in [0.0, 1e-4, 1e-3, 1e-2]:
        m = MLP([D] + h + [1], act="relu", init="he", alpha=alpha)
        _, hva, ep = train(m, X_tr, y_tr, X_va, y_va, eta=ETA, epochs=EPOCHS, patience=PAT)
        GRID.append((h, alpha, ep, auc(m, X_va, y_va), m))
        print(f"5.4 {name_of(h):6} α = {alpha:<6} | epoch tốt nhất {ep:3} | AUC kiểm định {GRID[-1][3]:.4f} | BCE kiểm định {hva.min():.4f}")
h, alpha, ep_best, a_best, BEST = max(GRID, key=lambda r: r[3])
print(f"    Chọn {name_of(h)}, α = {alpha}, epoch {ep_best}, AUC kiểm định {a_best:.4f}")
np.savez(DATA / "mlp_best.npz", sizes=np.array([D] + h + [1]), alpha=alpha, epochs=ep_best,
         **{f"W{l}": W for l, W in enumerate(BEST.W)}, **{f"b{l}": b for l, b in enumerate(BEST.b)})

# =========================================================== 5.5 Đối chứng với sklearn (Bảng 5.6)
own, skl = [], []
for r in range(3):
    m = MLP([D] + h + [1], act="relu", init="he", alpha=alpha, seed=SEED + r)
    train(m, X_tr, y_tr, eta=ETA, epochs=ep_best, seed=SEED + r)            # cùng số epoch, không dừng sớm
    own.append(auc(m, X_va, y_va))
    common = dict(hidden_layer_sizes=tuple(h), solver="sgd", learning_rate_init=ETA, momentum=0.9, nesterovs_momentum=False,
                  batch_size=64, alpha=alpha * 64, random_state=SEED + r)  # sklearn chia phạt L2 cho cỡ lô -> nhân 64
    skl.append(roc_auc_score(y_va, MLPClassifier(max_iter=ep_best, tol=0, n_iter_no_change=10 ** 6, **common)
                             .fit(X_tr, y_tr).predict_proba(X_va)[:, 1]))
print(f"5.5 tự cài {np.mean(own):.4f} ± {np.std(own):.4f} | sklearn cùng số epoch {np.mean(skl):.4f} ± {np.std(skl):.4f}")
