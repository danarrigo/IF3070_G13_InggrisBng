"""Visualisasi bonus: pohon DTL (top-N), video kontur loss LogReg, graf Naive Bayes."""
import heapq
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation


# ============================ Bonus DTL: gambar pohon top-N ============================
def _pilih_cabang(root, top_n):
    """Best-first: percabangan (node internal) dengan sampel terbanyak ditampilkan dulu."""
    dipilih, heap, urut = set(), [(-root.sample_count, 0, root)], 1
    while heap and len(dipilih) < top_n:
        _, _, node = heapq.heappop(heap)
        if not node.children:
            continue
        dipilih.add(id(node))
        for anak in node.children.values():
            heapq.heappush(heap, (-anak.sample_count, urut, anak))
            urut += 1
    return dipilih


def _layout(node, depth, dipilih, pos, counter):
    anak = list(node.children.values()) if id(node) in dipilih else []
    if not anak:
        x = counter[0]
        counter[0] += 1
    else:
        x = float(np.mean([_layout(a, depth + 1, dipilih, pos, counter) for a in anak]))
    pos[id(node)] = (x, -depth)
    return x


def _hitung_internal(node):
    return 0 if not node.children else 1 + sum(_hitung_internal(c) for c in node.children.values())


def plot_decision_tree(tree, top_n=10, path=None, figsize=(18, 8), nama_kelas=("Aman", "Phishing")):
    """Gambar pohon dari DecisionTree yang sudah di-fit. top_n = jumlah percabangan
    (node internal) terbesar yang ditampilkan; sisanya diringkas jadi daun '(...)'."""
    dipilih = _pilih_cabang(tree.root, top_n)
    pos = {}
    _layout(tree.root, 0, dipilih, pos, [0])
    cmap = plt.get_cmap("RdBu_r")
    fig, ax = plt.subplots(figsize=figsize)

    def gambar(node):
        x, y = pos[id(node)]
        p1 = float(node.probabilities[-1])
        if id(node) in dipilih:
            nama = tree.feature_names[node.feature_index]
            teks = f"{nama}\n(n={node.sample_count})" if node.threshold is None else \
                   f"{nama}\n<= {node.threshold:.3g}\n(n={node.sample_count})"
            for cabang, anak in node.children.items():
                cx, cy = pos[id(anak)]
                ax.plot([x, cx], [y, cy], color="gray", lw=1, zorder=1)
                label = str(cabang) if node.threshold is None else ("ya" if cabang else "tidak")
                ax.text((x + cx) / 2, (y + cy) / 2, label, fontsize=7, ha="center", va="center",
                        color="dimgray", bbox=dict(fc="white", ec="none", pad=0.5))
                gambar(anak)
        else:
            kelas = int(np.argmax(node.probabilities))
            teks = f"{nama_kelas[kelas]}\nn={node.sample_count}\nP(phishing)={p1:.2f}"
            if node.children:
                teks += "\n(...)"
        ax.text(x, y, teks, ha="center", va="center", fontsize=7, zorder=2,
                bbox=dict(boxstyle="round", fc=cmap(0.15 + 0.7 * p1), ec="black", alpha=0.85))

    gambar(tree.root)
    ax.set_title(f"Decision Tree: top-{top_n} percabangan dari {_hitung_internal(tree.root)} "
                 f"(biru = aman, merah = phishing)")
    ax.axis("off")
    plt.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ============================ Bonus LogReg: video kontur loss ============================
def animate_logreg_loss(X1, y, lr=0.5, n_epochs=150, path="logreg_loss.mp4", fps=15, grid_size=100):
    """Latih LogReg 1 fitur (theta0 = bias, theta1 = bobot) lalu animasikan lintasan
    parameter di atas kontur log-loss. Simpan mp4 (butuh ffmpeg), fallback ke gif."""
    from models import LogisticRegression

    X1 = np.asarray(X1, float).reshape(-1, 1)
    y = np.asarray(y, float)
    x = X1[:, 0]
    model = LogisticRegression(penalty=None, lr=lr, n_epochs=n_epochs, tol=0.0,
                               batch_size=None).fit(X1, y)
    ref = LogisticRegression(penalty=None, lr=lr, n_epochs=5000, tol=1e-10).fit(X1, y)

    th0 = np.r_[0.0, model.history_["b"]]
    th1 = np.r_[0.0, [w[0] for w in model.history_["w"]]]
    loss = np.r_[np.log(2), model.history_["loss"]]   # loss awal (0,0) = ln 2

    b_all = np.r_[th0, ref.b_]
    w_all = np.r_[th1, ref.w_[0]]
    mb, mw = 0.2 * np.ptp(b_all) + 0.1, 0.2 * np.ptp(w_all) + 0.1
    B, W = np.meshgrid(np.linspace(b_all.min() - mb, b_all.max() + mb, grid_size),
                       np.linspace(w_all.min() - mw, w_all.max() + mw, grid_size))
    Z = np.empty_like(B)
    for i in range(grid_size):
        z = B[i][:, None] + W[i][:, None] * x[None, :]
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-12, 1 - 1e-12)
        Z[i] = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p), axis=1)

    fig, ax = plt.subplots(figsize=(7, 6))
    cs = ax.contourf(B, W, Z, levels=30, cmap="viridis")
    ax.contour(B, W, Z, levels=30, colors="white", linewidths=0.3)
    fig.colorbar(cs, label="log-loss")
    ax.plot(ref.b_, ref.w_[0], "r*", ms=14, label="optimum")
    garis, = ax.plot([], [], "r.-", lw=1.2, ms=3, label="lintasan")
    titik, = ax.plot([], [], "wo", mec="red")
    ax.set_xlabel(r"$\theta_0$ (bias)")
    ax.set_ylabel(r"$\theta_1$ (bobot)")
    ax.legend(loc="upper right")

    frames = list(range(len(th0)))

    def update(f):
        garis.set_data(th0[:f + 1], th1[:f + 1])
        titik.set_data([th0[f]], [th1[f]])
        ax.set_title(f"Gradient descent | epoch {f} | log-loss = {loss[f]:.4f}")
        return garis, titik

    try:    # opsional: ffmpeg lewat imageio-ffmpeg
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    anim = animation.FuncAnimation(fig, update, frames=frames, interval=1000 / fps)
    if animation.writers.is_available("ffmpeg"):
        anim.save(path, writer=animation.FFMpegWriter(fps=fps, bitrate=2000))
    else:
        path = Path(path).with_suffix(".gif")
        anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return path


# ============================ Bonus NB: graf fitur-kelas ============================
def _H(*kolom):
    _, c = np.unique(np.column_stack(kolom), axis=0, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def plot_nb_graph(X_bin, y, top_k=14, top_pairs=10, path=None, figsize=(10, 10)):
    """Graf: kelas di tengah, fitur teratas (mutual information terhadap kelas) di lingkaran.
    Garis tebal = I(Xi;C) (struktur Naive Bayes). Garis putus oranye = I(Xi;Xj|C): pasangan
    fitur yang masih saling bergantung walau kelas diketahui (pelanggaran asumsi naif).
    X_bin: DataFrame hasil diskretisasi (NaN diisi -1 dulu)."""
    y = np.asarray(y)
    kode = {k: np.asarray(X_bin[k]) for k in X_bin.columns}
    Hy = _H(y)
    mi = pd.Series({k: _H(v) + Hy - _H(v, y) for k, v in kode.items()}).sort_values(ascending=False)
    fitur = list(mi.index[:top_k])

    cmi = {}
    for i, a in enumerate(fitur):
        for b in fitur[i + 1:]:
            cmi[(a, b)] = _H(kode[a], y) + _H(kode[b], y) - _H(kode[a], kode[b], y) - Hy
    pasangan = sorted(cmi.items(), key=lambda kv: kv[1], reverse=True)[:top_pairs]

    sudut = np.linspace(0, 2 * np.pi, len(fitur), endpoint=False)
    pos = {f: (np.cos(s), np.sin(s)) for f, s in zip(fitur, sudut)}
    fig, ax = plt.subplots(figsize=figsize)
    for f in fitur:
        ax.plot([0, pos[f][0]], [0, pos[f][1]], color="steelblue", alpha=0.7,
                lw=0.5 + 6 * mi[f] / mi.max(), zorder=1)
    cmax = max(v for _, v in pasangan)
    for (a, b), v in pasangan:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], "--", color="darkorange",
                lw=0.5 + 4 * v / cmax, zorder=1)
    for f in fitur:
        ax.scatter(*pos[f], s=500, color="lightyellow", edgecolor="black", zorder=2)
        ax.text(pos[f][0] * 1.13, pos[f][1] * 1.13, f"{f}\nI={mi[f]:.3f}", ha="center",
                va="center", fontsize=8)
    ax.scatter(0, 0, s=2200, color="tomato", edgecolor="black", zorder=3)
    ax.text(0, 0, "target\n(phishing)", ha="center", va="center", fontsize=9, zorder=4)
    ax.plot([], [], color="steelblue", lw=3, label="kelas -> fitur: I(Xi;C)")
    ax.plot([], [], "--", color="darkorange", lw=3, label="fitur - fitur: I(Xi;Xj|C)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2)
    ax.set_title(f"Graf Naive Bayes: top-{top_k} fitur dan {top_pairs} ketergantungan terkuat")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.axis("off")
    plt.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig, mi