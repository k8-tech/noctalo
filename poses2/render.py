"""Рендер кадров позы: ортографическая проекция, капсулы как толстые линии, тень на полу. Только matplotlib."""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import horse_skel as hs

COL = {"barrel": "#8b5a3c", "neck": "#9a6747", "head": "#a8754f", "FL": "#996644", "FR": "#6e4429", "HL": "#996644", "HR": "#6e4429",
       "tail": "#2c2018", "hoof": "#26211c"}


def cam_matrix(az=55.0, el=22.0):
    a, e = math.radians(az), math.radians(el)
    right = np.array([math.sin(a), -math.cos(a), 0.0])          # вправо на экране
    fwd = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), -math.sin(e)])  # взгляд (в сцену)
    up = np.cross(right, fwd)
    return right, up, fwd


def draw_frame(ax, f, title="", ok=True, az=-35.0, el=24.0, span=3.6, note=""):
    """Камера смотрит с левой-передней стороны; az=-35 -> видим лошадь слева-спереди-3/4 (морда справа)."""
    right, up, fwd = cam_matrix(az + 90, el)                   # az отсчитывается от оси +x
    pts = np.vstack([f.A, f.B])
    sx = pts @ right; sy = pts @ up
    cx, cy = (sx.max() + sx.min()) / 2, (min(sy.min(), 0) + sy.max()) / 2
    ax.set_xlim(cx - span / 2, cx + span / 2); ax.set_ylim(cy - span * 0.36, cy + span * 0.36); ax.set_aspect("equal"); ax.axis("off")
    # пол: сетка 1 м
    gx = np.arange(math.floor((f.o[0] - 3) ), math.ceil(f.o[0] + 3) + 1); gy = np.arange(math.floor(f.o[1] - 3), math.ceil(f.o[1] + 3) + 1)
    for x in gx: p = np.array([[x, gy[0], 0], [x, gy[-1], 0]]) @ np.c_[right, up]; ax.plot(p[:, 0], p[:, 1], color="#d6d2c4", lw=0.4, zorder=0)
    for y in gy: p = np.array([[gx[0], y, 0], [gx[-1], y, 0]]) @ np.c_[right, up]; ax.plot(p[:, 0], p[:, 1], color="#d6d2c4", lw=0.4, zorder=0)
    ppm = ax.figure.dpi * ax.get_window_extent().width / ax.figure.dpi / span      # пикселей на метр
    lw = lambda r: 2 * r * ppm * 72 / ax.figure.dpi
    # тень
    for i in range(hs.N):
        a, b = f.A[i].copy(), f.B[i].copy(); a[2] = b[2] = 0
        p = np.array([a, b]) @ np.c_[right, up]; ax.plot(p[:, 0], p[:, 1], color="#000000", alpha=0.13, lw=lw(hs.RAD[i]), solid_capstyle="round", zorder=1)
    depth = ((f.A + f.B) / 2) @ fwd                              # дальше от камеры = больше
    for i in np.argsort(-depth):
        n = hs.NAMES[i]
        c = COL["barrel"] if n == "barrel" else COL["neck"] if n.startswith("neck") else COL["head"] if n == "head" else COL["tail"] if n.startswith("tail") else COL[n[:2]]
        if n.endswith("pas"): c = COL["hoof"]
        p = np.array([f.A[i], f.B[i]]) @ np.c_[right, up]
        ax.plot(p[:, 0], p[:, 1], color=c, lw=lw(hs.RAD[i]), solid_capstyle="round", zorder=2)
    # глаза и ухо — чтобы читалась сторона головы
    k = f.kp; q = k[[0, 1, 17, 18, 2]] @ np.c_[right, up]
    ax.plot(q[0:2, 0], q[0:2, 1], ".", color="white", ms=2.2, zorder=9); ax.plot(q[2:4, 0], q[2:4, 1], "^", color="#3a2a1e", ms=2.4, zorder=9)
    ax.plot(q[4:5, 0], q[4:5, 1], ".", color="#d8a0a0", ms=2.6, zorder=9)
    ax.set_title(title, fontsize=6.6, pad=1.5, color="#1b6e2a" if ok else "#b3261e", loc="left")
    if note: ax.text(0.99, 0.02, note, transform=ax.transAxes, fontsize=5, ha="right", va="bottom", color="#555")
    for sp in ax.spines.values(): sp.set_visible(False)


def sheet(frames, path, cols=6, tile=(3.2, 2.3), dpi=130, views=None, **kw):
    """frames: список (Frame, заголовок, ok, note)."""
    rows = math.ceil(len(frames) / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * tile[0], rows * tile[1]), dpi=dpi); axs = np.atleast_2d(axs)
    for i, ax in enumerate(axs.ravel()):
        if i < len(frames):
            f, t, ok, note = frames[i]; draw_frame(ax, f, t, ok, note=note, **kw)
            ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec="#2e9e44" if ok else "#d0392b", lw=1.0))
        else: ax.axis("off")
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2); fig.savefig(path); plt.close(fig)
