"""CCTV camera output stage (0.9), calibrated against the E5 statistics of the real stall frames (research/06_experiments.md, E5).

What E5 found (medians, 640 px wide frames): real colour CCTV is much sharper (Laplacian variance ~8.5k vs ~0.5k synthetic), carries visible
fine noise (Immerkaer sigma ~12.8 vs ~1), is about twice as saturated (HSV S ~71 vs ~33) and less blocky (8x8 blockiness 1.05 vs 1.35);
real IR night is smooth (sigma ~1.35, Laplacian ~1.3k: heavy in-camera denoise) and blockier (1.30). The 0.8 finish() did the opposite in
places (soft blur, JPEG quality 40-78 on top of a second JPEG). This stage replaces lighting.finish() for the CCTV profile:

    fine sensor-like noise (after the ISP denoise of develop(), so it survives like in a real camera)
 -> in-camera sharpening (unsharp mask, often strong: halo/ringing at edges)
 -> one compression pass: JPEG at moderate-high quality (or H.264 intra through ffmpeg when available and asked for)
 -> on-screen display (date/time, camera name) in several layouts

It works on any 8-bit RGB image and needs only numpy, cv2 and PIL, so the same code can run as an ONLINE augmentation in a training
dataloader (apply to clean renders with a fresh rng per sample):  im = cctv_degrade.augment(im, rng)."""
import io, math, os, random, shutil, subprocess, tempfile
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

# ranges are per camera (drawn once per scene / clip); colour vs IR night
PARAMS = dict(
    colour=dict(noise=(2.5, 7.5), chroma=(0.15, 0.45), sharpen_p=0.95, sharpen_radius=(0.6, 1.4), sharpen_amount=(1.2, 3.0), jpeg_q=(70, 93), sat=(1.0, 1.25)),
    ir=dict(noise=(0.15, 0.8), chroma=(0.0, 0.0), sharpen_p=0.75, sharpen_radius=(0.8, 1.6), sharpen_amount=(0.6, 1.5), jpeg_q=(55, 85), sat=(1.0, 1.0)),
)
DEVELOP_OVER = dict(sat=(1.25, 1.65), nr=(0.05, 0.3), contrast=(0.12, 0.35))   # lighting.develop() settings of a CCTV camera in colour mode
DEVELOP_OVER_IR = dict(nr=(0.6, 0.9))                                           # IR night: strong in-camera denoise (real IR frames are smooth)
OSD_P = 0.85            # share of frames with an on-screen display
# v0.10: a share of cameras are "clean" (a good camera in good light): little noise, mild sharpening, high JPEG quality
CLEAN_P = 0.18
CLEAN_OVER = dict(colour=dict(noise=(0.6, 2.2), chroma=(0.05, 0.15), sharpen_amount=(0.6, 1.4), jpeg_q=(88, 96)),
                  ir=dict(noise=(0.05, 0.3), sharpen_amount=(0.5, 1.0), jpeg_q=(80, 92)))
CLEAN_DEVELOP = dict(nr=(0.35, 0.6))
H264_P = 0.0            # share of frames compressed with H.264 instead of JPEG (needs ffmpeg; 0 in the generator by default: speed, determinism)


def camera(P_develop, seed):
    """Everything CCTV-specific of one camera, drawn from its own stream: updates the develop() parameters (colour mode) and returns
    the output-stage parameters. Used by gen.py and by scripts/tools/degrade_stats.py --redevelop (so re-developing follows the current ranges)."""
    rng = random.Random(seed); ir = P_develop["mode"] == "ir"
    P_develop.update({k: rng.uniform(*v) for k, v in (DEVELOP_OVER_IR if ir else DEVELOP_OVER).items()})
    clean = rng.random() < CLEAN_P
    if clean and not ir: P_develop.update({k: rng.uniform(*v) for k, v in CLEAN_DEVELOP.items()})
    # v0.10: a little less sensor noise overall (bigger full-well "nf" = more photons per level); clean cameras much less
    if "nf" in P_develop: P_develop["nf"] = P_develop["nf"] * (rng.uniform(3.0, 5.0) if clean else rng.uniform(1.3, 2.2))
    o = sample(rng, ir, CLEAN_OVER["ir" if ir else "colour"] if clean else None); o["clean"] = clean
    return o


# v0.11m "mild" camera (NOCTA_MILD=1 or gen.py --mild 1): the same pipeline, weaker. Factors on the drawn parameters of one camera:
# about half the sensor noise (shot noise sd ~ 1/sqrt(nf): nf x4; read-noise sd ~ read/nf: read x2 keeps it at half too), half the output-stage
# grain and chroma noise, half the sharpening amount (smaller halo), JPEG quality moved halfway towards 97, half the white-balance error
# and half the raised black level.
MILD = dict(nf=4.0, read=2.0, noise=0.5, chroma=0.5, sharpen_amount=0.5, jpeg_q_to=97, jpeg_q_frac=0.5, awb_err=0.5, black=0.5)

def mild(P_develop, P_out, M=None):
    """Apply MILD to one camera's develop() parameters and output-stage parameters (in place). Returns the factors used (for provenance)."""
    M = dict(MILD, **(M or {}))
    if "nf" in P_develop: P_develop["nf"] *= M["nf"]
    if "read" in P_develop: P_develop["read"] *= M["read"]
    if "awb_err" in P_develop: P_develop["awb_err"] = tuple(x * M["awb_err"] for x in P_develop["awb_err"])
    if "black" in P_develop: P_develop["black"] *= M["black"]
    for k in ("noise", "chroma", "sharpen_amount"): P_out[k] *= M[k]
    P_out["jpeg_q"] = int(round(P_out["jpeg_q"] + (M["jpeg_q_to"] - P_out["jpeg_q"]) * M["jpeg_q_frac"])); P_out["mild"] = M
    return M


def sample(rng, ir, over=None):
    """Draw one camera's output parameters."""
    P = {**PARAMS["ir" if ir else "colour"], **(over or {})}; o = dict(ir=bool(ir))
    for k, v in P.items(): o[k] = rng.uniform(*v) if isinstance(v, tuple) else v
    o["sharpen"] = rng.random() < P["sharpen_p"]; o["jpeg_q"] = int(round(o["jpeg_q"])); o["h264"] = rng.random() < H264_P and shutil.which("ffmpeg") is not None
    o["crf"] = rng.randint(20, 32); o["osd"] = rng.random() < OSD_P; o["osd_layout"] = rng.randint(0, 3); o["osd_seed"] = rng.randint(0, 10**9)
    o["seed"] = rng.randint(0, 10**9)
    return o


def _osd(im, P):
    r = random.Random(P["osd_seed"]); W, H = im.size; d = ImageDraw.Draw(im)
    def font(sz):
        try: return ImageFont.load_default(size=sz)
        except TypeError: return ImageFont.load_default()
    sz = max(10, int(H * r.uniform(0.028, 0.045))); f = font(sz)
    y, mo, dd, hh, mi, ss = r.randint(2023, 2026), r.randint(1, 12), r.randint(1, 28), r.randint(0, 23), r.randint(0, 59), r.randint(0, 59)
    ts = r.choice([f"{y}-{mo:02d}-{dd:02d} {hh:02d}:{mi:02d}:{ss:02d}", f"{dd:02d}/{mo:02d}/{y} {hh:02d}:{mi:02d}:{ss:02d}",
                   f"{mo:02d}-{dd:02d}-{y} {r.choice(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])} {hh:02d}:{mi:02d}:{ss:02d}"])
    name = r.choice(["CAM 0{}".format(r.randint(1, 9)), f"Stall {r.randint(1, 24)}", f"Box {r.randint(1, 12)}", f"IPC{r.randint(1, 16):02d}", f"CH{r.randint(1, 16)}", "Stable"])
    col = (255, 255, 255) if r.random() < 0.85 else (255, 255, 0); st = dict(fill=col, font=f, stroke_width=1, stroke_fill=(0, 0, 0))
    L = P["osd_layout"]; m = int(sz * 0.6)
    if L == 0: d.text((m, m), ts, **st); d.text((W - m - int(sz * 0.6 * len(name)), H - m - sz), name, **st)
    elif L == 1: d.text((W - m - int(sz * 0.62 * len(ts)), m), ts, **st); d.text((m, H - m - sz), name, **st)
    elif L == 2: d.text((m, m), ts, **st); d.text((m, m + int(sz * 1.3)), name, **st)
    else: d.text((m, H - m - sz), f"{ts}  {name}", **st)
    return im


def _h264(a, crf):
    """Intra-coded H.264 round trip through ffmpeg (yuv420p). Returns None if ffmpeg fails."""
    H, W = a.shape[:2]; W2, H2 = W - W % 2, H - H % 2
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "i.png"), os.path.join(td, "o.mp4")
        cv2.imwrite(src, cv2.cvtColor(a[:H2, :W2], cv2.COLOR_RGB2BGR))
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", dst], capture_output=True)
        if r.returncode: return None
        cap = cv2.VideoCapture(dst); ok, f = cap.read(); cap.release()
        if not ok: return None
        out = a.copy(); out[:H2, :W2] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); return out


def apply(im, P, salt=0):
    """8-bit RGB PIL image -> CCTV output. P from sample(); salt changes only the noise (frames of one clip share everything else)."""
    a = np.asarray(im.convert("RGB")).astype(np.float32); nrng = np.random.default_rng(P["seed"] + 104729 * salt)
    if P["ir"]: a = np.repeat(a.mean(axis=2, keepdims=True), 3, axis=2)
    elif P["sat"] != 1.0:
        lum = (a * np.array([.2126, .7152, .0722], np.float32)).sum(axis=2, keepdims=True); a = lum + (a - lum) * P["sat"]
    # fine noise, luminance mostly; slightly correlated (demosaic) like the output of a real ISP
    n = nrng.normal(0, 1, a.shape[:2]).astype(np.float32); n = cv2.GaussianBlur(n, (0, 0), 0.5) * 1.35
    a = a + n[..., None] * P["noise"]
    if P["chroma"] > 0: a = a + cv2.GaussianBlur(nrng.normal(0, 1, a.shape).astype(np.float32), (0, 0), 0.8) * P["noise"] * P["chroma"] * 1.6
    if P["sharpen"]:
        bl = cv2.GaussianBlur(a, (0, 0), P["sharpen_radius"]); a = a + (a - bl) * P["sharpen_amount"]
    a = np.clip(a + 0.5, 0, 255).astype(np.uint8); info = dict(codec="jpeg", q=P["jpeg_q"])
    if P.get("h264"):
        b = _h264(a, P["crf"])
        if b is not None: a = b; info = dict(codec="h264", crf=P["crf"])
    out = Image.fromarray(a)
    if info["codec"] == "jpeg":
        bio = io.BytesIO(); out.save(bio, "JPEG", quality=P["jpeg_q"], subsampling=2); bio.seek(0); out = Image.open(bio).convert("RGB")
    if P["osd"]: out = _osd(out, P)
    return out, info


def augment(im, rng=None, ir=None, over=None):
    """Online augmentation: im (PIL or HxWx3 uint8 RGB), fresh parameters each call. ir=None decides from the image (greyscale -> IR)."""
    rng = rng or random.Random()
    pil = im if isinstance(im, Image.Image) else Image.fromarray(np.asarray(im))
    if ir is None:
        s = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2HSV)[..., 1].mean(); ir = s < 12
    return apply(pil, sample(rng, ir, over))[0]


# ---------------------------------------------------------------- E5 statistics (same definitions as research/experiments/scripts/e5_domain_gap.py)
def noise_sigma(g):
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float); c = cv2.filter2D(g.astype(float), -1, k); H, W = g.shape
    return float(np.sum(np.abs(c[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6 * (W - 2) * (H - 2)))

def blockiness(g):
    d = np.abs(np.diff(g.astype(float), axis=1)); idx = np.arange(d.shape[1]); b = d[:, idx % 8 == 7].mean(); o = d[:, idx % 8 != 7].mean()
    dv = np.abs(np.diff(g.astype(float), axis=0)); idy = np.arange(dv.shape[0]); bv = dv[idy % 8 == 7].mean(); ov = dv[idy % 8 != 7].mean()
    return float((b / (o + 1e-9) + bv / (ov + 1e-9)) / 2)

def img_stats(bgr):
    m = ~(np.abs(bgr.astype(int) - 114).max(2) <= 3); g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lap = cv2.Laplacian(g, cv2.CV_64F); er = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return dict(brightness=float(g[m].mean()), contrast=float(g[m].std()), saturation=float(hsv[..., 1][m].mean()), lap_var=float(lap[er].var()),
                noise_sigma=noise_sigma(g), blockiness=blockiness(g), is_grey=float(hsv[..., 1][m].mean() < 12))

# E5 medians of the real frames (research/06_experiments.md, table E5) - the calibration target
E5_REAL = dict(day=dict(brightness=104, contrast=63.6, saturation=71.3, lap_var=8469, noise_sigma=12.8, blockiness=1.05),
               night=dict(brightness=104, contrast=50.6, saturation=0, lap_var=1349, noise_sigma=1.35, blockiness=1.30),
               wyze=dict(brightness=137, contrast=49.0, saturation=43.0, lap_var=192, noise_sigma=0.85, blockiness=1.17))
E5_SYN_V1 = dict(brightness=105, contrast=44.5, saturation=33.5, lap_var=446, noise_sigma=0.88, blockiness=1.35)
