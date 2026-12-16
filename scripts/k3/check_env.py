"""K3: check the training venv on the NVIDIA box before the ladder.   python scripts/k3/check_env.py [--device 0]

Prints torch / CUDA / GPU (name, sm, free memory, other processes), checks that this torch build has kernels for the GPU's
arch (RTX 5090 = sm_120), imports ultralytics + the K3 modules, runs a tiny conv forward/backward under AMP, then one
forward/backward of the real init model (runs/pose_v1/train/weights/best.pt, YOLO26s-pose) at batch 64 x 640 under AMP
and reports peak memory. Also: disk free under the repo, RAM, CPU count. Exit code 1 on any failure."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/k3"))
ok = True


def say(k, v, good=True):
    global ok
    ok &= bool(good)
    print(f"{'OK ' if good else 'BAD'} {k:28s} {v}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="0"); ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    say("python", sys.version.split()[0], sys.version_info[:2] >= (3, 10))
    import torch
    say("torch", f"{torch.__version__} (CUDA build {torch.version.cuda})")
    say("cuda available", torch.cuda.is_available(), torch.cuda.is_available())
    if not torch.cuda.is_available(): return finish()
    d = int(a.device); torch.cuda.set_device(d)
    cap = torch.cuda.get_device_capability(d); arch = f"sm_{cap[0]}{cap[1]}"
    say("gpu", f"{torch.cuda.get_device_name(d)} {arch}")
    archs = torch.cuda.get_arch_list(); say("torch arch list has gpu arch", f"{arch} in {archs}", arch in archs or f"compute_{cap[0]}{cap[1]}" in archs)
    free, tot = torch.cuda.mem_get_info(d); say("gpu memory free / total", f"{free / 2**30:.1f} / {tot / 2**30:.1f} GiB", free > 8 * 2**30)
    try:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        say("other gpu processes", q.replace("\n", " | ") or "none")
    except Exception as e:
        say("nvidia-smi", repr(e))
    import ultralytics
    say("ultralytics", ultralytics.__version__, ultralytics.__version__ == "8.4.208")
    import masked_pose, build_views, train_k3  # noqa: F401
    masked_pose.install(); say("k3 modules + masked loss", "imported, installed")
    # tiny AMP step
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(16, 1)).cuda()
    opt = torch.optim.SGD(m.parameters(), lr=0.01); sc = torch.amp.GradScaler("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        loss = m(torch.randn(8, 3, 64, 64, device="cuda")).float().pow(2).mean()
    sc.scale(loss).backward(); sc.step(opt); sc.update(); torch.cuda.synchronize()
    say("tiny AMP forward/backward", f"loss {float(loss):.4f}", torch.isfinite(loss).item())
    # real model, batch x 640
    w = ROOT / "runs/pose_v1/train/weights/best.pt"
    if w.exists():
        from ultralytics import YOLO
        net = YOLO(str(w)).model.float().cuda().train()
        for p in net.parameters(): p.requires_grad_(True)
        torch.cuda.reset_peak_memory_stats(d); t0 = time.time()
        x = torch.rand(a.batch, 3, 640, 640, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x)
            flat = [o for o in (out.values() if isinstance(out, dict) else out if isinstance(out, (list, tuple)) else [out])]
            flat = [t for o in flat for t in (o.values() if isinstance(o, dict) else o if isinstance(o, (list, tuple)) else [o]) if torch.is_tensor(t)]
            loss = sum(t.float().mean() for t in flat)
        loss.backward(); torch.cuda.synchronize()
        pk = torch.cuda.max_memory_allocated(d) / 2**30
        say(f"YOLO26s-pose fwd/bwd b{a.batch}x640", f"{time.time() - t0:.2f} s, peak {pk:.1f} GiB (training adds the loss / optimizer: plan ~1.5x)", torch.isfinite(loss).item())
    else:
        say("init weights", f"{w} missing", False)
    return finish()


def finish():
    du = shutil.disk_usage(ROOT); say("disk free (repo)", f"{du.free / 2**30:.0f} GiB", du.free > 30 * 2**30)
    try:
        mem = dict(l.split(":", 1) for l in open("/proc/meminfo").read().splitlines()); say("RAM available", mem["MemAvailable"].strip())
    except Exception:
        pass
    say("cpu count", os.cpu_count())
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
