"""K3: train one keypoint-set ablation variant (configs/k3/variant_<X>.yaml) with the schema-masked loss and 50/50 mixing.

  python scripts/k3/train_k3.py configs/k3/variant_B.yaml --device 0            # full run (NVIDIA)
  python scripts/k3/train_k3.py configs/k3/variant_B.yaml --smoke --device mps  # 1 epoch, 20 batches, finite-loss check

What differs from stock Ultralytics (everything else = the pose_v11m2 recipe):
  * masked_pose.install(): points a source does not define (v = 3 in the view labels) get no coordinate and no
    visibility loss, survive augmentation, and are ignored by OKS validation;
  * MixSampler: each epoch = every synthetic train frame + a draw of real images (without replacement) so that the
    epoch is `real_fraction` real; the draw depends only on (draw_seed, epoch) and the real pool;
  * head init by keypoint NAME from the S22 checkpoint (runs/pose_v1 best.pt): rows of cv4_kpts / cv4_sigma (and the
    one2one copies) are copied for points the set shares with S22, new points keep their random init.
Output: <project>/<variant>/ (Ultralytics run) + k3_run.json (config, view summary, commit, draws per epoch).
"""
import argparse, hashlib, json, math, os, random, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import build_views  # noqa: E402
import masked_pose  # noqa: E402

SC = json.loads((ROOT / "configs/schema_candidates.json").read_text())


class MixSampler(torch.utils.data.Sampler):
    """All synthetic indices + a per-epoch draw of real indices; shuffled together. Epoch = number of __iter__ calls."""

    def __init__(self, syn_idx, real_idx, real_fraction=0.5, draw_seed=0, max_items=None):
        self.syn, self.real = list(syn_idx), list(real_idx)
        self.n_real = min(len(self.real), int(round(len(self.syn) * real_fraction / max(1e-9, 1 - real_fraction))))
        self.seed, self.max_items, self.epoch, self.log = draw_seed, max_items, 0, []

    def __len__(self):
        n = len(self.syn) + self.n_real
        return min(n, self.max_items) if self.max_items else n

    def __iter__(self):
        r = random.Random(f"k3-draw-{self.seed}-{self.epoch}")
        draw = r.sample(self.real, self.n_real)
        order = self.syn + draw
        random.Random(f"k3-order-{self.seed}-{self.epoch}").shuffle(order)
        if self.max_items:
            order = order[: self.max_items]
        self.log.append(dict(epoch=self.epoch, n=len(order), real=sum(i in set(draw) for i in order),
                             draw_sha1=hashlib.sha1(",".join(map(str, sorted(draw))).encode()).hexdigest()[:12]))
        self.epoch += 1
        return iter(order)


def transfer_head(model, src_model, src_names, dst_names):
    """Copy keypoint-head rows by name (cv4_kpts: K*3 rows, cv4_sigma: K*2 rows, also one2one_*)."""
    hd, hs = model.model[-1], src_model.model[-1]
    sd = dict(hs.named_parameters()); ks, kd = len(src_names), len(dst_names)
    pairs = [(src_names.index(n), j) for j, n in enumerate(dst_names) if n in src_names]
    done = []
    with torch.no_grad():
        for name, p in hd.named_parameters():
            if not any(t in name for t in ("cv4_kpts", "cv4_sigma")) or name not in sd: continue
            q = sd[name]; per = 3 if "kpts" in name else 2
            if q.shape[0] != ks * per or p.shape[0] != kd * per: continue
            for i, j in pairs:
                p[j * per:(j + 1) * per] = q[i * per:(i + 1) * per].to(p.dtype)
            done.append(name)
    return dict(copied_points=[dst_names[j] for _, j in pairs], new_points=[n for n in dst_names if n not in src_names], params=done)


def make_trainer_cls(cfg, smoke_batches=None):
    from ultralytics.data.build import InfiniteDataLoader, seed_worker
    from ultralytics.models.yolo.pose import PoseTrainer

    set_names = SC["sets"][build_views.SETKEY[cfg["set"]]]["names"]
    src_names = SC["sets"][cfg["train"].get("init_names", "S22_current")]["names"]

    class K3Trainer(PoseTrainer):
        k3_info = {}

        def get_model(self, cfg_=None, weights=None, verbose=True):
            model = super().get_model(cfg_, weights, verbose)
            if weights is not None:
                K3Trainer.k3_info["head_transfer"] = transfer_head(model, weights, src_names, set_names)
            return model

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode != "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            ds = self.build_dataset(dataset_path, mode, batch_size)
            real = [i for i, f in enumerate(ds.im_files) if f"{os.sep}real_train{os.sep}" in f]
            syn = [i for i, f in enumerate(ds.im_files) if f"{os.sep}syn_train{os.sep}" in f]
            assert len(real) + len(syn) == len(ds.im_files) and syn and real, (len(syn), len(real), len(ds.im_files))
            mx = cfg["mix"]
            smp = MixSampler(syn, real, mx["real_fraction"], mx["draw_seed"], max_items=smoke_batches * batch_size if smoke_batches else None)
            K3Trainer.k3_info.update(sampler=smp, n_syn=len(syn), n_real_pool=len(real), n_real_per_epoch=smp.n_real)
            g = torch.Generator(); g.manual_seed(cfg["train"].get("seed", 0))
            nw = min(os.cpu_count() or 1, self.args.workers)
            return InfiniteDataLoader(dataset=ds, batch_size=batch_size, sampler=smp, shuffle=False, num_workers=nw,
                                      prefetch_factor=4 if nw > 0 else None, pin_memory=False, collate_fn=getattr(ds, "collate_fn", None),
                                      worker_init_fn=seed_worker, generator=g, drop_last=False)

    return K3Trainer


def git_sha():
    try: return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception: return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--device", default="0"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-batches", type=int, default=20); ap.add_argument("--rebuild-view", action="store_true")
    ap.add_argument("--seed", type=int, default=None); ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    cfg = build_views.load_cfg(a.config); X = cfg["variant"]; tc = dict(cfg["train"])
    if a.seed is not None: tc["seed"] = a.seed
    view = ROOT / "datasets/k3_views" / X
    if a.rebuild_view or not (view / "data.yaml").exists():
        build_views.build(cfg)
    masked_pose.install()
    sb = a.smoke_batches if a.smoke else None
    T = make_trainer_cls(cfg, sb)
    name = a.name or (f"{X}_smoke" if a.smoke else f"{X}_s{tc['seed']}")
    project = ROOT / ("runs/k3_smoke" if a.smoke else tc.get("project", "runs/k3"))
    losses = []

    def on_batch_end(tr):
        li = tr.loss_items.detach().float().cpu() if hasattr(tr.loss_items, "detach") else torch.tensor(tr.loss_items)
        losses.append(li.tolist())

    args = dict(model=str(ROOT / tc["model"]), data=str(view / "data.yaml"), epochs=1 if a.smoke else tc["epochs"], imgsz=tc["imgsz"],
                batch=tc["batch"], device=a.device, workers=0 if a.smoke else tc["workers"], cache=False if a.smoke else tc["cache"],
                seed=tc["seed"], deterministic=tc["deterministic"], close_mosaic=tc["close_mosaic"], patience=tc["patience"],
                save_period=-1 if a.smoke else tc["save_period"], project=str(project), name=name, exist_ok=True, plots=not a.smoke,
                amp=not a.smoke)
    t0 = time.time()
    tr = T(overrides=args)
    tr.add_callback("on_train_batch_end", on_batch_end)
    tr.train()
    info = dict(T.k3_info); smp = info.pop("sampler", None)
    L = np.array(losses, float) if losses else np.zeros((0, 0))
    res = dict(variant=X, config=a.config, config_sha1=hashlib.sha1(Path(a.config).read_bytes()).hexdigest(), commit=git_sha(),
               view=json.loads((view / "view_summary.json").read_text()), smoke=a.smoke, device=a.device, seed=tc["seed"],
               args=args, seconds=round(time.time() - t0, 1), batches=len(losses), loss_finite=bool(L.size and np.isfinite(L).all()),
               loss_first=L[0].tolist() if len(L) else None, loss_last=L[-1].tolist() if len(L) else None,
               draws=smp.log if smp else None, **info)
    out = Path(tr.save_dir) / "k3_run.json"; out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("variant", "batches", "loss_finite", "loss_first", "loss_last", "seconds")}))
    return res


if __name__ == "__main__":
    main()
