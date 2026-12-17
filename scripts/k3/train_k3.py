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

import build_views  # noqa: E402
import masked_pose  # noqa: E402

SC = build_views.SC                      # schema_candidates.json + schema_common.json (set C)


class MixSampler(torch.utils.data.Sampler):
    """All synthetic indices + a per-epoch draw of real indices; shuffled together. Epoch = number of __iter__ calls."""

    def __init__(self, syn_idx, real_idx, real_fraction=0.5, draw_seed=0, max_items=None, epoch_images=None):
        self.syn, self.real = list(syn_idx), list(real_idx)
        if epoch_images and not self.syn:            # real only (H_real): a fixed number of real images per epoch
            self.n_real = min(len(self.real), int(epoch_images))
        elif not self.real or real_fraction <= 0:    # synthetic only (H_syn)
            self.n_real = 0
        else:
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


def transfer_head(model, src_model, src_names, dst_names, check=True):
    """Initialise the keypoint branch of the Pose26 head from the S22 checkpoint, by keypoint NAME.

    The branch is cv4 (2 convs per scale, width c4 = max(ch0 // 4, 5 K)) -> cv4_kpts (3 K rows) / cv4_sigma (2 K rows), plus the
    one2one_* copies. Its width depends on K (S22: 110, S15: 75, S29: 145, S37: 185), so Ultralytics' shape-matched loading skips
    the whole cv4 trunk for every set but S22. Here:
      * narrower set (S15): the branch is rebuilt at the source width, so the trunk transfers exactly;
      * wider set (S29/S37): function-preserving widening: the first c_src channels are the source channels, weights from the
        new channels into the old ones and into the copied output rows are zero, the new channels keep their random init;
      * output rows of points shared with S22 are copied; new points keep their random rows.
    With check=True the copied rows are compared with the source model on a random image (max abs diff, should be ~0)."""
    import copy
    import torch.nn as nn
    from ultralytics.nn.modules.conv import Conv
    hd, hs = model.model[-1], src_model.model[-1]
    c_src = hs.cv4[0][0].conv.out_channels; c_dst0 = hd.cv4[0][0].conv.out_channels
    pre = [""] + (["one2one_"] if hasattr(hd, "one2one_cv4") and hd.one2one_cv4 is not None else [])
    if c_dst0 < c_src:
        ch = [s[0].conv.in_channels for s in hd.cv4]
        for pf in pre:
            trunk = nn.ModuleList(nn.Sequential(Conv(x, c_src, 3), Conv(c_src, c_src, 3)) for x in ch)
            for a, b in zip(trunk.modules(), getattr(hs, pf + "cv4").modules()):   # same BN eps / momentum as the source
                if isinstance(a, nn.BatchNorm2d): a.eps, a.momentum = b.eps, b.momentum
            setattr(hd, pf + "cv4", trunk)
            setattr(hd, pf + "cv4_kpts", nn.ModuleList(nn.Conv2d(c_src, hd.nk, 1) for _ in ch))
            setattr(hd, pf + "cv4_sigma", nn.ModuleList(nn.Conv2d(c_src, hd.nk_sigma, 1) for _ in ch))
    c_dst = hd.cv4[0][0].conv.out_channels; c = c_src
    sd_s, sd_d = hs.state_dict(), hd.state_dict()
    pairs = [(src_names.index(n), j) for j, n in enumerate(dst_names) if n in src_names]
    done = []
    with torch.no_grad():
        for name, p in sd_d.items():
            if name not in sd_s: continue
            q = sd_s[name].to(p.dtype); parts = name.split(".")
            if parts[0] in ("cv4", "one2one_cv4"):
                if p.dim() == 0: p.copy_(q)
                elif parts[2] == "1" and p.dim() == 4: p[:c, :c] = q; p[:c, c:] = 0
                else: p[:c] = q
                done.append(name)
            elif parts[0] in ("cv4_kpts", "cv4_sigma", "one2one_cv4_kpts", "one2one_cv4_sigma"):
                per = 3 if "kpts" in parts[0] else 2
                for i, j in pairs:
                    if p.dim() == 4: p[j * per:(j + 1) * per, :c] = q[i * per:(i + 1) * per]; p[j * per:(j + 1) * per, c:] = 0
                    else: p[j * per:(j + 1) * per] = q[i * per:(i + 1) * per]
                done.append(name)
    info = dict(copied_points=[dst_names[j] for _, j in pairs], new_points=[n for n in dst_names if n not in src_names],
                width_src=c_src, width_set=c_dst0, width_used=c_dst, rebuilt=c_dst0 < c_src, n_tensors=len(done))
    if check:
        ms, md = copy.deepcopy(src_model).float().eval(), copy.deepcopy(model).float().eval()
        outs = {}
        def hook(tag):
            def f(_m, _i, o): outs.setdefault(tag, []).append(o.detach())
            return f
        hh = []
        for tag, mm in (("s", ms), ("d", md)):
            h_ = mm.model[-1]
            for pf in pre:
                for k_ in ("cv4_kpts", "cv4_sigma"):
                    for conv in getattr(h_, pf + k_): hh.append(conv.register_forward_hook(hook((tag, pf + k_))))
        x = torch.rand(1, 3, 320, 320, generator=torch.Generator().manual_seed(0))
        with torch.no_grad(): ms(x); md(x)
        for h_ in hh: h_.remove()
        diff, ncmp = 0.0, 0
        for (tag, k_), lst in outs.items():
            if tag != "s" or ("d", k_) not in outs: continue
            per = 3 if "kpts" in k_ else 2
            for a, b in zip(lst, outs[("d", k_)]):
                for i, j in pairs:
                    diff = max(diff, float((a[:, i * per:(i + 1) * per] - b[:, j * per:(j + 1) * per]).abs().max())); ncmp += 1
        info["check_max_abs_diff"], info["check_n_compared"] = diff, ncmp
        assert ncmp > 0 and diff < 1e-4, f"head transfer changed the shared points: max diff {diff}, compared {ncmp}"
    return info


def make_trainer_cls(cfg, smoke_batches=None):
    from ultralytics.data.build import InfiniteDataLoader, seed_worker
    from ultralytics.models.yolo.pose import PoseTrainer

    set_names = SC["sets"][build_views.SETKEY[cfg["set"]]]["names"]
    src_names = SC["sets"][cfg["train"].get("init_names", "S22_current")]["names"]

    class K3Trainer(PoseTrainer):
        k3_info = {}

        def get_model(self, cfg=None, weights=None, verbose=True):  # noqa: A002 (Ultralytics calls it with cfg=)
            if weights is not None and getattr(self.args, "resume", None):   # resume: the checkpoint's own (already transferred) layout
                import copy
                model = copy.deepcopy(weights).float()
                for p_ in model.parameters(): p_.requires_grad_(True)
                K3Trainer.k3_info["head_transfer"] = "resumed from checkpoint (transfer done at the run's start)"
                return model
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if weights is not None:
                K3Trainer.k3_info["head_transfer"] = transfer_head(model, weights, src_names, set_names)
            return model

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode != "train":
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            ds = self.build_dataset(dataset_path, mode, batch_size)
            real = [i for i, f in enumerate(ds.im_files) if f"{os.sep}real_train{os.sep}" in f]
            syn = [i for i, f in enumerate(ds.im_files) if f"{os.sep}syn_train{os.sep}" in f]
            assert len(real) + len(syn) == len(ds.im_files) and (syn or real), (len(syn), len(real), len(ds.im_files))
            mx = cfg["mix"]
            smp = MixSampler(syn, real, mx["real_fraction"], mx["draw_seed"], max_items=smoke_batches * batch_size if smoke_batches else None,
                             epoch_images=mx.get("epoch_images"))
            K3Trainer.k3_info.update(sampler=smp, n_syn=len(syn), n_real_pool=len(real), n_real_per_epoch=smp.n_real)
            g = torch.Generator(); g.manual_seed(int(self.args.seed))   # per-run seed (was the config default: all seeds trained identically)
            nw = min(os.cpu_count() or 1, self.args.workers)
            return InfiniteDataLoader(dataset=ds, batch_size=batch_size, sampler=smp, shuffle=False, num_workers=nw,
                                      prefetch_factor=4 if nw > 0 else None, pin_memory=False, collate_fn=getattr(ds, "collate_fn", None),
                                      worker_init_fn=seed_worker, generator=g, drop_last=False)

    return K3Trainer


def git_sha():
    try: return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:                                   # GPU box: no git checkout, pack_for_gpu.sh writes PACK_COMMIT
        f = ROOT / "PACK_COMMIT"
        return f.read_text().strip() if f.exists() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--device", default="0"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-batches", type=int, default=20); ap.add_argument("--rebuild-view", action="store_true")
    ap.add_argument("--seed", type=int, default=None); ap.add_argument("--name", default=None)
    ap.add_argument("--batch", type=int, default=None); ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--cache", default=None, help="false | ram | disk"); ap.add_argument("--project", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override (tests only)")
    ap.add_argument("--resume", action="store_true", help="continue <project>/<name>/weights/last.pt if it exists")
    a = ap.parse_args(argv)
    cfg = build_views.load_cfg(a.config); X = cfg["variant"]; tc = dict(cfg["train"])
    if a.seed is not None: tc["seed"] = a.seed
    if a.epochs is not None: tc["epochs"] = a.epochs
    if a.batch is not None: tc["batch"] = a.batch
    if a.workers is not None: tc["workers"] = a.workers
    if a.cache is not None: tc["cache"] = {"false": False, "true": "ram"}.get(a.cache.lower(), a.cache)
    if a.project is not None: tc["project"] = a.project
    view = ROOT / "datasets/k3_views" / X
    if a.rebuild_view or not (view / "data.yaml").exists():
        build_views.build(cfg)
    masked_pose.install()
    sb = a.smoke_batches if a.smoke else None
    T = make_trainer_cls(cfg, sb)
    name = a.name or (f"{X}_smoke" if a.smoke else f"{X}_s{tc['seed']}")
    project = Path(ROOT / ("runs/k3_smoke" if a.smoke else tc.get("project", "runs/k3")))
    losses, loss_names = [], []

    def on_batch_end(tr):
        li = tr.loss_items                                   # tensor (older Ultralytics) or dict name -> value (8.4)
        if isinstance(li, dict):
            loss_names[:] = list(li)
            li = [float(v.detach().float().cpu()) if hasattr(v, "detach") else float(v) for v in li.values()]
        else:
            li = (li.detach().float().cpu() if hasattr(li, "detach") else torch.as_tensor(li, dtype=torch.float32)).flatten().tolist()
            loss_names[:] = list(getattr(tr, "loss_names", []))
        losses.append(li)

    args = dict(model=str(ROOT / tc["model"]), data=str(view / "data.yaml"), epochs=(a.epochs or 1) if a.smoke else tc["epochs"], imgsz=tc["imgsz"],
                batch=tc["batch"], device=a.device, workers=0 if a.smoke else tc["workers"], cache=False if a.smoke else tc["cache"],
                seed=tc["seed"], deterministic=tc["deterministic"], close_mosaic=0 if a.smoke else tc["close_mosaic"], patience=tc["patience"],
                save_period=-1 if a.smoke else tc["save_period"], project=str(project), name=name, exist_ok=True, plots=not a.smoke,
                amp=not a.smoke)
    last = project / name / "weights" / "last.pt"
    resumed = bool(a.resume and last.exists())
    if resumed:
        ep = torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1)
        if ep < 0:                                          # training finished (Ultralytics strips last.pt), only k3_run.json is missing
            res = dict(variant=X, config=a.config, commit=git_sha(), seed=tc["seed"], args=args, resumed=True,
                       note="training had finished; k3_run.json written afterwards by --resume (no loss log)")
            (project / name / "k3_run.json").write_text(json.dumps(res, indent=1, default=str)); print(json.dumps(res)[:300]); return res
        args["resume"] = str(last)
    t0 = time.time()
    tr = T(overrides=args)
    tr.add_callback("on_train_batch_end", on_batch_end)

    def on_pretrain_end(t):                                  # a resumed run continues the per-epoch real draws where it stopped
        smp_ = T.k3_info.get("sampler")
        if smp_ is not None:
            smp_.epoch = t.start_epoch
    tr.add_callback("on_pretrain_routine_end", on_pretrain_end)
    tr.train()
    info = dict(T.k3_info); smp = info.pop("sampler", None)
    L = np.array(losses, float) if losses else np.zeros((0, 0))
    res = dict(variant=X, config=a.config, config_sha1=hashlib.sha1(Path(a.config).read_bytes()).hexdigest(), commit=git_sha(),
               view=json.loads((view / "view_summary.json").read_text()), smoke=a.smoke, device=a.device, seed=tc["seed"],
               args=args, resumed=resumed, seconds=round(time.time() - t0, 1), batches=len(losses), loss_finite=bool(L.size and np.isfinite(L).all()), loss_names=loss_names,
               loss_first=L[0].tolist() if len(L) else None, loss_last=L[-1].tolist() if len(L) else None,
               draws=smp.log if smp else None, **info)
    out = Path(tr.save_dir) / "k3_run.json"; out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("variant", "batches", "loss_finite", "loss_first", "loss_last", "seconds")}))
    return res


if __name__ == "__main__":
    main()
