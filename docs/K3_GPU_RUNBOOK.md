# K3 on the RTX 5090 box: runbook

Box: `ssh bpa@192.168.50.21` (host `mangal`), Ubuntu 24.04, driver 580 (CUDA 13.0), RTX 5090 32 GB, Python 3.12, uv in
`~/.local/bin/uv`, tmux, 32 cores, 123 GB RAM, ~210 GB free disk (95 % used: keep everything under the work dir and watch it).
Another process (`/app/.venv/bin/python3`, ~700 MiB) already uses the GPU: **do not kill it**.
Work dir: `/home/bpa/k8tech/horseAI/noctalo_k3` (its own folder, nothing else in `horseAI` is touched).

What runs there: the K3 ladder = variants B, C, D, E, F, G, H_common_synreal, H_real, H_syn × seeds 0, 1, 2 (27 runs; variant A =
pose_v11m2 already exists and is only evaluated), then the evaluation of all 28 models and one summary table.
Variants: `research/14_keypoint_ablation_plan.md` (B–G), `research/k3_common_points.md` (H: common set C, 11 points).

Commands are numbered; run them in order. `[Mac]` = in Terminal on the Mac, `[5090]` = in the ssh session.

## 0. Probe the machine `[Mac]`
```bash
ssh bpa@192.168.50.21 'hostname; nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; df -h /home/bpa; free -g | head -2; nproc; python3 -V; ~/.local/bin/uv --version; tmux -V'
```
Need: RTX 5090, ≥ 25 GB GPU memory free, ≥ 40 GB disk free.

## 1. Copy code + data from the Mac `[Mac]`, repo root `~/Desktop/dev/noctalo/noctalo-synth-prototype-v0.3`
```bash
bash scripts/k3/pack_for_gpu.sh
```
```bash
ssh bpa@192.168.50.21 'mkdir -p /home/bpa/k8tech/horseAI/noctalo_k3'
```
```bash
rsync -avP out/k3_pack/ bpa@192.168.50.21:/home/bpa/k8tech/horseAI/noctalo_k3/
```
The pack (~1.8 GB) has: K3 code + configs, synthetic v11m2 (images + labels S15/S22/S29/S37), external real ext_real_v1,
eval sets (real CCTV 76 frames, ext test, synthetic val, Mu 2020 1,000 JPEGs, walk demo, Wyze clip), init weights
pose_v1 and the variant A weights pose_v11m2, `PACK_COMMIT` (git commit of the code). Re-running rsync later only sends changes.

## 2. venv + install + checks `[5090]`
```bash
ssh bpa@192.168.50.21
```
```bash
cd /home/bpa/k8tech/horseAI/noctalo_k3 && ~/.local/bin/uv venv --python 3.12 .venv
```
```bash
~/.local/bin/uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 torchvision==0.29.1
```
```bash
~/.local/bin/uv pip install --python .venv/bin/python -r requirements_cuda.txt
```
```bash
.venv/bin/python scripts/k3/check_env.py
```
```bash
.venv/bin/python -m pytest -q scripts/k3/tests
```
Expected: `ALL OK` (RTX 5090 sm_120, sm_120 in the torch arch list, ultralytics 8.4.208, a batch-64 forward/backward with
AMP) and `9 passed`. If the cu130 wheel fails (driver error, no sm_120): fallback
`~/.local/bin/uv pip install --python .venv/bin/python --reinstall --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 torchvision==0.26.0`.

One-minute GPU smoke (builds the H view, 20 batches, then validation):
```bash
.venv/bin/python scripts/k3/train_k3.py configs/k3/variant_H_common_synreal.yaml --smoke --device 0 2>&1 | tail -3
```
Last line must show `"loss_finite": true`.

## 3. Start the ladder in tmux `[5090]`
```bash
cd /home/bpa/k8tech/horseAI/noctalo_k3 && tmux new -s k3
```
inside tmux:
```bash
bash scripts/k3/train_all.sh
```
Detach: `Ctrl-b` then `d` (training keeps running after you close ssh). Re-attach later: `tmux attach -t k3`.
Without tmux (alternative): `nohup bash scripts/k3/train_all.sh > runs/k3_logs/nohup.out 2>&1 &`

- Order: seed 0 of all 9 variants, then seed 1, then seed 2. After the seed-0 round we already have a full comparison.
- Resumable: if anything stops (crash, reboot, Ctrl-c), just run `bash scripts/k3/train_all.sh` again: finished runs are skipped,
  an interrupted run continues from its `weights/last.pt` (same real-image draws per epoch).
- Settings (env vars): `BATCH=64 WORKERS=16 CACHE=ram DEVICE=0 MIN_FREE_GB=25`; only one variant/seed:
  `VARIANTS="H_common_synreal" SEEDS="0" bash scripts/k3/train_all.sh`.
- It stops itself if disk free < 25 GB. Each finished run keeps best.pt + last.pt (~50 MB); periodic epoch checkpoints are deleted.
- Time [ENGINEERING ESTIMATE, not measured]: ~20–40 min per run (54 epochs × 1,926 images; H_syn 963), so ~3–6 h for the
  seed-0 round and ~9–18 h for all 27. The first epoch of B_s0 gives the real number (see step 4).

## 4. Progress `[5090]`
```bash
cd /home/bpa/k8tech/horseAI/noctalo_k3 && tail -n 5 runs/k3_logs/train_all.log && column -t -s $'\t' runs/k3_logs/ladder.tsv
```
Current run (epoch, losses) and its per-epoch metrics:
```bash
R=$(ls -t runs/k3_logs/*_s?.log | head -1); echo $R; tail -c 3000 $R | tr '\r' '\n' | grep -v '^\s*$' | tail -4
```
```bash
R=$(ls -td runs/k3/*_s? | head -1); echo $R; cut -d, -f1,2,9,10,11 $R/results.csv | tail -3
```
GPU and disk:
```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv; df -h /home/bpa | tail -1
```
Low GPU utilisation (< 50 %) means the CPU data pipeline is the limit; that is expected with mosaic, nothing to fix.

## 5. Evaluate + summary `[5090]`
After the ladder (or after the seed-0 round, in a second tmux window `Ctrl-b c`; it is incremental, run it again later):
```bash
cd /home/bpa/k8tech/horseAI/noctalo_k3 && bash scripts/k3/eval_all.sh
```
~1–2 min per model. Writes `runs/k3_eval/<run>.json` and `runs/k3_eval/SUMMARY.md` and prints the summary.

## 6. What to paste back in the chat
```bash
cd /home/bpa/k8tech/horseAI/noctalo_k3 && cat runs/k3_eval/SUMMARY.md && column -t -s $'\t' runs/k3_logs/ladder.tsv
```
plus, only if something failed: the output of `check_env.py`, or `tail -n 40 runs/k3_logs/<run>.log` of the failed run.
To bring everything back to the Mac for the report (`[Mac]`, repo root; ~1.5 GB, weights included):
```bash
rsync -avP --exclude 'weights/epoch*' bpa@192.168.50.21:/home/bpa/k8tech/horseAI/noctalo_k3/runs/k3 bpa@192.168.50.21:/home/bpa/k8tech/horseAI/noctalo_k3/runs/k3_eval bpa@192.168.50.21:/home/bpa/k8tech/horseAI/noctalo_k3/runs/k3_logs runs/
```

## If the box were Windows / WSL
- Use WSL2 Ubuntu, not native Windows: run every `[5090]` command inside WSL; keep the work dir on the Linux filesystem
  (`~/...`), not under `/mnt/c` (10× slower image reads).
- The NVIDIA driver is the Windows one; inside WSL do **not** install a Linux driver. `nvidia-smi` works in WSL if the driver
  is recent; the torch wheels are the same Linux ones.
- `rsync` target becomes the WSL host (needs sshd inside WSL) or copy the pack with `scp -r` to Windows and `cp` it into WSL.
- Native Windows python would need `WORKERS=0`–`8` and different shell scripts (`train_all.sh` is bash): not supported here.
