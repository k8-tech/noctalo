# Brief for research agents (NOCTALO-22)

Owner: Master of IT student (Monash). Goal: computer vision for horses in individual stalls (boxes) seen by ordinary stable CCTV cameras (1080p-4MP, wide 2.8-4 mm lens with barrel distortion, mounted high in a corner/above a wall, H.264/H.265, auto IR night mode greyscale, timestamp overlay). Downstream: behaviour time budgets (feeding/foraging, resting, lying, moving, "unstable"/discomfort) for welfare/pain monitoring.

NOCTALO-22 = his Blender (bpy, Cycles, Metal on Mac M4 16GB) synthetic generator: one rigged horse mesh, 21 coats, 43 hand-made poses + 14 clips, 25 stall templates + 1 reference stall built from real photos, 20 light presets incl. night IR, surveillance degradation model, crops/occlusion, 22 keypoints (AP-10K 17 order + l_ear,r_ear,withers,croup,tail_tip), YOLO-pose labels + truth JSON. ~40 s/frame.
Current results (pose_v1, yolo26s-pose, 900 synthetic train frames, 145 epochs on MPS): synthetic val pose mAP50 0.455; REAL frames (76 labelled, 3 videos: day overhead, night IR overhead, Wyze corner cam with rugged horse) pose mAP50 0.022, detection 39.5%, PCK@0.1 0.263. Huge sim-to-real gap. Training compute later: NVIDIA GPU.
Key papers already known: Mu et al. CVPR 2020 "Learning from Synthetic Animals" (CC-SSL); Martin-Cirera et al. 2024 Biosystems Eng. 242 (transformer vs LSTM behaviour time budget in boxed horses, 9 keypoints, HRNet-32, 2 fps). PDFs in /mnt/project-files/.

Rules:
- Write reports in RUSSIAN (technical terms, names, code, file names in English). Markdown.
- Never invent numbers, citations, URLs or licences. Every claim about a paper/dataset/model gets a link you actually verified (WebSearch/WebFetch). If unsure, say "не проверено".
- Today is 2026-12-10: check current versions, links still alive, licences.
- /mnt/project-files is a network mount: write only your own file(s) under /mnt/project-files/research/, use trailing slash for the dir, never search the whole folder, re-read your file ~10 s after writing to confirm.
- huggingface.co is blocked from the shell in this container (web search/fetch may still work); github and pypi work.
- Final message back to me: 10-20 line summary of key findings + the file path.
