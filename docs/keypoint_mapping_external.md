# Keypoint mapping: external datasets → NOCTALO-22

Checked 2026-12-13 on the downloaded files. Machine-readable map: `keypoint_maps.json`. Overlays with point indices: `_preview/09_keypoint_indices.jpg`.

Rule: a point that is not in the table gets v=0 and is masked from the loss. Do not fill it from a "similar" point.

## Summary

| Dataset | Points | Usable for NOCTALO-22 | Missing | Do not map |
|---|---|---|---|---|
| AP-10K / APTv2 (17) | 17 | **13** (eyes, nose, tail_base, carpus, hooves, stifle, hock) | poll, shoulders, ears, withers, croup, tail_tip | **neck (3), shoulder (5, 8)**: different landmarks |
| Animal-Pose (20) | 20 | **17** (eyes, nose, ears, tail_base, carpus, hooves, stifle, hock, withers) | poll, shoulders, croup, tail_tip | front elbow, throat |
| Horse-30 (22, one side) | 22 | **12** (1 eye, nose, near shoulder, 4 carpus/hoof, near stifle, 2 hocks, 2 hind hooves, withers) | left eye, poll, tail_base, left shoulder/stifle, ears, croup, tail_tip | Hip, Ischium, fetlocks, Girth, Elbow, Midshoulder |
| Mu 2020 synthetic / TigDog (18) | 18 | **15** (nose only approx = chin) | poll, ears, withers, croup, tail_tip | index 7 (rump point, unnamed) |
| VarenPoser (21) | 21 | about 15 after naming | poll, withers, shoulders | neck side point |
| PFERD (132 markers, 3D) | 132 | **21** (all except tail_tip; eyes from temple markers) | tail_tip | — |
| AwA-Pose (39 names) | 39 | names include ear end, tail end, knees, paws; not checked on images (AwA2 images not downloaded) | — | — |

## Findings that matter

1. **AP-10K "neck" is not our `neck`.** In NOCTALO, index 3 is the poll (between the ears). In AP-10K horses it sits halfway down the neck: position along eye→shoulder is 0.53 (median, 176 horses), against 0.17 in our v0.10s labels (987 horses). Our spec (section 2) calls this mapping "approximate"; the data say it is a different landmark, 30–40 cm away on a horse.
2. **AP-10K "shoulder" on horses is the elbow.** Ratio shoulder→carpus / carpus→hoof is 0.93 in AP-10K (293 legs) and 1.01 for the Animal-Pose *elbow* (964 legs), against 1.90 for our shoulder joint (2,041 legs). So AP-10K annotators put "shoulder" where the leg leaves the body.
3. Consequences:
   - Do not mix AP-10K / APTv2 labels for indices 3, 5, 8 into NOCTALO training; set them to v=0.
   - A model trained on AP-10K and evaluated on our labels will show a fixed error on 3, 5, 8. Exclude those points from any zero-shot comparison.
   - Using AP-10K weights only as initialisation is fine; fine-tuning on our labels moves those heads.
   - Spec 0.5 section 2 should change "приблизительное" to "different landmark" for neck and shoulder.
4. **AP-10K "elbow" = our carpus, "hip" = stifle, "knee" = hock** on horses: confirmed on the overlays, as the spec says.
5. **Animal-Pose** is the closest real schema: it has withers and tail base. Its ears are marked at the top of the ear (good for our ear tips, check a few more). Front "elbow" is the true elbow (we have none). Back "elbow" = stifle, back "knee" = hock.
6. **Horse-30** labels only the near side; all 4,491 frames with nose and ischium face right, so the camera sees the horse's right side: near = RIGHT (corrected 2026-12-16; the earlier "near = left" was wrong and swapped L/R in the map). "Foot" is the ground contact of the hoof; our hoof point is the front of the coronet, a few cm higher. Hip (tuber coxae) and Ischium are not croup / tail base.
7. **Mu 2020 synthetic**: 18 points are fixed mesh vertices (indices in the json). The nose is the chin. Index 7 sits on the rump and has no name in the repo. Left/right order is not verified.
8. **PFERD** has markers for almost every NOCTALO point, in 3D, so it can check our rig after retargeting: poll, ear tops, nostrils, shoulder/carpal/stifle/hock joints, hoof fronts, tail base. Withers ≈ `C_Back_1`, croup ≈ `C_Back_5` (judged from marker heights on one frame). Markers sit on the skin, so joint centres lie 2–8 cm deeper.

## What this means in practice
- For pretraining on real images: Animal-Pose horse (17 points) is the best label source; AP-10K adds 13 points.
- No external set has `croup` or `tail_tip` labelled on real images. Those two stay synthetic-only, and `neck` (poll) is only in PFERD.
- For the stall-8 scheme from the horse-stall-team archive (nose, poll, withers, tail_base, 4 hooves): only PFERD has all 8. Animal-Pose has 7 (no poll), AP-10K 6 (no poll, no withers), Horse-30 4 (nose, withers, 2 hooves).
