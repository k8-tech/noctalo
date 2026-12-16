# K3-H: common keypoint set C

Instances: aptv2 3,458, ap10k 217, animal_pose 960, horse30 7,896, mu2020 10,000, NOCTALO v11m2 1,112.
Cell = share of instances with the point labelled (v > 0); `–` = source does not define it; `far*` = one-sided source (Horse-30 labels the near = right side only), far-side point masked.

| point | aptv2 | ap10k | animal_pose | horse30 | mu2020 | v11m2 syn | approx in | C |
|---|---|---|---|---|---|---|---|---|
| l_eye | 0.79 | 0.74 | 0.64 | far* | 0.94 | 1.00 | – | **C** |
| r_eye | 0.72 | 0.64 | 0.64 | 0.79 | 0.94 | 0.99 | – | **C** |
| nose | 0.82 | 0.97 | 0.90 | 0.79 | 0.96~ | 0.98 | mu2020 | **C** |
| tail_base | 0.83 | 0.65 | 0.57 | – | – | 1.00 | – |  |
| l_shoulder | – | – | – | far* | 0.99~ | 1.00 | mu2020 |  |
| l_carpus | 0.81~ | 0.77~ | 0.71 | 0.79 | 1.00 | 1.00 | ap10k | **C** |
| l_front_hoof | 0.79 | 0.69 | 0.65 | 0.80~ | 1.00 | 1.00 | horse30 | **C** |
| r_shoulder | – | – | – | 0.77 | 1.00~ | 1.00 | mu2020 |  |
| r_carpus | 0.81~ | 0.78~ | 0.70 | 0.77 | 1.00 | 1.00 | ap10k | **C** |
| r_front_hoof | 0.79 | 0.70 | 0.63 | 0.81~ | 1.00 | 1.00 | horse30 | **C** |
| l_stifle | 0.77~ | 0.66~ | 0.49~ | far* | 1.00~ | 1.00 | animal_pose, ap10k, mu2020 |  |
| l_hock | 0.78 | 0.70 | 0.66 | 0.78 | 1.00 | 1.00 | – | **C** |
| l_hind_hoof | 0.76 | 0.62 | 0.58 | 0.80~ | 1.00 | 1.00 | horse30 | **C** |
| r_stifle | 0.73~ | 0.67~ | 0.48~ | 0.76 | 1.00~ | 1.00 | animal_pose, ap10k, mu2020 |  |
| r_hock | 0.77 | 0.69 | 0.65 | 0.70 | 1.00 | 1.00 | – | **C** |
| r_hind_hoof | 0.75 | 0.63 | 0.58 | 0.77~ | 1.00 | 1.00 | horse30 | **C** |
| l_ear | – | – | 0.80~ | – | – | 0.95 | animal_pose |  |
| r_ear | – | – | 0.79~ | – | – | 0.95 | animal_pose |  |
| withers | – | – | 0.80~ | 0.79 | – | 1.00 | animal_pose |  |
| neck_base | 0.86~ | 0.94~ | – | – | – | 1.00 | ap10k |  |
| l_elbow | 0.82~ | 0.78~ | 0.64 | far* | 1.00~ | 1.00 | ap10k, mu2020 |  |
| r_elbow | 0.79~ | 0.82~ | 0.61 | 0.78 | 1.00~ | 1.00 | ap10k, mu2020 |  |
| l_tuber_coxae | – | – | – | far* | – | 1.00 | – |  |
| r_tuber_coxae | – | – | – | 0.76 | – | 1.00 | – |  |
| l_hind_fetlock | – | – | – | 0.79 | – | 1.00 | – |  |
| r_hind_fetlock | – | – | – | 0.76 | – | 1.00 | – |  |
| l_front_fetlock | – | – | – | 0.79 | – | 1.00 | – |  |
| r_front_fetlock | – | – | – | 0.80 | – | 1.00 | – |  |
| l_ischium | – | – | – | far* | – | 1.00 | – |  |
| r_ischium | – | – | – | 0.77 | – | 1.00 | – |  |
| throat | – | – | 0.84~ | – | – | 1.00 | animal_pose |  |

`~` = mapping marked approx/check for that source.

**C (11)**: l_eye, r_eye, nose, l_carpus, l_front_hoof, r_carpus, r_front_hoof, l_hock, l_hind_hoof, r_hock, r_hind_hoof
flip_idx: [1, 0, 2, 5, 6, 3, 4, 9, 10, 7, 8]

C14 (alternative = the brief's C13; Horse-30 and Mu 2020 out, stifles approx in 3 schemes): l_eye, r_eye, nose, tail_base, l_carpus, l_front_hoof, r_carpus, r_front_hoof, l_stifle, l_hock, l_hind_hoof, r_stifle, r_hock, r_hind_hoof
C15 (alternative, keeps approx stifle/elbow): l_eye, r_eye, nose, l_carpus, l_front_hoof, r_carpus, r_front_hoof, l_stifle, l_hock, l_hind_hoof, r_stifle, r_hock, r_hind_hoof, l_elbow, r_elbow
core7 (predicted by every K3 model incl. variant C = S15): nose, l_front_hoof, r_front_hoof, l_hock, l_hind_hoof, r_hock, r_hind_hoof

Rule:

(all three must hold; candidates = the 37 master points):
  1. presence: every real source and Mu 2020 define the point. A left/right pair also passes when a source that labels
     ONE side of the body by design (Horse-30: near side only) defines only its near-side member; the far member stays
     masked (v = 3) for that source;
  2. definition agreement: the source->NOCTALO mapping is marked approx/check in at most ONE annotation scheme
     (AP-10K and APTv2 share one scheme); points whose meaning differs between several datasets are left out;
  3. NOCTALO synthetic labels exist (all 37 do).

Mu 2020 left/right verified 2026-12-17 on all 10,000 frames: horse facing image-right (camera sees its right side): right_eye visible 82 %, left_eye 16 %, rf_elbow 100 %, lf_elbow 1 %; facing left: the reverse.
