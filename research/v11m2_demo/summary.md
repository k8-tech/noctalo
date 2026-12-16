# pose_v11m vs pose_v11m2 on the labelled real frames (conf >= 0.05)

| slice | model | found | PCK@0.05 | PCK@0.1 | PCK@0.2 | hoof PCK@0.05 | hoof PCK@0.1 |
|---|---|---|---|---|---|---|---|
| ALL | pose_v11m | 67 | 0.177 | 0.479 | 0.699 | 0.179 | 0.448 |
| day | pose_v11m | 28 | 0.198 | 0.505 | 0.75 | 0.202 | 0.505 |
| night | pose_v11m | 36 | 0.174 | 0.481 | 0.682 | 0.178 | 0.433 |
| wyze | pose_v11m | 3 | 0.0 | 0.2 | 0.375 | 0.0 | 0.083 |
| ALL | pose_v11m2 | 51 | 0.241 | 0.486 | 0.694 | 0.279 | 0.438 |
| day | pose_v11m2 | 14 | 0.104 | 0.295 | 0.446 | 0.101 | 0.202 |
| night | pose_v11m2 | 36 | 0.385 | 0.695 | 0.96 | 0.511 | 0.756 |
| wyze | pose_v11m2 | 1 | 0.0 | 0.075 | 0.225 | 0.0 | 0.0 |

Files: day.jpg, night.jpg, wyze.jpg (v11m | v11m2 | GT), worst.jpg (8 worst v11m2 frames), clip.jpg (v11m2 on 24 unlabelled Wyze frames).
found = top box IoU >= 0.3 with the GT box; misses count as 0 in PCK. Script: research/v11m2_demo/make_demo.py
