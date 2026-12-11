"""E3b: top-down with the best COCO detector of E2 (yolo26l, masked frames, animal classes @0.1), plain and flip-TTA, plus CLAHE crops."""
import sys; sys.argv = ["x"]
src = open("/home/user/exp/e3_topdown.py").read().split("R = {}")[0]; exec(src)
R = {}
exec("def rec(name, its, P):\n    R[name] = {f'conf{c}': score(its, thr(P, c)) for c in (0.25, 0.05, 0.01)}\n    print(name, short(R[name]['conf0.01']), flush=True)")
bx = det_boxes("yolo26l_masked_640", (15,16,17,18,19,20,21,22,23), 0.1)
rec("coco_yolo26l_masked_animal@0.1", items, topdown(items, bx))
rec("coco_yolo26l_masked_animal@0.1_flipTTA", items, topdown(items, bx, flip=True))
rec("coco_yolo26l_masked_animal@0.1_clahe", items, topdown(items, bx, prep="clahe"))
rec("gt_pad20_clahe_flipTTA", items, topdown(items, [it["gt"]["box"] if it["gt"] else None for it in items], prep="clahe", flip=True))
json.dump(R, open(f"{OUT}/e3b_yolo26l.json", "w"), indent=1)
