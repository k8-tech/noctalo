"""Single entry point: python -m convert_external.cli <source> [source args]

sources: aptv2, ap10k_yolo, horse30, animal_pose, mu2020, awa_pose, to_coco
Example (Mac, repo root):
  python -m scripts.convert_external.cli aptv2 --ann-dir data/external/aptv2/APTv2/annotations --out data/ext_labels/aptv2
"""
import json
import sys

from . import animal_pose, ap10k_yolo, aptv2, awa_pose, horse30, mu2020, to_coco

SOURCES = {"aptv2": aptv2, "ap10k_yolo": ap10k_yolo, "horse30": horse30, "animal_pose": animal_pose,
           "mu2020": mu2020, "awa_pose": awa_pose, "to_coco": to_coco}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in SOURCES:
        print(__doc__)
        return 2
    res = SOURCES[argv[0]].main(argv[1:])
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
