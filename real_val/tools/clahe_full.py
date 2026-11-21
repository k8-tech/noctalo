import cv2, sys, glob, os
c = cv2.createCLAHE(3.0, (8,8))
for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "images/val/night_stable1_*.jpg"))):
    g = cv2.imread(f, 0); cv2.imwrite(os.path.join(os.path.dirname(__file__), "..", "v2/clahe_full", os.path.basename(f).replace(".jpg", ".png")), c.apply(g))
