"""Score detections against hand-labelled boxes.

A detection is a true positive if it has the right label and IoU >= 0.3 with
an unmatched ground-truth box. The threshold is loose because fruit in a bowl
hide each other, and hand-drawn boxes are approximate.

    python evaluate.py              # runs detect on every image in images/
"""
import json
from pathlib import Path

import cv2

import detect

HERE = Path(__file__).parent
IOU_T = 0.3


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / (aw * ah + bw * bh - inter + 1e-9)


def match(dets, gt):
    rows = {}
    for label, boxes in gt.items():
        pred = sorted([d for d in dets if d["label"] == label], key=lambda d: -d["score"])
        used = set()
        tp = 0
        for d in pred:
            best, bi = 0, None
            for i, g in enumerate(boxes):
                if i in used:
                    continue
                v = iou(d["box"], g)
                if v > best:
                    best, bi = v, i
            if bi is not None and best >= IOU_T:
                used.add(bi)
                tp += 1
        rows[label] = (tp, len(pred), len(boxes))
    return rows


def main():
    gt_all = json.loads((HERE / "ground_truth.json").read_text())
    ex_all = json.loads((HERE / "exemplars.json").read_text())
    tot = [0, 0, 0]
    for name, gt in gt_all.items():
        if name.startswith("_"):
            continue
        bgr = cv2.imread(str(HERE / "images" / name))
        dets, _ = detect.detect(bgr, ex_all[name])
        for label, (tp, npred, ngt) in match(dets, gt).items():
            print(f"{name:28s} {label:7s} found {tp}/{ngt}   false alarms {npred - tp}")
            tot[0] += tp; tot[1] += npred; tot[2] += ngt
    p = tot[0] / max(tot[1], 1)
    r = tot[0] / max(tot[2], 1)
    print(f"TOTAL  precision {p:.2f}  recall {r:.2f}  F1 {2 * p * r / max(p + r, 1e-9):.2f}")


if __name__ == "__main__":
    main()
