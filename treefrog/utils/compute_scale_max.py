#!/usr/bin/env python3
"""Compute the FMSP max-scale normalisation constants of a dataset.

Paper convention (labels must lie in (0, 1] to match the sigmoid scale heads):

  mode C : SCALE_MAX          = max over instances of sqrt(area / pi)
                                (area-equivalent radius, pixels)
  mode L : SCALE_MAX_PAR      = max skeleton arc length
                                (orthogonal steps + sqrt(2) * diagonal steps)
           SCALE_MAX_PER      = max mean width (instance area / arc length)

Statistics are computed in the TRAINING INPUT SPACE (after the LSJ resize to
--image-size), because the FMSP pseudo-labels are built at that resolution.
Instances are rasterized from the COCO polygons of
datasets/<NAME>/annotations/instances_sem_<split>.json.

For mode L, degenerate instances (skeleton arc < 3 px, or area covering
>= 99% of the image) receive no skeleton supervision in the model and are
excluded from the reported *_max; the raw (unfiltered) values are printed
as well.

Usage:
  python tools/compute_scale_max.py --dataset ChangE --mode C --image-size 448
"""
import argparse
import json
import math
import os

import cv2
import numpy as np


def skeleton_length(skel):
    """Skeleton arc length in pixels: orthogonal steps + sqrt(2) * diagonal steps."""
    s = skel.astype(np.float32)
    orth = (s[:, :-1] * s[:, 1:]).sum() + \
           (s[:-1] * s[1:]).sum()
    diag = (s[:-1, :-1] * s[1:, 1:]).sum() + \
           (s[1:, :-1] * s[:-1, 1:]).sum()
    return float(orth + np.sqrt(2.0) * diag)


def rasterize(poly, h, w):
    m = np.zeros((h, w), np.uint8)
    pts = np.array(poly, np.float64).reshape(-1, 2).round().astype(np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m


def lsj_scale(w, h, size):
    """ResizeShortestEdge(size, size): shortest edge -> size, longest capped at size."""
    s = size / min(w, h)
    if max(w, h) * s > size:
        s = size / max(w, h)
    return s


def iter_masks(root, dataset, splits, image_size):
    for sp in splits:
        path = os.path.join(root, dataset, "annotations",
                            f"instances_sem_{sp}.json")
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        dims = {im["id"]: (im["width"], im["height"]) for im in d["images"]}
        for a in d["annotations"]:
            w, h = dims[a["image_id"]]
            m = rasterize(a["segmentation"][0], h, w)
            if image_size:
                s = lsj_scale(w, h, image_size)
                m = cv2.resize(m, (max(1, round(w * s)), max(1, round(h * s))),
                               interpolation=cv2.INTER_NEAREST)
            yield m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="dataset name under --root")
    ap.add_argument("--mode", required=True, choices=["C", "L"],
                    help="C = blob-like (crater/nucleus), L = line-like (lineament)")
    ap.add_argument("--image-size", type=int, default=None,
                    help="training INPUT.IMAGE_SIZE; statistics are computed after "
                         "the LSJ resize to this size (omit for native resolution)")
    ap.add_argument("--splits", nargs="+",
                    default=["train2017", "val2017"],
                    help="annotation splits to include (default: train2017 val2017)")
    ap.add_argument("--root", default="datasets", help="datasets root directory")
    args = ap.parse_args()

    if args.mode == "C":
        r_max = 0.0
        n = 0
        for m in iter_masks(args.root, args.dataset, args.splits, args.image_size):
            area = m.sum()
            if area > 0:
                r_max = max(r_max, (area / np.pi) ** 0.5)
                n += 1
        print(f"dataset={args.dataset} mode=C instances={n}")
        print(f"  SCALE_MAX: {r_max:.2f}")
    else:
        from skimage.morphology import skeletonize
        a_raw = t_raw = 0.0
        a_max = t_max = 0.0
        n = n_deg = 0
        for m in iter_masks(args.root, args.dataset, args.splits, args.image_size):
            area = int(m.sum())
            if area == 0:
                continue
            arc = skeleton_length(skeletonize(m))
            width = area / max(arc, 1e-6)
            a_raw, t_raw = max(a_raw, arc), max(t_raw, width)
            degenerate = (arc < 3) or (area >= 0.99 * m.size)
            if degenerate:
                n_deg += 1
            else:
                a_max, t_max = max(a_max, arc), max(t_max, width)
            n += 1
        print(f"dataset={args.dataset} mode=L instances={n} "
              f"(degenerate excluded: {n_deg})")
        print(f"  SCALE_MAX_PAR: {a_max:.1f}   (raw incl. degenerate: {a_raw:.1f})")
        print(f"  SCALE_MAX_PER: {t_max:.1f}   (raw incl. degenerate: {t_raw:.1f})")


if __name__ == "__main__":
    main()
