# -*- coding: utf-8 -*-
"""
Shared prediction / visualization utilities for lunar-terrain benchmark models.

All predict scripts should:
    1. Load the trained model.
    2. Run inference on every validation image.
    3. Save visualizations:
        - *_pred_instance_no_text.png  (colored instance masks)
        - *_pred_bbox.png              (predicted boxes)
        - *_pred_semantic.png          (binary semantic mask, if available)
        - *_label_instance.png         (colored GT instance masks)
        - *_label_bbox.png             (GT boxes)
        - *_label_semantic.png         (GT semantic mask)
        - *_gt_pred_bbox.png           (GT green + pred yellow boxes)
    4. Write per-image metrics to a JSONL + TXT file.
"""
import json
import os

import cv2
import numpy as np
import torch
from detectron2.structures import BitMasks, Instances, polygons_to_bitmask


__all__ = [
    "COLOR_MAP",
    "MAX_INST",
    "draw_instance_masks",
    "draw_boxes",
    "draw_semantic_mask",
    "bitmask_from_polygons",
    "match_boxes_iou",
    "compute_detection_metrics",
    "compute_semantic_metrics",
    "save_prediction_outputs",
]


MAX_INST = 600
COLOR_MAP = np.random.randint(64, 256, (MAX_INST, 3), dtype=np.uint8)


def draw_instance_masks(image_rgb, instances, alpha=0.3):
    """
    Args:
        image_rgb: (H, W, 3) uint8 RGB image.
        instances: detectron2 Instances with pred_masks (N, H, W).
    Returns:
        (H, W, 3) uint8 RGB image.
    """
    if len(instances) == 0:
        return image_rgb.copy()
    canvas = image_rgb.copy().astype(np.float32)
    masks = instances.pred_masks
    if isinstance(masks, torch.Tensor):
        masks = masks.cpu().numpy()
    for idx in range(len(instances)):
        mask = masks[idx].astype(bool)
        if mask.sum() == 0:
            continue
        color = COLOR_MAP[idx % MAX_INST].astype(np.float32)
        canvas[mask] = canvas[mask] * (1 - alpha) + color * alpha
        edge = mask & (
            ~np.pad(mask, ((1, 0), (0, 0)), mode="constant")[:-1, :]
            | ~np.pad(mask, ((0, 1), (0, 0)), mode="constant")[1:, :]
            | ~np.pad(mask, ((0, 0), (1, 0)), mode="constant")[:, :-1]
            | ~np.pad(mask, ((0, 0), (0, 1)), mode="constant")[:, 1:]
        )
        canvas[edge] = color
    return np.clip(canvas, 0, 255).astype(np.uint8)


def draw_boxes(image_rgb, boxes, color=(255, 255, 0), thickness=1):
    """
    Args:
        image_rgb: (H, W, 3) uint8 RGB.
        boxes: (N, 4) array [x1, y1, x2, y2] or detectron2 Boxes.
    Returns:
        uint8 RGB image with boxes drawn.
    """
    img = image_rgb.copy()
    if hasattr(boxes, "tensor"):
        boxes = boxes.tensor.cpu().numpy()
    else:
        boxes = np.asarray(boxes)
    for box in boxes:
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img


def draw_semantic_mask(sem_seg_logits, threshold=0.5):
    """
    Args:
        sem_seg_logits: (C, H, W) or (H, W) numpy array (logits or probabilities).
        threshold: binarization threshold for single-channel inputs.
    Returns:
        (H, W) uint8 binary mask (0 / 255).
    """
    sem_seg_logits = np.asarray(sem_seg_logits)
    if sem_seg_logits.ndim == 3:
        # Multi-class: take argmax over the channel dimension.
        if sem_seg_logits.shape[0] in (1, 2):
            # Foreground is the last channel.
            binary = (sem_seg_logits.argmax(axis=0) > 0).astype(np.uint8)
        else:
            sem_seg_logits = sem_seg_logits.squeeze()
            binary = _threshold_sem(sem_seg_logits, threshold)
    else:
        binary = _threshold_sem(sem_seg_logits, threshold)
    return (binary * 255).astype(np.uint8)


def _threshold_sem(sem_seg_logits, threshold):
    """Threshold a single-channel semantic logit/probability map."""
    if sem_seg_logits.min() < 0:
        return (sem_seg_logits > 0).astype(np.uint8)
    return (sem_seg_logits >= threshold).astype(np.uint8)


def bitmask_from_polygons(annotations, height, width):
    """Build a merged binary mask from COCO polygon annotations."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for ann in annotations:
        seg = ann.get("segmentation")
        if not seg:
            continue
        try:
            m = polygons_to_bitmask(seg, height, width)
        except Exception:
            continue
        mask[m] = 1
    return mask


def _box_iou(boxes1, boxes2):
    """Compute pairwise IoU between two sets of boxes (N,4) and (M,4)."""
    boxes1 = np.asarray(boxes1, dtype=np.float32)
    boxes2 = np.asarray(boxes2, dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-6)


def match_boxes_iou(pred_boxes, gt_boxes, iou_thresh=0.5):
    """
    Greedy IoU matching. Returns TP, FP, FN counts.
    """
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)
    iou = _box_iou(pred_boxes, gt_boxes)
    matched_gt = set()
    tp = 0
    for i in range(len(pred_boxes)):
        best_j = np.argmax(iou[i])
        if iou[i, best_j] >= iou_thresh and best_j not in matched_gt:
            matched_gt.add(best_j)
            tp += 1
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def compute_detection_metrics(pred_boxes, gt_boxes, iou_thresh=0.5):
    """Compute per-image detection metrics from matched boxes."""
    tp, fp, fn = match_boxes_iou(pred_boxes, gt_boxes, iou_thresh)
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "Precision": round(float(precision), 6),
        "Recall": round(float(recall), 6),
        "F1": round(float(f1), 6),
    }


def compute_semantic_metrics(pred_mask, gt_mask, ignore_label=255):
    """
    Compute binary semantic segmentation metrics.
    Args:
        pred_mask: (H, W) binary {0,1} numpy array.
        gt_mask:   (H, W) {0,1,ignore_label} numpy array.
    """
    valid = gt_mask != ignore_label
    if valid.sum() == 0:
        return {
            "IoU": float("nan"),
            "Dice": float("nan"),
            "Recall": float("nan"),
            "Precision": float("nan"),
            "F1": float("nan"),
            "Accuracy": float("nan"),
        }
    pred_v = pred_mask[valid].astype(bool)
    gt_v = gt_mask[valid].astype(bool)
    tp = int(np.logical_and(pred_v, gt_v).sum())
    fp = int(np.logical_and(pred_v, ~gt_v).sum())
    fn = int(np.logical_and(~pred_v, gt_v).sum())
    tn = int(np.logical_and(~pred_v, ~gt_v).sum())
    iou = tp / (tp + fp + fn + 1e-7)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    precision = tp / (tp + fp + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-7)
    return {
        "IoU": round(float(iou), 6),
        "Dice": round(float(dice), 6),
        "Recall": round(float(recall), 6),
        "Precision": round(float(precision), 6),
        "F1": round(float(f1), 6),
        "Accuracy": round(float(accuracy), 6),
    }


def save_prediction_outputs(
    out_dir,
    base_name,
    image_bgr,
    outputs,
    annotations,
    score_thresh=0.1,
    top_k=None,
    semantic_threshold=0.5,
    ignore_label=255,
):
    """
    Save all prediction visualizations and return per-image metric dicts.

    Args:
        out_dir: output directory.
        base_name: image file basename (without extension or with).
        image_bgr: original BGR image read by cv2.
        outputs: dict from predictor, may contain "instances" and/or "sem_seg".
        annotations: list of COCO annotations.
        score_thresh: confidence threshold.
        top_k: keep only top-k instances by score.
        semantic_threshold: threshold for semantic mask.
        ignore_label: ignore label value.

    Returns:
        dict with keys "detection" and/or "semantic" containing metric dicts.
    """
    os.makedirs(out_dir, exist_ok=True)
    image_rgb = image_bgr[:, :, ::-1]
    h, w = image_bgr.shape[:2]

    result = {}

    # ------------------------------------------------------------------
    # Instances / detection
    # ------------------------------------------------------------------
    instances = outputs.get("instances")
    if instances is not None:
        instances = instances.to("cpu")
        scores = instances.scores
        if top_k is not None and top_k > 0 and len(scores) > top_k:
            keep_idx = torch.topk(scores, k=top_k).indices
            instances = instances[keep_idx]
            scores = instances.scores
        keep = scores > score_thresh
        instances = instances[keep]

        # Save original image
        cv2.imwrite(os.path.join(out_dir, f"{base_name}"), image_bgr)

        # GT instance mask
        gt_mask = bitmask_from_polygons(annotations, h, w)
        gt_instances = Instances((h, w))
        if gt_mask.any():
            gt_instances.gt_masks = BitMasks(torch.from_numpy(gt_mask[None, ...]))
            gt_instances.gt_boxes = gt_instances.gt_masks.get_bounding_boxes()
            gt_instances.gt_classes = torch.tensor([1])
            gt_instances.pred_masks = gt_instances.gt_masks.tensor
            gt_vis = draw_instance_masks(image_rgb, gt_instances)
        else:
            gt_vis = image_rgb.copy()
        cv2.imwrite(
            os.path.join(out_dir, f"{base_name}_label_instance.png"),
            cv2.cvtColor(gt_vis, cv2.COLOR_RGB2BGR),
        )

        # GT bboxes
        gt_boxes = []
        for ann in annotations:
            x, y, bw, bh = ann["bbox"]
            gt_boxes.append([x, y, x + bw, y + bh])
        gt_boxes = np.array(gt_boxes) if gt_boxes else np.zeros((0, 4))
        gt_bbox_img = draw_boxes(image_rgb, gt_boxes, color=(0, 255, 0))
        cv2.imwrite(
            os.path.join(out_dir, f"{base_name}_label_bbox.png"),
            cv2.cvtColor(gt_bbox_img, cv2.COLOR_RGB2BGR),
        )

        # Predicted instance masks (only if the model produced masks).
        if len(instances) > 0 and hasattr(instances, "pred_masks"):
            vis_ins = draw_instance_masks(image_rgb, instances)
            cv2.imwrite(
                os.path.join(out_dir, f"{base_name}_pred_instance_no_text.png"),
                cv2.cvtColor(vis_ins, cv2.COLOR_RGB2BGR),
            )

        # Predicted bounding boxes (pure yellow).
        if len(instances) > 0 and hasattr(instances, "pred_boxes"):
            vis_bbox = draw_boxes(image_rgb, instances.pred_boxes)
            cv2.imwrite(
                os.path.join(out_dir, f"{base_name}_pred_bbox.png"),
                cv2.cvtColor(vis_bbox, cv2.COLOR_RGB2BGR),
            )

            # GT (green) + pred (yellow) boxes
            both = image_rgb.copy()
            both = draw_boxes(both, gt_boxes, color=(0, 255, 0))
            both = draw_boxes(both, instances.pred_boxes, color=(255, 255, 0))
            cv2.imwrite(
                os.path.join(out_dir, f"{base_name}_gt_pred_bbox.png"),
                cv2.cvtColor(both, cv2.COLOR_RGB2BGR),
            )

        pred_boxes = instances.pred_boxes.tensor.numpy() if len(instances) > 0 else np.zeros((0, 4))
        det_metrics = compute_detection_metrics(pred_boxes, gt_boxes)
        det_metrics["NumPredictions"] = len(pred_boxes)
        det_metrics["NumGT"] = len(gt_boxes)
        result["detection"] = det_metrics

    # ------------------------------------------------------------------
    # Semantic segmentation
    # ------------------------------------------------------------------
    if "sem_seg" in outputs:
        sem_seg = outputs["sem_seg"].squeeze().cpu().numpy()
        pred_sem = draw_semantic_mask(sem_seg, semantic_threshold)
        cv2.imwrite(os.path.join(out_dir, f"{base_name}_pred_semantic.png"), pred_sem)

        # GT semantic mask
        gt_sem = bitmask_from_polygons(annotations, h, w)
        gt_sem[gt_sem > 0] = 1
        cv2.imwrite(
            os.path.join(out_dir, f"{base_name}_label_semantic.png"),
            (gt_sem * 255).astype(np.uint8),
        )

        sem_metrics = compute_semantic_metrics(
            (pred_sem > 0).astype(np.uint8), gt_sem, ignore_label
        )
        result["semantic"] = sem_metrics

    return result


def write_metrics_file(metrics_path, records):
    """Append a JSON line to the metrics file."""
    with open(metrics_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(records, ensure_ascii=False) + "\n")


def format_metrics_txt(base_name, metrics):
    """Return a human-readable multi-line string for one image."""
    lines = [f"file_name: {base_name}"]
    for task, vals in metrics.items():
        lines.append(f"[{task}]")
        for k, v in vals.items():
            lines.append(f"  {k}: {v}")
    lines.append("-" * 60)
    return "\n".join(lines)
