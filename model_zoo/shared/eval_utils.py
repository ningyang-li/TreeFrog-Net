# -*- coding: utf-8 -*-
"""
Shared evaluator builders for lunar-terrain benchmark models.

Models belong to one of three task families:
    - object_detection   : COCO bbox AP
    - instance_seg       : COCO bbox + segm AP
    - semantic_seg       : semantic segmentation mIoU

Importing from lunacad.evaluation is allowed; we do not modify lunacad/.
"""
import os

import yaml
from detectron2.data import MetadataCatalog
from detectron2.evaluation import DatasetEvaluators

from treefrog.evaluation import COCOEvaluator, SemSegEvaluator


__all__ = [
    "build_coco_evaluator",
    "build_sem_seg_evaluator",
    "build_combined_evaluator",
]


# Load dataset-specific area-range thresholds shared across model_zoo.
# These values are kept in sync with LunaCAD/configs/lunacad_*.yaml.
_AREA_RANGE_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "area_range_settings.yaml"
)
with open(_AREA_RANGE_CONFIG_PATH, "r", encoding="utf-8") as _f:
    _AREA_RANGE_SETTINGS = yaml.safe_load(_f)


def _to_area_range_dict(area_range):
    """
    Normalize area-range config into the dict expected by COCOEvaluator.

    Accepts either a list [S-M, M-L] or a dict {"S-M": x, "M-L": y}.
    """
    if area_range is None:
        return None
    if isinstance(area_range, dict):
        return area_range
    if isinstance(area_range, (list, tuple)) and len(area_range) == 2:
        return {"S-M": area_range[0], "M-L": area_range[1]}
    raise ValueError(
        f"AREA_RANGE_SETTING must be a list/tuple of length 2 or a dict, got {area_range}"
    )


def _get_area_range_setting(cfg, dataset_name):
    """
    Resolve the area-range setting for evaluation.

    Priority:
        1. cfg.SOLVER.AREA_RANGE_SETTING if explicitly set.
        2. Dataset-specific default from model_zoo/shared/area_range_settings.yaml,
           looked up via the lunar_dataset_name stored in MetadataCatalog.
        3. Hard-coded fallback [10, 50].
    """
    if cfg.SOLVER.get("AREA_RANGE_SETTING") is not None:
        return _to_area_range_dict(cfg.SOLVER.AREA_RANGE_SETTING)

    lunar_dataset_name = None
    try:
        lunar_dataset_name = MetadataCatalog.get(dataset_name).get("lunar_dataset_name")
    except Exception:
        pass

    if lunar_dataset_name and lunar_dataset_name in _AREA_RANGE_SETTINGS:
        return _to_area_range_dict(
            _AREA_RANGE_SETTINGS[lunar_dataset_name]["AREA_RANGE_SETTING"]
        )

    return _to_area_range_dict([10, 50])


def build_coco_evaluator(cfg, dataset_name, output_folder=None, task="bbox"):
    """
    Build a COCO-style evaluator for bbox or bbox+segm tasks.

    Args:
        cfg: detectron2 config.
        dataset_name: registered dataset name (e.g. "val2017").
        output_folder: inference output directory.
        task: "bbox" or "segm" (segm also reports bbox).
    """
    if output_folder is None:
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")

    max_dets = cfg.TEST.get("MAX_NUM_TARGETS", 100)
    area_range = _get_area_range_setting(cfg, dataset_name)

    if task == "bbox":
        tasks = ("bbox",)
    elif task == "segm":
        # A single evaluator returns both bbox and segm metrics; adding a
        # dedicated segm evaluator on top would produce duplicate result keys.
        tasks = ("bbox", "segm")
    else:
        raise ValueError(f"Unsupported COCO task: {task}")

    return COCOEvaluator(
        dataset_name,
        output_dir=output_folder,
        max_dets_per_image=max_dets,
        area_range_setting=area_range,
        tasks=tasks,
    )


def build_sem_seg_evaluator(cfg, dataset_name, output_folder=None):
    """Build a semantic-segmentation evaluator."""
    if output_folder is None:
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
    sem_threshold = cfg.MODEL.SEM_SEG_HEAD.get("SEM_THRESHOLD", 0.5)
    return SemSegEvaluator(
        dataset_name,
        distributed=True,
        output_dir=output_folder,
        sem_threshold=sem_threshold,
    )


def build_combined_evaluator(cfg, dataset_name, output_folder=None):
    """
    Build a combined evaluator (bbox + segm + sem_seg) matching LunaCAD.
    """
    if output_folder is None:
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")

    max_dets = cfg.TEST.get("MAX_NUM_TARGETS", 100)
    area_range = _get_area_range_setting(cfg, dataset_name)
    sem_threshold = cfg.MODEL.SEM_SEG_HEAD.get("SEM_THRESHOLD", 0.5)

    return DatasetEvaluators(
        [
            COCOEvaluator(
                dataset_name,
                output_dir=output_folder,
                max_dets_per_image=max_dets,
                area_range_setting=area_range,
                tasks=("bbox", "segm"),
            ),
            SemSegEvaluator(
                dataset_name,
                distributed=True,
                output_dir=output_folder,
                sem_threshold=sem_threshold,
            ),
        ]
    )
