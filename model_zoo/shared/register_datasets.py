# -*- coding: utf-8 -*-
"""
Shared dataset registration for all lunar-terrain benchmark models.

Datasets:
    - ChangE   : 448 x 448 RGB, class "crater"
    - LU       : 416 x 416 RGB, class "crater"
    - LUL100MT : 896 x 896 RGB, class "lineaments"

Each dataset is registered as train2017 / val2017 with COCO annotations and
semantic masks, matching the LunaCAD framework layout.
"""
import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_coco_json


__all__ = ["register_lunar_dataset", "LUNAR_DATASETS"]


LUNAR_DATASETS = {
    "ChangE": {"size": 448, "class": "crater"},
    "LU": {"size": 416, "class": "crater"},
    "LU-fixed": {"size": 416, "class": "crater"},
    "LUL100MT": {"size": 896, "class": "lineaments"},
    "LRO-L4": {"size": 416, "class": "lineaments"},
}


def _load_coco_with_semantic(json_file, image_root, sem_seg_root):
    dataset = load_coco_json(json_file, image_root)
    for d in dataset:
        d["sem_seg_file_name"] = os.path.join(
            sem_seg_root, os.path.basename(d["file_name"])
        )
    return dataset


def register_lunar_dataset(dataset_name, data_root="datasets"):
    """
    Register train2017/val2017 for a supported lunar dataset.

    Args:
        dataset_name: one of ChangE, LU, LU-fixed, LUL100MT, LRO-L4.
        data_root: root directory containing the dataset folders.

    Returns:
        (train_key, val_key) both are "train2017" / "val2017".
    """
    if dataset_name not in LUNAR_DATASETS:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Supported: {list(LUNAR_DATASETS)}"
        )

    cls_name = LUNAR_DATASETS[dataset_name]["class"]
    is_lineament = cls_name == "lineaments"
    thing_classes = [cls_name]
    stuff_classes = ["background", cls_name]
    evaluator_type = "coco" if not is_lineament else "coco"

    train_key = "train2017"
    val_key = "val2017"

    def _train_loader():
        return _load_coco_with_semantic(
            os.path.join(data_root, dataset_name, "annotations/instances_sem_train2017.json"),
            os.path.join(data_root, dataset_name, "train2017"),
            os.path.join(data_root, dataset_name, "annotations/sem/train2017"),
        )

    def _val_loader():
        return _load_coco_with_semantic(
            os.path.join(data_root, dataset_name, "annotations/instances_sem_val2017.json"),
            os.path.join(data_root, dataset_name, "val2017"),
            os.path.join(data_root, dataset_name, "annotations/sem/val2017"),
        )

    # Detectron2 allows re-registration only if the previous one is cleared.
    for key, loader in [(train_key, _train_loader), (val_key, _val_loader)]:
        if key in DatasetCatalog.list():
            DatasetCatalog.remove(key)
            MetadataCatalog.remove(key)
        DatasetCatalog.register(key, loader)

    for key in [train_key, val_key]:
        MetadataCatalog.get(key).set(
            thing_classes=thing_classes,
            stuff_classes=stuff_classes,
            evaluator_type=evaluator_type,
            ignore_label=255,
            lunar_dataset_name=dataset_name,
            sem_seg_root=os.path.join(
                data_root, dataset_name, "annotations/sem/",
                "train2017" if "train" in key else "val2017",
            ),
        )

    return train_key, val_key


def get_lunar_class_name(dataset_name):
    return LUNAR_DATASETS[dataset_name]["class"]
