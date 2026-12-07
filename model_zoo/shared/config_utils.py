# -*- coding: utf-8 -*-
"""
Shared config helpers for lunar-terrain benchmark models.

Detectron2's default CfgNode does not contain all keys used by LunaCAD.
This module adds the minimal set of custom keys required by the model-zoo
scripts without touching lunacad/.
"""
from detectron2.config import CfgNode as CN


__all__ = ["add_lunar_config"]


def add_lunar_config(cfg):
    """Add lunar-model-zoo custom keys to a detectron2 config."""
    # Solver
    cfg.SOLVER.OPTIMIZER = "SGD"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 1.0
    cfg.SOLVER.PRINT_PERIOD = 20
    cfg.SOLVER.LR_DROP_ITERS = []
    cfg.SOLVER.LR_MULTIPLIER = [1.0]
    cfg.SOLVER.ACCUMULATION_STEPS = 1

    # Test
    cfg.TEST.MAX_NUM_TARGETS = 100
    cfg.TEST.BEST_METRIC = -1.0
    cfg.TEST.MAIN_TASK = "bbox"
    cfg.TEST.MAIN_METRIC = "AP50"

    # Input
    cfg.INPUT.IMAGE_SIZE = 448
    cfg.INPUT.SIZE_DIVISIBILITY = 1

    # Model
    cfg.MODEL.PIXEL_MEAN = [123.675, 116.280, 103.530]
    cfg.MODEL.PIXEL_STD = [58.395, 57.120, 57.375]
    cfg.MODEL.SEM_SEG_HEAD.SEM_THRESHOLD = 0.5
