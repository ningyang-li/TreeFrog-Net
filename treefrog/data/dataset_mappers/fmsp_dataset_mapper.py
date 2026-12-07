# ------------------------------------------------------------------------
# TreeFrog-Net
# COCO instance mapper with in-worker FMSP pseudo-label generation.
# ------------------------------------------------------------------------
# The FMSP geometry pseudo-labels (fg / radius for mode C, or fg / length /
# width / dir2 for mode L) are derived from the augmented instance masks of
# each sample. Generating them here, inside the dataloader worker processes,
# overlaps this CPU work with the GPU forward/backward of the previous
# iterations instead of blocking the main process in the encoder forward.

import numpy as np
import torch

from detectron2.config import configurable

from .coco_instance_new_baseline_dataset_mapper import (
    COCOInstanceNewBaselineDatasetMapper,
)
from ...modeling.treefrog_modules.pseudo_labels import build_fmsp_labels_image

__all__ = ["FMSPInstanceDatasetMapper"]


class FMSPInstanceDatasetMapper(COCOInstanceNewBaselineDatasetMapper):
    """COCOInstanceNewBaselineDatasetMapper + FMSP pseudo-label generation.

    Behaves exactly like the parent mapper, then additionally derives the
    FMSP geometry pseudo-labels from the (augmented) instance masks and
    stores them in dataset_dict["fmsp_labels"] as a dict of tensors:
    fg/valid are stored as uint8 to keep the shared-memory footprint small,
    the floating-point maps stay float32. treefrog.py pads these maps to the
    padded image size and the encoder stacks them across the batch.
    """

    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        tfm_gens,
        image_format,
        treefrog_mode,
        fmsp_scale_max,
    ):
        super().__init__(is_train, tfm_gens=tfm_gens, image_format=image_format)
        self.treefrog_mode = treefrog_mode
        # dataset-wide scale normalisation constants (see pseudo_labels)
        self.fmsp_scale_max = fmsp_scale_max

    @classmethod
    def from_config(cls, cfg, is_train=True):
        ret = super().from_config(cfg, is_train)
        ret["treefrog_mode"] = cfg.MODEL.TREEFROG.MODE
        if cfg.MODEL.TREEFROG.MODE == "C":
            ret["fmsp_scale_max"] = cfg.MODEL.FMSP.SCALE_MAX
        else:
            ret["fmsp_scale_max"] = (cfg.MODEL.FMSP.SCALE_MAX_PAR,
                                     cfg.MODEL.FMSP.SCALE_MAX_PER)
        return ret

    def __call__(self, dataset_dict):
        dataset_dict = super().__call__(dataset_dict)
        if not self.is_train:
            return dataset_dict

        h, w = dataset_dict["image"].shape[-2:]
        instances = dataset_dict.get("instances", None)
        if instances is None or not instances.has("gt_masks") or len(instances) == 0:
            masks = np.zeros((0, h, w), np.uint8)
        else:
            # gt_masks is already a (G, H, W) uint8 tensor at this point
            # (converted from polygons by the parent mapper).
            masks = instances.gt_masks.cpu().numpy().astype(np.uint8)

        labels = build_fmsp_labels_image(masks, self.treefrog_mode,
                                         self.fmsp_scale_max)
        out = {}
        for k, v in labels.items():
            t = torch.from_numpy(np.ascontiguousarray(v))
            # fg/valid are binary: uint8 halves the worker->main transfer cost
            out[k] = t.to(torch.uint8) if k in ("fg", "valid") else t
        dataset_dict["fmsp_labels"] = out
        return dataset_dict
