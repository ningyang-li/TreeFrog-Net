# -*- coding: utf-8 -*-
"""
Shared trainer utilities for the lunar-terrain model zoo.

Provides:
    - build_optimizer: AdamW / SGD with optional full-model gradient clipping.
    - BestEvalHook: save the best checkpoint based on a validation metric.
    - LunarTrainer: a DefaultTrainer subclass that wires the above together.
"""
import copy
import itertools
import json
import os

import torch
import detectron2.utils.comm as comm
from detectron2.engine import DefaultTrainer, AMPTrainer, SimpleTrainer, EvalHook
from detectron2.engine.hooks import HookBase, PeriodicCheckpointer
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.analysis import parameter_count, FlopCountAnalysis

from .eval_utils import build_coco_evaluator, build_sem_seg_evaluator, build_combined_evaluator


__all__ = [
    "build_optimizer",
    "BestEvalHook",
    "LunarTrainer",
    "SemanticTrainer",
    "DetectionTrainer",
    "InstanceSegTrainer",
    "UnifiedTrainer",
    "FinalCheckpointer",
    "GPUMemoryLogger",
]


def build_optimizer(cfg, model):
    """Build AdamW/SGD optimizer with full-model gradient clipping support."""
    weight_decay_norm = cfg.SOLVER.get("WEIGHT_DECAY_NORM", 0.0)
    weight_decay = cfg.SOLVER.WEIGHT_DECAY
    base_lr = cfg.SOLVER.BASE_LR
    backbone_multiplier = cfg.SOLVER.get("BACKBONE_MULTIPLIER", 1.0)

    norm_module_types = (
        torch.nn.BatchNorm1d,
        torch.nn.BatchNorm2d,
        torch.nn.BatchNorm3d,
        torch.nn.SyncBatchNorm,
        torch.nn.GroupNorm,
        torch.nn.InstanceNorm1d,
        torch.nn.InstanceNorm2d,
        torch.nn.InstanceNorm3d,
        torch.nn.LayerNorm,
        torch.nn.LocalResponseNorm,
    )

    params = []
    memo = set()
    for module_name, module in model.named_modules():
        for module_param_name, value in module.named_parameters(recurse=False):
            if not value.requires_grad or value in memo:
                continue
            memo.add(value)
            hyperparams = {"lr": base_lr, "weight_decay": weight_decay}
            if "backbone" in module_name:
                hyperparams["lr"] = base_lr * backbone_multiplier
            if isinstance(module, norm_module_types):
                hyperparams["weight_decay"] = weight_decay_norm
            params.append({"params": [value], **hyperparams})

    def maybe_add_full_model_gradient_clipping(optim):
        clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
        enable = (
            cfg.SOLVER.CLIP_GRADIENTS.ENABLED
            and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
            and clip_norm_val > 0.0
        )

        class FullModelGradientClippingOptimizer(optim):
            def step(self, closure=None):
                all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                super().step(closure=closure)

        return FullModelGradientClippingOptimizer if enable else optim

    optimizer_type = cfg.SOLVER.OPTIMIZER
    if optimizer_type == "SGD":
        optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
            params, base_lr, momentum=cfg.SOLVER.get("MOMENTUM", 0.9)
        )
    elif optimizer_type in ("ADAMW", "AdamW"):
        optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
            params, base_lr
        )
    elif optimizer_type in ("ADAM", "Adam"):
        optimizer = maybe_add_full_model_gradient_clipping(torch.optim.Adam)(
            params, base_lr
        )
    else:
        raise NotImplementedError(f"Unsupported optimizer: {optimizer_type}")

    if not cfg.SOLVER.CLIP_GRADIENTS.get("CLIP_TYPE") == "full_model":
        optimizer = maybe_add_gradient_clipping(cfg, optimizer)
    return optimizer


class BestEvalHook(EvalHook):
    """EvalHook that saves the best model based on a chosen metric."""

    def __init__(
        self,
        eval_period,
        eval_function,
        checkpointer,
        output_dir,
        best_metric=-1.0,
        main_task="bbox",
        main_metric="AP50",
    ):
        super().__init__(eval_period, eval_function)
        self.checkpointer = checkpointer
        self.output_dir = output_dir
        self.best_metric = best_metric
        self.main_task = main_task
        self.main_metric = main_metric
        os.makedirs(output_dir, exist_ok=True)

    def _do_eval(self):
        results = self._func()
        if self.main_task in results:
            metric = results[self.main_task][self.main_metric]
            if metric > self.best_metric:
                self.best_metric = metric
                self.checkpointer.save("model_best")
                txt_path = os.path.join(self.output_dir, "best_eval_results.txt")
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(f"best {self.main_metric} ({self.main_task}) = {metric:.4f}\n")
                    f.write("-" * 60 + "\n")
                    f.write(json.dumps(results, indent=4))
                print(
                    f"[BestEvalHook] New best {self.main_task}/{self.main_metric}="
                    f"{metric:.4f} -> model_best.pth"
                )
        return results


class LunarTrainer(DefaultTrainer):
    """
    Generic trainer for lunar-terrain models.

    Subclasses only need to override ``build_evaluator`` and optionally
    ``build_train_loader``.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        paras_dict = parameter_count(self.model)
        total_params = paras_dict.get("", 0)
        print("Model total parameters:", total_params)
        try:
            device = next(self.model.parameters()).device
            size = cfg.INPUT.get("IMAGE_SIZE", cfg.INPUT.MIN_SIZE_TEST)
            # DeepMoon uses single-channel inputs; default to 3 channels otherwise.
            if cfg.MODEL.get("DEEPMOON", None) is not None and cfg.MODEL.DEEPMOON.get("IN_CHANNELS", 3) == 1:
                in_channels = 1
            else:
                in_channels = 3
            dummy = torch.randn(1, in_channels, size, size, device=device)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            try:
                # FLOPs must be measured in inference mode; the training path
                # requires task-specific keys (instances / sem_seg) that a dummy
                # input does not provide.
                training_mode = self.model.training
                self.model.eval()
                flops = FlopCountAnalysis(
                    self.model,
                    [{"image": dummy[0], "height": size, "width": size}],
                )
                gflops = float(flops.total()) / 1e9
                print("GFLOPs:", gflops)
                if training_mode:
                    self.model.train()
            except Exception as e:
                print(f"Could not compute GFLOPs: {e}")
                if self.model.training:
                    self.model.train()
            if device.type == "cuda":
                max_mem_mb = torch.cuda.max_memory_allocated(device) / 1024.0 / 1024.0
                print(f"Peak GPU memory (dummy forward): {max_mem_mb:.1f} MB ({max_mem_mb/1024.0:.2f} GB)")
        except Exception as e:
            print("Could not compute FLOPs / memory:", e)

    @classmethod
    def build_optimizer(cls, cfg, model):
        return build_optimizer(cfg, model)

    def build_hooks(self):
        hooks_list = [
            h
            for h in super().build_hooks()
            if not isinstance(h, (EvalHook, PeriodicCheckpointer))
        ]
        eval_period = self.cfg.TEST.EVAL_PERIOD
        if eval_period > 0:
            evaluator = self.build_evaluator(self.cfg, self.cfg.DATASETS.TEST[0])

            def _eval():
                self.model.eval()
                with torch.no_grad():
                    results = self.test(self.cfg, self.model, [evaluator])
                self.model.train()
                return results

            hooks_list.insert(
                0,
                BestEvalHook(
                    eval_period=eval_period,
                    eval_function=_eval,
                    checkpointer=self.checkpointer,
                    output_dir=self.cfg.OUTPUT_DIR,
                    best_metric=self.cfg.TEST.get("BEST_METRIC", -1.0),
                    main_task=self.cfg.TEST.get("MAIN_TASK", "bbox"),
                    main_metric=self.cfg.TEST.get("MAIN_METRIC", "AP50"),
                ),
            )

        # Only the best checkpoint is saved by BestEvalHook; no final checkpoint.

        # Log peak GPU memory every PRINT_PERIOD iterations (main process only).
        print_period = self.cfg.SOLVER.get("PRINT_PERIOD", 20)
        if print_period > 0:
            hooks_list.append(GPUMemoryLogger(period=print_period))

        return hooks_list


class FinalCheckpointer(HookBase):
    """Save a single ``model_final.pth`` checkpoint at the end of training."""

    def __init__(self, checkpointer):
        super().__init__()
        self.checkpointer = checkpointer

    def after_train(self):
        if comm.is_main_process():
            self.checkpointer.save("model_final")
            print("[FinalCheckpointer] Saved model_final.pth")


class GPUMemoryLogger(HookBase):
    """Print peak GPU memory usage every ``period`` iterations."""

    def __init__(self, period=20):
        super().__init__()
        self.period = period

    def after_step(self):
        if not comm.is_main_process():
            return
        if not torch.cuda.is_available():
            return
        next_iter = self.trainer.iter + 1
        if next_iter % self.period != 0:
            return
        device = next(self.trainer.model.parameters()).device
        max_mem_mb = torch.cuda.max_memory_allocated(device) / 1024.0 / 1024.0
        print(f"[GPUMemoryLogger] iter {next_iter} peak GPU memory: {max_mem_mb:.1f} MB ({max_mem_mb/1024.0:.2f} GB)")
        torch.cuda.reset_peak_memory_stats(device)


class SemanticTrainer(LunarTrainer):
    """Trainer for pure semantic-segmentation models."""

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return build_sem_seg_evaluator(cfg, dataset_name, output_folder)


class DetectionTrainer(LunarTrainer):
    """Trainer for pure object-detection models."""

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return build_coco_evaluator(cfg, dataset_name, output_folder, task="bbox")


class InstanceSegTrainer(LunarTrainer):
    """Trainer for instance-segmentation models (bbox + segm)."""

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return build_coco_evaluator(cfg, dataset_name, output_folder, task="segm")


class UnifiedTrainer(LunarTrainer):
    """Trainer for unified models that output bbox + segm + sem_seg."""

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return build_combined_evaluator(cfg, dataset_name, output_folder)
