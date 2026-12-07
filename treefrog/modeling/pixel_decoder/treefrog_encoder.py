# TreeFrogEncoder: pixel decoder of TreeFrog-Net.
#
# Multi-scale deformable encoder where each layer is
#   LN -> HAS (hierarchical autonomous sampling attention) -> residual
#   LN -> SSFE (scale-routed structured feature extraction) -> residual
# with an FMSP instance per layer supplying per-pixel scale fields
# (s_eff / s_par_eff / s_per_eff / theta / r_eq / f) to both HAS and SSFE.
#
# Replaces the former ETCA/MoFFN/UAGR/HGC encoder stack. The final weighted
# sampling aggregation of HAS still runs through the MultiScaleDeformableAttention
# CUDA kernel (ops/), which is reused unchanged.

import logging
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple, Union
import fvcore.nn.weight_init as weight_init

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_, uniform_, normal_
from torch.cuda.amp import autocast

from detectron2.config import configurable
from detectron2.layers import Conv2d, ShapeSpec, get_norm
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

from .position_encoding import PositionEmbeddingSine
from ...utils.utils import _get_clones, _get_activation_fn
from ..treefrog_modules import FMSP, HASAttention, SSFE, fmsp_losses, build_fmsp_labels, pool_labels, stack_fmsp_labels


def build_treefrog_encoder(cfg, input_shape):
    """Build a pixel decoder from `cfg.MODEL.SEM_SEG_HEAD.PIXEL_DECODER_NAME`."""
    name = cfg.MODEL.SEM_SEG_HEAD.PIXEL_DECODER_NAME
    model = SEM_SEG_HEADS_REGISTRY.get(name)(cfg, input_shape)
    forward_features = getattr(model, "forward_features", None)
    if not callable(forward_features):
        raise ValueError(
            "Only SEM_SEG_HEADS with forward_features method can be used as pixel decoder. "
            f"Please implement forward_features for {name} to only return mask features."
        )
    return model


def _tokens_to_maps(src, spatial_shapes, level_start_index):
    """(N, Len, C) -> list of (N, C, H_l, W_l)."""
    N, _, C = src.shape
    maps = []
    for l in range(spatial_shapes.shape[0]):
        st = level_start_index[l]
        h_l, w_l = int(spatial_shapes[l][0]), int(spatial_shapes[l][1])
        maps.append(src[:, st:st + h_l * w_l].transpose(1, 2).reshape(N, C, h_l, w_l))
    return maps


class TreeFrogTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024, dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, mode='C',
                 # HAS
                 n_main=4, n_sub=4,
                 margin=1.5,
                 q_chunk=1024,
                 has_enabled=True, has_out_zero_init=True, has_weight_norm='none',
                 has_skip_dropped=True,
                 # FMSP
                 stem_dim=64, radii=(4, 8, 16), n_angles=8, strip_len=15,
                 fmsp_detach=False, fmsp_enabled=True,
                 # SSFE
                 n_experts=3, top_k=1, expert_dim=256,
                 polar_r_max=(8, 16, 32), polar_rings=1, polar_angles=8,
                 curv_spans=((3, 7), (5, 11), (7, 15)), curv_axial=7, curv_trans=3,
                 curv_sample='cross',
                 ssfe_enabled=True):
        super().__init__()
        self.mode = mode
        self.n_levels = n_levels
        # ablation switches: a disabled block is skipped entirely (the residual
        # stream passes through); its parameters stay at init, harmless
        self.has_enabled = has_enabled
        self.ssfe_enabled = ssfe_enabled

        # per-layer FMSP (parameters independent across encoder layers)
        self.fmsp = FMSP(mode=mode, in_dim=d_model, stem_dim=stem_dim,
                         radii=radii, n_angles=n_angles, strip_len=strip_len)
        # when True, FMSP probes the trunk features without shaping them:
        # its losses train only FMSP's own parameters (plus the main-task
        # gradient through the sampling geometry), never the shared stream
        self.fmsp_detach = fmsp_detach
        # ablation switch: False removes FMSP; HAS/SSFE then receive NEUTRAL
        # scale fields (s_eff=1, theta=0, r_eq=1, f=0) and no scale supervision
        self.fmsp_enabled = fmsp_enabled
        # HAS sampling base radii are given in IMAGE pixels (level independent)
        self.self_attn = HASAttention(
            mode=mode, d_model=d_model, n_levels=n_levels, n_heads=n_heads,
            n_main=n_main, n_sub=n_sub,
            margin=margin,
            q_chunk=q_chunk,
            out_proj_zero_init=has_out_zero_init, weight_norm=has_weight_norm,
            skip_dropped=has_skip_dropped)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = SSFE(mode=mode, d_model=d_model, n_experts=n_experts,
                        top_k=top_k, expert_dim=expert_dim,
                        polar_r_max=polar_r_max, polar_rings=polar_rings,
                        polar_angles=polar_angles, curv_spans=curv_spans,
                        curv_axial=curv_axial, curv_trans=curv_trans,
                        curv_sample=curv_sample)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index,
                padding_mask=None, fmsp_labels=None, warmup=False):
        """
        :param src: (N, Len, C)
        :param fmsp_labels: None (eval) or list of per-level pooled label dicts
        :return: (src, losses dict, metrics dict)
        """
        losses = {}
        metrics = {}

        # ---------------- FMSP: per-level scale fields ----------------
        if self.fmsp_enabled:
            maps = _tokens_to_maps(src.detach() if self.fmsp_detach else src,
                                   spatial_shapes, level_start_index)
            fields_lv = [self.fmsp(m, warmup=warmup) for m in maps]
            if fmsp_labels is not None:
                for l, fd in enumerate(fields_lv):
                    l_d = fmsp_losses(fd, fmsp_labels[l], self.mode)
                    for k, v in l_d.items():
                        losses[k] = losses.get(k, 0.0) + v
            # flatten fields to token layout (only needed by HAS/SSFE)
            if self.has_enabled or self.ssfe_enabled:
                fields_flat = {}
                for k in fields_lv[0].keys():
                    fields_flat[k] = torch.cat(
                        [fd[k].flatten(2).transpose(1, 2) for fd in fields_lv], dim=1)
            else:
                fields_flat = None
        else:
            # FMSP ablated: HAS/SSFE run with NEUTRAL scale fields
            # (s_eff/s_par_eff/s_per_eff = 1: sampling falls back to the
            # r0-bounded tanh range; theta = 0; r_eq = 1, f = 0: the router
            # prior becomes a per-expert constant).  No scale supervision.
            fields_flat = None
            if self.has_enabled or self.ssfe_enabled:
                N, Len, _ = src.shape
                one = src.new_ones(N, Len, 1)
                zero = src.new_zeros(N, Len, 1)
                if self.mode == 'C':
                    fields_flat = {'s_eff': one, 'r_eq': one, 'f': zero}
                else:
                    fields_flat = {'s_par_eff': one, 's_per_eff': one,
                                   'theta': zero, 'r_eq': one, 'f': zero}

        # ---------------- HAS attention ----------------
        if self.has_enabled:
            src2, has_losses, has_metrics = self.self_attn(
                self.with_pos_embed(src, pos), reference_points, src,
                spatial_shapes, level_start_index, padding_mask, fields_flat)
            src = src + self.dropout1(src2)
            src = self.norm1(src)
            losses.update(has_losses)
            metrics.update(has_metrics)

        # ---------------- SSFE ----------------
        if self.ssfe_enabled:
            src3, ssfe_losses = self.ffn(src, spatial_shapes, level_start_index, fields_flat)
            src = src + src3
            src = self.norm2(src)
            losses.update(ssfe_losses)

        return src, losses, metrics


class TreeFrogTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
                indexing='ij')
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points

    def forward(self, src, spatial_shapes, level_start_index, valid_ratios,
                pos=None, padding_mask=None, fmsp_labels=None, warmup=False):
        output = src
        losses = {}
        metrics = {}

        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=src.device)
        for _, layer in enumerate(self.layers):
            output, layer_losses, layer_metrics = layer(
                output, pos, reference_points, spatial_shapes, level_start_index,
                padding_mask, fmsp_labels, warmup)
            for k, v in layer_losses.items():
                losses[k] = losses.get(k, 0.0) + v
            for k, v in layer_metrics.items():
                metrics[k] = metrics.get(k, 0.0) + v / self.num_layers
        return output, losses, metrics


class TreeFrogTransformerEncoderOnly(nn.Module):
    def __init__(self, d_model=256, nhead=8,
                 num_encoder_layers=6, dim_feedforward=1024, dropout=0.1,
                 activation="relu", num_feature_levels=4,
                 mode='C',
                 has_kwargs=None, fmsp_kwargs=None, ssfe_kwargs=None,
                 fmsp_warmup_iters=1000):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.mode = mode
        self.fmsp_warmup_iters = fmsp_warmup_iters

        encoder_layer = TreeFrogTransformerEncoderLayer(
            d_model, dim_feedforward, dropout, activation,
            num_feature_levels, nhead, mode=mode,
            **(has_kwargs or {}), **(fmsp_kwargs or {}), **(ssfe_kwargs or {}))
        self.encoder = TreeFrogTransformerEncoder(encoder_layer, num_encoder_layers)
        self.level_embed = nn.Parameter(torch.Tensor(num_feature_levels, d_model))

        # FMSP warmup: foreground probability fixed to 0.5 for the first iterations
        self.register_buffer('step', torch.zeros((), dtype=torch.long))

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        normal_(self.level_embed)

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def forward(self, srcs, masks, pos_embeds, labels_img=None):
        """
        :param srcs:       list of L feature maps (N, C, H_l, W_l), in encoder order
        :param masks:      padding masks or None
        :param pos_embeds: list of L positional encodings
        :param labels_img: None or image-resolution FMSP pseudo-label dict
        """
        enable_mask = 0
        if masks is not None:
            for src in srcs:
                if src.size(2) % 32 or src.size(3) % 32:
                    enable_mask = 1
        if enable_mask == 0:
            masks = [torch.zeros((x.size(0), x.size(2), x.size(3)), device=x.device,
                                 dtype=torch.bool) for x in srcs]

        src_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            src = src.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
            mask_flatten.append(mask)
        src_flatten = torch.cat(src_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long,
                                         device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)),
                                       spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)

        # pool pseudo-labels to each feature level
        fmsp_labels = None
        if labels_img is not None:
            fmsp_labels = [pool_labels(labels_img, (int(h), int(w)), self.mode)
                           for h, w in spatial_shapes]

        # warmup bookkeeping
        warmup = False
        if self.training:
            warmup = int(self.step.item()) < self.fmsp_warmup_iters
            self.step += 1

        memory, losses, metrics = self.encoder(
            src_flatten, spatial_shapes, level_start_index, valid_ratios,
            lvl_pos_embed_flatten, mask_flatten, fmsp_labels, warmup)
        return memory, spatial_shapes, level_start_index, losses, metrics


@SEM_SEG_HEADS_REGISTRY.register()
class TreeFrogEncoder(nn.Module):
    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        transformer_dropout: float,
        transformer_nheads: int,
        transformer_dim_feedforward: int,
        transformer_enc_layers: int,
        conv_dim: int,
        mask_dim: int,
        norm: Optional[Union[str, Callable]] = None,
        transformer_in_features: List[str],
        common_stride: int,
        num_feature_levels: int,
        total_num_feature_levels: int,
        feature_order: str,
        # TreeFrog-Net
        mode: str,
        has_kwargs: dict,
        fmsp_kwargs: dict,
        ssfe_kwargs: dict,
        fmsp_warmup_iters: int,
        fmsp_scale_max=None,
    ):
        super().__init__()

        # dataset-wide scale normalisation constants for the fallback
        # on-main-process FMSP label path (see pseudo_labels)
        self.fmsp_scale_max = fmsp_scale_max
        transformer_input_shape = {
            k: v for k, v in input_shape.items() if k in transformer_in_features
        }
        # this is the input shape of pixel decoder
        input_shape = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, v in input_shape]  # starting from "res2" to "res5"
        self.feature_strides = [v.stride for k, v in input_shape]
        self.feature_channels = [v.channels for k, v in input_shape]
        self.feature_order = feature_order

        if feature_order == "low2high":
            transformer_input_shape = sorted(transformer_input_shape.items(),
                                             key=lambda x: -x[1].stride)
        else:
            transformer_input_shape = sorted(transformer_input_shape.items(),
                                             key=lambda x: x[1].stride)
        self.transformer_in_features = [k for k, v in transformer_input_shape]
        transformer_in_channels = [v.channels for k, v in transformer_input_shape]
        self.transformer_feature_strides = [v.stride for k, v in transformer_input_shape]
        self.transformer_feature_stride_map = {
            k: v.stride for k, v in transformer_input_shape}

        self.total_num_feature_levels = total_num_feature_levels
        self.common_stride = common_stride

        self.transformer_num_feature_levels = len(self.transformer_in_features)
        self.low_resolution_index = transformer_in_channels.index(max(transformer_in_channels))
        self.high_resolution_index = 0 if self.feature_order == 'low2high' else -1
        if self.transformer_num_feature_levels > 1:
            # input projection layers for different levels
            input_proj_list = []
            for in_channels in transformer_in_channels[::-1]:
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, conv_dim, kernel_size=1),
                    nn.GroupNorm(32, conv_dim),
                ))
            # input projection for downsample [more levels not output by backbone]
            in_channels = max(transformer_in_channels)
            for _ in range(self.total_num_feature_levels - self.transformer_num_feature_levels):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, conv_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, conv_dim),
                ))
                in_channels = conv_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(transformer_in_channels[-1], conv_dim, kernel_size=1),
                    nn.GroupNorm(32, conv_dim),
                )])
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        self.transformer = TreeFrogTransformerEncoderOnly(
            d_model=conv_dim,
            dropout=transformer_dropout,
            nhead=transformer_nheads,
            dim_feedforward=transformer_dim_feedforward,
            num_encoder_layers=transformer_enc_layers,
            num_feature_levels=self.total_num_feature_levels,
            mode=mode,
            has_kwargs=has_kwargs,
            fmsp_kwargs=fmsp_kwargs,
            ssfe_kwargs=ssfe_kwargs,
            fmsp_warmup_iters=fmsp_warmup_iters,
        )

        # positional encoding
        N_steps = conv_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)

        self.mask_dim = mask_dim
        self.mask_features = Conv2d(
            conv_dim,
            mask_dim,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        weight_init.c2_xavier_fill(self.mask_features)
        # extra fpn levels
        stride = min(self.transformer_feature_strides)
        self.num_fpn_levels = max(int(np.log2(stride) - np.log2(self.common_stride)), 1)

        lateral_convs = []
        output_convs = []

        use_bias = norm == ""
        for idx, in_channels in enumerate(self.feature_channels[:self.num_fpn_levels]):
            lateral_norm = get_norm(norm, conv_dim)
            output_norm = get_norm(norm, conv_dim)

            lateral_conv = Conv2d(
                in_channels, conv_dim, kernel_size=1, bias=use_bias, norm=lateral_norm
            )
            output_conv = Conv2d(
                conv_dim,
                conv_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=use_bias,
                norm=output_norm,
                activation=F.relu,
            )
            weight_init.c2_xavier_fill(lateral_conv)
            weight_init.c2_xavier_fill(output_conv)
            self.add_module("adapter_{}".format(idx + 1), lateral_conv)
            self.add_module("layer_{}".format(idx + 1), output_conv)

            lateral_convs.append(lateral_conv)
            output_convs.append(output_conv)
        # Place convs into top-down order (from low to high resolution)
        # to make the top-down computation in forward clearer.
        self.lateral_convs = lateral_convs[::-1]
        self.output_convs = output_convs[::-1]

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        ret = {}
        ret["input_shape"] = {
            k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
        }
        ret["conv_dim"] = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        ret["mask_dim"] = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        ret["norm"] = cfg.MODEL.SEM_SEG_HEAD.NORM
        ret["transformer_dropout"] = cfg.MODEL.DECODER.DROPOUT
        ret["transformer_nheads"] = cfg.MODEL.DECODER.NHEADS
        ret["transformer_dim_feedforward"] = cfg.MODEL.SEM_SEG_HEAD.DIM_FEEDFORWARD
        ret["transformer_enc_layers"] = cfg.MODEL.SEM_SEG_HEAD.TRANSFORMER_ENC_LAYERS
        ret["transformer_in_features"] = cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES
        ret["common_stride"] = cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE
        ret["total_num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.TOTAL_NUM_FEATURE_LEVELS
        ret["num_feature_levels"] = cfg.MODEL.SEM_SEG_HEAD.NUM_FEATURE_LEVELS
        ret["feature_order"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_ORDER

        # TreeFrog-Net modules
        ret["mode"] = cfg.MODEL.TREEFROG.MODE
        ret["has_kwargs"] = {
            "n_main": cfg.MODEL.HAS.N_MAIN,
            "n_sub": cfg.MODEL.HAS.N_SUB,
            "margin": cfg.MODEL.HAS.TAU_MARGIN,
            "q_chunk": cfg.MODEL.HAS.Q_CHUNK,
            "has_enabled": cfg.MODEL.HAS.ENABLED,
            "has_out_zero_init": cfg.MODEL.HAS.OUT_PROJ_ZERO_INIT,
            "has_weight_norm": cfg.MODEL.HAS.WEIGHT_NORM,
            "has_skip_dropped": cfg.MODEL.HAS.SKIP_DROPPED,
        }
        ret["fmsp_kwargs"] = {
            "stem_dim": cfg.MODEL.FMSP.STEM_DIM,
            "radii": tuple(cfg.MODEL.FMSP.RADII),
            "n_angles": cfg.MODEL.FMSP.N_ANGLES,
            "strip_len": cfg.MODEL.FMSP.STRIP_LEN,
            "fmsp_detach": cfg.MODEL.FMSP.DETACH,
            "fmsp_enabled": cfg.MODEL.FMSP.ENABLED,
        }
        ret["ssfe_kwargs"] = {
            "n_experts": cfg.MODEL.SSFE.NUM_EXPERTS,
            "top_k": cfg.MODEL.SSFE.TOP_K,
            "expert_dim": cfg.MODEL.SSFE.EXPERT_DIM,
            "polar_r_max": tuple(cfg.MODEL.SSFE.POLAR_R_MAX),
            "polar_rings": cfg.MODEL.SSFE.POLAR_RINGS,
            "polar_angles": cfg.MODEL.SSFE.POLAR_ANGLES,
            "curv_spans": tuple(tuple(s) for s in cfg.MODEL.SSFE.CURV_SPANS),
            "curv_axial": cfg.MODEL.SSFE.CURV_AXIAL,
            "curv_trans": cfg.MODEL.SSFE.CURV_TRANS,
            "curv_sample": cfg.MODEL.SSFE.CURV_SAMPLE,
            "ssfe_enabled": cfg.MODEL.SSFE.ENABLED,
        }
        ret["fmsp_warmup_iters"] = cfg.MODEL.FMSP.WARMUP_ITERS
        if cfg.MODEL.TREEFROG.MODE == "C":
            ret["fmsp_scale_max"] = cfg.MODEL.FMSP.SCALE_MAX
        else:
            ret["fmsp_scale_max"] = (cfg.MODEL.FMSP.SCALE_MAX_PAR,
                                     cfg.MODEL.FMSP.SCALE_MAX_PER)
        return ret

    @autocast(enabled=False)
    def forward_features(self, features, masks, targets=None):
        """
        :param features: multi-scale features from the backbone
        :param masks: image mask
        :param targets: training targets (for FMSP pseudo-labels), None in eval
        :return: mask_features, transformer_encoder_features, multi_scale_features,
                 aux losses dict, metrics dict
        """
        # backbone features
        srcs = []
        pos = []
        # additional downsampled features (more scales not provided by backbone)
        srcsl = []
        posl = []
        if self.total_num_feature_levels > self.transformer_num_feature_levels:
            smallest_feat = features[self.transformer_in_features[self.low_resolution_index]].float()
            _len_srcs = self.transformer_num_feature_levels
            for l in range(_len_srcs, self.total_num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](smallest_feat)
                else:
                    src = self.input_proj[l](srcsl[-1])
                srcsl.append(src)
                posl.append(self.pe_layer(src))
        srcsl = srcsl[::-1]
        # Reverse feature maps
        for idx, f in enumerate(self.transformer_in_features[::-1]):
            x = features[f].float()  # deformable attention does not support half precision
            srcs.append(self.input_proj[idx](x))
            pos.append(self.pe_layer(x))
        # high2low: additional-backbone; low2high: backbone-additional
        srcs.extend(srcsl) if self.feature_order == 'low2high' else srcsl.extend(srcs)
        pos.extend(posl) if self.feature_order == 'low2high' else posl.extend(pos)
        if self.feature_order != 'low2high':
            srcs = srcsl
            pos = posl

        # FMSP pseudo-labels from instance GT (training only)
        labels_img = None
        if self.training and targets is not None:
            if targets[0].get("fmsp_labels") is not None:
                # precomputed in the dataloader workers, already padded to the
                # padded image size by prepare_targets; just stack the batch
                labels_img = stack_fmsp_labels(
                    [t["fmsp_labels"] for t in targets],
                    next(self.parameters()).device)
            else:
                # fallback: build on the main process (blocks the GPU)
                labels_img = build_fmsp_labels(
                    targets, self.transformer.mode, next(self.parameters()).device,
                    self.fmsp_scale_max)

        y, spatial_shapes, level_start_index, losses, metrics = self.transformer(
            srcs, masks, pos, labels_img)
        bs = y.shape[0]

        split_size_or_sections = [None] * self.total_num_feature_levels
        for i in range(self.total_num_feature_levels):
            if i < self.total_num_feature_levels - 1:
                split_size_or_sections[i] = level_start_index[i + 1] - level_start_index[i]
            else:
                split_size_or_sections[i] = y.shape[1] - level_start_index[i]
        y = torch.split(y, split_size_or_sections, dim=1)

        out = []
        multi_scale_features = []
        num_cur_levels = 0
        for i, z in enumerate(y):
            out.append(z.transpose(1, 2).view(bs, -1, spatial_shapes[i][0], spatial_shapes[i][1]))

        for idx, f in enumerate(self.in_features[:self.num_fpn_levels][::-1]):
            x = features[f].float()
            lateral_conv = self.lateral_convs[idx]
            output_conv = self.output_convs[idx]
            cur_fpn = lateral_conv(x)
            y = cur_fpn + F.interpolate(
                out[self.high_resolution_index], size=cur_fpn.shape[-2:],
                mode="bilinear", align_corners=False
            )
            y = output_conv(y)
            out.append(y)

        for o in out:
            if num_cur_levels < self.total_num_feature_levels:
                multi_scale_features.append(o)
                num_cur_levels += 1

        return self.mask_features(out[-1]), out[0], multi_scale_features, losses, metrics
