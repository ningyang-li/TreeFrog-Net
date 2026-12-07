# Geometry pseudo-labels for FMSP supervision (zero annotation cost).
#
# Built online from the instance GT masks of each batch, at the padded image
# resolution; pooled per feature level by pool_labels().
#
# Generation happens either inside the dataloader workers (preferred:
# FMSPInstanceDatasetMapper attaches per-image label tensors to the dataset
# dict, treefrog.py pads them and the encoder stacks them via
# stack_fmsp_labels) or, as a fallback, on the main process inside the encoder
# forward (build_fmsp_labels). Both paths share build_fmsp_labels_image and
# produce identical results.
#
#   mode C (crater):    fg, radius (area-equivalent radius in pixels), valid
#   mode L (lineament): fg, length (skeleton arc length, pixels),
#                       width (2 x local half-width from distance transform),
#                       dir2 (sin 2t, cos 2t of the skeleton tangent), valid
#                       (junction zones of the skeleton are excluded from valid)
#
# Skeletonisation needs scikit-image (pip install scikit-image); it is only
# required for mode L.
#
# ---------------------------------------------------------------------------
# Label pooling, two versions (switch: LABEL_POOL_VERSION):
#
# v0_adaptive (BACKUP, kept verbatim below as build_fmsp_labels_image_v0 /
# pool_labels_v0_adaptive): fg = adaptive MAX pool (>0.25), scale = adaptive
# average pool masked by valid (>0.25). Any partially covered cell becomes
# foreground, so small instances straddling cell boundaries turn into flat
# rectangles / irregular fragments, the scale map is diluted with zeros at
# cell edges, and fg=1 cells can carry scale=0.
#
# v1_instance_majority (ACTIVE): per-instance geometric rasterization. Every
# cell votes for the instance that covers most of its pixels; a cell is
# foreground only when the winning instance covers >= FG_MAJORITY_FRAC of it
# (shapes stay regular: a 3x3 px crater rasterizes to a single square cell,
# a crater rim stays circular). Scale values are gathered from the WINNING
# instance's pixels only, so radius/length are exact per-instance constants
# (no edge dilution) and the scale map support coincides with fg. Instances
# whose cells all fall below the majority fraction (tiny instances on cell
# boundaries) are promoted: their best-covered cell is kept, guaranteeing at
# least one supervised cell per instance. Falls back to v0 when the image
# size is not an integer multiple of the target resolution.
# ---------------------------------------------------------------------------

import math
import warnings

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _skeletonize(mask):
    """Binary mask (H, W) uint8 -> skeleton (H, W) bool."""
    try:
        from skimage.morphology import skeletonize
        return skeletonize(mask > 0)
    except ImportError as e:
        raise ImportError(
            "scikit-image is required for FMSP-L skeleton pseudo-labels. "
            "Install with: pip install scikit-image") from e


def _skeleton_tangents(skel):
    """Local tangent (sin 2t, cos 2t) at each skeleton pixel via neighbourhood PCA.

    :param skel: (H, W) bool
    :return: dir2 (H, W, 2) float32, valid skeleton pixels only
    """
    H, W = skel.shape
    ys, xs = np.nonzero(skel)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)           # (P, 2) x, y
    dir2 = np.zeros((H, W, 2), dtype=np.float32)
    if len(pts) < 3:
        return dir2
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    win = 5
    for i, p in enumerate(pts):
        idx = tree.query_ball_point(p, r=win)
        if len(idx) < 3:
            continue
        nb = pts[idx] - p
        cov = nb.T @ nb / len(idx)
        eigvals, eigvecs = np.linalg.eigh(cov)
        v = eigvecs[:, np.argmax(eigvals)]                        # principal axis (x, y)
        nrm = np.linalg.norm(v)
        if nrm < 1e-6:
            continue
        v = v / nrm
        # double angle removes the sign ambiguity of the axis
        dir2[int(p[1]), int(p[0])] = [2 * v[0] * v[1], v[0] ** 2 - v[1] ** 2]
    return dir2


def _skeleton_junctions(skel):
    """Skeleton pixels with >= 3 8-neighbours, dilated by 1 (junction zones)."""
    k = np.ones((3, 3), np.uint8)
    nb = cv2.filter2D(skel.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT) - skel
    junction = (skel & (nb >= 3)).astype(np.uint8)
    return cv2.dilate(junction, k, iterations=1).astype(bool)


# ===========================================================================
# V0 backup (verbatim original implementation, 2026-10)
# Kept for A/B comparison and as the fallback of v1. Do not modify.
# ===========================================================================

def build_fmsp_labels_image_v0(masks, mode, scale_max=None):
    """Build image-resolution pseudo-label maps for ONE image.

    :param masks: (G, H, W) uint8 numpy array of instance masks
    :param mode:  'C' or 'L'
    :param scale_max: dataset-wide normalisation constants for the scale maps;
        mode C: scalar, the maximum instance radius over the whole dataset;
        mode L: (max_length, max_width). The scale labels are divided by these
        maxima and therefore lie in (0, 1], matching the sigmoid scale heads of
        FMSP (s_eff = f * s). None keeps raw pixel units (visualisation
        scripts only; training must always pass the dataset statistics).
    :return: dict of numpy arrays: fg/radius/length/width/valid (H, W) float32,
             dir2 (2, H, W) float32
        mode C: fg, radius, valid
        mode L: fg, length, width, dir2, valid
    """
    G, H, W = masks.shape
    fg = (masks.sum(0) > 0).astype(np.float32)
    valid = fg.copy()
    if mode == 'C':
        radius = np.zeros((H, W), np.float32)
        for g in range(G):
            m = masks[g]
            area = float(m.sum())
            if area <= 0:
                continue
            radius[m > 0] = math.sqrt(area / math.pi)
        if scale_max is not None:
            radius = radius / float(scale_max)
        return {'fg': fg, 'radius': radius, 'valid': valid}

    length = np.zeros((H, W), np.float32)
    width = np.zeros((H, W), np.float32)
    dir2map = np.zeros((2, H, W), np.float32)
    for g in range(G):
        m = masks[g]
        if m.sum() <= 0:
            continue
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)   # half-width
        width[m > 0] = 2.0 * dist[m > 0]
        skel = _skeletonize(m)
        n_skel = int(skel.sum())
        if n_skel < 3:
            # degenerate instance: no skeleton supervision
            valid[m > 0] = 0.0
            continue
        junction = _skeleton_junctions(skel)
        dir2 = _skeleton_tangents(skel)
        ys, xs = np.nonzero(skel & ~junction)
        if len(ys) < 3:
            valid[m > 0] = 0.0
            continue
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        my, mx = np.nonzero(m)
        _, nn_idx = tree.query(np.stack([mx, my], axis=1))
        # propagate skeleton properties to the whole instance
        length[my, mx] = float(n_skel)
        d2 = dir2[ys[nn_idx], xs[nn_idx]]                 # (N, 2)
        keep = (np.abs(d2).sum(1) > 0)
        dir2map[0, my[keep], mx[keep]] = d2[keep, 0]
        dir2map[1, my[keep], mx[keep]] = d2[keep, 1]
        # exclude junction zones from supervision
        zone = junction & (m > 0)
        valid[zone] = 0.0
    if scale_max is not None:
        length = length / float(scale_max[0])
        width = width / float(scale_max[1])
    return {'fg': fg, 'length': length, 'width': width,
            'dir2': dir2map, 'valid': valid}


def pool_labels_v0_adaptive(labels, out_hw, mode):
    """Pool image-resolution labels to one feature-level resolution.

    fg: max pooling; scale/dir: valid-masked average pooling.
    :param labels: output of build_fmsp_labels
    :param out_hw: (H_l, W_l)
    :param mode:   'C' or 'L'
    """
    out = {}
    fg = F.adaptive_max_pool2d(labels['fg'], out_hw)
    out['fg'] = (fg > 0.25).float()

    valid = labels['valid']
    vp = F.adaptive_avg_pool2d(valid, out_hw)
    out['valid'] = (vp > 0.25).float()

    def masked_avg(x):
        num = F.adaptive_avg_pool2d(x * valid, out_hw)
        return num / (vp + 1e-6)

    if mode == 'C':
        out['radius'] = masked_avg(labels['radius'])
    else:
        out['length'] = masked_avg(labels['length'])
        out['width'] = masked_avg(labels['width'])
        d = labels['dir2'] * valid                                 # (B,2,H,W)
        num = F.adaptive_avg_pool2d(d, out_hw)
        d2 = num / (vp + 1e-6)
        n = d2.norm(dim=1, keepdim=True)
        d2 = torch.where(n > 1e-4, d2 / (n + 1e-6), torch.zeros_like(d2))
        out['dir2'] = d2
    return out


# ===========================================================================
# V1: instance-majority rasterization
# ===========================================================================

# "v1_instance_majority" (active) or "v0_adaptive" (backup below)
LABEL_POOL_VERSION = "v1_instance_majority"

FG_MAJORITY_FRAC = 0.5   # a cell is foreground of instance g iff g covers at
                         # least this fraction of the cell's pixels
VALID_MIN_FRAC = 0.5     # (mode L) fraction of the winner instance's pixels
                         # that must be junction-valid inside the cell
PROMOTE_VANISHED = True  # instances below the majority fraction in every cell
                         # still get their single best-covered cell kept

_warned_v1_fallback = False


def _warn_v1_fallback(reason):
    global _warned_v1_fallback
    if not _warned_v1_fallback:
        _warned_v1_fallback = True
        warnings.warn(
            f"pool_labels v1 unavailable ({reason}); falling back to "
            "pool_labels_v0_adaptive for this level.")


def build_fmsp_labels_image(masks, mode, scale_max=None):
    """Build image-resolution pseudo-label maps for ONE image (V1).

    Identical to build_fmsp_labels_image_v0 except for the additional
    'inst' entry: the instance-index map (H, W) int32, 0 = background,
    g = instance g + 1. pool_labels (v1) uses it for per-instance
    geometric rasterization.

    :return: v0 outputs plus 'inst' (H, W) int32
    """
    G, H, W = masks.shape
    fg = (masks.sum(0) > 0).astype(np.float32)
    valid = fg.copy()
    inst = np.zeros((H, W), np.int32)
    for g in range(G):
        m = masks[g]
        if m.sum() <= 0:
            continue
        inst[m > 0] = g + 1
    if mode == 'C':
        radius = np.zeros((H, W), np.float32)
        for g in range(G):
            m = masks[g]
            area = float(m.sum())
            if area <= 0:
                continue
            radius[m > 0] = math.sqrt(area / math.pi)
        if scale_max is not None:
            radius = radius / float(scale_max)
        return {'fg': fg, 'radius': radius, 'valid': valid, 'inst': inst}

    length = np.zeros((H, W), np.float32)
    width = np.zeros((H, W), np.float32)
    dir2map = np.zeros((2, H, W), np.float32)
    for g in range(G):
        m = masks[g]
        if m.sum() <= 0:
            continue
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)   # half-width
        width[m > 0] = 2.0 * dist[m > 0]
        skel = _skeletonize(m)
        n_skel = int(skel.sum())
        if n_skel < 3:
            # degenerate instance: no skeleton supervision
            valid[m > 0] = 0.0
            continue
        junction = _skeleton_junctions(skel)
        dir2 = _skeleton_tangents(skel)
        ys, xs = np.nonzero(skel & ~junction)
        if len(ys) < 3:
            valid[m > 0] = 0.0
            continue
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        my, mx = np.nonzero(m)
        _, nn_idx = tree.query(np.stack([mx, my], axis=1))
        # propagate skeleton properties to the whole instance
        length[my, mx] = float(n_skel)
        d2 = dir2[ys[nn_idx], xs[nn_idx]]                 # (N, 2)
        keep = (np.abs(d2).sum(1) > 0)
        dir2map[0, my[keep], mx[keep]] = d2[keep, 0]
        dir2map[1, my[keep], mx[keep]] = d2[keep, 1]
        # exclude junction zones from supervision
        zone = junction & (m > 0)
        valid[zone] = 0.0
    if scale_max is not None:
        length = length / float(scale_max[0])
        width = width / float(scale_max[1])
    return {'fg': fg, 'length': length, 'width': width,
            'dir2': dir2map, 'valid': valid, 'inst': inst}


def _unfold_cells(x, sh, sw):
    """(B, C, H, W) -> (B, C, Hl*Wl, sh*sw), cells in row-major order."""
    B, C, H, W = x.shape
    Hl, Wl = H // sh, W // sw
    x = x.unfold(2, sh, sh).unfold(3, sw, sw)             # (B,C,Hl,Wl,sh,sw)
    return x.reshape(B, C, Hl * Wl, sh * sw)


def _instance_pool(labels, out_hw, mode):
    """Per-instance majority rasterization of image-res labels to out_hw.

    Every target cell inspects the sh x sw image pixels it aggregates and
    assigns itself to the instance covering the largest fraction of them.
    Foreground requires the winner to cover >= FG_MAJORITY_FRAC of the cell;
    instances left without any cell are promoted to their best-covered cell
    (PROMOTE_VANISHED). Scale values are computed from the winner instance's
    pixels only: radius/length are exact per-instance constants, width/dir2
    are winner-masked means (dir2 renormalised).

    :return: pooled label dict (same keys as pool_labels_v0_adaptive),
        or None when the sizes are not an integer multiple (caller falls
        back to v0)
    """
    fg_img = labels['fg']
    B, _, H, W = fg_img.shape
    Hl, Wl = out_hw
    if H % Hl != 0 or W % Wl != 0:
        return None
    if 'inst' not in labels:
        return None
    sh, sw = H // Hl, W // Wl
    P = sh * sw
    device = fg_img.device
    inst = labels['inst']
    G = int(inst.max().item())
    cells = Hl * Wl
    ids = _unfold_cells(inst, sh, sw)[:, 0].long()          # (B,cells,P)
    rows = B * cells
    row_id = (torch.arange(B, device=device).view(B, 1, 1) * cells
              + torch.arange(cells, device=device).view(1, cells, 1))
    index = (row_id * (G + 1) + ids).reshape(-1)            # (B*cells*P,)

    def hist(val_map):
        """(B,C,H,W) -> (rows, G+1): sum of val_map over the pixels of
        every (batch, cell, instance-id) combination."""
        v = _unfold_cells(val_map, sh, sw)                  # (B,C,cells,P)
        c = v.shape[1]
        h = val_map.new_zeros(rows * (G + 1))
        h.scatter_add_(0, index.repeat(c),
                       v.permute(1, 0, 2, 3).reshape(-1))
        return h.view(rows, G + 1)

    cnt = hist(torch.ones_like(fg_img))
    cnt_v = hist(labels['valid'])
    if mode == 'C':
        val_r = hist(labels['radius'])
    else:
        val_len = hist(labels['length'])
        val_w = hist(labels['width'])
        val_d0 = hist(labels['dir2'][:, :1])
        val_d1 = hist(labels['dir2'][:, 1:])

    cnt_bcg = cnt.view(B, cells, G + 1)
    win_cnt, winner = cnt_bcg.max(dim=-1)                   # (B,cells)
    keep = (winner > 0) & (win_cnt >= FG_MAJORITY_FRAC * P)

    # promote instances whose cells all fell below the majority fraction
    tot = cnt_bcg.sum(dim=1)                                # (B,G+1)
    covered = fg_img.new_zeros(B, G + 1)
    covered.scatter_add_(1, winner.masked_fill(~keep, 0),
                         keep.to(fg_img.dtype))
    vanished = (tot > 0) & (covered == 0)
    vanished[:, 0] = False                                  # id 0 = background
    if PROMOTE_VANISHED and bool(vanished.any()):
        vb, vg = vanished.nonzero(as_tuple=True)
        for b, g in zip(vb.tolist(), vg.tolist()):
            cell_star = int(cnt_bcg[b, :, g].argmax())
            winner[b, cell_star] = g
            keep[b, cell_star] = True

    def gather_w(h):
        return h.view(B, cells, G + 1).gather(
            2, winner.unsqueeze(-1)).squeeze(-1)            # (B,cells)

    cnt_w = gather_w(cnt).clamp(min=1.0)
    fg = keep.to(fg_img.dtype).view(B, 1, Hl, Wl)
    out = {'fg': fg}
    if mode == 'C':
        # radius is filled with a per-instance constant at image res, so the
        # winner-restricted mean is EXACTLY that constant on every fg cell
        out['radius'] = (gather_w(val_r) / cnt_w).view(B, 1, Hl, Wl) * fg
        out['valid'] = fg.clone()
    else:
        out['length'] = (gather_w(val_len) / cnt_w).view(B, 1, Hl, Wl) * fg
        out['width'] = (gather_w(val_w) / cnt_w).view(B, 1, Hl, Wl) * fg
        valid_frac = gather_w(cnt_v) / cnt_w
        out['valid'] = (valid_frac >= VALID_MIN_FRAC).to(
            fg_img.dtype).view(B, 1, Hl, Wl)
        d0 = gather_w(val_d0) / cnt_w
        d1 = gather_w(val_d1) / cnt_w
        nrm = torch.sqrt(d0 * d0 + d1 * d1)
        inv = torch.where(nrm > 1e-4, 1.0 / (nrm + 1e-6),
                          fg_img.new_zeros(()))
        dir2 = torch.stack([d0 * inv, d1 * inv], dim=1)     # (B,2,Hl*Wl)
        out['dir2'] = dir2.view(B, 2, Hl, Wl) * keep.to(
            fg_img.dtype).view(B, 1, Hl, Wl)
    return out


def stack_fmsp_labels(imgs, device=None):
    """Stack a list of per-image label dicts into batched float32 tensors.

    Each entry maps fg/radius/length/width/valid -> (H, W) and dir2 -> (2, H, W);
    entries may be numpy arrays or torch tensors of any dtype.
    :return: dict with (B, 1, H, W) entries, dir2 (B, 2, H, W)
    """
    out = {}
    keys = imgs[0].keys()
    for k in keys:
        ts = []
        for im in imgs:
            v = im[k]
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(np.ascontiguousarray(v))
            ts.append(v.to(torch.float32))
        t = torch.stack(ts)
        if k != 'dir2':
            t = t.unsqueeze(1)                            # (B, 1, H, W)
        out[k] = t.to(device) if device is not None else t
    return out


def build_fmsp_labels(targets, mode, device, scale_max=None):
    """Build image-resolution pseudo-label maps for a batch.

    :param targets: list of per-image dicts, each with 'masks' (G, H, W) binary
    :param mode:    'C' or 'L'
    :param device:  output device
    :param scale_max: dataset-wide normalisation constants (see
                      build_fmsp_labels_image)
    :return: dict of tensors (B, 1, H, W) (dir2: (B, 2, H, W))
        mode C: fg, radius, valid
        mode L: fg, length, width, dir2, valid
    """
    imgs = []
    for t in targets:
        masks = t['masks'].detach().cpu().numpy().astype(np.uint8)  # (G, H, W)
        imgs.append(build_fmsp_labels_image(masks, mode, scale_max))
    return stack_fmsp_labels(imgs, device)


def pool_labels(labels, out_hw, mode):
    """Pool image-resolution labels to one feature-level resolution.

    V1 (instance-majority rasterization, see module docstring) with
    automatic fallback to the v0 backup when the image size is not an
    integer multiple of out_hw or the instance-index map is missing.
    Returns the same keys as pool_labels_v0_adaptive.
    """
    if LABEL_POOL_VERSION == "v1_instance_majority":
        out = _instance_pool(labels, out_hw, mode)
        if out is not None:
            return out
        reason = ("sizes not divisible"
                  if ('inst' in labels) else "no 'inst' map")
        _warn_v1_fallback(reason)
    return pool_labels_v0_adaptive(labels, out_hw, mode)
