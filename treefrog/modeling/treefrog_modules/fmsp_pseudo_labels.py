# FMSP pseudo-label generation (release version).
#
# Implements exactly the label generation described in the supplementary
# material of "Tree Frog-Inspired Hierarchical Autonomous Sampling Network
# for Lunar Landform Recognition":
#
#   - foreground label: union of all instance masks
#   - mode C (crater):    scale label = area-equivalent radius sqrt(A / pi)
#   - mode L (lineament): axial scale = skeleton arc length (orthogonal
#                         edges weighted by 1, diagonal edges by sqrt(2),
#                         every edge counted once), transverse scale =
#                         mask area / skeleton arc length
#   - regions shared by multiple instances take the MEAN scale of all
#     covering instances
#   - scale labels are normalized by dataset-level maxima (scale_max)
#
# Labels are built at image resolution and pooled to every feature level
# by instance-majority rasterization: each target cell adopts the instance
# covering most of its pixels and becomes foreground when the winner
# covers at least FG_MAJORITY_FRAC of the cell; scale values are gathered
# from the winning instance's pixels only, so per-instance constants stay
# exact. Instances winning no cell are promoted to their best-covered
# cell, guaranteeing at least one supervised cell per instance.
#
# Public interface (identical to the training implementation):
#   build_fmsp_labels_image(masks, mode, scale_max=None)
#   build_fmsp_labels(targets, mode, device, scale_max=None)
#   stack_fmsp_labels(imgs, device=None)
#   pool_labels(labels, out_hw, mode)
#
# Skeletonization needs scikit-image (pip install scikit-image), mode L
# only.

import numpy as np
import torch
import torch.nn.functional as F

FG_MAJORITY_FRAC = 0.5   # a cell is foreground iff the winning instance
                         # covers at least this fraction of its pixels
PROMOTE_VANISHED = True  # instances below the majority fraction in every
                         # cell still keep their single best-covered cell


def _skeletonize(mask):
    """Binary mask (H, W) -> skeleton (H, W) bool."""
    try:
        from skimage.morphology import skeletonize
    except ImportError as e:
        raise ImportError(
            "scikit-image is required for FMSP-L skeleton pseudo-labels. "
            "Install with: pip install scikit-image") from e
    return skeletonize(mask > 0)


def _skeleton_length(skel):
    """Arc length of a binary skeleton. Four forward neighbor pairs are
    examined so that every edge is counted exactly once, with weight 1
    for horizontal and vertical edges and sqrt(2) for diagonal edges."""
    s = skel.astype(np.float32)
    orth = (s[:, :-1] * s[:, 1:]).sum() + (s[:-1] * s[1:]).sum()
    diag = (s[:-1, :-1] * s[1:, 1:]).sum() + (s[1:, :-1] * s[:-1, 1:]).sum()
    return float(orth + np.sqrt(2.0) * diag)


def build_fmsp_labels_image(masks, mode, scale_max=None):
    """Build image-resolution pseudo-label maps for ONE image.

    :param masks: (G, H, W) uint8 numpy array of instance masks
    :param mode:  'C' or 'L'
    :param scale_max: dataset-wide normalization constants for the scale
        maps; mode C: scalar, the maximum instance radius over the whole
        dataset; mode L: (max_length, max_width). Training must always
        pass the dataset statistics so that the scale labels lie in
        (0, 1]; None keeps raw pixel units (visualization only).
    :return: dict of numpy arrays
        mode C: fg, radius, valid, inst
        mode L: fg, length, width, valid, inst
        fg/radius/length/width/valid: (H, W) float32; inst: (H, W) int32
        with 0 = background and g + 1 = instance g. Where instance masks
        overlap, the scale maps store the mean of all covering instances,
        while inst keeps the last one (inst is only used for cell votes
        in pool_labels).
    """
    G, H, W = masks.shape
    fg = (masks.sum(0) > 0).astype(np.float32)
    valid = fg.copy()
    inst = np.zeros((H, W), np.int32)
    acc_a = np.zeros((H, W), np.float32)   # summed radius / axial scales
    acc_t = np.zeros((H, W), np.float32)   # summed transverse scales
    cnt = np.zeros((H, W), np.float32)     # number of covering instances

    if mode == 'C':
        for g in range(G):
            m = masks[g] > 0
            area = float(m.sum())
            if area <= 0:
                continue
            inst[m] = g + 1
            acc_a[m] += np.sqrt(area / np.pi)   # area-equivalent radius
            cnt[m] += 1.0
        radius = acc_a / np.maximum(cnt, 1.0)
        if scale_max is not None:
            radius = radius / float(scale_max)
        return {'fg': fg, 'radius': radius, 'valid': valid, 'inst': inst}

    for g in range(G):
        m = masks[g] > 0
        area = float(m.sum())
        if area <= 0:
            continue
        length = _skeleton_length(_skeletonize(m))
        if length < 1e-6:
            # degenerate instance: excluded from the scale supervision
            valid[m] = 0.0
            continue
        inst[m] = g + 1
        acc_a[m] += length
        acc_t[m] += area / length
        cnt[m] += 1.0
    denom = np.maximum(cnt, 1.0)
    length_map = acc_a / denom
    width_map = acc_t / denom
    if scale_max is not None:
        length_map = length_map / float(scale_max[0])
        width_map = width_map / float(scale_max[1])
    return {'fg': fg, 'length': length_map, 'width': width_map,
            'valid': valid, 'inst': inst}


def stack_fmsp_labels(imgs, device=None):
    """Stack per-image label dicts into batched float32 tensors of shape
    (B, 1, H, W). inst is carried as float32 (exact for instance indices)
    and cast back to integer inside pool_labels."""
    out = {}
    for k in imgs[0].keys():
        ts = []
        for im in imgs:
            v = im[k]
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(np.ascontiguousarray(v))
            ts.append(v.to(torch.float32))
        out[k] = torch.stack(ts).unsqueeze(1)
        if device is not None:
            out[k] = out[k].to(device)
    return out


def build_fmsp_labels(targets, mode, device, scale_max=None):
    """Build image-resolution pseudo-label maps for a batch.

    :param targets: list of per-image dicts, each with 'masks' (G, H, W)
    :param mode:    'C' or 'L'
    :param device:  output device
    :param scale_max: dataset-wide normalization constants (see
                      build_fmsp_labels_image)
    :return: dict of tensors (B, 1, H, W)
        mode C: fg, radius, valid, inst
        mode L: fg, length, width, valid, inst
    """
    imgs = []
    for t in targets:
        masks = t['masks'].detach().cpu().numpy().astype(np.uint8)
        imgs.append(build_fmsp_labels_image(masks, mode, scale_max))
    return stack_fmsp_labels(imgs, device)


def _unfold_cells(x, sh, sw):
    """(B, C, H, W) -> (B, C, Hl*Wl, sh*sw), cells in row-major order."""
    B, C, H, W = x.shape
    Hl, Wl = H // sh, W // sw
    x = x.unfold(2, sh, sh).unfold(3, sw, sw)
    return x.reshape(B, C, Hl * Wl, sh * sw)


def _instance_pool(labels, out_hw, mode):
    """Instance-majority rasterization of image-resolution labels.

    Every target cell adopts the instance covering most of its pixels and
    becomes foreground when the winner covers at least FG_MAJORITY_FRAC
    of the cell. Scale values are gathered from the winning instance's
    pixels only. Instances winning no cell are promoted to their
    best-covered cell (PROMOTE_VANISHED). Returns None when the image
    size is not an integer multiple of out_hw or the inst map is missing.
    """
    fg_img = labels['fg']
    B, _, H, W = fg_img.shape
    Hl, Wl = out_hw
    if H % Hl != 0 or W % Wl != 0 or 'inst' not in labels:
        return None
    sh, sw = H // Hl, W // Wl
    P = sh * sw
    inst = labels['inst']
    G = int(inst.max().item())
    cells = Hl * Wl
    ids = _unfold_cells(inst, sh, sw)[:, 0].long()          # (B,cells,P)
    rows = B * cells
    row_id = (torch.arange(B, device=inst.device).view(B, 1, 1) * cells
              + torch.arange(cells, device=inst.device).view(1, cells, 1))
    index = (row_id * (G + 1) + ids).reshape(-1)            # (B*cells*P,)

    def hist(val_map):
        """(B,C,H,W) -> (rows, G+1): per-(batch, cell, instance) sums."""
        v = _unfold_cells(val_map, sh, sw)
        c = v.shape[1]
        h = val_map.new_zeros(rows * (G + 1))
        h.scatter_add_(0, index.repeat(c),
                       v.permute(1, 0, 2, 3).reshape(-1))
        return h.view(rows, G + 1)

    cnt = hist(torch.ones_like(fg_img))
    cnt_v = hist(labels['valid'])
    val_a = hist(labels['radius'] if mode == 'C' else labels['length'])
    val_t = None if mode == 'C' else hist(labels['width'])

    cnt_bcg = cnt.view(B, cells, G + 1)
    win_cnt, winner = cnt_bcg.max(dim=-1)                   # (B,cells)
    keep = (winner > 0) & (win_cnt >= FG_MAJORITY_FRAC * P)

    # promote instances whose cells all fell below the majority fraction
    if PROMOTE_VANISHED:
        tot = cnt_bcg.sum(dim=1)                            # (B,G+1)
        covered = fg_img.new_zeros(B, G + 1)
        covered.scatter_add_(1, winner.masked_fill(~keep, 0),
                             keep.to(fg_img.dtype))
        vanished = (tot > 0) & (covered == 0)
        vanished[:, 0] = False                              # 0 = background
        if bool(vanished.any()):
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
    valid = ((gather_w(cnt_v) / cnt_w) >= FG_MAJORITY_FRAC).to(
        fg_img.dtype).view(B, 1, Hl, Wl) * fg
    out = {'fg': fg, 'valid': valid}
    scale_a = (gather_w(val_a) / cnt_w).view(B, 1, Hl, Wl) * fg
    if mode == 'C':
        out['radius'] = scale_a
    else:
        out['length'] = scale_a
        out['width'] = (gather_w(val_t) / cnt_w).view(B, 1, Hl, Wl) * fg
    return out


def _adaptive_pool(labels, out_hw, mode):
    """Fallback when instance-majority rasterization is unavailable:
    max pooling for fg/valid and valid-masked average pooling for the
    scale maps."""
    fg = (F.adaptive_max_pool2d(labels['fg'], out_hw) > 0.5).float()
    valid = (F.adaptive_max_pool2d(labels['valid'], out_hw) > 0.5)
    valid = valid.float() * fg
    vp = F.adaptive_avg_pool2d(labels['valid'], out_hw) + 1e-6

    def masked_avg(x):
        return F.adaptive_avg_pool2d(x * labels['valid'], out_hw) / vp

    out = {'fg': fg, 'valid': valid}
    if mode == 'C':
        out['radius'] = masked_avg(labels['radius'])
    else:
        out['length'] = masked_avg(labels['length'])
        out['width'] = masked_avg(labels['width'])
    return out


def pool_labels(labels, out_hw, mode):
    """Pool image-resolution labels to one feature-level resolution by
    instance-majority rasterization, with adaptive pooling as the
    fallback for non-divisible sizes."""
    out = _instance_pool(labels, out_hw, mode)
    if out is None:
        out = _adaptive_pool(labels, out_hw, mode)
    return out
