# FMSP: Foreground Morphology-guided Scale Prior
#
# Per-level foreground-gated scale prior for TreeFrog-Net.
#   mode "C" (crater):     annular radial profile -> scalar scale s, foreground f
#   mode "L" (lineament):  4-direction depthwise strip convs -> (s_par, s_per, theta), f
#
# One FMSP instance belongs to one encoder layer (parameters are NOT shared
# across encoder layers); inside one instance the same weights process every
# feature level.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_at_offsets(feat, offsets):
    """Bilinear sampling of a 2D feature map at per-pixel relative offsets.

    :param feat:     (B, C, H, W)
    :param offsets:  (B, H, W, P, 2), pixel units, (dx, dy) relative to each pixel
    :return:         (B, C, H, W, P)
    """
    B, C, H, W = feat.shape
    P = offsets.shape[3]
    ys = torch.arange(H, device=feat.device, dtype=feat.dtype).view(1, H, 1, 1)
    xs = torch.arange(W, device=feat.device, dtype=feat.dtype).view(1, 1, W, 1)
    gx = (xs + offsets[..., 0] + 0.5) / W * 2.0 - 1.0
    gy = (ys + offsets[..., 1] + 0.5) / H * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).view(B, H, W * P, 2)
    out = F.grid_sample(feat, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return out.view(B, C, H, W, P)


class FMSP(nn.Module):
    """Foreground morphology-guided scale prior (one encoder layer, all levels)."""

    def __init__(self, mode='C', in_dim=256, stem_dim=64,
                 radii=(4, 8, 16), n_angles=8, strip_len=15):
        super().__init__()
        assert mode in ('C', 'L')
        self.mode = mode
        self.stem_dim = stem_dim
        # scale labels are normalised by the dataset-wide maximum to (0, 1];
        # the scale heads are plain sigmoid regressors in that range and the
        # effective scale is s_eff = f * s (f = foreground probability)
        self.radii = tuple(radii)
        self.n_angles = n_angles
        self.strip_len = strip_len

        # shared stem: Conv3x3(C->stem_dim) + GN + SiLU
        self.stem = nn.Sequential(
            nn.Conv2d(in_dim, stem_dim, kernel_size=3, padding=1, groups=in_dim),
            # nn.Conv2d(in_dim, stem_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, stem_dim),
            nn.SiLU(),
        )

        # foreground head (both modes); it reads the SAMPLED morphology
        # features (aggregated ring profile in mode C, direction-weighted
        # strip features in mode L), not the raw stem features
        self.f_head = nn.Conv2d(stem_dim, 1, kernel_size=1)

        if mode == 'C':
            # annular radial profile: len(radii) rings x n_angles points
            n_pts = len(self.radii) * n_angles
            offsets = []
            for r in self.radii:
                for a in range(n_angles):
                    phi = 2.0 * math.pi * a / n_angles
                    offsets.append([r * math.cos(phi), r * math.sin(phi)])
            self.register_buffer('ring_offsets',
                                 torch.tensor(offsets, dtype=torch.float32).view(1, 1, 1, n_pts, 2))
            # 1x1 conv aggregation of the profile
            self.profile_agg = nn.Sequential(
                nn.Conv2d(stem_dim * n_pts, stem_dim, kernel_size=1),
                nn.GroupNorm(8, stem_dim),
                nn.SiLU(),
            )
            self.s_head = nn.Conv2d(stem_dim, 1, kernel_size=1)
        else:
            # 4 base directions: 0 / 45 / 90 / 135 degrees
            L = strip_len
            # 0 and 90 degrees: direct depthwise strip convs
            self.strip_h = nn.Conv2d(stem_dim, stem_dim, kernel_size=(1, L),
                                     padding=(0, L // 2), groups=stem_dim)
            self.strip_v = nn.Conv2d(stem_dim, stem_dim, kernel_size=(L, 1),
                                     padding=(L // 2, 0), groups=stem_dim)
            # +-45 degrees: 31-tap diagonal bilinear sampling + depthwise 1D conv
            taps = torch.arange(L, dtype=torch.float32) - L // 2
            c = math.sqrt(0.5)
            off_45 = torch.stack([taps * c, taps * c], dim=-1)    # (L, 2) dx, dy
            off_135 = torch.stack([taps * c, -taps * c], dim=-1)  # (L, 2)
            self.register_buffer('diag45_offsets', off_45.view(1, 1, 1, L, 2))
            self.register_buffer('diag135_offsets', off_135.view(1, 1, 1, L, 2))
            self.strip_d1 = nn.Conv1d(stem_dim, stem_dim, kernel_size=L,
                                      groups=stem_dim)
            self.strip_d2 = nn.Conv1d(stem_dim, stem_dim, kernel_size=L,
                                      groups=stem_dim)
            # per-direction pointwise
            self.pointwise = nn.ModuleList(
                [nn.Conv2d(stem_dim, stem_dim, kernel_size=1) for _ in range(4)])
            # direction strength head (one per base direction)
            self.dir_head = nn.ModuleList(
                [nn.Conv2d(stem_dim, 1, kernel_size=1) for _ in range(4)])
            # steerable bases: theta_d = 0, 45, 90, 135 deg -> (sin 2t, cos 2t)
            sin2 = torch.tensor([0.0, 1.0, 0.0, -1.0])
            cos2 = torch.tensor([1.0, -1.0, 1.0, -1.0])
            self.register_buffer('sin2_base', sin2.view(1, 4, 1, 1))
            self.register_buffer('cos2_base', cos2.view(1, 4, 1, 1))
            # scale heads on axial / transverse aggregated features
            self.s_par_head = nn.Conv2d(stem_dim, 1, kernel_size=1)
            self.s_per_head = nn.Conv2d(stem_dim, 1, kernel_size=1)

    def forward(self, x, warmup=False):
        """Run FMSP on one feature level.

        :param x:       (B, C, H, W) feature map of one level
        :param warmup:  if True, foreground probability is fixed to 0.5
                        (scale prior half-active, training warmup)
        :return: dict of per-pixel fields, each (B, 1, H, W) unless noted:
            common:  f, r_eq
            mode C:  s, s_eff
            mode L:  s_par, s_per, s_par_eff, s_per_eff, theta, dir2 (B, 2, H, W)
        """
        feat = self.stem(x)
        # feat = x
        # feat = self.pre_proj(F.silu(feat[..., :64]) if False else feat)

        if self.mode == 'C':
            B, _, H, W = feat.shape
            offs = self.ring_offsets.expand(B, H, W, -1, -1)
            prof = sample_at_offsets(feat, offs)                # (B, S, H, W, P)
            prof = prof.permute(0, 1, 4, 2, 3).reshape(B, -1, H, W)
            prof = self.profile_agg(prof)                       # (B, S, H, W)
            # foreground probability from the sampled profile
            f = torch.sigmoid(self.f_head(prof))
            if warmup:
                f = torch.full_like(f, 0.5)
            s = torch.sigmoid(self.s_head(prof))                # (0, 1)
            s_eff = f * s
           
            # import torchvision.utils as vutils
            # vutils.save_image(f[0], 'fea/f.png', normalize=True)
            # vutils.save_image(s[0], 'fea/s.png', normalize=True)
            # vutils.save_image(s_eff[0], 'fea/s_eff.png', normalize=True)

            return {
                'f': f, 's': s, 's_eff': s_eff,
                'r_eq': s_eff,
            }

        # ---------------- mode L ----------------
        B, _, H, W = feat.shape
        resp = []
        resp.append(self.strip_h(feat))                         # 0 deg
        d45 = sample_at_offsets(feat, self.diag45_offsets.expand(B, H, W, -1, -1))
        d45 = d45.permute(0, 2, 3, 1, 4).reshape(B * H * W, self.stem_dim, self.strip_len)
        resp.append(self.strip_d1(d45).view(B, self.stem_dim, H, W))   # 45 deg
        resp.append(self.strip_v(feat))                         # 90 deg
        d135 = sample_at_offsets(feat, self.diag135_offsets.expand(B, H, W, -1, -1))
        d135 = d135.permute(0, 2, 3, 1, 4).reshape(B * H * W, self.stem_dim, self.strip_len)
        resp.append(self.strip_d2(d135).view(B, self.stem_dim, H, W))  # 135 deg
        feats_d = [pw(r) for pw, r in zip(self.pointwise, resp)]  # 4 x (B, S, H, W)

        # direction strengths -> softmax weights over the 4 base directions
        a = torch.cat([head(fd) for head, fd in zip(self.dir_head, feats_d)], dim=1)  # (B,4,H,W)
        w = F.softmax(a, dim=1)                                 # (B,4,H,W)

        # steerable orientation export (double-angle)
        sin2 = (w * self.sin2_base).sum(dim=1, keepdim=True)    # (B,1,H,W)
        cos2 = (w * self.cos2_base).sum(dim=1, keepdim=True)
        theta = 0.5 * torch.atan2(sin2, cos2)                   # (B,1,H,W)
        dir2 = torch.cat([sin2, cos2], dim=1)                   # (B,2,H,W)

        # axial / transverse feature aggregation
        # pairing: 0<->90 (d, d+2), 45<->135 (d, d+2)
        feat_par = sum(w[:, d:d + 1] * feats_d[d] for d in range(4))
        feat_per = sum(w[:, d:d + 1] * feats_d[(d + 2) % 4] for d in range(4))

        # foreground probability from the direction-weighted strip features
        feat_mix = sum(w[:, d:d + 1] * feats_d[d] for d in range(4))
        f = torch.sigmoid(self.f_head(feat_mix))
        if warmup:
            f = torch.full_like(f, 0.5)

        s_par = torch.sigmoid(self.s_par_head(feat_par))        # (0, 1)
        s_per = torch.sigmoid(self.s_per_head(feat_per))        # (0, 1)
        s_par_eff = f * s_par
        s_per_eff = f * s_per
        r_eq = torch.sqrt(s_par_eff * s_per_eff)

        # import torchvision.utils as vutils
        # vutils.save_image(f[0], 'fea/f.png', normalize=True)
        # vutils.save_image(s[0], 'fea/s.png', normalize=True)
        # vutils.save_image(s_eff[0], 'fea/s_eff.png', normalize=True)
        return {
            'f': f, 's_par': s_par, 's_per': s_per,
            's_par_eff': s_par_eff, 's_per_eff': s_per_eff,
            'theta': theta, 'dir2': dir2, 'r_eq': r_eq,
        }


def fmsp_losses(fields, labels, mode):
    """Supervision for one FMSP instance at one feature level.

    :param fields:    output dict of FMSP.forward (B, *, H, W)
    :param labels:    pooled pseudo-label dict (see pseudo_labels.pool_labels);
                      the scale maps (radius / length / width) are already
                      normalised by the DATASET-WIDE maxima to (0, 1] at label
                      build time (pseudo_labels.build_fmsp_labels_image)
    :param mode:      'C' or 'L'
    :return: dict with loss_fg, loss_scale, (loss_dir for mode L)
    """
    zero = fields['f'].sum() * 0.0
    fg = labels['fg']
    loss_fg = F.binary_cross_entropy(fields['f'], fg)
    
    valid = labels['valid'] > 0.5            # (B, 1, H, W)
    if valid.sum() == 0:
        out = {'loss_fg': loss_fg, 'loss_scale': zero}
        if mode == 'L':
            out['loss_dir'] = zero
        return out

    if mode == 'C':
        loss_scale = F.smooth_l1_loss(fields['s'][valid], labels['radius'][valid],
                                      reduction='mean')
        return {'loss_fg': loss_fg, 'loss_scale': loss_scale}

    # mode L
    loss_scale = (
        F.smooth_l1_loss(fields['s_par'][valid], labels['length'][valid],
                         reduction='mean')
        + F.smooth_l1_loss(fields['s_per'][valid], labels['width'][valid],
                           reduction='mean'))
    v2 = valid.expand(-1, 2, -1, -1)
    loss_dir = F.smooth_l1_loss(fields['dir2'][v2], labels['dir2'][v2], reduction='mean')
    return {'loss_fg': loss_fg, 'loss_scale': loss_scale, 'loss_dir': loss_dir}
