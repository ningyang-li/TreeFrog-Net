# SSFE: Scale-routed Structured Feature Extraction
#
# Replaces the FFN of the encoder layer.
#   router logits: z_k = w_k . x + lambda * g_k(r_eq, f)   (scale-biased routing)
#   noisy top-k routing with the dispatch machinery inherited from the MoE
#   codebase (compute_gating + parallel_experts.ParallelExperts, used exactly
#   as in ETCA/MoFFN): tokens are sorted by their selected expert and every
#   expert is executed ONLY on its dispatched tokens (true sparse execution,
#   no dense run-all-then-weight).
#   K=3 structured experts per morphology mode:
#     SSFE-C polar expert:        polar grid (R rings x A angles, r_max tiered),
#                                 cyclic angular depthwise conv (single-ring config:
#                                 a radial conv degenerates to a per-channel affine,
#                                 see PolarCore)
#     SSFE-L curvilinear expert:  curvilinear grid along FMSP orientation theta
#                                 (m axial x n transverse), transverse 1D conv
#                                 then axial 1D conv
#   MoE routing losses (topk loss, switch loss, z-loss) and routing
#   statistics as in ETCA/MoFFN

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_

from .parallel_experts import ParallelExperts


@torch.jit.script
def compute_gating(k: int, probs: torch.Tensor, top_k_gates: torch.Tensor, top_k_indices: torch.Tensor):
    # probs: original probs
    # top_k_gates: logits of topK gating function
    # top_k_indices: indices of topK exprets

    # create an array containing the topk logits only
    zeros = torch.zeros_like(probs)
    gates = zeros.scatter(1, top_k_indices, top_k_gates)

    # flat for sorting
    top_k_gates = top_k_gates.flatten()
    top_k_experts = top_k_indices.flatten()

    # exclude zero elements and sort the remaining
    nonzeros = top_k_gates.nonzero().squeeze(-1)
    top_k_experts_nonzero = top_k_experts[nonzeros]
    _, _index_sorted_experts = top_k_experts_nonzero.sort(0)

    # count
    # number of selected experts
    expert_size = (gates > 0).long().sum(0)
    # indices of selected and sorted experts
    index_sorted_experts = nonzeros[_index_sorted_experts]
    # map sorted indices to original indices
    batch_index = index_sorted_experts.div(k, rounding_mode='trunc')
    # get corrssponding gating logits (sorted)
    batch_gates = top_k_gates[index_sorted_experts]

    return batch_gates, batch_index, expert_size, gates, index_sorted_experts


def _sample_tokens(maps, lvl_id, ys, xs, tok_pos, tok_batch, offsets):
    """Bilinear sampling of multi-level maps around a set of tokens.

    :param maps:      list of L raw feature maps (N, C, H_l, W_l)
    :param lvl_id:    (Len,) level index of each token
    :param ys, xs:    (Len,) row / col of each token on its level
    :param tok_pos:   (t,) token positions (index into Len) to sample
    :param tok_batch: (t,) batch index of each sampled token
    :param offsets:   (t, P, 2) per-token pixel offsets (dx, dy) in units of
                      the token's own level
    :return:          (t, P, C)
    """
    t, P, _ = offsets.shape
    N, C = maps[0].shape[0], maps[0].shape[1]
    device = maps[0].device
    out = maps[0].new_zeros(t, P, C)
    for l, fmap in enumerate(maps):
        H, W = fmap.shape[-2:]
        sel_l = lvl_id[tok_pos] == l
        if not sel_l.any():
            continue
        pos_l = tok_pos[sel_l]
        off_l = offsets[sel_l]                                # (n, P, 2)
        px = xs[pos_l].to(fmap.dtype).view(-1, 1) + off_l[..., 0]
        py = ys[pos_l].to(fmap.dtype).view(-1, 1) + off_l[..., 1]
        gx = (px + 0.5) / W * 2.0 - 1.0
        gy = (py + 0.5) / H * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1)                  # (n, P, 2)
        b_l = tok_batch[sel_l]
        for b in range(N):
            mb = b_l == b
            if not mb.any():
                continue
            g_b = grid[mb].unsqueeze(0)                       # (1, n_b, P, 2)
            s = F.grid_sample(fmap[b:b + 1], g_b, mode='bilinear',
                              padding_mode='zeros', align_corners=False)
            # (1, C, n_b, P) -> (n_b, P, C)
            idx = sel_l.nonzero(as_tuple=True)[0][mb]
            out[idx] = s[0].permute(1, 2, 0)
    return out


class PolarCore(nn.Module):
    """SSFE-C expert core: cyclic angular depthwise convolution.

    Single-ring config (n_rings = 1): a radial conv degenerates to a
    per-channel affine transform -- its (3,1) kernel sees only zero padding
    above/below the single ring, so there is no radial neighbourhood to mix
    and the per-channel gain duplicates the in/out 1x1 projections. It is
    therefore omitted; restore a radial conv here if multi-ring experts
    (n_rings > 1) are ever revisited.

    The 1x1 in/out projections are shared across experts and live in the
    SSFE module as ParallelExperts; this core only holds the structured part.
    """

    def __init__(self, expert_dim=32, r_max=16, n_rings=8, n_angles=8):
        super().__init__()
        self.n_rings = n_rings
        self.n_angles = n_angles
        self.n_pts = n_rings * n_angles
        offsets = []
        for i in range(1, n_rings + 1):
            r = r_max * i / n_rings
            for a in range(n_angles):
                phi = 2.0 * math.pi * a / n_angles
                offsets.append([r * math.cos(phi), r * math.sin(phi)])
        self.register_buffer('offsets',
                             torch.tensor(offsets, dtype=torch.float32).view(1, -1, 2))
        self.angular = nn.Conv2d(expert_dim, expert_dim, kernel_size=(1, 3),
                                 padding=(0, 0), groups=expert_dim)  # cyclic pad applied manually

    def token_offsets(self, n, device, dtype, theta=None):
        return self.offsets.to(dtype).expand(n, -1, -1)       # (n, R*A, 2)

    def forward_tokens(self, h):
        """h: (t, E, R, A) -> (t, E)"""
        h = F.pad(h, (1, 1, 0, 0), mode='circular')           # cyclic angular boundary
        h = F.silu(self.angular(h))
        return h.mean(dim=(-2, -1))                           # (t, E)


class CurvCore(nn.Module):
    """SSFE-L expert core: curvilinear symmetric decomposition along theta.

    Both convolutions are depthwise (see the note at their definition); the
    structure is then exactly isomorphic to PolarCore's angular depthwise
    conv + mean aggregation.
    """

    is_grid = True

    def __init__(self, expert_dim=32, span_w=5, span_l=11, n_axial=15, n_trans=7):
        super().__init__()
        self.n_axial = n_axial
        self.n_trans = n_trans
        self.n_pts = n_axial * n_trans
        u = torch.linspace(-span_l, span_l, n_axial)          # axial
        v = torch.linspace(-span_w, span_w, n_trans)          # transverse
        uu, vv = torch.meshgrid(u, v, indexing='ij')          # (m, n)
        self.register_buffer('grid_u', uu)
        self.register_buffer('grid_v', vv)
        # depthwise (groups=E), mirroring PolarCore's angular conv: the per-
        # position channel recombination is already provided by the in/out 1x1
        # projections, so the core only pays for the structured position
        # mixing. Full 256->256 convs here cost 21 positions x 3 taps x E x E
        # MACs per token (~88% of the whole model's FLOPs at 640px with
        # expert_dim=256); depthwise cuts that by E (256x).
        self.conv_v = nn.Conv2d(expert_dim, expert_dim, kernel_size=(1, 3),
                                padding=(0, 1), groups=expert_dim)
        self.conv_u = nn.Conv2d(expert_dim, expert_dim, kernel_size=(3, 1),
                                padding=(1, 0), groups=expert_dim)

    def token_offsets(self, n, device, dtype, theta):
        """theta: (n,) orientation per token -> (n, m*n, 2)"""
        u = self.grid_u.reshape(-1).to(dtype)                 # (P,)
        v = self.grid_v.reshape(-1).to(dtype)
        cos = torch.cos(theta).to(dtype).view(n, 1)
        sin = torch.sin(theta).to(dtype).view(n, 1)
        dx = u.view(1, -1) * cos - v.view(1, -1) * sin
        dy = u.view(1, -1) * sin + v.view(1, -1) * cos
        return torch.stack([dx, dy], dim=-1)                  # (n, P, 2)

    def forward_tokens(self, h):
        """h: (t, E, m, n) -> (t, E)"""
        h = F.silu(self.conv_v(h))                            # transverse cross-section
        h = F.silu(self.conv_u(h))                            # axial long-range
        return h.mean(dim=(-2, -1))


class CurvCrossCore(nn.Module):
    """SSFE-L expert core, paper version (CURV_SAMPLE = "cross").

    Samples only the two axis lines of the curvilinear frame: n_axial points
    along the axial direction and n_trans points along the transverse
    direction. The centre point is shared, so the unique sample count is
    n_axial + n_trans - 1 (= 9 for 7 + 3). Theta comes from FMSP-L (steerable
    double-angle orientation, skeleton-tangent supervised), same as CurvCore.

    Processing mirrors the grid version: a depthwise 3-tap conv along each
    axis (the transverse conv reuses the shared centre as its middle tap),
    then the outputs of BOTH axes are averaged together uniformly -- exactly
    the grid version's mean over all sampled positions.
    """

    is_grid = False

    def __init__(self, expert_dim=32, span_w=5, span_l=11, n_axial=7, n_trans=3):
        super().__init__()
        self.n_axial = n_axial
        self.n_trans = n_trans
        self.n_pts = n_axial + n_trans - 1                    # centre shared
        u = torch.linspace(-span_l, span_l, n_axial)          # axial line
        v = torch.linspace(-span_w, span_w, n_trans)          # transverse line
        axial = torch.stack([u, torch.zeros_like(u)], dim=-1)  # (m, 2)
        trans = torch.stack([torch.zeros_like(v), v], dim=-1)  # (n, 2)
        self.register_buffer('axial_offs', axial)
        self.register_buffer('trans_offs', trans)
        # depthwise 3-tap along each axis (channel mixing lives in in/out projs)
        self.conv_u = nn.Conv1d(expert_dim, expert_dim, kernel_size=3,
                                padding=1, groups=expert_dim)
        self.conv_v = nn.Conv1d(expert_dim, expert_dim, kernel_size=3,
                                padding=1, groups=expert_dim)

    def token_offsets(self, n, device, dtype, theta):
        """theta: (n,) orientation per token -> (n, m+n-1, 2)"""
        ax = self.axial_offs.to(dtype)                        # (m, 2)
        tr = self.trans_offs.to(dtype)                        # (n, 2)
        nc = self.n_trans // 2
        tr_nc = torch.cat([tr[:nc], tr[nc + 1:]], dim=0)      # centre excluded
        offs = torch.cat([ax, tr_nc], dim=0)                  # (m+n-1, 2)
        u = offs[:, 0].view(1, -1)
        v = offs[:, 1].view(1, -1)
        cos = torch.cos(theta).to(dtype).view(n, 1)
        sin = torch.sin(theta).to(dtype).view(n, 1)
        dx = u * cos - v * sin
        dy = u * sin + v * cos
        return torch.stack([dx, dy], dim=-1)                  # (n, m+n-1, 2)

    def forward_tokens(self, h):
        """h: (t, E, m+n-1) -> (t, E)

        Layout: [axial 0..m-1 (centre at m//2), transverse non-centre points].
        """
        m, nc = self.n_axial, self.n_trans // 2
        c = m // 2
        ax = h[..., :m]                                       # (t, E, m)
        flanks = h[..., m:]                                   # (t, E, n-1)
        tr = torch.cat([flanks[..., :nc], h[..., c:c + 1],
                        flanks[..., nc:]], dim=-1)            # (t, E, n)
        a = F.silu(self.conv_u(ax))                           # axial profile
        t = F.silu(self.conv_v(tr))                           # transverse cross-section
        return torch.cat([a, t], dim=-1).mean(dim=-1)         # uniform mean over both axes


class SSFE(nn.Module):
    """Scale-routed structured feature extraction (replaces the FFN).

    Sparse execution with the MoE dispatch machinery (as in ETCA/MoFFN):
    the router selects the top-k expert per token, tokens are sorted by
    expert (compute_gating), and each expert core runs only on its
    dispatched tokens; the per-expert 1x1 in/out projections are evaluated
    with ParallelExperts.
    """

    def __init__(self, mode='C', d_model=256, n_experts=3, top_k=1, expert_dim=32,
                 polar_r_max=(8, 16, 32), polar_rings=8, polar_angles=8,
                 curv_spans=((3, 7), (5, 11), (7, 15)), curv_axial=15, curv_trans=7,
                 curv_sample='cross', token_chunk=2048, noisy_gating=True):
        super().__init__()
        assert mode in ('C', 'L')
        self.mode = mode
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        self.d_model = d_model
        self.expert_dim = expert_dim
        self.token_chunk = token_chunk
        self.noisy_gating = noisy_gating
        self.refer_fg = True  # using foreground probability sometimes is helpful to accelerate convergence

        # gate layer (as in ETCA/MoFFN): clean logits + raw noise std
        self.gate = nn.Linear(d_model,
                              2 * n_experts if noisy_gating else n_experts,
                              bias=False)
        # scale prior injected into the clean logits (TreeFrog-specific):
        # z_k = w_k . x + lambda * g_k(r_eq, f)
        self.prior_mlp = nn.Sequential(
            nn.Linear(2 if self.refer_fg else 1, 32), nn.SiLU(), nn.Linear(32, n_experts))        
        self.lam = nn.Parameter(torch.tensor(0.0))

        # expert layers (MoFFN style): per-expert 1x1 projections evaluated
        # with ParallelExperts, the structured core in between; the weight
        # part of a linear projection commutes with bilinear sampling, so the
        # in-projection is applied to the sampled neighbourhood features
        # (the bias is added after sampling)
        self.in_projs = ParallelExperts(n_experts, d_model, expert_dim, bias=True)
        self.out_projs = ParallelExperts(n_experts, expert_dim, d_model, bias=True)

        if mode == 'C':
            self.cores = nn.ModuleList([
                PolarCore(expert_dim, r_max=polar_r_max[k],
                          n_rings=polar_rings, n_angles=polar_angles)
                for k in range(n_experts)])
        else:
            core_cls = CurvCrossCore if curv_sample == 'cross' else CurvCore
            self.cores = nn.ModuleList([
                core_cls(expert_dim, span_w=curv_spans[k][0],
                         span_l=curv_spans[k][1],
                         n_axial=curv_axial, n_trans=curv_trans)
                for k in range(n_experts)])

        self._reset_parameters()

        # routing statistics (as in ETCA/MoFFN)
        self.k = self.top_k
        # running total of the expert usage, never cleared (visualisation)
        self.register_buffer('expert_frequency', torch.zeros(n_experts))
        self.init_aux_statistics()

    def _reset_parameters(self):
        # zero-initialised gate and experts (as in ETCA/MoFFN): the routing
        # starts uniform and the branch starts as a zero contribution
        constant_(self.gate.weight.data, 0.)
        constant_(self.in_projs.w.data, 0.)
        constant_(self.in_projs.b.data, 0.)
        constant_(self.out_projs.w.data, 0.)
        constant_(self.out_projs.b.data, 0.)

    def top_k_gating(self, x, prior, noise_epsilon=1e-2):
        """Noisy top-k gating (as in ETCA/MoFFN), extended with the FMSP
        scale prior on the clean logits.

        :param x:     (T, d_model) token features
        :param prior: (T, 2) per-token scale fields (r_eq, f)
        """
        # get original gating logits
        clean_logits = self.gate(x)
        if self.noisy_gating:
            clean_logits, raw_noise_stddev = clean_logits.chunk(2, dim=-1)
        # scale-biased clean logits: z_k = w_k . x + lam * g_k(r_eq, f)
        clean_logits = clean_logits * torch.sigmoid(self.lam) * self.prior_mlp(prior)
        
        if self.noisy_gating and self.training:
            noise_stddev = F.softplus(raw_noise_stddev) + noise_epsilon
            eps = torch.randn_like(clean_logits)
            noisy_logits = clean_logits + eps * noise_stddev
            logits = noisy_logits
        # no noise during test
        else:
            logits = clean_logits
        # activate original logits
        probs = torch.softmax(logits, dim=1) + 1e-4

        # top-k
        top_k_gates, top_k_indices = probs.topk(self.top_k, dim=1)

        # sort selected logits and get corresponding indices
        batch_gates, batch_index, expert_size, gates, index_sorted_experts = \
            compute_gating(self.top_k, probs, top_k_gates, top_k_indices)
        self.expert_size = expert_size
        self.index_sorted_experts = index_sorted_experts
        self.batch_index = batch_index
        self.batch_gates = batch_gates

        # routing statistics of the router (as in ETCA/MoFFN)
        self.update_aux_statistics(logits, probs, gates)
        return logits, probs, gates

    # ------------------------------------------------------------------
    # routing statistics and MoE losses (ETCA/MoFFN)
    # ------------------------------------------------------------------
    def init_aux_statistics(self, clear=True):
        # initialize the statistics of probality, topk probality, frequency of router
        self.acc_probs = 0.
        self.acc_gates = 0.
        self.acc_freq = 0.
        self.acc_lsesq = 0.
        self.acc_lsesq_count = 0.

        if clear:
            self.topk_acc_probs = 0.

    def update_aux_statistics(self, logits, probs, gates):
        # update existing statistics of router
        lsesq = torch.log(torch.exp(logits).sum(dim=1) + 0.0001) ** 2
        self.acc_probs = self.acc_probs + probs.sum(0)
        self.acc_gates = self.acc_gates + gates.sum(0)
        self.acc_freq = self.acc_freq + (gates > 0).float().sum(0)
        self.acc_lsesq = self.acc_lsesq + lsesq.sum()
        self.acc_lsesq_count = self.acc_lsesq_count + lsesq.size(0)

        self.topk_acc_probs = self.topk_acc_probs + probs.mean(0)

    def get_topk_loss_and_clear(self):
        # select topk probs and corresponding indices
        top_k_probs, top_k_indices = self.topk_acc_probs.topk(self.k, dim=0)
        # create the array with the same shape containing the topk probs only
        zeros = torch.zeros_like(self.topk_acc_probs)
        gates = zeros.scatter(0, top_k_indices, top_k_probs)
        # squre of topk probs and original probs (MSE)
        topk_loss = ((self.topk_acc_probs - gates) * (self.topk_acc_probs - gates)).sum()

        # reset topk_acc_probs
        self.topk_acc_probs = 0.
        return {'topk_loss': topk_loss}

    def get_aux_loss_and_clear(self):
        '''
            acc_gates: sum of topk soft score
            acc_freq: the number of being chosen
            acc_probs: sum of probs
        '''
        # compute losses
        switchloss = (F.normalize(self.acc_probs, p=1, dim=0) *
                      F.normalize(self.acc_freq, p=1, dim=0)).sum() * self.n_experts
        zloss = self.acc_lsesq / (self.acc_lsesq_count)
        zloss = torch.where(
            torch.isinf(zloss) | torch.isnan(zloss),
            torch.tensor(1e6, device=zloss.device),
            zloss
        )

        # running total of the expert usage (never cleared, visualisation)
        self.expert_frequency += self.acc_freq

        self.init_aux_statistics(clear=False)
        return {'switch_loss': switchloss, 'z_loss': zloss}

    def _one_hot_sizes(self, k, count, device):
        sizes = torch.zeros(self.n_experts, dtype=torch.long, device=device)
        sizes[k] = count
        return sizes

    def forward(self, src, spatial_shapes, level_start_index, fmsp):
        """
        :param src: (N, Len, C) encoder tokens (post-attention)
        :param spatial_shapes: (L, 2)
        :param level_start_index: (L, )
        :param fmsp: per-token fields of this layer; needs 'r_eq' and 'f'
            (N, Len, 1); mode L additionally needs 'theta'
        :return: (out (N, Len, C), losses dict with the MoE routing losses)
        """
        N, Len, C = src.shape
        L = spatial_shapes.shape[0]
        E = self.expert_dim
        K = self.n_experts
        device = src.device
        T = N * Len

        # ---------------- gating (noisy top-k, MoFFN style) ----------------
        x = src.reshape(T, C)
        if self.refer_fg:
            prior_in = torch.cat([fmsp['r_eq'], fmsp['f']], dim=-1).reshape(T, 2)
        else:
            prior_in = fmsp['r_eq'].reshape(T, 1)
        logits, probs, gates = self.top_k_gating(x, prior_in)

        # ---------------- token geometry ----------------
        lvl_id = torch.zeros(Len, dtype=torch.long, device=device)
        ys = torch.zeros(Len, dtype=torch.long, device=device)
        xs = torch.zeros(Len, dtype=torch.long, device=device)
        for l in range(L):
            st = int(level_start_index[l])
            h_l, w_l = int(spatial_shapes[l][0]), int(spatial_shapes[l][1])
            n_l = h_l * w_l
            lvl_id[st:st + n_l] = l
            ys[st:st + n_l] = torch.arange(n_l, device=device) // w_l
            xs[st:st + n_l] = torch.arange(n_l, device=device) % w_l

        # raw multi-level maps to sample from
        maps = []
        for l in range(L):
            st = int(level_start_index[l])
            h_l, w_l = int(spatial_shapes[l][0]), int(spatial_shapes[l][1])
            maps.append(src[:, st:st + h_l * w_l].transpose(1, 2).reshape(N, C, h_l, w_l))

        if self.mode == 'L':
            theta_flat = fmsp['theta'].reshape(T)

        # ---------------- sparse expert execution ----------------
        # routing: tokens sorted by expert (compute_gating),
        # Original Index ==> Expert Index
        tok_pos_sorted = self.batch_index % Len                     # token position
        tok_batch_sorted = self.batch_index // Len                  # batch index
        stream = src.new_zeros(self.batch_index.numel(), C)
        offset = 0
        for k, core in enumerate(self.cores):
            t_k = int(self.expert_size[k])
            if t_k == 0:
                continue
            seg = slice(offset, offset + t_k)
            offset += t_k
            idx_k = self.batch_index[seg]                           # (t_k,)
            pos_k = tok_pos_sorted[seg]
            b_k = tok_batch_sorted[seg]
            theta_k = theta_flat[idx_k] if self.mode == 'L' else None

            outs_k = []
            for s in range(0, t_k, self.token_chunk):
                e = min(s + self.token_chunk, t_k)
                n = e - s
                pos_c, b_c = pos_k[s:e], b_k[s:e]
                th_c = theta_k[s:e] if theta_k is not None else None
                offs = core.token_offsets(n, device, src.dtype, th_c)
                # sample raw neighbourhood, then per-expert projection
                g_raw = _sample_tokens(maps, lvl_id, ys, xs, pos_c, b_c, offs)
                h = self.in_projs(g_raw.reshape(n * core.n_pts, C),
                                  self._one_hot_sizes(k, n * core.n_pts, device))
                if self.mode == 'C':
                    h = h.view(n, core.n_pts, E).permute(0, 2, 1)
                    h = h.view(n, E, core.n_rings, core.n_angles)
                else:
                    h = h.view(n, core.n_pts, E).permute(0, 2, 1)
                    if getattr(core, 'is_grid', True):
                        h = h.view(n, E, core.n_axial, core.n_trans)
                h = core.forward_tokens(h)                          # (n, E)
                y = self.out_projs(h, self._one_hot_sizes(k, n, device))
                outs_k.append(y)
            y_k = torch.cat(outs_k, dim=0)                          # (t_k, C)
            stream[seg] = y_k * self.batch_gates[seg].unsqueeze(-1).to(y_k.dtype)

        # Expert Index ==> Original Index
        out = src.new_zeros(T, C)
        out = out.index_add(0, self.batch_index, stream)
        
        # MoE routing losses (as in ETCA/MoFFN)
        losses = {}
        losses['loss_topk_ssfe'] = self.get_topk_loss_and_clear()['topk_loss']
        aux = self.get_aux_loss_and_clear()
        losses['loss_switch_ssfe'] = aux['switch_loss']
        losses['loss_z_ssfe'] = aux['z_loss']
        return out.view(N, Len, C), losses
