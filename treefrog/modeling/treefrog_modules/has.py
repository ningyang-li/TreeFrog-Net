# HAS: Hierarchical Autonomous Sampling
#
# Replaces the plain deformable sampling stage of the encoder attention.
# Only the sampling process (where to sample, how many points, which points
# survive) is redesigned; the subsequent multi-head attention aggregation
# still runs through the MultiScaleDeformableAttention CUDA kernel.
#
# Per query pixel, per head, per feature level:
#   M main points  -> coarse localisation (paw placement)
#   N secondary points per main point -> local refinement (toe adjustment)
# The secondary offsets are predicted from the feature sampled AT the main
# point (hierarchical causal chain), and each secondary point carries a CPG
# contact gate: a noisy sigmoid keep/drop decision -- a point survives iff
# its sigmoid probability exceeds 0.5, so the number of surviving secondary
# points per (token, head) is NOT fixed (this is not a top-k routing).
# The MoE bookkeeping (compute_gating + index_add, inherited from the
# parallel_experts/MoE codebase, used as in ETCA/MoFFN) serves purely as
# the explicit sparse dispatch mechanism: dropped points carry a zero gate
# and never enter batch_index.
# A main point survives iff at least one of its secondary points survives; a
# global fallback (TFA) flips the highest-probability secondary point when
# every main point died.
#
# Memory note: the secondary-point chain materialises per-point features of
# size (B, chunk, heads, levels, M, C+d_head), so the chain is processed in
# chunks of Q_CHUNK queries; the final aggregation is delegated to the MSDA
# kernel which chunks internally (im2col_step).

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_, constant_

from ..pixel_decoder.ops.functions import MSDeformAttnFunction
from ..pixel_decoder.ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch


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


def _sample_multilevel(value_maps, loc):
    """Bilinear sampling of multi-level value features.

    :param value_maps: list of L tensors, each (B*H, Dh, H_l, W_l)
    :param loc:        (B, Lq, H, L, P, 2), normalized [0, 1]
    :return:           (B, Lq, H, L, P, Dh)
    """
    B, Lq, H, L, P, _ = loc.shape
    outs = []
    for l, vmap in enumerate(value_maps):
        grid = loc[:, :, :, l] * 2.0 - 1.0                      # (B, Lq, H, P, 2)
        grid = grid.permute(0, 2, 1, 3, 4).reshape(B * H, 1, Lq * P, 2)
        samp = F.grid_sample(vmap, grid, mode='bilinear',
                             padding_mode='zeros', align_corners=False)
        Dh = vmap.shape[1]
        samp = samp.view(B, H, Dh, Lq, P).permute(0, 3, 1, 4, 2)  # (B, Lq, H, P, Dh)
        outs.append(samp)
    return torch.stack(outs, dim=3)                             # (B, Lq, H, L, P, Dh)


class HASAttention(nn.Module):
    """Hierarchical Autonomous Sampling attention.

    Interface-compatible replacement of MSDeformAttn inside the encoder
    layer (same input list, returns (output, losses, metrics)).
    """

    def __init__(self, mode='C', d_model=256, n_levels=4, n_heads=8,
                 n_main=4, n_sub=4,
                 margin=1.5,
                 q_chunk=1024,
                 out_proj_zero_init=True, weight_norm='none',
                 skip_dropped=True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError('d_model must be divisible by n_heads')
        self.mode = mode
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_main = n_main
        self.n_sub = n_sub
        self.d_head = d_model // n_heads
        self.margin = float(margin)
        self.q_chunk = q_chunk
        self.im2col_step = 128
        # ops-fast: the MSDA CUDA kernels skip points with exactly zero
        # attention weight (dropped by the contact gate); pure speed-up,
        # output and parameter gradients unchanged
        self.skip_dropped = skip_dropped

        # main offset head W1, secondary offset head W2, contact gate
        self.main_offset = nn.Linear(d_model, n_heads * n_levels * n_main * 2)
        # self.sub_offset = nn.Linear(d_model + self.d_head, n_sub * 2)
        self.sub_offset = nn.Linear(self.d_head, n_sub * 2)
        # CPG contact gate (noisy-gating style, as in ETCA/MoFFN): the linear
        # produces (clean logit, raw noise std); a secondary point is kept iff
        # its sigmoid probability exceeds 0.5 (variable keep count)
        self.noisy_gating = True
        self.contact_gate = nn.Linear(self.d_head,
                                      2 if self.noisy_gating else 1,
                                      bias=False)

        # learnable main/secondary blend per head (sigmoid -> init 0.5)
        self.alpha = nn.Parameter(torch.zeros(n_heads))
        self.tau = nn.Parameter(torch.zeros(1,))
        # the gated hierarchical weights are NOT softmax-normalised: their total
        # mass is ~4.5 per level (~18 over 4 levels) and the keep/drop gate is
        # pure noise at init (zero-init contact gate + noisy gating).  A
        # xavier-init output projection would therefore inject a ~18x
        # over-scaled, randomly gated spatial average into the residual stream,
        # diluting every token's own content and preventing masks from forming.
        # Zero-init makes HAS an exact identity at iteration 0; the projection
        # still receives gradient (grad ∝ upstream grad x attention output) and
        # grows as fast as the sampling proves useful.
        self.out_proj_zero_init = out_proj_zero_init
        # attention-weight normalisation strategy:
        #   'none'   raw gated weights (total mass ~4.5 per level)
        #   'global' divide by the sum over all levels and points per
        #            (token, head): total mass 1, the softmax-equivalent
        #            magnitude of standard deformable attention
        #   'level'  divide within each level and by n_levels: per-level
        #            mass 1/L, every level contributes equally
        #   'hier'   per level the main points share alpha/L (uniform over
        #            alive groups) and the secondary points share
        #            (1-alpha)/L (by keep probability inside each group),
        #            preserving the alpha blend semantics
        if weight_norm not in ('none', 'global', 'level', 'hier'):
            raise ValueError(f'unknown weight_norm: {weight_norm}')
        self.weight_norm = weight_norm

        # regular attention projections (aggregation still uses the MSDA kernel)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        # routing statistics of the contact gate (as in ETCA/MoFFN): the
        # keep/drop decision is a 2-class dispatch, k = 1
        self.k = 1
        # running total of the keep/drop usage, never cleared (visualisation)
        self.register_buffer('expert_frequency', torch.zeros(2))
        self.init_aux_statistics()

        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.main_offset.weight.data, 0.)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0])
        grid_init = grid_init.view(self.n_heads, 1, 1, 2).repeat(1, self.n_levels, self.n_main, 1)
        for i in range(self.n_main):
            grid_init[:, :, i, :] *= (i + 1) / self.n_main
        with torch.no_grad():
            self.main_offset.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.sub_offset.weight.data, 0.)
        constant_(self.sub_offset.bias.data, 0.)
        constant_(self.contact_gate.weight.data, 0.)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.)
        if self.out_proj_zero_init:
            constant_(self.output_proj.weight.data, 0.)
        else:
            xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.)

    # ------------------------------------------------------------------
    # secondary-point chain, evaluated on a query chunk
    # ------------------------------------------------------------------
    def _sub_chain(self, query_c, p_main_c, fmsp_c, value_maps, normalizer):
        """
        :param query_c:  (N, cq, C)
        :param p_main_c: (N, cq, H, L, M, 2)
        :return: dsub (N, cq, H, L, M, Nn, 2) in level pixels,
                 q_sub (N, cq, H, L, M, Nn, 2) normalized,
                 g     (N, cq, H, L, M, Nn, Dh) features at the secondary
                       points (input of the CPG contact gate)
        """
        N, cq, _ = query_c.shape
        H, L, M, Nn = self.n_heads, self.n_levels, self.n_main, self.n_sub

        # feature sampled at each main point
        f_m = _sample_multilevel(value_maps, p_main_c)            # (N,cq,H,L,M,Dh)
        ds = self.sub_offset(f_m)                    # (N,cq,H,L,M,Nn*2)
        ds = ds.view(N, cq, H, L, M, Nn, 2)
        if self.mode == 'C':
            sc2 = fmsp_c['s_eff'].view(N, cq, 1, 1, 1, 1, 1)
            dsub = ds * (0.5 * torch.exp(-self.tau**2) * sc2)
        else:
            sc2 = fmsp_c['s_per_eff'].view(N, cq, 1, 1, 1, 1, 1)
            dsub = ds * (0.5 * torch.exp(-self.tau**2) * sc2)
        q_sub = p_main_c[..., None, :] \
            + dsub / normalizer[None, None, None, :, None, None, :]

        # feature sampled at each secondary point: input of the contact gate
        g = _sample_multilevel(value_maps, q_sub.flatten(4, 5))   # (N,cq,H,L,M*Nn,Dh)
        g = g.view(N, cq, H, L, M, Nn, self.d_head)
        return dsub, q_sub, g

    # ------------------------------------------------------------------
    # CPG contact gating: noisy sigmoid keep/drop with MoE sparse dispatch
    # ------------------------------------------------------------------
    def contact_gating(self, g, n_groups, noise_epsilon=1e-2):
        """Sigmoid keep/drop gating of the secondary points.

        This is NOT a top-k routing: every secondary point is kept
        independently whenever its sigmoid probability exceeds 0.5, so the
        number of surviving points per (token, head) group varies.  The MoE
        bookkeeping (compute_gating) is used purely as the explicit sparse
        dispatch mechanism: dropped points carry a zero gate and therefore
        never enter batch_index.

        :param g:        (T, d_head) features sampled at the secondary
                         points, T = n_groups * S, laid out group-major
        :param n_groups: number of (token, head) groups G
        :return: batch_gates (n_kept,) sigmoid probabilities of the kept
                 points, sorted by expert (keep class)
                 batch_index (n_kept,) flat secondary-point indices
                 keep_prob   (G, S) sigmoid probabilities
                 z           (T, 1) gating logits (noisy during training)
                 dead        (G,) groups with no surviving point before the
                             TFA fallback
        """
        out = self.contact_gate(g)
        if self.noisy_gating:
            clean, raw_noise_stddev = out.chunk(2, dim=-1)        # (T, 1) each
        else:
            clean = out
        if self.noisy_gating and self.training:
            noise_stddev = F.softplus(raw_noise_stddev) + noise_epsilon
            eps = torch.randn_like(clean)
            z = clean + eps * noise_stddev
        else:
            z = clean

        G = n_groups
        S = g.shape[0] // G
        keep_prob = torch.sigmoid(z).view(G, S)
        keep = keep_prob > 0.5                                    # (G, S) hard decision

        # TFA fallback: flip the globally strongest secondary point when
        # every main point of this (token, head) group died
        dead = ~keep.any(dim=1)                                   # (G,)
        fix_idx = keep_prob.argmax(dim=1, keepdim=True)           # (G, 1)
        flip = torch.where(dead.view(G, 1), keep.new_ones(G, 1),
                           keep.gather(1, fix_idx))
        keep = keep.scatter(1, fix_idx, flip)

        # sparse dispatch bookkeeping inherited from the MoE codebase;
        # the drop class carries a zero gate, so only kept points are
        # sorted into batch_index
        # NOTE: must be stack, not cat -- cat on the last dim of (G, S)
        # produces (G, 2S) and view() then pairs up WRONG entries, pinning
        # the column means of probs at exactly (0.5, 0.5)
        probs = torch.stack([1.0 - keep_prob, keep_prob], dim=-1)  # (G, S, 2)
        probs = probs.view(G * S, 2)
        top_k_gates = (keep_prob * keep.to(keep_prob.dtype)).view(G * S, 1)
        top_k_indices = keep.long().view(G * S, 1)
        batch_gates, batch_index, _, gates, _ = compute_gating(
            1, probs, top_k_gates, top_k_indices)

        # routing statistics of the contact gate (as in ETCA/MoFFN);
        # the sigmoid pair is written as symmetric 2-class logits
        logits2 = torch.cat([-z / 2, z / 2], dim=-1)              # (T, 2)
        self.update_aux_statistics(logits2, probs, gates)
        return batch_gates, batch_index, keep_prob, z, dead

    # ------------------------------------------------------------------
    # routing statistics and MoE losses of the contact gate (ETCA/MoFFN)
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
            self.topk_count = 0.

    def update_aux_statistics(self, logits, probs, gates):
        # update existing statistics of router
        lsesq = torch.log(torch.exp(logits).sum(dim=1) + 0.0001) ** 2
        self.acc_probs = self.acc_probs + probs.sum(0)
        self.acc_gates = self.acc_gates + gates.sum(0)
        self.acc_freq = self.acc_freq + (gates > 0).float().sum(0)
        self.acc_lsesq = self.acc_lsesq + lsesq.sum()
        self.acc_lsesq_count = self.acc_lsesq_count + lsesq.size(0)

        # contact_gating is called once per q-chunk; keep the running MEAN of
        # the per-chunk mean probs so the topk MSE does not scale with the
        # number of chunks (ETCA/MoFFN gate once per forward, so they need no
        # such normalisation)
        self.topk_acc_probs = self.topk_acc_probs + probs.mean(0)
        self.topk_count = self.topk_count + 1

    def get_topk_loss_and_clear(self):
        # average the per-chunk accumulated probs before the MSE
        probs_mean = self.topk_acc_probs / max(self.topk_count, 1)
        # select topk probs and corresponding indices
        top_k_probs, top_k_indices = probs_mean.topk(self.k, dim=0)
        # create the array with the same shape containing the topk probs only
        zeros = torch.zeros_like(probs_mean)
        gates = zeros.scatter(0, top_k_indices, top_k_probs)
        # squre of topk probs and original probs (MSE)
        topk_loss = ((probs_mean - gates) * (probs_mean - gates)).sum()

        # reset topk_acc_probs
        self.topk_acc_probs = 0.
        self.topk_count = 0.
        return {'topk_loss': topk_loss}

    def get_aux_loss_and_clear(self):
        '''
            acc_gates: sum of topk soft score
            acc_freq: the number of being chosen
            acc_probs: sum of probs
        '''
        # compute losses (2-class keep/drop dispatch)
        switchloss = (F.normalize(self.acc_probs, p=1, dim=0) *
                      F.normalize(self.acc_freq, p=1, dim=0)).sum() * 2
        zloss = self.acc_lsesq / (self.acc_lsesq_count)
        zloss = torch.where(
            torch.isinf(zloss) | torch.isnan(zloss),
            torch.tensor(1e6, device=zloss.device),
            zloss
        )

        # running total of the keep/drop usage (never cleared, visualisation)
        self.expert_frequency += self.acc_freq

        self.init_aux_statistics(clear=False)
        return {'switch_loss': switchloss, 'z_loss': zloss}

    def forward(self, query, reference_points, input_flatten, input_spatial_shapes,
                input_level_start_index, input_padding_mask=None, fmsp=None):
        """
        :param query:                (N, Len_q, C)
        :param reference_points:     (N, Len_q, n_levels, 2), normalized [0, 1]
        :param input_flatten:        (N, Len_in, C)
        :param input_spatial_shapes: (n_levels, 2)
        :param input_level_start_index: (n_levels, )
        :param input_padding_mask:   (N, Len_in), True for padding
        :param fmsp: dict of per-token scale fields from the FMSP of this layer,
            mode C: 's_eff' (N, Len_q, 1)
            mode L: 's_par_eff', 's_per_eff', 'theta' (N, Len_q, 1)
        :return: (output (N, Len_q, C), losses dict, metrics dict)
        """
        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        H, L, M, Nn = self.n_heads, self.n_levels, self.n_main, self.n_sub
        Dh = self.d_head

        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], float(0))
        value = value.view(N, Len_in, H, Dh)

        # split value into per-level maps (N*H, Dh, H_l, W_l) for explicit sampling
        value_maps = []
        for l in range(L):
            st = input_level_start_index[l]
            h_l, w_l = input_spatial_shapes[l]
            v_l = value[:, st:st + h_l * w_l]                       # (N, H_l*W_l, H, Dh)
            v_l = v_l.permute(0, 2, 3, 1).reshape(N * H, Dh, h_l, w_l)
            value_maps.append(v_l)

        normalizer = torch.stack([input_spatial_shapes[..., 1],
                                  input_spatial_shapes[..., 0]], -1)  # (L, 2) (W, H)

        # ---------------- (1) main points (cheap: no sampling, computed at once) ----------------
        mo = self.main_offset(query)
        mo = mo.view(N, Len_q, H, L, M, 2)                        # unit offsets
        if self.mode == 'C':
            sc = fmsp['s_eff'].view(N, Len_q, 1, 1, 1, 1)
            dmain = mo * sc
        else:
            sp = fmsp['s_par_eff'].view(N, Len_q, 1, 1, 1, 1)
            dmain = mo * sp
        p_main = reference_points[:, :, None, :, None, :] \
            + dmain / normalizer[None, None, None, :, None, :]    # (N,Len_q,H,L,M,2)

        # ---------------- (2)-(6) chunked secondary chain + gating ----------------
        P_total = M + M * Nn
        sampling_locations = query.new_empty(N, Len_q, H, L, P_total, 2)
        attention_weights = query.new_empty(N, Len_q, H, L, P_total)
        sampling_locations[..., :M, :] = p_main

        alpha = torch.sigmoid(self.alpha).view(1, 1, H, 1, 1, 1)

        margin_sum = query.new_zeros(())
        dead_sum = torch.zeros((), device=query.device)
        n_elem = 0

        for s in range(0, Len_q, self.q_chunk):
            e = min(s + self.q_chunk, Len_q)
            cq = e - s
            fmsp_c = {k: v[:, s:e] for k, v in fmsp.items()}
            dsub, q_sub, g = self._sub_chain(
                query[:, s:e], p_main[:, s:e], fmsp_c, value_maps, normalizer)

            # ---------------- (3) CPG contact gating ----------------
            # noisy sigmoid keep/drop (kept iff p > 0.5, variable keep
            # count), sparsely dispatched with the MoE bookkeeping:
            # only kept points enter batch_index and receive a load
            S = L * M * Nn
            T = N * cq * H * S
            G = N * cq * H
            g_flat = g.reshape(T, Dh)
            batch_gates, batch_index, keep_prob, z, dead = \
                self.contact_gating(g_flat, G)
            dead_sum = dead_sum + dead.float().sum()

            # explicit scatter of the dispatched (kept) points back to slots
            w = query.new_zeros(T)
            w = w.index_add(0, batch_index, batch_gates.to(w.dtype))
            w = w.view(N, cq, H, L, M, Nn)
            hard = query.new_zeros(T)
            hard = hard.index_add(0, batch_index,
                                  torch.ones_like(batch_gates).to(hard.dtype))
            hard = hard.view(N, cq, H, L, M, Nn)

            # ---------------- (4)(5)(6) gated hierarchical weights ----------------
            gate_m = (hard.sum(-1) > 0).float()                   # (N,cq,H,L,M)
            a = alpha                                             # (1,1,H,1,1,1)
            if self.weight_norm == 'hier':
                # per level: main points share alpha/L uniformly over the
                # alive groups; secondary points share (1-alpha)/L,
                # distributed by keep probability inside each main group
                alive = gate_m.sum(-1, keepdim=True).clamp(min=1.0)  # TFA: >= 1
                att_main = a[..., 0] * gate_m / alive / L
                sub_mass = w.sum(-1, keepdim=True)                   # (N,cq,H,L,M,1)
                att_sub = (1.0 - a) * gate_m[..., None] * w \
                    / (sub_mass + 1e-6) / alive[..., None] / L
            else:
                att_main = a[..., 0] * gate_m               # (N,cq,H,L,M)
                att_sub = (1.0 - a) * gate_m[..., None] * w       # (N,cq,H,L,M,Nn)
            sampling_locations[:, s:e, :, :, M:] = q_sub.flatten(4, 5)
            attention_weights[:, s:e, :, :, :M] = att_main
            attention_weights[:, s:e, :, :, M:] = att_sub.flatten(4, 5)

            # loss accumulators (sums, normalised after the loop)
            margin_sum = margin_sum + F.relu(self.margin - z.abs()).sum()
            n_elem += z.numel()

        attention_weights = attention_weights.contiguous().view(N, Len_q, H, L * P_total)

        if self.weight_norm == 'global':
            # softmax-equivalent magnitude: total mass 1 per (token, head)
            attention_weights = attention_weights / \
                (attention_weights.sum(dim=-1, keepdim=True) + 1e-6)
        elif self.weight_norm == 'level':
            # per-level mass 1/L: every level contributes equally, total mass 1
            attention_weights = attention_weights.view(N, Len_q, H, L, P_total)
            attention_weights = attention_weights / \
                (attention_weights.sum(dim=-1, keepdim=True) + 1e-6) / L
            attention_weights = attention_weights.view(N, Len_q, H, L * P_total)
        att_mass = attention_weights.sum(-1).mean().detach()
    
        try:
            try:
                output = MSDeformAttnFunction.apply(
                    value, input_spatial_shapes, input_level_start_index,
                    sampling_locations.contiguous(), attention_weights,
                    self.im2col_step, self.skip_dropped)
            except TypeError:
                # the installed MSDA op is the original build without the
                # skip_zero_weight argument: call it without the flag
                # (dense computation, identical output, just slower)
                output = MSDeformAttnFunction.apply(
                    value, input_spatial_shapes, input_level_start_index,
                    sampling_locations.contiguous(), attention_weights,
                    self.im2col_step)
        except Exception:
            output = ms_deform_attn_core_pytorch(
                value, input_spatial_shapes, sampling_locations, attention_weights)
            
        output = self.output_proj(output)

        # ---------------- (7) losses ----------------
        losses = {}
        losses['loss_margin'] = margin_sum / max(n_elem, 1)
        # MoE routing losses of the contact gate (as in ETCA/MoFFN)
        losses['loss_topk_has'] = self.get_topk_loss_and_clear()['topk_loss']
        aux = self.get_aux_loss_and_clear()
        losses['loss_switch_has'] = aux['switch_loss']
        losses['loss_z_has'] = aux['z_loss']

        metrics = {'tfa_rate': (dead_sum / (N * Len_q * H)).detach(),
                   'att_mass': att_mass}
        return output, losses, metrics
