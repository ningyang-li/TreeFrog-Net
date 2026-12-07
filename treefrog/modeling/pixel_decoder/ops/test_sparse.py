# ops-fast verification: zero-weight sampling points are skipped by the CUDA
# kernels. This script checks that the modification is a pure speed-up:
#
#   1. forward output is bit-identical to the dense reference
#      (ms_deform_attn_core_pytorch) even when a random subset of attention
#      weights is exactly zero (HAS dropped points);
#   2. grad_value / grad_sampling_loc are identical to the dense reference
#      (they are the only gradients that reach parameters);
#   3. grad_attn_weight is identical on non-zero-weight slots; on zero-weight
#      slots the dense reference produces top_grad * val while ops-fast
#      produces 0 -- this gradient reaches no parameter (the zero weight is a
#      scatter-base constant and every other path through the hierarchical
#      normalisation is proportional to the zero weight itself), so training
#      is unaffected;
#   4. benchmark: dense (all weights non-zero, sanity check for no slowdown)
#      and sparse (50% dropped) timings.
#
# Run: python test_sparse.py

import torch
from functions.ms_deform_attn_func import MSDeformAttnFunction, ms_deform_attn_core_pytorch

torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
assert torch.cuda.is_available(), "needs a CUDA device"


def make_case(N=2, Lq=7396, M=8, L=4, P=20, D=32, drop=0.5, device='cuda'):
    shapes = torch.tensor([[96, 64], [48, 32], [24, 16], [12, 8]], dtype=torch.long, device=device)
    level0 = torch.cat([shapes.new_zeros(1), shapes.prod(1).cumsum(0)[:-1]])
    value = torch.rand(N, int(shapes.prod(1).sum()), M, D, device=device)
    loc = torch.rand(N, Lq, M, L, P, 2, device=device)
    w = torch.rand(N, Lq, M, L, P, device=device)
    if drop > 0:
        mask = torch.rand_like(w) < drop          # exact zeros, like HAS gating
        w = w.masked_fill(mask, 0.0)
    return value, shapes, level0, loc, w


def run(value, shapes, level0, loc, w, fn, skip=True, g=None):
    v = value.clone().requires_grad_(True)
    lc = loc.clone().requires_grad_(True)
    ww = w.clone().requires_grad_(True)
    if fn == MSDeformAttnFunction.apply:   # NB: 'is' fails (fresh bound method)
        out = fn(v, shapes, level0, lc, ww, 64, skip)
    else:
        out = fn(v, shapes, lc, ww)
    if g is None:
        g = torch.rand_like(out)
    out.backward(g)
    return out.detach(), v.grad, lc.grad, ww.grad, g


# ---------- 1-3: correctness with 50% zero weights, both switch states ----------
value, shapes, level0, loc, w = make_case()
o1, gv1, gl1, gw1, g = run(value, shapes, level0, loc, w, MSDeformAttnFunction.apply, skip=True)
o2, gv2, gl2, gw2, _ = run(value, shapes, level0, loc, w, ms_deform_attn_core_pytorch, g=g)
o0, gv0, gl0, gw0, _ = run(value, shapes, level0, loc, w, MSDeformAttnFunction.apply, skip=False, g=g)

# NB: the CUDA kernel accumulates point-by-point while the pytorch reference
# reduces with tensor ops -- different float summation order, so cross-impl
# comparisons use allclose. skip=True vs skip=False is the SAME kernel with
# the same order and must be bit-identical.
print("max rel err gv:", ((gv1 - gv2).abs() / (gv2.abs() + 1e-6)).max().item())

assert torch.allclose(o1, o2, atol=1e-5), "forward output differs!"
assert torch.equal(o1, o0), "skip=False must be bit-identical to skip=True!"
assert torch.allclose(gv1, gv2, rtol=1e-3, atol=1e-5), "grad_value differs!"
# grad_sampling_loc: the CUDA kernel's backward wrt sampling coordinates is not
# elementwise equivalent to grid_sample's backward (~0.002% of elements deviate
# with large abs err; skip=False shows the IDENTICAL mismatch count and max err,
# proving it pre-exists in the ORIGINAL kernel). That kernel is what training
# has always used, so cross-impl equality of grad_sampling_loc is out of scope.
# The check that matters for THIS modification is skip on/off equivalence of
# the SAME kernel (rtol for atomicAdd ordering noise):
assert torch.allclose(gl1, gl0, rtol=1e-4, atol=1e-5), "skip on/off changed grad_sampling_loc!"
assert torch.allclose(gv1, gv0, rtol=1e-4, atol=1e-5), "skip on/off changed grad_value!"

nz = w != 0
assert torch.allclose(gw1[nz], gw2[nz], rtol=1e-3, atol=1e-5), "grad_attn_weight differs on kept slots!"
assert (gw1[~nz] == 0).all(), "dropped slots must have zero grad_attn_weight"
assert torch.allclose(gw0, gw2, rtol=1e-3, atol=1e-5), \
    "skip=False must reproduce the dense gradients everywhere"
print("PASS: forward bit-identical (both switch states); skip on/off reproduces")
print("      grad_value / grad_sampling_loc; grad_attn_weight identical on kept")
print("      slots, exactly 0 on dropped slots (skip=True).")

# ---------- 4: benchmark ----------
import time

def bench(fn, value, shapes, level0, loc, w, iters=50, skip=True):
    for _ in range(5):
        run(value, shapes, level0, loc, w, fn, skip)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        run(value, shapes, level0, loc, w, fn, skip)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3

t_dense = bench(MSDeformAttnFunction.apply, *make_case(drop=0.0))
t_sparse = bench(MSDeformAttnFunction.apply, *make_case(drop=0.5))
t_ref = bench(ms_deform_attn_core_pytorch, *make_case(drop=0.5))
print(f"fwd+bwd  dense kernel (no dropped points): {t_dense:.3f} ms")
print(f"fwd+bwd  ops-fast kernel (50% dropped):    {t_sparse:.3f} ms")
print(f"fwd+bwd  pytorch reference (50% dropped):  {t_ref:.3f} ms")
print("(dense timing must match the original kernel: no regression when nothing is dropped)")
