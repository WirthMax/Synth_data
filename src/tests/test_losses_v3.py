"""Phase 5 tests: Hungarian matching, the loss primitives, the schedule, augmentation, and an
end-to-end total_loss backprop on real ModelV3 output. Standalone script (synmodel env, no scipy):

    /mnt/Vol_b/miniconda3/envs/synmodel/bin/python tests/test_losses_v3.py
"""
import itertools
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import losses_v3 as L
from model_v3 import ModelV3


def _brute_assignment(cost):
    R, C = cost.shape
    best, bestp = np.inf, None
    if R <= C:
        for perm in itertools.permutations(range(C), R):
            s = cost[np.arange(R), perm].sum()
            if s < best:
                best, bestp = s, perm
        return best
    for perm in itertools.permutations(range(R), C):
        s = cost[perm, np.arange(C)].sum()
        if s < best:
            best = s
    return best


def test_hungarian_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        R = rng.integers(1, 6)
        C = rng.integers(R, R + 4)                           # include rectangular R<=C and R>C
        if rng.random() < 0.5:
            R, C = C, R
        cost = rng.random((R, C))
        r, c = L.linear_sum_assignment(cost)
        got = cost[r, c].sum()
        assert abs(got - _brute_assignment(cost)) < 1e-9, f"{R}x{C}: {got} vs brute"
        assert len(set(c.tolist())) == len(c) and len(set(r.tolist())) == len(r)


def test_schedule():
    assert L.schedule(0, 100)["p_teacher"] == 1.0
    assert L.schedule(0, 100)["w_seed"] == 10.0
    mid = L.schedule(35, 100)                                # f=0.35 inside the decay window
    assert 0 < mid["p_teacher"] < 1 and 0 < mid["w_seed"] < 10
    assert L.schedule(70, 100)["p_teacher"] == 0.0 and L.schedule(70, 100)["w_seed"] == 0.0


def test_dirichlet_nll_value():
    # uniform alpha=1 (flat Dirichlet) -> nll = lgamma(J) constant, independent of target
    a = torch.ones(3)
    t1, t2 = torch.tensor([0.2, 0.3, 0.5]), torch.tensor([0.8, 0.1, 0.1])
    assert torch.allclose(L.dirichlet_nll(a, t1), L.dirichlet_nll(a, t2), atol=1e-6)


def test_discriminative_clusters():
    d = 8
    sep = torch.cat([torch.zeros(10, d), 5 + torch.zeros(10, d)]) + 0.01 * torch.randn(20, d)
    y = torch.tensor([0] * 10 + [1] * 10)
    mixed = 0.01 * torch.randn(20, d)                        # both labels at the same place
    assert L.discriminative_loss(sep, y) < L.discriminative_loss(mixed, y)


def test_token_comp_target_placement():
    J, N, K = 2, 5, 4
    frac16 = torch.rand(1 + J, N)
    slot_of_type = torch.tensor([3, 1])
    T = L.token_comp_target(frac16, slot_of_type, K)
    assert T.shape == (K + 1, N)
    assert torch.allclose(T[K], frac16[0])                   # background last
    assert torch.allclose(T[3], frac16[1]) and torch.allclose(T[1], frac16[2])
    assert torch.allclose(T[0], torch.zeros(N)) and torch.allclose(T[2], torch.zeros(N))


def test_match_one_recovers_obvious():
    K, J, N, M = 6, 3, 16, 4
    # three disjoint true maps; slots 0,1,2 carry them in a shuffled order
    Mgt = torch.zeros(J, N)
    for j in range(J):
        Mgt[j, j * 4:(j + 1) * 4] = 1.0
    A = torch.full((K, N), 1e-4)
    order = [2, 0, 1]                                        # slot s carries type order[s]
    for s, j in enumerate(order):
        A[s, j * 4:(j + 1) * 4] = 0.99
    E = torch.zeros(K, M)
    seed = torch.zeros(K, J)
    slot_idx, type_idx = L.match_one(A, Mgt, E, torch.zeros(J, M), torch.ones(M),
                                     torch.zeros(K), seed, L.MatchWeights())
    pairing = {int(s): int(t) for s, t in zip(slot_idx, type_idx)}
    assert pairing == {0: 2, 1: 0, 2: 1}


def _synthetic_targets(out, B, M, K, J, H, W, n_global, P, C):
    N4 = (H // 4) * (H // 4)
    N16 = (H // 16) * (H // 16)
    g = torch.Generator().manual_seed(0)
    type_t = []
    for b in range(B):
        Mgt = torch.rand(J, N4, generator=g)
        Mgt = Mgt / Mgt.sum(0, keepdim=True)                 # fractions per location
        frac16 = torch.rand(1 + J, N16, generator=g)
        frac16 = frac16 / frac16.sum(0, keepdim=True)
        pi = torch.rand(C, J, generator=g)
        pi = pi / pi.sum(1, keepdim=True)
        type_t.append(dict(
            Mgt=Mgt, E_gt=torch.rand(J, M, generator=g), mk=torch.ones(M),
            positive=(torch.rand(J, M, generator=g) < 0.4).float(),
            level=torch.rand(J, M, generator=g).clamp(0.05, 0.95),
            geometry=torch.rand(J, 5, generator=g).clamp(0.05, 0.95),
            seed_frac=torch.zeros(K, J), pi=pi,
            context_cells=torch.full((C,), 20.0), frac16=frac16,
            token_mask=torch.ones(N16), type4_pure=torch.randint(0, J, (N4,), generator=g)))
    dense = dict(
        nucleus=torch.rand(B, H, W, generator=g).round(), cell=torch.rand(B, H, W, generator=g).round(),
        flow=torch.randn(B, 2, H, W, generator=g).tanh(),
        nuc_flow=torch.randn(B, 2, H, W, generator=g).tanh(),
        ignore=torch.zeros(B, H, W, dtype=torch.bool),
        cell_visible=torch.ones(B, H, W), nuc_visible=torch.ones(B, H, W),
        structure_mask=torch.ones(B, H // 16, W // 16))
    st = torch.rand(B, C, H // 16, W // 16, generator=g)
    dense["structure"] = st / st.sum(1, keepdim=True)
    marker = dict(noise_u=torch.rand(B, M, P, generator=g).clamp(0.05, 0.95),
                  mu_u=torch.rand(B, M, generator=g).clamp(0.05, 0.95),
                  offset=torch.randn(B, M, 2, generator=g), present=torch.ones(B, M, dtype=torch.bool))
    glob = dict(u=torch.rand(B, n_global, generator=g).clamp(0.05, 0.95))
    return dict(type=type_t, dense=dense, marker=marker, global_=glob,
                **{"global": glob})


def test_total_loss_backprop_on_model():
    torch.manual_seed(0)
    B, M, H, W, K, J = 2, 5, 64, 64, 8, 3
    n_global, P, C = 16, 4, 1 + 2
    model = ModelV3(n_global=n_global, n_marker_noise=P, K=K, T=3)
    x = torch.randn(B, M, H, W, requires_grad=True)
    N4 = (H // 4) * (W // 4)
    seeds = torch.stack([torch.randperm(N4)[:K] for _ in range(B)])
    n_seeds = torch.full((B,), K, dtype=torch.long)
    out = model(x, seeds=seeds, n_seeds=n_seeds)
    tgt = _synthetic_targets(out, B, M, K, J, H, W, n_global, P, C)
    total, log = L.total_loss(out, tgt, step=50, total_steps=1000)
    assert torch.isfinite(total), f"loss not finite: {total}"
    total.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)
    print("  total_loss =", float(total), "| terms:", {k: round(v, 3) for k, v in log.items()})


def _empty_type_target(M, K, N4, N16, C):
    """A J=0 (empty-tile) per-sample type target: every type-level tensor has zero rows, the
    stride-16 target is background-only, and no stride-4 location is pure. Mirrors what
    targets_v3.build_sample_targets produces for a zero-cell tile."""
    return dict(
        Mgt=torch.zeros(0, N4), E_gt=torch.zeros(0, M), mk=torch.ones(M),
        positive=torch.zeros(0, M), level=torch.zeros(0, M), geometry=torch.zeros(0, 5),
        seed_frac=torch.zeros(K, 0), pi=torch.zeros(C, 0), context_cells=torch.full((C,), 20.0),
        frac16=torch.cat([torch.ones(1, N16), torch.zeros(0, N16)], 0),
        token_mask=torch.ones(N16), type4_pure=torch.full((N4,), -1, dtype=torch.long))


def test_total_loss_with_empty_sample():
    # a batch mixing a normal tile (J=3) and an EMPTY tile (J=0): the loss must stay finite and
    # backprop, exercising the J=0 guards in type_losses_one (no match, existence-only).
    torch.manual_seed(0)
    B, M, H, W, K, J = 2, 5, 64, 64, 8, 3
    n_global, P, C = 16, 4, 1 + 2
    model = ModelV3(n_global=n_global, n_marker_noise=P, K=K, T=3)
    x = torch.randn(B, M, H, W, requires_grad=True)
    N4 = (H // 4) * (W // 4)
    seeds = torch.stack([torch.randperm(N4)[:K] for _ in range(B)])
    n_seeds = torch.full((B,), K, dtype=torch.long)
    out = model(x, seeds=seeds, n_seeds=n_seeds)
    tgt = _synthetic_targets(out, B, M, K, J, H, W, n_global, P, C)
    N16 = (H // 16) * (W // 16)
    tgt["type"][0] = _empty_type_target(M, K, N4, N16, C)     # make sample 0 an empty tile
    total, log = L.total_loss(out, tgt, step=50, total_steps=1000)
    assert torch.isfinite(total), f"loss not finite with a J=0 sample: {total}"
    assert all(np.isfinite(v) for v in log.values()), f"non-finite term: {log}"
    total.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print("  total_loss (with empty sample) =", float(total))


def test_augment_flow_and_angles():
    # a single rightward flow (dx=+1, dy=0) at one pixel; 90deg ccw rot -> upward (dy stays sign?)
    s = dict(image=torch.zeros(1, 4, 4), map_keys=("inst",), inst=torch.zeros(4, 4),
             flow=torch.zeros(2, 4, 4), offsets=torch.tensor([[0.0, 1.0]]),  # (dy,dx)=(0,1)
             angles_deg=torch.tensor([0.0]))
    s["flow"][1, 1, 1] = 1.0                                 # dx=+1 at (1,1)
    a = L.augment_geometric(s, k_rot=1, flip=False)
    # rot90 ccw maps (dy,dx)->(-dx,dy): a rightward flow becomes upward (dy=-1)
    assert torch.isclose(a["offsets"][0, 0], torch.tensor(-1.0))
    assert torch.isclose(a["offsets"][0, 1], torch.tensor(0.0))
    assert torch.isclose(a["angles_deg"][0], torch.tensor(90.0))
    f = L.augment_geometric(s, k_rot=0, flip=True)           # horizontal flip negates dx and angle
    assert torch.isclose(f["offsets"][0, 1], torch.tensor(-1.0))
    assert torch.isclose(f["angles_deg"][0], torch.tensor(180.0))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            import traceback
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
