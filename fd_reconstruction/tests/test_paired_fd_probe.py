import importlib.util
from pathlib import Path

import pytest
import torch

from recon_fd.objectives.frechet import frechet_distance
from recon_fd.representations import TinyRepresentation


spec = importlib.util.spec_from_file_location(
    "paired_fd_probe", Path(__file__).resolve().parents[1] / "scripts/paired_fd_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.mark.parametrize("n,d", [(7, 23), (24, 5)])
def test_small_sample_identity_and_permutation(n, d):
    x, y = torch.randn(2, n, d, dtype=torch.float64)
    costs = probe.feature_costs(x, y)
    expected = frechet_distance(x.mean(0), torch.cov(x.T), y.mean(0), torch.cov(y.T))
    torch.testing.assert_close(costs["fd"], expected, atol=1e-5, rtol=1e-6)
    assert costs["gap"] >= 0
    # Identity is perfect. A cyclic shift of the same set breaks only pairing.
    same = probe.feature_costs(x, x)
    shifted = probe.feature_costs(x, x.roll(1, 0))
    assert abs(same["fd"]) < 1e-10 and abs(shifted["fd"]) < 1e-10
    assert abs(same["paired_cost"]) < 1e-10 < shifted["paired_cost"]


def test_tile_fit_uses_the_pooled_gradient_with_uneven_chunks():
    model = TinyRepresentation().double().eval().requires_grad_(False)
    x, y = torch.rand(2, 9, 3, 8, 8, dtype=torch.float64)
    ref = model(x)
    tile = (torch.randn(3, 2, 2, dtype=torch.float64) * .02).requires_grad_()
    z = model((y + probe.tile_like(tile, y)).clamp(0, 1))
    loss = frechet_distance(ref.mean(0), torch.cov(ref.T), z.mean(0), torch.cov(z.T))
    expected, = torch.autograd.grad(loss, tile)
    value, actual = probe.tile_gradient(ref, y, tile, model, batch=4)
    assert value == pytest.approx(loss.item(), abs=1e-9)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
    fitted, curve = probe.learn_tile(x, y, model, 2, steps=2, limit_levels=0.1)
    assert len(curve) == 3 and 0 < fitted.abs().max() <= .1 / 255
    assert all(p.grad is None for p in model.parameters())


def test_pattern_recovery_and_equal_power_controls():
    x = torch.full((5, 3, 16, 16), .5, dtype=torch.double)
    tile = torch.randn(3, 4, 4, dtype=torch.double) / 100
    tile -= tile.mean((-1, -2), keepdim=True)
    y = x + probe.tile_like(tile, x)
    errors = probe.phase_residual(y - x, 4)
    torch.testing.assert_close(errors.mean(0), tile)
    assert (probe.projection(errors, tile) > 0).all()
    variants = dict(probe.variants(y, tile))
    torch.testing.assert_close(variants["remove"], x)
    for image in variants.values():
        torch.testing.assert_close((image - y).norm(), (y - x).norm())


def test_reject_leakage_and_invalid_inputs():
    probe.check_split(["synset/a", "b"], ["c", "d"])
    for dup in (["a", "d"], ["c", "c"]):
        with pytest.raises(ValueError, match="disjoint"):
            probe.check_split(["synset/a", "b"], dup)
    with pytest.raises(ValueError, match="divide"):
        probe.phase_residual(torch.randn(4, 3, 8, 8), 5)
    with pytest.raises(ValueError, match="empty"):
        probe.projection(torch.randn(4, 3, 8, 8), torch.zeros(3, 8, 8))
    with pytest.raises(ValueError, match="paired feature"):
        probe.feature_costs(torch.randn(2, 4), torch.randn(3, 4))


control_spec = importlib.util.spec_from_file_location(
    "paired_c_control", Path(__file__).resolve().parents[1] / "scripts/paired_c_control.py")
control = importlib.util.module_from_spec(control_spec)
control_spec.loader.exec_module(control)


def test_whitened_bound_is_sensitive_to_permutation():
    x = torch.randn(32, 6)
    for other in (x, x.roll(1, 0), torch.randn_like(x)):
        y = other.detach().clone().requires_grad_()
        fd, paired = control.objectives(x, y, .001)
        assert fd <= paired + 1e-5
        assert torch.isfinite(torch.autograd.grad(paired, y)[0]).all()
    fd, paired = control.objectives(x, x.roll(1, 0), .001)
    assert abs(float(fd)) < 1e-6 and paired > 1.


def test_fraction_zero_matches_production_c_updates(project):
    from copy import deepcopy
    from recon_fd.config import load_config
    from recon_fd.data import SyntheticDataset
    from recon_fd.engine.current_both import current_both_g_step
    from recon_fd.engine.trainer import build_objective, initialize_statistics

    cfg = load_config(project / "configs/ours_current_both_smoke.yaml")
    dataset = SyntheticDataset(32, 16, 217)
    model = control.MirrorToy(.65).eval()
    objective, _ = build_objective(cfg, dataset, "cpu")
    initialize_statistics(model, objective, dataset, cfg, "cpu")
    x = torch.stack([x["image"] for x in objective.real_reference.pool])
    direct_model, direct_psi = deepcopy(model), deepcopy(objective.extractor)
    lr = .01
    g = torch.optim.AdamW(model.parameters(), lr=lr, betas=cfg["train"]["betas"], weight_decay=0)
    d = torch.optim.AdamW(objective.critic_parameters(), lr=cfg["adaptive"]["lr"],
                          betas=cfg["adaptive"]["betas"], weight_decay=0)
    for step in range(3):
        current_both_g_step(model, objective, g, d, 0, step)
    control.posttrain(direct_model, direct_psi, x, cfg, 0., 3, lr, lambda *args: {})
    for a, b in ((model, direct_model), (objective.extractor, direct_psi)):
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)


def test_control_corrects_inverted_start_on_symmetric_pairs(project):
    from recon_fd.config import load_config
    cfg = load_config(project / "configs/ours_current_both_smoke.yaml")
    x = torch.rand(20, 3, 16, 16)
    x = torch.cat([x, x.flip(-1)])
    for fraction in (0., .5, 1.):
        trace = control.train(x, x, cfg, .65, fraction, 50, .08)
        assert trace[0]["psi_sha256"] != trace[-1]["psi_sha256"]
        assert trace[0]["model_sha256"] != trace[-1]["model_sha256"]
        assert trace[-1]["test"]["closer_to_mirror"] == (len(x) if fraction == 0 else 0)


def test_budget_penalizes_only_regressions_per_image():
    real = torch.zeros(3, 1, 2, 2)
    reference_mse = torch.full((3,), .25)
    recon = torch.tensor([.25, .5, 1.]).reshape(3, 1, 1, 1).expand_as(real).requires_grad_()
    excess = control.excess_distortion(recon, real, reference_mse)
    assert excess.item() == pytest.approx(1.)
    grad, = torch.autograd.grad(excess, recon)
    assert grad[:2].count_nonzero() == 0
    assert (grad[2] > 0).all()


@pytest.mark.parametrize("penalty", ["mse", "excess"])
def test_small_ae_smoke_both_sides_update(project, monkeypatch, penalty):
    from recon_fd.config import load_config
    import sys

    monkeypatch.setitem(sys.modules, "paired_fd_probe", probe)
    monkeypatch.setitem(sys.modules, "paired_c_control", control)
    path = project / "scripts/paired_c_pilot.py"
    pilot_spec = importlib.util.spec_from_file_location("paired_c_pilot", path)
    pilot = importlib.util.module_from_spec(pilot_spec)
    pilot_spec.loader.exec_module(pilot)
    x = torch.rand(12, 3, 16, 16)
    model = pilot.pretrain(x, 2)
    psi = TinyRepresentation()
    cfg = load_config(project / "configs/ours_current_both_smoke.yaml")
    trace = control.posttrain(model, psi, x, cfg, 0., 3, .0002, lambda *args: {},
                              budget_weight=.1, penalty=penalty)
    for key in ("psi_sha256", "model_sha256"):
        assert trace[0][key] != trace[-1][key]
    assert not any(p.requires_grad for p in psi.parameters())
