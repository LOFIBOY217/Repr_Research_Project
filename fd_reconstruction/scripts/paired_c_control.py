"""Mirror-pair positive control for C, deliberately small enough for a direct graph.

A model can switch the input with its mirror image while leaving the distribution
unchanged. This script tests that blind spot. It is not SD-VAE training.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from recon_fd.config import load_config
from recon_fd.objectives.whitening import build_real_whitening, real_whitened_frechet_distance
from recon_fd.provenance import state_fingerprint, write_json
from recon_fd.representations import build_representation


class MirrorToy(nn.Module):
    """Two degrees of freedom: encoder orientation mixture and decoder contrast."""
    def __init__(self, start):
        super().__init__()
        self.orientation = nn.Parameter(torch.logit(torch.tensor(float(start))))
        self.contrast = nn.Parameter(torch.logit(torch.tensor(.95)))

    def forward(self, x):
        z = x.lerp(x.flip(-1), self.orientation.sigmoid())
        return .5 + self.contrast.sigmoid() * (z - .5)

    def parameter_groups(self):
        return {"encoder": [self.orientation], "decoder": [self.contrast]}


def objectives(real, fake, eps):
    """Original C FD and a paired upper bound, under the same detached whitening.

    The paired cost compares corresponding feature rows in whitened space.
    Its covariance term uses ddof=1. Adding identical noise on both sides
    explains why the equal covariance regularizer cancels in that cost.
    """
    r, f = real.detach().double(), fake.double()
    mean, cov = r.mean(0), torch.cov(r.T)
    fd = real_whitened_frechet_distance(mean, cov, f.mean(0), torch.cov(f.T), eps)
    _, vec, scale = build_real_whitening(mean, cov, eps)
    difference = ((f - r) @ vec) * scale
    mu = difference.mean(0)
    paired = mu.square().sum() + (difference - mu).square().sum() / (len(f) - 1)
    return fd, paired


@torch.no_grad()
def evaluate(model, psi, x, eps, fixed):
    y = model(x)
    fd, paired = objectives(psi(x), psi(y), eps)
    fixed_fd, fixed_paired = objectives(fixed(x), fixed(y), eps)
    error = (y - x).square().flatten(1).mean(1)
    flipped = (y - x.flip(-1)).square().flatten(1).mean(1)
    return {"mirror_weight": float(model.orientation.sigmoid()), "contrast": float(model.contrast.sigmoid()),
            "closer_to_mirror": int((flipped < error).sum()), "count": len(x), "mse": float(error.mean()),
            "current_psi_fd": float(fd), "paired": float(paired), "gap": float(paired - fd),
            "fixed_fd": float(fixed_fd), "fixed_paired": float(fixed_paired)}


def excess_distortion(recon, images, initial_mse):
    """Soft, per-input budget relative to the pretraining checkpoint."""
    mse = (recon - images).square().flatten(1).mean(1)
    return ((mse - initial_mse) / initial_mse.clamp_min(1e-8)).relu().mean()


def posttrain(model, psi, x, config, fraction, steps, lr, measure, budget_weight=0.,
              penalty="excess"):
    """D always uses original C. Only the G discrepancy changes before normalization."""
    if (not 0 <= fraction <= 1 or steps <= 0 or budget_weight < 0
            or penalty not in ("excess", "mse")):
        raise ValueError("Invalid fraction or steps")
    a = config["adaptive"]
    eps = a["whiten_eps"]
    model.eval().requires_grad_(True)
    psi.eval().requires_grad_(False)
    g = torch.optim.AdamW(model.parameters(), lr=lr, betas=config["train"]["betas"], weight_decay=0)
    d = torch.optim.AdamW(psi.parameters(), lr=a["lr"], betas=a["betas"], weight_decay=0)
    if budget_weight:
        with torch.no_grad():
            initial_mse = (model(x) - x).square().flatten(1).mean(1)
    trace = []
    for step in range(steps + 1):
        if step in (0, 1, steps // 2, steps):
            with torch.no_grad():
                trace.append({"step": step, "psi_sha256": state_fingerprint(psi),
                              "model_sha256": state_fingerprint(model), **measure(model, psi)})
        if step == steps:
            break
        g.zero_grad(set_to_none=True)
        if step % a["update_freq"] == 0:
            psi.requires_grad_(True)
            d.zero_grad(set_to_none=True)
            with torch.no_grad():
                detached = model(x)
                ref = psi(x)
            fd, _ = objectives(ref, psi(detached), eps)
            (-fd).backward()
            nn.utils.clip_grad_norm_(psi.parameters(), a["grad_clip"], error_if_nonfinite=True)
            d.step()
            d.zero_grad(set_to_none=True)
            psi.requires_grad_(False)
        recon = model(x)
        fd, paired = objectives(psi(x), psi(recon), eps)
        target = fd if fraction == 0 else (1 - fraction) * fd + fraction * paired
        loss = a["weight"] * target / (target.detach() + a["norm_eps"])
        if budget_weight:
            if penalty == "excess":
                cost = excess_distortion(recon, x, initial_mse)
            else:
                cost = F.mse_loss(recon, x) / initial_mse.mean().clamp_min(1e-8)
            loss = loss + budget_weight * cost
        loss.backward()
        if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
            raise FloatingPointError("Invalid toy generator gradient")
        g.step()
    return trace


def train(x, test, config, start, fraction, steps, lr):
    if not 0 < start < 1:
        raise ValueError("Invalid initial mixture")
    a = config["adaptive"]
    psi = build_representation(a["representation"])
    fixed = build_representation({**a["representation"], "seed": 999})

    def measure(model, critic):
        return {name: evaluate(model, critic, images, a["whiten_eps"], fixed)
                for name, images in (("train", x), ("test", test))}
    return posttrain(MirrorToy(start), psi, x, config, fraction, steps, lr, measure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--originals", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from paired_fd_probe import check_split, read_image
    torch.set_num_threads(1)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/ours_current_both_smoke.yaml")
    samples = json.loads((args.fit / "manifest.json").read_text())["samples"]
    test_paths = sorted(args.originals.glob("*.JPEG"))
    check_split([s["sample_id"] for s in samples], [p.name for p in test_paths])
    train_images = [read_image(args.fit / s["synset"] / "original" / f"{s['index']:02d}.png") for s in samples]
    x = F.avg_pool2d(torch.stack(train_images), 16)
    test = F.avg_pool2d(torch.stack([read_image(p, crop=True) for p in test_paths]), 16)
    result = {"engineering_only": True, "model": "MirrorToy", "resolution": 16, "steps": 100,
              "lr": .08, "critic": cfg["adaptive"]["representation"], "fixed_seed": 999,
              "fit_ids": [s["sample_id"] for s in samples], "test_ids": [p.name for p in test_paths],
              "runs": []}
    for mirrored in (True, False):
        pool = torch.cat([x, x.flip(-1)]) if mirrored else x
        held = torch.cat([test, test.flip(-1)]) if mirrored else test
        for start in (.35, .65):
            for fraction in (0., .5, 1.):
                trace = train(pool, held, cfg, start, fraction, result["steps"], result["lr"])
                result["runs"].append({"include_mirrors": mirrored, "initial_mirror_weight": start,
                                       "paired_fraction": fraction, "trace": trace})
                print(mirrored, start, fraction, trace[-1]["test"])
    write_json(args.output, result)


if __name__ == "__main__":
    main()
