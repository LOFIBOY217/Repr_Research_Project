"""CPU pilot on natural, unmirrored previews. No changes to production C."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from paired_c_control import objectives, posttrain
from paired_fd_probe import check_split, feature_costs, features, read_image
from recon_fd.config import load_config
from recon_fd.evaluation.runner import psnr_per_image, quantize
from recon_fd.provenance import state_fingerprint, write_json
from recon_fd.representations import build_representation


class SmallAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 6, 4, stride=2, padding=1))
        self.decoder = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 12, 3, padding=1), nn.PixelShuffle(2), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x * 2 - 1))


def critic():
    # 16 channels for 36 examples. Every layer in this truncated CNN is trainable on D.
    from torchvision.models import squeezenet1_1, SqueezeNet1_1_Weights
    from torchvision.transforms import Normalize
    net = squeezenet1_1(weights=SqueezeNet1_1_Weights.IMAGENET1K_V1)
    return nn.Sequential(Normalize((.485, .456, .406), (.229, .224, .225)),
                         net.features[:5], nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(128, 16, bias=False)).eval()


def pretrain(x, steps):
    ae = SmallAE()
    opt = torch.optim.AdamW(ae.parameters(), lr=.003, weight_decay=0)
    for _ in range(steps):
        images = x[torch.randperm(len(x))[:8]]
        opt.zero_grad(set_to_none=True)
        F.mse_loss(ae(images), images).backward()
        opt.step()
    return ae.eval()


def main():
    import lpips
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "originals", "output", "weights"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[217, 218, 219])
    parser.add_argument("--suite", choices=("pair", "budget", "mse", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/ours_current_both_smoke.yaml")
    cfg["adaptive"]["lr"] = 1e-5
    samples = json.loads((args.fit / "manifest.json").read_text())["samples"]
    test_paths = sorted(args.originals.glob("*.JPEG"))
    fit_ids, test_ids = [s["sample_id"] for s in samples], [p.name for p in test_paths]
    check_split(fit_ids, test_ids)
    x = F.avg_pool2d(torch.stack([read_image(args.fit / s["synset"] / "original" / f"{s['index']:02d}.png")
                                  for s in samples]), 4)
    test = F.avg_pool2d(torch.stack([read_image(p, crop=True) for p in test_paths]), 4)
    frozen = build_representation({"kind": "inception", "weights": str(args.weights)})
    ref = features(frozen, test)
    lp = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
    report = {"engineering_only": True, "resolution": 64, "fit_ids": fit_ids, "test_ids": test_ids,
              "model": "SmallAE", "pretrain_mse_steps": 250, "steps": 40, "lr": .0002,
              "critic": "SqueezeNet1_1.features[:5] + GAP + 16-d projection",
              "critic_lr": cfg["adaptive"]["lr"], "inception": frozen.identity, "runs": []}
    arms = []
    if args.suite in ("pair", "all"):
        arms.extend([("C", 0., 0., 1.), ("blend", .5, 0., 1.), ("paired_G", 1., 0., 1.)])
    if args.suite in ("budget", "all"):
        arms.extend([("C_slow", 0., 0., .25), ("C_budget", 0., .1, 1.)])
    if args.suite in ("mse", "all"):
        arms.append(("C_mse", 0., .1, 1.))
    for seed in args.seeds:
        torch.manual_seed(seed)
        initial = pretrain(x, report["pretrain_mse_steps"])
        psi = critic()
        # Keep the original critic as a fixed diagnostic. No gradient or selection on test.
        initial_critic = deepcopy(psi).requires_grad_(False)
        initial_ref = initial_critic(test)

        def measure(model, current):
            fd, paired = objectives(current(x), current(model(x)), cfg["adaptive"]["whiten_eps"])
            y = quantize(model(test)).float() / 255
            dynamic = feature_costs(initial_ref, initial_critic(y))
            inception = feature_costs(ref, features(frozen, y))
            return {"train_current_fd": float(fd), "train_current_paired": float(paired),
                    "test": {"initial_critic_fd": float(dynamic["fd"]), "inception_fd": float(inception["fd"]),
                             "lpips": float(lp(test * 2 - 1, y * 2 - 1).mean()),
                             "psnr_db": float(psnr_per_image(test, y).mean())}}

        for name, fraction, weight, factor in arms:
            model = deepcopy(initial)
            trace = posttrain(model, deepcopy(psi), x, cfg, fraction, report["steps"],
                              report["lr"] * factor, measure, budget_weight=weight,
                              penalty="mse" if name == "C_mse" else "excess")
            if trace[0]["model_sha256"] != state_fingerprint(initial) or trace[0]["psi_sha256"] != state_fingerprint(psi):
                raise RuntimeError("Pilot arms must start from identical weights")
            if any(trace[0][key] == trace[-1][key] for key in ("model_sha256", "psi_sha256")):
                raise RuntimeError("Missing model or critic update")
            update = sum((p.detach() - q.detach()).double().square().sum()
                         for p, q in zip(model.parameters(), initial.parameters(), strict=True)).sqrt()
            report["runs"].append({"seed": seed, "name": name, "paired_fraction": fraction,
                                   "budget_weight": weight, "lr_factor": factor,
                                   "parameter_change_l2": float(update), "trace": trace})
            print(seed, name, trace[0]["test"], "->", trace[-1]["test"], flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
