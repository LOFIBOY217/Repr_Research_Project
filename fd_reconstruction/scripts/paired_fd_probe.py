"""Local, exploratory reconstruction diagnostics on disjoint preview exports.

This script never changes the training implementations or the official metrics.
All pixel values are in [0, 1] unless explicitly labelled as 8-bit levels.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from recon_fd.data import center_crop
from recon_fd.evaluation.runner import psnr_per_image, quantize, reconstructed_batch, verify_manifest
from recon_fd.provenance import write_json
from recon_fd.representations import build_representation


def feature_costs(real, fake):
    """Small-sample Gaussian FD and cost with the original pairing enforced.

    With centered sample matrices X,Y, the Bures cross term is the nuclear
    norm of X @ Y.T / (n-1). Matching by row instead gives the trace.
    This avoids a rank-deficient 2048 x 2048 matrix square root for n << d.
    """
    if real.ndim != 2 or real.shape != fake.shape or not 2 <= len(real) <= 512:
        raise ValueError("Expected 2..512 paired feature rows of the same shape")
    x, y = real.double(), fake.double()
    mean = (x.mean(0) - y.mean(0)).square().sum()
    x, y = x - x.mean(0), y - y.mean(0)
    cross = x @ y.T
    n = len(x) - 1
    paired = mean + (x - y).square().sum() / n
    gap = 2 * (torch.linalg.svdvals(cross).sum() - cross.trace()) / n
    return {"fd": paired - gap, "paired_cost": paired, "gap": gap}


def phase_residual(residual, period):
    """Average errors at equal (row mod p, column mod p), dropping color bias."""
    n, c, h, w = residual.shape
    if period < 2 or h % period or w % period:
        raise ValueError("The period must divide both image dimensions")
    grid = residual.double().reshape(n, c, h // period, period, w // period, period)
    tile = grid.mean((2, 4))
    return tile - tile.mean((-2, -1), keepdim=True)


def tile_like(tile, images):
    h, w = images.shape[-2:]
    return tile.repeat(1, h // tile.size(-2), w // tile.size(-1)).to(images)


def projection(errors, tile):
    rms = tile.square().mean().sqrt()
    if not rms.isfinite() or rms == 0:
        raise ValueError("Cannot project onto an empty residual pattern")
    return (errors * tile).mean((1, 2, 3)) / rms


def read_image(path, crop=False):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if crop:
            im = center_crop(im, 256)
        if im.size != (256, 256):
            raise ValueError(f"Unexpected preview dimensions in {path}")
        return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255


def check_split(fit_ids, test_ids):
    names = [Path(name).name for name in [*fit_ids, *test_ids]]
    if len(names) != len(set(names)) or min(len(fit_ids), len(test_ids)) < 2:
        raise ValueError("Need disjoint sets with unique image IDs and >=2 examples each")


def load_exports(fit, originals, exports, source):
    manifest = json.loads((fit / "manifest.json").read_text())
    samples = manifest["samples"]
    if len(samples) != manifest["count"] or source not in manifest["models"]:
        raise ValueError("Incomplete template manifest or missing source model")
    test_ids, recon, metadata = None, {}, {}
    for arm, path in exports.items():
        info = json.loads((path / "metrics.json").read_text())
        folder = path / "reconstructions"
        if test_ids is None:
            test_ids = json.loads((folder / "complete.json").read_text())["sample_ids"]
        identity = {"dataset": info["dataset"], "model_sha256": info["checkpoint_model_sha256"],
                    "quantization": "round_half_up_uint8_v1"}
        verify_manifest(folder, test_ids, identity)
        if arm in manifest["models"] and manifest["models"][arm]["model_sha256"] != identity["model_sha256"]:
            raise ValueError(f"Different {arm} checkpoints in the two sets")
        metadata[arm] = {"step": info["checkpoint_step"], "model_sha256": identity["model_sha256"]}
        recon[arm] = reconstructed_batch(folder, 0, len(test_ids))
    fit_ids = [s["sample_id"] for s in samples]
    check_split(fit_ids, test_ids)
    if len({(s["synset"], s["index"]) for s in samples}) != len(samples):
        raise ValueError("Duplicate template image path")
    def stack(arm):
        return torch.stack([read_image(fit / s["synset"] / arm / f"{s['index']:02d}.png") for s in samples])
    real = torch.stack([read_image(originals / name, crop=True) for name in test_ids])
    for arm, path in exports.items():
        expected = json.loads((path / "metrics.json").read_text())["paired"]["psnr"]
        if abs(float(psnr_per_image(real, recon[arm]).mean()) - expected) > 1e-4:
            raise ValueError(f"Originals or {arm} reconstructions do not reproduce saved PSNR")
    return stack("original"), stack(source), real, recon, {
        "fit_ids": fit_ids, "test_ids": test_ids, "models": metadata, "source": source}


@torch.no_grad()
def features(extractor, images):
    return torch.cat([extractor(batch) for batch in images.split(4)])


@torch.no_grad()
def scores(real, ref, images, extractor, perceptual):
    recon = features(extractor, images)
    costs = {k: float(v) for k, v in feature_costs(ref, recon).items()}
    lp = torch.cat([perceptual(x * 2 - 1, y * 2 - 1).flatten()
                    for x, y in zip(real.split(4), images.split(4))])
    return {**costs, "psnr_db": float(psnr_per_image(real, images).mean()), "lpips": float(lp.mean()),
            "mse_levels_squared": float(((real - images) * 255).square().mean())}


def variants(y, tile):
    p = tile.size(-1)
    for name, sign, shift in [("remove", -1, (0, 0)), ("add", 1, (0, 0)),
                              ("shift_y", -1, (p // 2, 0)), ("shift_x", -1, (0, p // 2)),
                              ("shift_xy", -1, (p // 2, p // 2))]:
        delta = tile_like(tile.roll(shift, (-2, -1)), y)
        yield name, (y + sign * delta).clamp(0, 1)


def tile_gradient(ref, y, tile, extractor, batch=4):
    """Exact gradient of the preview FD with respect to a single shared RGB tile.

    Only feature rows are retained. Each backward chunk replays the same frozen
    network and gets its piece of the derivative of the ONE pooled loss.
    """
    if extractor.training or any(p.requires_grad for p in extractor.parameters()):
        raise ValueError("The preview needs a frozen deterministic extractor")
    z = features(extractor, (y + tile_like(tile.detach(), y)).clamp(0, 1)).requires_grad_()
    value = feature_costs(ref, z)["fd"]
    adjoint, = torch.autograd.grad(value, z)
    delta = tile.detach().requires_grad_()
    grad = torch.zeros_like(delta)
    for images, v in zip(y.split(batch), adjoint.split(batch)):
        replay = extractor((images + tile_like(delta, images)).clamp(0, 1))
        grad += torch.autograd.grad(replay, delta, v)[0]
    if not torch.isfinite(grad).all():
        raise FloatingPointError("Non-finite tile gradient")
    return float(value.detach()), grad


def learn_tile(real, y, extractor, period, steps, lr_levels=1.0, limit_levels=8.0):
    """Fit on the first split only, without using LPIPS or any test images."""
    ref = features(extractor, real)
    tile = torch.zeros(3, period, period, dtype=y.dtype, device=y.device)
    optimizer = torch.optim.Adam([tile], lr=lr_levels / 255)
    trace = []
    for step in range(steps):
        value, grad = tile_gradient(ref, y, tile, extractor)
        trace.append(value)
        print(f"fit step {step}, FD {value:.6f}", flush=True)
        tile.grad = grad
        optimizer.step()
        tile.clamp_(-limit_levels / 255, limit_levels / 255)
    z = features(extractor, (y + tile_like(tile, y)).clamp(0, 1))
    trace.append(float(feature_costs(ref, z)["fd"]))
    return tile, trace


@torch.no_grad()
def stress_test(real, y, ref, tile, extractor, perceptual):
    """All variants rounded back to 8-bit. Shifts preserve the tile histogram."""
    result = {}
    half = tile.size(-1) // 2
    for name, shift in [("learned", (0, 0)), ("shift_y", (half, 0)),
                        ("shift_x", (0, half)), ("shift_xy", (half, half))]:
        images = quantize(y + tile_like(tile.roll(shift, (-2, -1)), y)).float() / 255
        result[name] = scores(real, ref, images, extractor, perceptual)
        result[name]["rms_change_levels"] = float(((images - y) * 255).square().mean().sqrt())
    return result


@torch.no_grad()
def measure(real, recon, template, extractor, perceptual, source):
    ref = features(extractor, real)
    result = {}
    for group, y in recon.items():
        errors = phase_residual(y - real, template.size(-1))
        amps = projection(errors, template) * 255
        result[group] = {"projection_levels": amps.tolist(), "positive": int((amps > 0).sum()),
                         "mean_levels": float(amps.mean()),
                         "unchanged": scores(real, ref, y, extractor, perceptual)}
    y = recon[source]
    # Shuffling leaves FD unchanged for every deterministic feature map.
    fake = features(extractor, y)
    shuffled = feature_costs(ref, fake.roll(1, 0))
    result[source]["shuffled"] = {k: float(v) for k, v in shuffled.items()}
    for name, images in variants(y, template):
        row = scores(real, ref, images, extractor, perceptual)
        png = quantize(images).float() / 255
        row["changed_after_png_fraction"] = float((png != y).float().mean())
        row["png"] = scores(real, ref, png, extractor, perceptual) if not torch.equal(y, png) else result[source]["unchanged"]
        result[source][name] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "originals", "a", "b", "c", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source", choices=("B", "C"), default="B")
    parser.add_argument("--period", type=int, default=8)
    parser.add_argument("--fit-steps", type=int, default=0,
                        help="Also optimize a universal tile against Inception on the fit split")
    args = parser.parse_args()
    if args.fit_steps < 0:
        parser.error("--fit-steps must be nonnegative")
    torch.set_num_threads(4)
    fit_x, fit_y, real, recon, info = load_exports(
        args.fit, args.originals, {"A": args.a, "B": args.b, "C": args.c}, args.source)
    template = phase_residual(fit_y - fit_x, args.period).mean(0)
    extractor = build_representation({"kind": "inception", "weights": str(args.weights)})
    expected = json.loads((args.a / "metrics.json").read_text())["representations"]["inception"]
    if extractor.identity["weights_sha256"] != expected["representation"]["weights_sha256"]:
        raise ValueError("Inception weights differ from the saved A evaluation")
    import lpips
    perceptual = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
    report = {"engineering_only": True, "warning": "Exploratory preview only. No 50k ranking or visual claim.",
              **info, "inception": extractor.identity, "period": args.period,
              "template_rms_levels": float(template.square().mean().sqrt() * 255),
              "test": measure(real, recon, template, extractor, perceptual, args.source)}
    if args.fit_steps:
        tile, trace = learn_tile(fit_x, fit_y, extractor, args.period, args.fit_steps)
        report["stress_test"] = {
            "objective": "Inception FD only, shared RGB tile on saved reconstructions",
            "adam_lr_levels": 1.0, "limit_levels": 8.0, "steps": args.fit_steps,
            "fit_fd_float": trace, "tile_levels_chw": (tile * 255).tolist(),
            "test_png": stress_test(real, recon[args.source], features(extractor, real),
                                    tile, extractor, perceptual)}
    write_json(args.output, report)
    print(args.output, report["template_rms_levels"], flush=True)
    for name, row in report["test"][args.source].items():
        if isinstance(row, dict):
            print(name, {k: round(v, 7) for k, v in row.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
