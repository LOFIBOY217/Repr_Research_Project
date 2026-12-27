"""Small CPU/MPS analogue of Rethinking FID §6.2 for continuous KL latents.

No parameter updates or selection using FD. This measures metric sensitivity,
not whether post-training actually exploits an observed blind spot.
"""
import argparse
from pathlib import Path
import json

import torch

from paired_fd_probe import features, read_image, scores
from recon_fd.evaluation.runner import quantize
from recon_fd.provenance import state_fingerprint, write_json
from recon_fd.representations import build_representation
from recon_fd.tokenizers import KLReconstructor


def make_replacements(z, seed):
    """A whole channel vector from another image per site, with nested masks.

    A single derangement of the image indices and one spatial permutation
    per donor preserve the pool of available vectors. No interpolation.
    """
    n, c, h, w = z.shape
    if n < 2 or z.device.type != "cpu":
        raise ValueError("Need at least two images and CPU latents")
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=rng)
    donor = torch.empty_like(order)
    donor[order] = order.roll(1)
    positions = torch.rand(n, h * w, generator=rng).argsort(1)
    replacements = z[donor].flatten(2).gather(2, positions[:, None].expand(n, c, h * w))
    ranks = torch.rand(n, h * w, generator=rng).argsort(1).view(n, 1, h, w)
    return replacements.view_as(z), ranks


def corrupt(z, replacements, ranks, probability):
    if not 0 <= probability <= 1:
        raise ValueError("Expected corruption fraction in [0, 1]")
    sites = z.shape[-2] * z.shape[-1]
    count = round(sites * probability)
    return torch.where(ranks < count, replacements, z), count


@torch.inference_mode()
def run(args):
    import lpips
    torch.set_num_threads(4)
    if args.originals:
        paths = sorted(args.originals.glob("*.JPEG"))
        ids = [p.name for p in paths]
    else:
        samples = json.loads((args.curated / "manifest.json").read_text())["samples"]
        paths = [args.curated / s["synset"] / "original" / f"{s['index']:02d}.png" for s in samples]
        ids = [s["sample_id"] for s in samples]
    if not 2 <= len(paths) <= 512 or len(set(ids)) != len(paths) or len(set(paths)) != len(paths):
        raise ValueError("Need 2..512 distinct preview images")
    x = torch.stack([read_image(p, crop=bool(args.originals)) for p in paths])
    vae = KLReconstructor(str(args.vae)).eval().requires_grad_(False).model
    identity = state_fingerprint(vae)
    vae.to(args.device)
    def encode(image):
        return vae.encode(image.to(args.device) * 2 - 1).latent_dist.mean.cpu()
    def decode(latent):
        raw = vae.decode(latent.to(args.device)).sample.cpu()
        return quantize((raw.clamp(-1, 1) + 1) / 2).float() / 255
    z = torch.cat([encode(image) for image in x.split(1)])
    net = build_representation({"kind": "inception", "weights": str(args.weights)})
    lp = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
    ref = features(net, x)
    report = {"engineering_only": True, "ids": ids, "device": args.device, "vae_sha256": identity,
              "inception": net.identity, "protocol": "posterior mean, cross-image spatial vector replacement, uint8",
              "latent_shape": list(z.shape), "seeds": args.seeds, "fractions": args.fractions, "rows": []}
    clean = None
    for seed in args.seeds:
        replacements, ranks = make_replacements(z, seed)
        for p in args.fractions:
            if p == 0 and clean is not None:
                continue
            changed, count = corrupt(z, replacements, ranks, p)
            y = torch.cat([decode(v) for v in changed.split(1)])
            metrics = scores(x, ref, y, net, lp)
            if clean is None:
                clean = metrics
            row = {"seed": seed if p else None, "requested_fraction": p, "sites_per_image": count,
                   **metrics, "delta_fd": metrics["fd"] - clean["fd"],
                   "delta_lpips": metrics["lpips"] - clean["lpips"],
                   "delta_psnr_db": metrics["psnr_db"] - clean["psnr_db"]}
            report["rows"].append(row)
            print(row, flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--originals", type=Path, help="Random preview directory of ImageNet JPEGs")
    data.add_argument("--curated", type=Path, help="Curated preview directory with manifest.json")
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[217])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0., .001, .01, .05, .1, .2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.fractions != sorted(set(args.fractions)) or args.fractions[0] != 0
            or args.fractions[-1] > 1 or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Use distinct seeds and increasing fractions from zero to at most one")
    run(args)
