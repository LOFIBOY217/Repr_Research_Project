"""Local discrete reconstruction analogue of Rethinking FID, section 6.2.

Requires taming-transformers==0.0.1 (only its torch modules), LPIPS and the
project's frozen Inception. No optimizer, training, or checkpoint selection.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

from PIL import Image
import torch
from torch import nn

from paired_fd_probe import features, feature_costs, read_image
from recon_fd.evaluation.runner import psnr_per_image, quantize
from recon_fd.provenance import write_json
from recon_fd.representations import build_representation


CHECKPOINT_SHA256 = "845a68805098cb666420d5db93df53f3a3b6dd443e6dd85c05759c5b998cd663"
VOCAB = 16384


class _CallbackKey:
    """Non-executable placeholder for a Lightning callback dictionary key."""


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class DiscreteVQGAN(nn.Module):
    """Inference subset of CompVis VQModel, ImageNet f16, 16,384 codes."""
    def __init__(self, checkpoint, device):
        super().__init__()
        from taming.modules.diffusionmodules.model import Decoder, Encoder
        from taming.modules.vqvae.quantize import VectorQuantizer

        if sha256(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("Expected the documented ImageNet f16 checkpoint")
        cfg = dict(ch=128, out_ch=3, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2,
                   attn_resolutions=(16,), in_channels=3, resolution=256,
                   z_channels=256, double_z=False, dropout=0.)
        self.encoder, self.decoder = Encoder(**cfg), Decoder(**cfg)
        self.quant_conv = nn.Conv2d(256, 256, 1)
        self.post_quant_conv = nn.Conv2d(256, 256, 1)
        self.quantize = VectorQuantizer(VOCAB, 256, beta=.25)
        callback = (_CallbackKey, "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint")
        with torch.serialization.safe_globals([callback]):
            state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        self.load_state_dict({k: v for k, v in state.items() if not k.startswith("loss.")}, strict=True)
        del state
        # Run the exact nearest-code lookup on CPU, even for MPS convolutions.
        self.device = device
        for module in (self.encoder, self.decoder, self.quant_conv, self.post_quant_conv):
            module.to(device)
        self.eval().requires_grad_(False)

    def encode(self, x):
        pre = self.quant_conv(self.encoder(x.to(self.device) * 2 - 1)).cpu()
        if not torch.isfinite(pre).all() or pre.shape[1:] != (256, 16, 16):
            raise RuntimeError("Unexpected encoder output")
        direct, _, info = self.quantize(pre)
        codes = info[2].reshape(len(x), 16, 16)
        torch.testing.assert_close(self.lookup(codes), direct, atol=2e-6, rtol=1e-5)
        return codes

    def lookup(self, codes):
        return self.quantize.embedding(codes).permute(0, 3, 1, 2).contiguous()

    def decode(self, codes):
        emb = self.lookup(codes).to(self.device)
        y = self.decoder(self.post_quant_conv(emb)).cpu()
        if not torch.isfinite(y).all() or y.shape[1:] != (3, 256, 256):
            raise RuntimeError("Unexpected decoder output")
        return quantize((y.clamp(-1, 1) + 1) / 2)


def replacement_plan(codes, seed):
    """Use one uniform draw and one random token per site for all p in a trial."""
    if codes.ndim != 3 or codes.dtype != torch.long or codes.min() < 0 or codes.max() >= VOCAB:
        raise ValueError("Expected integer VQGAN code grids")
    rng = torch.Generator().manual_seed(seed)
    return torch.rand(codes.shape, generator=rng), torch.randint(VOCAB, codes.shape, generator=rng)


def corrupt(codes, plan, probability):
    threshold, donor = plan
    if not 0 <= probability <= 1 or threshold.shape != codes.shape or donor.shape != codes.shape:
        raise ValueError("Invalid probability or grid shape")
    # Independent Bernoulli draws. A uniform token can coincide with the original.
    return torch.where(threshold < probability, donor, codes)


def load_images(args):
    if args.curated:
        items = json.loads((args.curated / "manifest.json").read_text())["samples"]
        paths = [args.curated / i["synset"] / "original" / f"{i['index']:02d}.png" for i in items]
        ids = [i["sample_id"] for i in items]
    else:
        items = json.loads((args.coco / "samples.json").read_text())
        ids = [i["file"] for i in items]
        paths = [args.coco / name for name in ids]
    if not 2 <= len(ids) <= 512 or len(set(ids)) != len(ids) or len(set(paths)) != len(paths):
        raise ValueError("Need 2..512 unique images")
    hashes = [sha256(p) for p in paths]
    if len(set(hashes)) != len(hashes) or (args.coco and hashes != [i["sha256"] for i in items]):
        raise ValueError("Duplicate or mismatched image content")
    return torch.stack([read_image(p, crop=bool(args.coco)) for p in paths]), ids, hashes


def export_preview(folder, images):
    folder.mkdir(parents=True, exist_ok=True)
    for i, tensor in enumerate(images[:6]):
        Image.fromarray(tensor.permute(1, 2, 0).numpy()).save(folder / f"{i:02d}.png")


@torch.inference_mode()
def run(args):
    import lpips
    torch.set_num_threads(4)
    x, ids, hashes = load_images(args)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new directory for each run")
    model = DiscreteVQGAN(args.checkpoint, args.device)
    print("VQGAN loaded. Encoding", len(ids), "images", flush=True)
    codes = torch.cat([model.encode(v) for v in x.split(1)])
    del model.encoder, model.quant_conv
    if args.device == "mps":
        torch.mps.empty_cache()
    print("Token grid", list(codes.shape), "distinct codes", codes.unique().numel(), flush=True)
    net = build_representation({"kind": "inception", "weights": str(args.weights)})
    perceptual = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
    ref = features(net, x)
    report = {
        "engineering_only": True, "complete": False, "device": args.device,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                          text=True).strip(),
        "script_sha256": sha256(Path(__file__)), "ids": ids, "image_sha256": hashes,
        "taming_version": version("taming-transformers"), "checkpoint_sha256": CHECKPOINT_SHA256,
        "inception": net.identity, "token_shape": list(codes.shape), "vocabulary": VOCAB,
        "distinct_original_codes": codes.unique().numel(), "seeds": args.seeds, "probabilities": args.p,
        "protocol": "f16, 256px, independent uniform code replacement, nested masks, uint8, matched references",
        "rows": []}
    export_preview(args.output / "original", quantize(x))
    base = None
    for seed in args.seeds:
        plan = replacement_plan(codes, seed)
        for p in args.p:
            if p == 0 and base is not None:
                continue
            modified = corrupt(codes, plan, p)
            changed = (modified != codes).flatten(1).sum(1)
            # Leave unchanged examples bit-identical even for sparse masks.
            if base is None:
                pixels = torch.cat([model.decode(v) for v in modified.split(1)])
                clean_pixels = pixels
            else:
                pixels = clean_pixels.clone()
                for i in torch.where(changed > 0)[0].tolist():
                    pixels[i:i+1] = model.decode(modified[i:i+1])
            y = pixels.float() / 255
            f = features(net, y)
            fd = float(feature_costs(ref, f)["fd"])
            lp = torch.cat([perceptual(a * 2 - 1, b * 2 - 1).flatten()
                            for a, b in zip(x.split(4), y.split(4))])
            psnr = psnr_per_image(x, y)
            row = {"seed": seed if p else None, "p": p, "changed_fraction": float((modified != codes).float().mean()),
                   "changed_counts": changed.tolist(), "fid": fd, "lpips": float(lp.mean()),
                   "psnr_db": float(psnr.mean()), "per_image_lpips": lp.tolist(), "per_image_psnr": psnr.tolist()}
            if base is None:
                base = row
            for k in ("fid", "lpips", "psnr_db"):
                row["delta_" + k] = row[k] - base[k]
            if seed == args.seeds[0]:
                export_preview(args.output / f"p{p:g}", pixels)
            report["rows"].append(row)
            write_json(args.output / "metrics.json", report)
            print(f"seed={seed} p={p:g} FID={fd:.4f} LPIPS={row['lpips']:.5f} PSNR={row['psnr_db']:.2f}", flush=True)
    report["complete"] = True
    write_json(args.output / "metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--coco", type=Path, help="COCO sample with samples.json")
    data.add_argument("--curated", type=Path, help="ImageNet preview with manifest.json")
    for name in ("checkpoint", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[217, 218, 219])
    parser.add_argument("--p", type=float, nargs="+", default=[0., .01, .05, .1, .2])
    args = parser.parse_args()
    if (len(args.p) < 2 or args.p[0] != 0 or args.p != sorted(set(args.p))
            or not all(0 <= v <= 1 for v in args.p) or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Use unique seeds and increasing probabilities starting at zero")
    run(args)
