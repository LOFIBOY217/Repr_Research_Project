import importlib.util
import sys

import pytest
import torch


@pytest.fixture
def probe(project, monkeypatch):
    for name in ("paired_fd_probe", "vqgan_distortion_probe"):
        spec = importlib.util.spec_from_file_location(name, project / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return module


def test_independent_code_replacements_and_shared_masks(probe):
    codes = torch.zeros((128, 16, 16), dtype=torch.long)
    plan = probe.replacement_plan(codes, 217)
    assert all(torch.equal(a, b) for a, b in zip(plan, probe.replacement_plan(codes, 217)))
    assert not torch.equal(plan[0], probe.replacement_plan(codes, 218)[0])
    assert torch.equal(probe.corrupt(codes, plan, 0), codes)
    assert torch.equal(probe.corrupt(codes, plan, 1), plan[1])
    assert 0 <= plan[1].min() and plan[1].max() < probe.VOCAB
    prev = codes
    for p in (.01, .05, .10, .20):
        y = probe.corrupt(codes, plan, p)
        assert torch.equal(y[prev != codes], prev[prev != codes])
        counts = (y != codes).flatten(1).sum(1)
        assert counts.unique().numel() > 1
        assert abs(float(counts.float().mean()) / 256 - p) < .01
        prev = y


def test_token_collisions_and_invalid_inputs(probe):
    codes = torch.tensor([[[3, 7], [9, 13]]])
    plan = torch.tensor([[[.05, .02], [.3, .7]]]), torch.tensor([[[3, 8], [10, 11]]])
    assert probe.corrupt(codes, plan, .2).tolist() == [[[3, 8], [9, 13]]]
    with pytest.raises(ValueError):
        probe.corrupt(codes, plan, -.1)
    with pytest.raises(ValueError):
        probe.replacement_plan(codes.float(), 217)
    with pytest.raises(ValueError):
        probe.replacement_plan(codes + probe.VOCAB, 217)


def test_codebook_layout_matches_original_quantizer(probe):
    quant = pytest.importorskip("taming.modules.vqvae.quantize")
    model = probe.DiscreteVQGAN.__new__(probe.DiscreteVQGAN)
    torch.nn.Module.__init__(model)
    model.quantize = quant.VectorQuantizer(17, 4, beta=.25)
    x = torch.randn(2, 4, 3, 5)
    direct, _, info = model.quantize(x)
    codes = info[2].reshape(2, 3, 5)
    torch.testing.assert_close(model.lookup(codes), direct, atol=2e-6, rtol=1e-5)
