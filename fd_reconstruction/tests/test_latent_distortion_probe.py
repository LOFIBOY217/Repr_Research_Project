import importlib.util
import sys

import pytest
import torch


@pytest.fixture
def distortion(project, monkeypatch):
    for module in ("paired_fd_probe", "latent_distortion_probe"):
        spec = importlib.util.spec_from_file_location(module, project / "scripts" / f"{module}.py")
        script = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module, script)
        spec.loader.exec_module(script)
    return script


def test_whole_vectors_nested_and_reproducible(distortion):
    # Both the donor image and position can be recovered from a single channel.
    z = torch.arange(5 * 4 * 4 * 8).reshape(5, 4, 4, 8).float()
    replacement, ranks = distortion.make_replacements(z, 217)
    other, other_ranks = distortion.make_replacements(z, 217)
    assert torch.equal(replacement, other) and torch.equal(ranks, other_ranks)
    assert not torch.equal(ranks, distortion.make_replacements(z, 218)[1])
    assert torch.equal(replacement[:, 0].flatten().sort().values, z[:, 0].flatten().sort().values)
    assert torch.all(replacement[:, 0] // 128 != z[:, 0] // 128)
    assert torch.equal(replacement[:, 1:] - replacement[:, :-1], z[:, 1:] - z[:, :-1])
    previous = torch.zeros_like(ranks, dtype=torch.bool)
    for p in [0., .03, .10, .25, 1.]:
        mixed, count = distortion.corrupt(z, replacement, ranks, p)
        mask = (mixed != z).any(dim=1, keepdim=True)
        assert torch.all(mask.flatten(1).sum(1) == round(32 * p)) and count == round(32 * p)
        assert (previous <= mask).all()
        assert torch.equal(mixed, torch.where(mask, replacement, z))
        previous = mask


def test_reject_invalid_distortion_inputs(distortion):
    z = torch.empty(1, 4, 2, 2)
    with pytest.raises(ValueError, match="at least two"):
        distortion.make_replacements(z, 217)
    with pytest.raises(ValueError, match="fraction"):
        distortion.corrupt(z, z, z, -.01)
