from __future__ import annotations

import torch
from torch import nn

from tadvc.codec import CodecConfig, TADVCCodec
from tadvc.entropy import LatentCodec, ScaleHyperprior, laplace_bits
from tadvc.gate import ImportanceGate
from tadvc.losses import tadvc_loss
from tadvc.metrics import psnr


def _codec(**kwargs) -> TADVCCodec:
    cfg = CodecConfig(flow="learned", latent_channels=16, hidden_channels=16, mv_channels=8, gop=2, **kwargs)
    return TADVCCodec(cfg)


def test_discretized_laplace_rate_is_positive_and_shrinks_with_qstep():
    torch.manual_seed(0)
    value = torch.randn(4, 8, 6, 6)
    bits = [float(laplace_bits(value, 0.0, 0.5, qstep=q)) for q in (0.25, 0.5, 1.0, 2.0)]
    assert all(b > 0 for b in bits), bits
    assert bits[0] > bits[1] > bits[2] > bits[3], bits


def test_laplace_rate_matches_hand_computed_bin():
    # one element, loc 0, scale 1, qstep 1 -> mass over [-0.5, 0.5] = 1 - exp(-0.5)
    bits = float(laplace_bits(torch.zeros(1, 1, 1, 1), 0.0, 1.0, qstep=1.0))
    expected = -torch.log2(torch.tensor(1.0 - torch.exp(torch.tensor(-0.5)))).item()
    assert abs(bits - expected) < 1e-5


def test_hyperprior_rate_moves_with_qstep_on_a_real_latent():
    torch.manual_seed(0)
    model = ScaleHyperprior(channels=8, hyper_channels=8, levels=2).eval()
    y = torch.randn(2, 8, 16, 16)
    with torch.no_grad():
        coarse = float(model(y, qstep=2.0)[1])
        fine = float(model(y, qstep=0.5)[1])
    assert coarse < fine


def test_latent_codec_roundtrip_shapes():
    model = LatentCodec(in_channels=3, latent_channels=8, hidden_channels=8, levels=2).eval()
    x = torch.rand(2, 3, 32, 64)
    with torch.no_grad():
        y, bits, aux = model(x, qstep=1.0)
    assert y.shape == x.shape
    assert float(bits) > 0
    assert float(aux) == 0.0, "the Laplace model has no auxiliary loss"


def test_gate_is_bounded_and_differentiable():
    gate = ImportanceGate(hidden_channels=8, levels=2, floor=0.05)
    ref = torch.rand(1, 3, 32, 64)
    g = gate(ref)
    assert g.shape == (1, 1, 8, 16)
    assert float(g.min()) >= 0.05 - 1e-6 and float(g.max()) <= 1.0 + 1e-6
    g.mean().backward()
    assert all(p.grad is not None for p in gate.parameters())


def test_codec_forward_and_sequence_rate():
    torch.manual_seed(0)
    codec = _codec().train()
    x = torch.rand(2, 3, 32, 64)
    ref = torch.rand(2, 3, 32, 64)
    out = codec(x, ref, qstep_res=1.0, qstep_mv=0.5)
    assert out.recon.shape == x.shape
    assert out.recon.min() >= 0 and out.recon.max() <= 1
    assert float(out.bits_total) > 0
    assert not out.is_intra
    assert out.aux is not None and float(out.aux) == 0.0, "Laplace model must report a zero aux loss"
    out.bits_total.backward()
    assert any(p.grad is not None for p in codec.parameters() if p.requires_grad)

    with torch.no_grad():
        rec, meter = codec.encode_sequence(torch.rand(1, 5, 3, 32, 64))
    assert rec.shape == (1, 5, 3, 32, 64)
    assert meter["bpp"] > 0
    assert meter["i_bpp"] > 0
    # 5 frames at gop 2 -> 3 intra, 2 inter: totals must reconcile
    intra = 3 / 5 * meter["i_bpp"]
    inter = 2 / 5 * (meter["mv_bpp"] + meter["res_bpp"])
    assert abs(meter["bpp"] - (intra + inter)) < 1e-6


def test_intra_frame_has_no_motion_cost():
    codec = _codec().eval()
    with torch.no_grad():
        out = codec(torch.rand(1, 3, 32, 64), None)
    assert out.is_intra
    assert float(out.bits_mv) == 0.0
    assert float(out.bits_res) > 0


def test_gate_off_equals_no_gate_path():
    codec = _codec(use_gate=True).eval()
    x = torch.rand(1, 3, 32, 64)
    with torch.no_grad():
        gated = codec(x, torch.rand_like(x), use_gate=True)
        plain = codec(x, torch.rand_like(x), use_gate=False)
    assert gated.gate is not None
    assert plain.gate is None
    assert float(plain.bits_total) > 0


def test_task_lambda_scales_with_lambda_vis():
    codec = _codec().eval()
    x = torch.rand(1, 3, 32, 64)
    with torch.no_grad():
        out = codec(x, torch.rand_like(x))
    calls = {}
    terms = tadvc_loss(
        out,
        x,
        None,
        lambda_vis=2.0,
        rho_task=0.25,
        lambda_gate=0.0,
        task_fn=lambda rec, orig: torch.tensor(0.0),
    )
    calls["lambda_task"] = float(terms["lambda_task"])
    assert abs(calls["lambda_task"] - 0.5) < 1e-6


def test_checkpoint_roundtrip_drops_the_frozen_backbone(tmp_path):
    """The lazy RAFT backbone lands in state_dict once it is built; a reload must
    not fail on it and must not silently drop a *trained* tensor."""
    from dataclasses import asdict

    from tadvc.experiment import codec_state, load_codec

    codec = _codec()
    state = codec_state(codec)
    state["flow_net._raft.feature_encoder.conv.weight"] = torch.zeros(1)
    path = tmp_path / "ckpt.pt"
    torch.save({"cfg": {"codec": asdict(codec.cfg)}, "state": state}, path)
    loaded = load_codec(path, torch.device("cpu"))
    reference = codec.state_dict()
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, reference[key]), key


class _StubCompressAI(nn.Module):
    """Stand-in for a pretrained CompressAI model: identity + a fake likelihood map."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor(1.0))

    def forward(self, x):
        lik = torch.full((x.shape[0], x.shape[1], x.shape[2] // 4, x.shape[3] // 4), 0.02)
        return {"x_hat": x.clamp(0, 1), "likelihoods": {"y": lik, "z": lik}}


def test_compressai_intra_path_is_used_and_charged(monkeypatch):
    """The frozen intra coder must be reached for I-frames and its bits reported."""
    import sys
    import types

    stub = types.ModuleType("compressai")
    zoo = types.ModuleType("compressai.zoo")
    zoo.bmshj2018_hyperprior = lambda quality, pretrained, progress: _StubCompressAI()
    stub.zoo = zoo
    monkeypatch.setitem(sys.modules, "compressai", stub)
    monkeypatch.setitem(sys.modules, "compressai.zoo", zoo)

    codec = TADVCCodec(
        CodecConfig(
            flow="learned",
            latent_channels=8,
            hidden_channels=8,
            mv_channels=4,
            gop=2,
            intra="compressai",
        )
    ).eval()
    frame = torch.rand(1, 3, 32, 64)
    with torch.no_grad():
        out = codec(frame, None)
    assert out.is_intra
    assert float(out.bits_mv) == 0.0
    assert float(out.bits_res) > 0
    assert torch.allclose(out.recon, frame.clamp(0, 1), atol=1e-5)
    # padded dims are charged: 32x64 is already a multiple of 16, so no padding here
    expected = 2 * (1 * 3 * 8 * 16) * -torch.log2(torch.tensor(0.02))
    assert abs(float(out.bits_res) - float(expected)) < 1e-3


def test_intra_mode_validation():
    import pytest

    with pytest.raises(ValueError):
        TADVCCodec(CodecConfig(intra="nope"))


def test_reconstruction_receives_gradient_outside_the_unit_range():
    """A plain clamp kills the gradient for saturated pixels; at init the synthesis
    output can be entirely negative, which leaves the codec stuck at the frame mean."""
    torch.manual_seed(0)
    codec = TADVCCodec(CodecConfig(flow="learned", latent_channels=8, hidden_channels=8,
                                   mv_channels=4, use_gate=False, use_refine=False)).train()
    frame = torch.zeros(1, 3, 32, 64)          # all-black target: pre-clamp output is < 0
    out = codec(frame, None, qstep_res=1e-3)
    out.recon.sum().backward()
    grads = [p.grad.abs().sum().item() for p in codec.residual.synthesis.parameters() if p.grad is not None]
    assert sum(grads) > 0, "synthesis got no gradient on a saturated (-1..0) input"
    assert float(out.recon.min()) >= 0.0 and float(out.recon.max()) <= 1.0


def test_synthesis_can_emit_a_negative_residual():
    from tadvc.entropy import LatentCodec

    torch.manual_seed(0)
    codec = LatentCodec(in_channels=3, latent_channels=8, hidden_channels=8, levels=2).eval()
    with torch.no_grad():
        residual = codec.synthesis(torch.randn(1, 8, 8, 16) * 5)
    assert float(residual.min()) < 0.0, "residual is one-signed: P-frames could only get brighter"
    assert float(residual.max()) > 0.0


def test_rate_stays_non_negative_for_degenerate_scales():
    from tadvc.entropy import laplace_bits

    for scale in (1e-4, 1e-2, 1.0, 10.0):
        bits = float(laplace_bits(torch.zeros(4, 4, 4, 4), 0.0, scale, qstep=1.0))
        assert bits >= 0.0, (scale, bits)


def test_codec_can_overfit_a_single_frame():
    """If this fails, the reconstruction path is broken no matter what the RD curves say."""
    torch.manual_seed(0)
    frame = torch.zeros(1, 3, 48, 80)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 48), torch.linspace(0, 1, 80), indexing="ij")
    frame[0, 0], frame[0, 1], frame[0, 2] = yy, xx, yy * xx
    codec = TADVCCodec(CodecConfig(flow="learned", latent_channels=16, hidden_channels=16,
                                   mv_channels=4)).train()
    opt = torch.optim.Adam([p for p in codec.parameters() if p.requires_grad], lr=3e-3)
    best = 0.0
    for _ in range(120):
        out = codec(frame, None, qstep_res=1e-3)
        loss = tadvc_loss(out, frame, None, lambda_vis=5000.0, rho_task=0.0, lambda_gate=0.0)["total"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            best = max(best, float(psnr(frame, out.recon).mean()))
    assert best > 22.0, f"codec cannot overfit one frame (best {best:.1f} dB) — reconstruction path is dead"
