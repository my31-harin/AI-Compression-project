"""TA-DVC v2 codec: frozen flow, gated residual coding, hyperprior entropy.

Frame types: the first frame of every GOP is intra (coded against a zero
reference), the rest are inter. All rates returned here are *estimated* bits from
the learned entropy model, not a bitstream size.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .entropy import LatentCodec
from .gate import ImportanceGate
from .modules import ConvBlock, warp
from .motion import FlowNet, MotionCoder


@dataclass
class CodecConfig:
    latent_channels: int = 64
    hidden_channels: int = 48
    latent_levels: int = 2
    flow: str = "learned"          # "raft" | "learned"
    flow_hidden: int = 48
    flow_iters: int = 8
    flow_downscale: int = 2
    mv_channels: int = 32
    use_gate: bool = True
    gate_rate: bool = True         # entropy scale multiplied by the gate
    use_refine: bool = True
    gop: int = 8
    entropy: str = "hyperprior"    # "hyperprior" = Laplace bin mass, "compressai" = GaussianConditional
    intra: str = "self"            # "self" = zero-reference P-frame path, "compressai" = frozen pretrained
    intra_quality: int = 3
    intra_model: str = "bmshj2018-hyperprior"


@dataclass
class CodecOutput:
    recon: Tensor
    flow: Tensor
    gate: Tensor | None
    bits_mv: Tensor
    bits_res: Tensor
    bits_total: Tensor
    is_intra: bool
    aux: Tensor | None = None


class TADVCCodec(nn.Module):
    def __init__(self, cfg: CodecConfig | None = None):
        super().__init__()
        self.cfg = cfg or CodecConfig()
        c = self.cfg
        self.flow_net = FlowNet(
            mode=c.flow,
            hidden_channels=c.flow_hidden,
            iters=c.flow_iters,
            downscale=c.flow_downscale,
        )
        self.motion_coder = MotionCoder(latent_channels=c.mv_channels, hidden_channels=c.mv_channels)
        self.residual = LatentCodec(
            in_channels=3,
            latent_channels=c.latent_channels,
            hidden_channels=c.hidden_channels,
            levels=c.latent_levels,
            entropy_kind=c.entropy,
        )
        self.intra_coder = None
        if c.intra == "compressai":
            from .intra import CompressAIIntra

            self.intra_coder = CompressAIIntra(quality=c.intra_quality, model=c.intra_model)
        elif c.intra != "self":
            raise ValueError(f"unknown intra mode {c.intra!r}; use 'self' or 'compressai'")
        self.gate = ImportanceGate() if c.use_gate else None
        self.refine = (
            nn.Sequential(ConvBlock(7, 24), ConvBlock(24, 16), nn.Conv2d(16, 3, 3, padding=1))
            if c.use_refine
            else None
        )

    def forward(
        self,
        frame: Tensor,
        reference: Tensor | None = None,
        qstep_res: float = 1.0,
        qstep_mv: float = 0.5,
        use_gate: bool | None = None,
    ) -> CodecOutput:
        use_gate = self.cfg.use_gate if use_gate is None else (use_gate and self.cfg.use_gate)
        self.motion_coder.last_aux = frame.new_zeros(())
        intra = reference is None
        if intra:
            reference = torch.zeros_like(frame)
        elif reference.shape != frame.shape:
            raise ValueError("reference and frame must share shape")

        gate = None
        if use_gate:
            # gate depends on the reference frame only, so it can also drive motion coding
            gate = self.gate(reference)

        if intra and self.intra_coder is not None:
            recon_i, bits_i = self.intra_coder(frame)
            return CodecOutput(
                recon=recon_i,
                flow=torch.zeros(frame.shape[0], 2, *frame.shape[-2:], device=frame.device, dtype=frame.dtype),
                gate=None,
                bits_mv=frame.new_zeros(()),
                bits_res=bits_i,
                bits_total=bits_i,
                is_intra=True,
                aux=frame.new_zeros(()),
            )

        if intra:
            zero_flow = torch.zeros(frame.shape[0], 2, *frame.shape[-2:], device=frame.device, dtype=frame.dtype)
            flow_hat, bits_mv = zero_flow, frame.new_zeros(())
            prediction = reference
        else:
            flow = self.flow_net(frame, reference)
            flow_hat, bits_mv = self.motion_coder(
                flow,
                qstep=qstep_mv,
                sigma_gate=gate if (gate is not None and self.cfg.gate_rate) else None,
                training=self.training,
            )
            prediction = warp(reference, flow_hat)

        residual = frame - prediction
        gate_full = None
        if gate is not None:
            gate_full = F.interpolate(gate, size=frame.shape[-2:], mode="bilinear", align_corners=False)
            res_in = residual * gate_full
        else:
            res_in = residual

        sigma_gate = gate if (gate is not None and self.cfg.gate_rate) else None
        res_hat, bits_res, aux = self.residual(res_in, qstep=qstep_res, sigma_gate=sigma_gate, training=self.training)

        if gate_full is not None:
            # same floor the entropy model applies, so the amplified noise cannot blow up
            res_hat = res_hat / gate_full.clamp_min(self.gate.floor if self.gate is not None else 0.05)

        recon = prediction + res_hat
        if self.refine is not None:
            gate_in = gate_full if gate_full is not None else torch.ones_like(prediction[:, :1])
            correction = torch.tanh(self.refine(torch.cat((prediction, res_hat, gate_in), dim=1))) * 0.5
            recon = recon + correction
        # Straight-through clamp: forward keeps the frame in [0,1], backward passes the
        # gradient even where the value saturated. A plain clamp kills the gradient for
        # every pixel outside the range, and at initialisation the synthesis output can be
        # uniformly negative — the codec then sits at "reconstruct the mean" forever
        # (observed: PSNR frozen at 5.83 dB for 400 iterations on a single frame).
        clamped = recon.clamp(0.0, 1.0)
        recon = recon + (clamped - recon).detach()

        return CodecOutput(
            recon=recon,
            flow=flow_hat,
            gate=gate,
            bits_mv=bits_mv,
            bits_res=bits_res,
            bits_total=bits_mv + bits_res,
            is_intra=intra,
            aux=aux + self.motion_coder.last_aux,
        )

    @torch.no_grad()
    def encode_sequence(
        self,
        frames: Tensor,
        qstep_res: float = 1.0,
        qstep_mv: float = 0.5,
        use_gate: bool | None = None,
        gop: int | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Encode ``[B,T,3,H,W]``; returns reconstructions and mean per-frame rates."""
        if frames.ndim != 5:
            raise ValueError("frames must be [B,T,3,H,W]")
        gop = gop or self.cfg.gop
        if gop < 1:
            raise ValueError("gop must be >= 1")
        self.eval()
        meter: dict[str, object] = {"bpp": 0.0, "mv_bpp": 0.0, "res_bpp": 0.0, "i_bpp": 0.0, "bpp_per_frame": []}
        recon_out: list[Tensor] = []
        reference = None
        frames_seen = 0
        intra_frames = 0
        inter_frames = 0
        pixels = 0
        for t in range(frames.shape[1]):
            frame = frames[:, t]
            if t % gop == 0:
                reference = None
            out = self.forward(
                frame,
                reference,
                qstep_res=qstep_res,
                qstep_mv=qstep_mv,
                use_gate=use_gate,
            )
            reference = out.recon
            recon_out.append(out.recon)
            n_pix = frame.shape[0] * frame.shape[2] * frame.shape[3]
            frame_bpp = float(out.bits_total) / n_pix
            meter["bpp_per_frame"].append(frame_bpp)  # type: ignore[union-attr]
            meter["bpp"] += frame_bpp
            if out.is_intra:
                meter["i_bpp"] += float(out.bits_total) / n_pix
                intra_frames += 1
            else:
                meter["mv_bpp"] += float(out.bits_mv) / n_pix
                meter["res_bpp"] += float(out.bits_res) / n_pix
                inter_frames += 1
            frames_seen += 1
            pixels += n_pix
        meter["bpp"] /= max(frames_seen, 1)
        meter["mv_bpp"] /= max(inter_frames, 1)      # inter frames only: intra has no motion
        meter["res_bpp"] /= max(inter_frames, 1)
        meter["i_bpp"] /= max(intra_frames, 1)
        return torch.stack(recon_out, dim=1), meter
