"""
utils/efficiency.py
Efficiency metrics for EgoAdapt — GMACs, trainable parameters and energy (J).

This module implements the three-factor energy model described in the paper's
supplementary "Details on Efficiency Metrics" (§ Energy Consumption):

  (1) Compute energy   — number of MAC operations × per-MAC energy.
  (2) Memory  energy   — bytes of intermediate activations (read + write) ×
                         per-byte access energy.
  (3) Sensor  energy   — per-modality sensor active-duration × sensor power.

GMACs are obtained from PyTorch's *native* FLOP counter
(``torch.utils.flop_counter.FlopCounterMode``), exactly matching the paper:
    "We use the native PyTorch FLOP counter to get the total FLOP count in the
     forward pass. We convert this to GMACs (≈ 2 FLOPs = 1 MAC)."

Because the dispatch-based FLOP counter does not decompose the fused ``aten::lstm``
kernel, MACs for ``nn.LSTM`` / ``nn.GRU`` layers are added analytically so the
policy network's recurrent compute is not undercounted.

Energy constants default to widely-cited 45 nm silicon figures
(Horowitz, ISSCC 2014; Sze et al., Proc. IEEE 2017) and representative AR/VR
sensor power envelopes. They are *estimates* — absolute Joules depend on the
target hardware. Override them through :class:`EnergyConfig`. The relative
ordering between models (the quantity the paper actually compares) is robust to
the exact constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

try:
    from torch.utils.flop_counter import FlopCounterMode
    _HAVE_FLOP_COUNTER = True
except Exception:  # pragma: no cover - very old torch
    _HAVE_FLOP_COUNTER = False


# ──────────────────────────────────────────────────────────────────────────────
# Energy configuration
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class EnergyConfig:
    """Hardware energy constants for the three-factor energy model.

    Defaults are 45 nm fp32 figures and representative wearable-sensor powers.
    All values are configurable; only relative comparisons should be treated as
    reliable across hardware.

    The model is calibrated so that compute + memory together cost ≈ 40 pJ per
    MAC — i.e. memory traffic (operand and activation fetches), not the multiply
    itself, dominates, as is standard for DNN accelerators (Sze et al., 2017).
    This reproduces the energy ∝ GMACs relationship observed across the paper's
    main tables (e.g. AdaMML 10.7 GMACs → 0.913 J vs EgoAdapt 0.07 GMACs →
    0.003 J on EasyCom ASL).
    """

    # (1) Compute: energy per multiply-accumulate. 45 nm fp32 ≈ 3.7 pJ (mult) +
    #     0.9 pJ (add) = 4.6 pJ  (Horowitz, ISSCC 2014).
    e_mac_j: float = 4.6e-12

    # (2) Memory: energy per byte of data traffic. A 32-bit (4-byte) SRAM access
    #     is ≈ 5 pJ; counting write + read ≈ 2.5 pJ/byte.
    e_mem_byte_j: float = 2.5e-12

    #     Operand bytes moved per MAC (≈ 3 fp32 operands: two reads + one write,
    #     before reuse). With e_mem_byte_j this contributes ≈ 30 pJ/MAC, the
    #     dominant memory term that makes energy track compute.
    bytes_per_mac: float = 12.0

    # (3) Sensors: operating power per modality while active (Watts). A small,
    #     additive correction relative to compute/memory. Camera is the most
    #     expensive; IMU/behaviour is cheap. Override for your device.
    sensor_power_w: Dict[str, float] = field(
        default_factory=lambda: {"vision": 0.010, "audio": 0.002, "behavior": 0.0005}
    )

    # Lower bound on sensor active-duration per inference window (paper: "we
    # ensure that the sensors capture a minimum of 1 second's worth of samples").
    # Default 0 charges only the actual window (T / fps); set to 1.0 to apply the
    # paper's measurement floor.
    sensor_min_seconds: float = 0.0


MODALITY_ORDER: List[str] = ["vision", "audio", "behavior"]


# ──────────────────────────────────────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────────────────────────────────────
def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Total number of (optionally trainable) parameters in ``model``."""
    return sum(
        p.numel()
        for p in model.parameters()
        if (p.requires_grad or not trainable_only)
    )


# ──────────────────────────────────────────────────────────────────────────────
# MAC counting
# ──────────────────────────────────────────────────────────────────────────────
def _rnn_macs(model: nn.Module, batch: int, seq_len: int) -> int:
    """Analytic MACs for nn.LSTM / nn.GRU layers (missed by FlopCounterMode).

    Per layer, per direction, per timestep:
        n_gates × (input_size × hidden + hidden × hidden) MACs
    (LSTM: 4 gates, GRU: 3 gates). Biases are negligible adds, ignored.
    """
    total = 0
    for m in model.modules():
        if isinstance(m, nn.LSTM):
            n_gates = 4
        elif isinstance(m, nn.GRU):
            n_gates = 3
        else:
            continue
        directions = 2 if m.bidirectional else 1
        for layer in range(m.num_layers):
            in_size = m.input_size if layer == 0 else m.hidden_size * directions
            per_step = n_gates * (in_size * m.hidden_size + m.hidden_size * m.hidden_size)
            total += batch * seq_len * directions * per_step
    return total


def count_macs(
    module: nn.Module,
    *inputs,
    seq_len: Optional[int] = None,
    **kwargs,
) -> int:
    """Count MACs of one ``module(*inputs, **kwargs)`` forward pass.

    Uses the native PyTorch FLOP counter (MACs = FLOPs // 2) and supplements it
    with analytic RNN MACs. ``seq_len`` (sequence length seen by recurrent
    layers) defaults to the time dimension of the first 3-D+ input.
    """
    if not _HAVE_FLOP_COUNTER:
        return 0

    was_training = module.training
    module.eval()

    flop_counter = FlopCounterMode(display=False)
    with torch.no_grad(), flop_counter:
        module(*inputs, **kwargs)
    flops = flop_counter.get_total_flops()

    if was_training:
        module.train()

    macs = flops // 2

    # Infer batch / seq_len for the RNN supplement from the first tensor input.
    batch, inferred_T = 1, 1
    for x in inputs:
        if torch.is_tensor(x) and x.dim() >= 2:
            batch = x.shape[0]
            inferred_T = x.shape[1] if x.dim() >= 3 else 1
            break
    macs += _rnn_macs(module, batch, seq_len if seq_len is not None else inferred_T)
    return macs


# ──────────────────────────────────────────────────────────────────────────────
# Activation memory (intermediate activations read/written during forward)
# ──────────────────────────────────────────────────────────────────────────────
def adafuse_gated_mac_share(vis_enc: nn.Module, x: torch.Tensor, ctrl) -> float:
    """Fraction of the vision encoder's MACs that AdaFuse's channel policy can elide.

    AdaFuse decides, per output channel and per frame, between recomputing (``keep``)
    and taking the previous frame's value (``reuse``). Only the convolution that
    *produces the gated tensor* can be skipped for a reused channel — everything
    upstream feeds all output channels and still has to run. For ``FasterNetBlock``
    (``PConv -> pw_exp(C->4C) -> BN -> ReLU -> pw_prj(4C->C) -> +x``) that is
    ``pw_prj`` at ``point="residual"`` and ``pw_exp`` at ``point="expanded"``.

    This measures the share instead of assuming it, because it depends on which blocks
    are gated (``adafuse_blocks``), on the fusion point, and on the input resolution —
    hardcoding a constant would silently go wrong the moment any of those changed.

    Returned share × (1 - keep_ratio) is the encoder-level saving. As with modality
    gating elsewhere in this file, the forward pass is dense and the saving is
    analytic: AdaFuse reports theoretical FLOPs for the same reason (sparse channel
    kernels are slower than dense ones on current hardware).
    """
    if ctrl is None or not getattr(ctrl, "_gated_blocks", None):
        return 0.0

    targets = {}
    for blk in ctrl._gated_blocks:
        conv = blk.pw_exp if ctrl.point == "expanded" else blk.pw_prj
        targets[conv] = None

    gated_macs = 0

    def _hook(mod, _inp, out):
        nonlocal gated_macs
        # 1x1 conv: MACs = C_out * C_in * H_out * W_out  (per sample in the batch)
        h, w = out.shape[-2], out.shape[-1]
        gated_macs += mod.out_channels * mod.in_channels * h * w * out.shape[0]

    handles = [c.register_forward_hook(_hook) for c in targets]
    was_training = vis_enc.training
    vis_enc.eval()
    try:
        with torch.no_grad():
            vis_enc(x)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            vis_enc.train()

    total = count_macs(vis_enc, x)
    return float(gated_macs) / float(total) if total else 0.0


def measure_activation_bytes(module: nn.Module, *inputs, **kwargs) -> int:
    """Sum of output-tensor bytes of every leaf submodule during one forward.

    A portable proxy for "storing intermediate activations and model outputs"
    (the paper's memory term). Counts each leaf module's output once; the
    energy model accounts for read+write via ``e_mem_byte_j``.
    """
    total = 0

    def _hook(_m, _inp, out):
        nonlocal total
        for t in _flatten_tensors(out):
            total += t.numel() * t.element_size()

    handles = []
    for m in module.modules():
        if len(list(m.children())) == 0:  # leaf module only
            handles.append(m.register_forward_hook(_hook))

    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            module(*inputs, **kwargs)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            module.train()
    return total


def _flatten_tensors(obj) -> List[torch.Tensor]:
    if torch.is_tensor(obj):
        return [obj]
    if isinstance(obj, (list, tuple)):
        out: List[torch.Tensor] = []
        for o in obj:
            out.extend(_flatten_tensors(o))
        return out
    if isinstance(obj, dict):
        out = []
        for o in obj.values():
            out.extend(_flatten_tensors(o))
        return out
    return []


# ──────────────────────────────────────────────────────────────────────────────
# Energy model
# ──────────────────────────────────────────────────────────────────────────────
def compute_energy(
    macs: int,
    activation_bytes: int,
    sensor_seconds: Dict[str, float],
    cfg: Optional[EnergyConfig] = None,
) -> Dict[str, float]:
    """Three-factor energy estimate (Joules) for a single inference.

    Args:
        macs:             total multiply-accumulate operations.
        activation_bytes: bytes of intermediate activations (read+write).
        sensor_seconds:   {modality: active seconds} for this inference.
        cfg:              hardware constants (defaults: 45 nm fp32).

    Returns dict with compute_j / memory_j / sensor_j / total_j.
    """
    cfg = cfg or EnergyConfig()
    compute_j = macs * cfg.e_mac_j
    # Memory = per-MAC operand traffic (dominant) + measured intermediate
    # activations, both at e_mem_byte_j.
    memory_j = (macs * cfg.bytes_per_mac + activation_bytes) * cfg.e_mem_byte_j
    sensor_j = sum(
        cfg.sensor_power_w.get(mod, 0.0) * secs
        for mod, secs in sensor_seconds.items()
    )
    return {
        "compute_j": compute_j,
        "memory_j": memory_j,
        "sensor_j": sensor_j,
        "total_j": compute_j + memory_j + sensor_j,
    }


# ──────────────────────────────────────────────────────────────────────────────
# End-to-end EgoAdapt efficiency report (policy-aware)
# ──────────────────────────────────────────────────────────────────────────────
def _as_util_dict(util: Union[Sequence[float], Dict[str, float], None]) -> Dict[str, float]:
    """Normalise a modality-utilisation spec to {vision, audio, behavior}."""
    if util is None:
        return {m: 1.0 for m in MODALITY_ORDER}
    if isinstance(util, dict):
        return {m: float(util.get(m, 1.0)) for m in MODALITY_ORDER}
    vals = list(util)
    return {m: float(vals[i]) if i < len(vals) else 1.0 for i, m in enumerate(MODALITY_ORDER)}


@torch.no_grad()
def measure_efficiency(
    phi: nn.Module,
    pi: nn.Module,
    task: str,
    example_batch: Dict[str, torch.Tensor],
    device: str = "cpu",
    utilisation: Union[Sequence[float], Dict[str, float], None] = None,
    frame_util: float = 1.0,
    energy_cfg: Optional[EnergyConfig] = None,
    fps: float = 20.0,
    recognizer: Optional[nn.Module] = None,
    adafuse_ctrl: Optional[nn.Module] = None,
    channel_util: float = 1.0,
) -> Dict[str, float]:
    """Measure GMACs / params / energy for one EgoAdapt task, policy-aware.

    Two policy regimes:
      * ASL / BA gate *modalities* — a dropped modality runs neither its encoder
        (compute) nor its sensor (sensor energy). ``utilisation`` (the mean
        keep-fraction per modality, e.g. the ``util_*`` values produced by
        ``evaluate.py``) scales those terms.
      * AR gates *frames* (TeMPLe keyframe selection) — every modality is on, but
        only a ``frame_util`` fraction of the T frames are encoded. The encoder
        compute/memory is therefore scaled by ``frame_util`` (sensors stay on for
        the full window, since selection happens after capture).

    Pass ``utilisation=None`` (all modalities on) and ``frame_util=1.0`` to get the
    "w/o TeMPLe" upper bound.

    Args:
        phi:           CrossModalStudentPhi student network.
        pi:            policy network (PolicyNetAR or PolicyNetASL_BA).
        task:          "ar" | "asl" | "ba".
        example_batch: a batch from the task loader (uses I_seq/A_seq/B_seq).
        utilisation:   per-modality keep fraction [vision, audio, behavior].
        frame_util:    AR keyframe keep-fraction (fraction of frames encoded).
        fps:           sensor sample rate (frames per second) for sensor duration.
        adafuse_ctrl:  AdaFuseController attached to phi.vision_enc, or None. Its
                       parameters are added to the reported params, and it identifies
                       which convolutions ``channel_util`` may scale.
        channel_util:  ASL/BA only — AdaFuse's mean channel keep-ratio
                       (``util_channels`` from evaluate.py). 1.0 = every channel
                       recomputed every frame, i.e. no channel-level saving.

    Returns dict: gmacs, params_M, energy_j (+ per-component breakdown).
    """
    cfg = energy_cfg or EnergyConfig()
    util = _as_util_dict(utilisation)
    # AR scales the encoded-frame count; ASL/BA process every frame.
    eff_frame_util = float(frame_util) if task == "ar" else 1.0

    phi = phi.to(device).eval()
    pi = pi.to(device).eval()

    # ── Build single-frame and sequence example inputs ───────────────────────
    I_seq = example_batch["I_seq"].to(device)
    A_seq = example_batch["A_seq"].to(device)
    B_seq = example_batch["B_seq"].to(device)
    Bsz, T = I_seq.shape[:2]

    I0, A0, B0 = I_seq[:, 0], A_seq[:, 0], B_seq[:, 0]

    # ── Per-encoder MACs (phi), measured independently so utilisation can scale
    #    each modality's encoder cost ─────────────────────────────────────────
    # Pick the vision encoder φ actually runs for this input: feature-based
    # (VisionFeatEncoder) for pre-extracted 3-D (B,1,D) inputs, else the raw-pixel
    # encoder for 4-D (B,3,H,W) frames — mirroring CrossModalStudentPhi.forward.
    vis_enc = (phi.vision_feat_enc
               if (I0.dim() == 3 and getattr(phi, "vision_feat_enc", None) is not None)
               else phi.vision_enc)
    # Audio: the same dispatch φ.forward uses — a pooled AuditorySlowFast embedding
    # goes to the MLP encoder, a waveform strip to the Conv1d stack. Counting the
    # wrong one misreports the audio column (they differ by ~an order of magnitude).
    aud_enc = (phi.audio_feat_enc
               if (getattr(phi, "audio_feat_enc", None) is not None
                   and A0.shape[-1] == phi.audio_feat_dim)
               else phi.audio_enc)

    # AR has no behavior modality when ar_use_behavior is off: the fusion head takes
    # 2 tokens, and behavior_enc is never called. Measure the fusion in exactly that
    # configuration, otherwise the MAC count bills a token the model does not use.
    ar_no_behavior = (task == "ar" and not bool(getattr(phi, "ar_use_behavior", True)))

    z_v = vis_enc(I0)
    z_a = aud_enc(A0)
    z_b = phi.behavior_enc(B0)

    mac_v = count_macs(vis_enc, I0)
    # AdaFuse (ASL/BA): a reused channel's producing convolution is not executed. Only
    # that convolution's share of the encoder is scalable — see adafuse_gated_mac_share.
    # AR is excluded because model.ab_temporal gates the ASL/BA path only.
    adafuse_share = 0.0
    if task != "ar" and adafuse_ctrl is not None and channel_util < 1.0:
        adafuse_share = adafuse_gated_mac_share(vis_enc, I0, adafuse_ctrl)
        mac_v = int(mac_v * (1.0 - adafuse_share * (1.0 - float(channel_util))))
    mac_a = count_macs(aud_enc, A0)
    mac_b = 0 if ar_no_behavior else count_macs(phi.behavior_enc, B0)
    mac_fuse = (count_macs(phi.fusion, z_v, z_a) if ar_no_behavior
                else count_macs(phi.fusion, z_v, z_a, z_b))

    # ── Policy network MACs over the full T-length sequence ──────────────────
    mac_recog = 0
    act_recog = 0
    if task == "ar":
        # AR policy is audio-driven (audio previewing): it consumes the per-frame
        # audio feature z_a, not the fused z_phi.
        # Audio previewing: the policy consumes only z_a, so build it with the audio
        # encoder alone. (The old per-frame phi(...) loop also ran the visual encoder
        # T times purely to reach z_a — pointless here, and with TSM a per-frame loop
        # produces different features than the batched call the model actually uses.)
        z_audio = aud_enc(
            A_seq.reshape(Bsz * T, *A_seq.shape[2:])
        ).reshape(Bsz, T, -1)
        mac_pi = count_macs(pi, z_audio, seq_len=T)
        act_pi = measure_activation_bytes(pi, z_audio)
        # Temporal recognizer: one forward over the T-token joint sequence (it reasons
        # over all T positions; masked frames stay in the tensor, so its cost does not
        # scale with frame_util). Included so the AR GMACs/Params reflect the head.
        if recognizer is not None:
            z_v_seq_ar = vis_enc(
                I_seq.reshape(Bsz * T, *I_seq.shape[2:]), n_segment=T
            ) if vis_enc is phi.vision_enc else vis_enc(
                I_seq.reshape(Bsz * T, *I_seq.shape[2:]))
            z_ar_seq   = torch.cat(
                [z_v_seq_ar, z_audio.reshape(Bsz * T, -1)], dim=-1
            ).reshape(Bsz, T, -1)                                          # (B, T, 2d)
            mask_full  = torch.ones(z_ar_seq.shape[0], T, device=device)
            mac_recog  = count_macs(recognizer, z_ar_seq, mask_full, seq_len=T)
            act_recog  = measure_activation_bytes(recognizer, z_ar_seq, mask_full)
    else:
        outs = [phi(I_seq[:, t], A_seq[:, t], B_seq[:, t]) for t in range(T)]
        z_v_seq = torch.stack([o["z_v"] for o in outs], dim=1)
        z_a_seq = torch.stack([o["z_a"] for o in outs], dim=1)
        z_b_seq = torch.stack([o["z_b"] for o in outs], dim=1)
        mac_pi = count_macs(pi, z_v_seq, z_a_seq, z_b_seq, seq_len=T, task=task)
        act_pi = measure_activation_bytes(pi, z_v_seq, z_a_seq, z_b_seq, task=task)

    # ── Per-modality effective frame counts over the sequence ────────────────
    # AR (audio-driven keyframe selection): audio previews EVERY frame, but the
    # visual encoder + fusion run only on the selected keyframes, and AR has no
    # behavior modality. ASL/BA: every frame, each modality scaled by its util.
    if task == "ar":
        frames_v, frames_a, frames_b, frames_fuse = (
            T * eff_frame_util, float(T), 0.0, T * eff_frame_util
        )
    else:
        frames_v, frames_a, frames_b, frames_fuse = (
            T * util["vision"], T * util["audio"], T * util["behavior"], float(T)
        )

    # ── Aggregate compute (per-sample: divide measured batch MACs by batch) ──
    per = float(max(Bsz, 1))
    total_macs = (frames_v * mac_v + frames_a * mac_a + frames_b * mac_b
                  + frames_fuse * mac_fuse) / per + mac_pi / per + mac_recog / per

    # ── Activation memory (phi single frame × effective frame count + pi) ────
    act_v = measure_activation_bytes(vis_enc, I0) / per
    act_a = measure_activation_bytes(phi.audio_enc, A0) / per
    act_b = measure_activation_bytes(phi.behavior_enc, B0) / per
    act_fuse = measure_activation_bytes(phi.fusion, z_v, z_a, z_b) / per
    act_bytes = (frames_v * act_v + frames_a * act_a + frames_b * act_b
                 + frames_fuse * act_fuse) + act_pi / per + act_recog / per

    # ── Sensor active duration (seconds) ─────────────────────────────────────
    # AR keeps camera + mic on for the whole window (selection is post-capture)
    # but uses no behavior sensor; ASL/BA scale each sensor by its utilisation.
    window_s = max(T / float(fps), cfg.sensor_min_seconds)
    if task == "ar":
        sensor_seconds = {"vision": window_s, "audio": window_s, "behavior": 0.0}
    else:
        sensor_seconds = {m: util[m] * window_s for m in MODALITY_ORDER}

    energy = compute_energy(int(total_macs), int(act_bytes), sensor_seconds, cfg)

    # Params: count only the modules this task actually EXECUTES. φ is a shared trunk
    # holding both vision encoders (raw-pixel and pre-extracted-feature) and both audio
    # encoders, plus align_proj — which exists solely for the Stage-1/3 feature-
    # distillation loss and is dead at inference. Billing all of them would inflate the
    # deployed parameter count, which is exactly the column the paper compares.
    unused = []
    if getattr(phi, "align_proj", None) is not None:
        unused.append(phi.align_proj)
    for enc in (getattr(phi, "vision_enc", None), getattr(phi, "vision_feat_enc", None)):
        if enc is not None and enc is not vis_enc:
            unused.append(enc)
    for enc in (getattr(phi, "audio_enc", None), getattr(phi, "audio_feat_enc", None)):
        if enc is not None and enc is not aud_enc:
            unused.append(enc)
    if ar_no_behavior:
        unused.append(phi.behavior_enc)
    params = count_parameters(phi) - sum(count_parameters(m) for m in unused)
    params += count_parameters(pi)
    if recognizer is not None:
        params += count_parameters(recognizer)
    # The AdaFuse policies ship with the model and run at inference, so they belong in
    # the Params column — counted only when the task actually executes them.
    if adafuse_ctrl is not None and task != "ar":
        params += count_parameters(adafuse_ctrl)

    return {
        "gmacs": total_macs / 1e9,
        "params_M": params / 1e6,
        "energy_j": energy["total_j"],
        "energy_compute_j": energy["compute_j"],
        "energy_memory_j": energy["memory_j"],
        "energy_sensor_j": energy["sensor_j"],
        "mac_vision": mac_v / per,
        "mac_audio": mac_a / per,
        "mac_behavior": mac_b / per,
        "mac_fusion": mac_fuse / per,
        "mac_policy": mac_pi / per,
        "util_vision": util["vision"],
        "util_audio": util["audio"],
        "util_behavior": util["behavior"],
        "util_frames": eff_frame_util,
        "util_channels": float(channel_util),
        "adafuse_share": adafuse_share,
    }


def print_efficiency(eff: Dict[str, float], title: str = "EFFICIENCY") -> None:
    """Pretty-print an efficiency report matching the paper's reported columns."""
    print(f"\n{'-' * 50}")
    print(f"  {title}  (GMACs / Params / Energy)")
    print(f"{'-' * 50}")
    print(f"  {'GMACs':<22}{eff['gmacs']:>14.4f}")
    print(f"  {'Params (M)':<22}{eff['params_M']:>14.4f}")
    print(f"  {'Energy (J)':<22}{eff['energy_j']:>14.6f}")
    print(f"  {'-' * 36}")
    print(f"    {'compute (J)':<20}{eff['energy_compute_j']:>14.6f}")
    print(f"    {'memory  (J)':<20}{eff['energy_memory_j']:>14.6f}")
    print(f"    {'sensor  (J)':<20}{eff['energy_sensor_j']:>14.6f}")
    print(f"  {'-' * 36}")
    print(f"    {'util [V/A/B]':<20}"
          f"{eff['util_vision']:>5.2f}/{eff['util_audio']:.2f}/{eff['util_behavior']:.2f}")
    if eff.get("util_channels", 1.0) < 1.0:
        print(f"    {'AdaFuse keep':<20}{eff['util_channels']:>14.3f}")
        print(f"    {'  gated MAC share':<20}{eff['adafuse_share']:>14.3f}")
