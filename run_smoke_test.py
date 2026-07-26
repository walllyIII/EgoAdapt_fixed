"""
run_smoke_test.py
End-to-end smoke test for EgoAdapt.
Runs all 3 training stages using stub data (no real datasets or TIM needed).
Passes if all forward/backward passes complete without error.

Usage:
    python run_smoke_test.py
    python run_smoke_test.py --device cuda   # if you have a GPU
"""

import argparse
import sys

# Robust console output on non-UTF-8 terminals (e.g. Windows GBK locale) so the
# ✓/═ status glyphs don't raise UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch

# ── Models ────────────────────────────────────────────────────────────────────
from models.fusion import CrossModalStudentPhi, TemporalKeyframeHead
from models.policy_pi_ar import PolicyNetAR
from models.policy_pi_avloc_ba import PolicyNetASL_BA
from models.teachers.tim_teacher import TIMTeacher
from models.teachers.swl_teacher_lite import SWLTeacherLite

# ── Losses ────────────────────────────────────────────────────────────────────
from losses.distillation import CFDLossWeights

# ── Train steps ───────────────────────────────────────────────────────────────
from train.stage1_cfd import train_step
from train.stage2_policy_ar import train_step_policy_ar
from train.stage2_policy_avloc_ba import train_step_policy_avloc_ba
from train.stage3_joint import train_step_joint

# ── Data ──────────────────────────────────────────────────────────────────────
from data.datasets import build_epic_loader, build_epic_seq_loader, EasyComStub, AEAStub
from torch.utils.data import DataLoader

# ── Utils ─────────────────────────────────────────────────────────────────────
from utils.schedulers import anneal_tau
from utils.optim import build_adamw, build_joint_optimizer

SEPARATOR = "─" * 60


def header(title: str):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def check(name: str, losses: dict):
    for k, v in losses.items():
        assert isinstance(v, float) and v == v, f"NaN/non-float in {name}.{k}: {v}"
    vals = "  ".join(f"{k}={v:.4f}" for k, v in losses.items())
    print(f"  ✓  {name}: {vals}")


# ─────────────────────────────────────────────────────────────────────────────
def main(device: str = "cpu", d: int = 64, B: int = 2, T: int = 4):
    print(f"\nEgoAdapt smoke test — device={device}  d={d}  B={B}  T={T}")

    # ── Shared models ─────────────────────────────────────────────────────────
    phi = CrossModalStudentPhi(n_classes=10, d=d).to(device)
    # Temporal AR recognizer (TeMPLe head) — reasons jointly over the kept keyframes.
    recognizer = TemporalKeyframeHead(d=d, d_in=2 * d, n_classes=10, n_classes_noun=10).to(device)

    # ─────────────────────────────────────────────────────────────────────────
    header("STAGE 1 — Cross-Modal Feature Distillation  (AR / TIM teacher)")
    tim_teacher = TIMTeacher(cfg={"num_classes": 10}, ckpt_path=None, device=device)
    loader_s1   = build_epic_loader(batch_size=B, n_samples=B * 4, n_classes=10)
    opt_s1      = build_adamw(phi, lr=2e-4)

    for i, batch in enumerate(loader_s1):
        losses = train_step(phi, tim_teacher, batch, CFDLossWeights(), opt_s1, device)
        check(f"  s1 step {i}", losses)
        if i >= 1:
            break

    # ─────────────────────────────────────────────────────────────────────────
    header("STAGE 1 — Cross-Modal Feature Distillation  (BA/ASL / SWL teacher)")

    swl_teacher  = SWLTeacherLite(d=d, n_classes_asl=2, n_classes_ba=10).to(device)
    phi_ba       = CrossModalStudentPhi(n_classes=10, d=d).to(device)
    opt_s1_ba    = build_adamw(phi_ba, lr=2e-4)

    for i, batch in enumerate(loader_s1):
        # Build SWL teacher inputs from stub batch features
        with torch.no_grad():
            out_phi = phi_ba(
                batch["I"].to(device),
                batch["A"].to(device),
                batch["B"].to(device),
            )
            v_tok = out_phi["z_v"].unsqueeze(1)   # (B, 1, d)
            a_tok = out_phi["z_a"].unsqueeze(1)
            b_tok = out_phi["z_b"].unsqueeze(1)
            t_out = swl_teacher(v_tok, a_tok, b_tok)

        # Inject SWL logits as teacher_inputs override
        batch["teacher_inputs"] = {
            "logits": t_out["ba_logits"].detach().cpu(),
            "labels": batch["y"].unsqueeze(1),
        }
        # Monkey-patch TIMTeacher to return SWL logits
        tim_teacher._swl_override = t_out["ba_logits"].detach().cpu()

        losses = train_step(phi_ba, tim_teacher, batch, CFDLossWeights(), opt_s1_ba, device)
        check(f"  s1-ba step {i}", losses)
        if i >= 1:
            break

    # ─────────────────────────────────────────────────────────────────────────
    header("STAGE 2 — Policy Learning  (AR)")

    pi_ar      = PolicyNetAR(d_feat=d).to(device)
    opt_s2_ar  = build_adamw(pi_ar, lr=2e-4)
    loader_s2  = build_epic_seq_loader(batch_size=B, T=T, n_samples=B * T * 4, n_classes=10)

    for i, batch_seq in enumerate(loader_s2):
        tau = anneal_tau(i, total_steps=100, tau_start=1.0, tau_end=0.1)
        losses = train_step_policy_ar(
            phi, pi_ar, batch_seq,
            lam_frame=0.3,
            gamma_miscls=1.0,
            tau=tau,
            optimizer=opt_s2_ar,
            device=device,
            recognizer=recognizer,
        )
        check(f"  s2-ar step {i}  tau={tau:.3f}", losses)
        if i >= 1:
            break

    # ─────────────────────────────────────────────────────────────────────────
    header("STAGE 2 — Policy Learning  (ASL)")

    pi_ab      = PolicyNetASL_BA(d_feat=d, n_modalities=3, n_classes_asl=2, n_classes_ba=20).to(device)
    opt_s2_ab  = build_adamw(pi_ab, lr=2e-4)
    ds_easycom = EasyComStub(n_samples=B * T * 4, n_classes_asl=2, T=T)
    loader_asl = DataLoader(ds_easycom, batch_size=B, shuffle=True)

    for i, batch_seq in enumerate(loader_asl):
        tau = anneal_tau(i, total_steps=100)
        losses = train_step_policy_avloc_ba(
            phi, pi_ab, batch_seq,
            lambdas=[0.3, 0.3, 0.3],
            task="asl",
            gamma_miscls=1.0,
            tau=tau,
            optimizer=opt_s2_ab,
            device=device,
        )
        check(f"  s2-asl step {i}", losses)
        if i >= 1:
            break

    # ─────────────────────────────────────────────────────────────────────────
    header("STAGE 2 — Policy Learning  (BA)")

    # BA needs gaze/orientation/trajectory regression targets — use the AEA stub,
    # not the EasyCom (ASL) loader, which has no y_ba_* keys.
    ds_aea    = AEAStub(n_samples=B * T * 4, n_classes_ba=20, T=T)
    loader_ba = DataLoader(ds_aea, batch_size=B, shuffle=True)

    for i, batch_seq in enumerate(loader_ba):
        tau = anneal_tau(i, total_steps=100)
        losses = train_step_policy_avloc_ba(
            phi, pi_ab, batch_seq,
            lambdas=[0.3, 0.3, 0.3],
            task="ba",
            gamma_miscls=1.0,
            tau=tau,
            optimizer=opt_s2_ab,
            device=device,
        )
        check(f"  s2-ba  step {i}", losses)
        if i >= 1:
            break

    # ─────────────────────────────────────────────────────────────────────────
    header("STAGE 3 — Joint Finetuning  (phi + pi_ar)")

    # Joint optimizer now also covers the recognizer (finetuned jointly in Stage 3).
    opt_joint = torch.optim.AdamW([
        {"params": phi.parameters(),        "lr": 1e-4},
        {"params": recognizer.parameters(), "lr": 1e-4},
        {"params": pi_ar.parameters(),      "lr": 2e-4},
    ])

    for i, batch_seq in enumerate(loader_s2):
        B_actual = batch_seq["I_seq"].shape[0]
        T_actual = batch_seq["I_seq"].shape[1]
        # Fake teacher logits seq
        teacher_logits_seq = torch.randn(B_actual, T_actual, 10)
        tau = anneal_tau(i, total_steps=100, tau_start=0.8, tau_end=0.1)
        losses = train_step_joint(
            model_phi=phi,
            model_pi=pi_ar,
            batch_seq=batch_seq,
            teacher_logits_seq=teacher_logits_seq,
            cfd_w=CFDLossWeights(alpha=0.5, beta=0.1, T=2.0),
            lambdas=[0.3, 0.3, 0.3],
            lam_frame=0.3,
            gamma_miscls=1.0,
            tau=tau,
            eta1=1.0,
            eta2=1.0,
            optimizer=opt_joint,
            device=device,
            task="ar",
            recognizer=recognizer,
        )
        check(f"  s3 step {i}", losses)
        if i >= 1:
            break

    # ─────────────────────────────────────────────────────────────────────────
    header("INFERENCE SMOKE TEST")

    phi.eval()
    with torch.no_grad():
        I = torch.randn(1, 3, 224, 224).to(device)
        A = torch.randn(1, 1, 128).to(device)
        B_t = torch.randn(1, 16, 3).to(device)
        out = phi(I, A, B_t)
        pred = out["logits"].argmax(-1)
    print(f"  ✓  Inference OK — predicted class: {pred.item()}")

    print(f"\n{'═'*60}")
    print("  ALL SMOKE TESTS PASSED ✅")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--d",      type=int, default=64,  help="feature dim (64 for speed)")
    parser.add_argument("--B",      type=int, default=2,   help="batch size")
    parser.add_argument("--T",      type=int, default=4,   help="sequence length")
    args = parser.parse_args()

    main(device=args.device, d=args.d, B=args.B, T=args.T)
