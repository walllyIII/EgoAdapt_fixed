import torch
import torch.nn as nn

from losses.distillation import exit_head_distillation_loss
from models.policy_pi_ar import PolicyNetAR
from train.stage2_policy_ar import train_step_exit_heads_ar


def _model():
    torch.manual_seed(7)
    return PolicyNetAR(
        d_feat=16,
        n_blocks=3,
        d_model=16,
        lstm_hidden=16,
        n_heads=4,
    )


def _input(batch=3, steps=8):
    torch.manual_seed(11)
    return torch.randn(batch, steps, 16)


def test_legacy_forward_contract_is_preserved():
    model = _model()
    out = model(_input(), tau=0.7, hard=False)
    assert set(out) == {"frame_mask", "logits_frame"}
    assert out["frame_mask"].shape == (3, 8)
    assert out["logits_frame"].shape == (3, 8, 2)


def test_return_all_exits_exposes_three_trainable_heads():
    model = _model()
    out = model(_input(), return_all_exits=True, deterministic=True)
    assert len(out["exit_logits"]) == 3
    assert len(out["exit_confidences"]) == 3
    assert all(logits.shape == (3, 8, 2) for logits in out["exit_logits"])
    assert all(conf.shape == (3,) for conf in out["exit_confidences"])
    assert torch.equal(out["exit_layer"], torch.full((3,), 4))


def test_force_exit_one_skips_later_blocks_and_final_lstm():
    model = _model().eval()
    calls = {"block2": 0, "block3": 0, "lstm": 0}

    handles = [
        model.blocks[1].register_forward_hook(
            lambda *_: calls.__setitem__("block2", calls["block2"] + 1)
        ),
        model.blocks[2].register_forward_hook(
            lambda *_: calls.__setitem__("block3", calls["block3"] + 1)
        ),
        model.lstm.register_forward_hook(
            lambda *_: calls.__setitem__("lstm", calls["lstm"] + 1)
        ),
    ]
    try:
        out = model(
            _input(),
            force_exit=1,
            hard=True,
            deterministic=True,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert torch.equal(out["exit_layer"], torch.ones(3, dtype=torch.long))
    assert calls == {"block2": 0, "block3": 0, "lstm": 0}


def test_dynamic_thresholds_really_change_executed_depth():
    model = _model().eval()
    calls = {"block2": 0, "block3": 0, "lstm": 0}
    handles = [
        model.blocks[1].register_forward_hook(
            lambda *_: calls.__setitem__("block2", calls["block2"] + 1)
        ),
        model.blocks[2].register_forward_hook(
            lambda *_: calls.__setitem__("block3", calls["block3"] + 1)
        ),
        model.lstm.register_forward_hook(
            lambda *_: calls.__setitem__("lstm", calls["lstm"] + 1)
        ),
    ]
    try:
        shallow = model(
            _input(),
            exit_thresholds=[0.0, 0.0, 0.0],
            hard=True,
            deterministic=True,
        )
        assert torch.equal(shallow["exit_layer"], torch.ones(3, dtype=torch.long))
        assert calls == {"block2": 0, "block3": 0, "lstm": 0}

        deep = model(
            _input(),
            exit_thresholds=[1.0, 1.0, 1.0],
            hard=True,
            deterministic=True,
        )
        assert torch.equal(deep["exit_layer"], torch.full((3,), 4))
        assert calls == {"block2": 1, "block3": 1, "lstm": 1}
    finally:
        for handle in handles:
            handle.remove()


def test_head_only_kd_updates_exit_heads_not_frozen_backbone():
    model = _model()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.exit_heads.parameters():
        parameter.requires_grad = True

    out = model(_input(), return_all_exits=True, deterministic=True)
    kd = exit_head_distillation_loss(
        out["exit_logits"],
        out["logits_frame"],
        T=2.0,
    )
    kd["loss"].backward()

    assert all(parameter.grad is not None for parameter in model.exit_heads.parameters())
    assert all(parameter.grad is None for parameter in model.blocks.parameters())
    assert all(parameter.grad is None for parameter in model.lstm.parameters())
    assert all(parameter.grad is None for parameter in model.frame_head.parameters())


def test_old_checkpoint_without_exit_heads_loads_non_strict():
    original = _model()
    legacy_state = {
        key: value
        for key, value in original.state_dict().items()
        if not key.startswith("exit_heads.")
    }
    restored = _model()
    missing, unexpected = restored.load_state_dict(legacy_state, strict=False)
    assert len(missing) == 6
    assert all(key.startswith("exit_heads.") for key in missing)
    assert unexpected == []


def test_head_only_training_step_changes_only_exit_heads():
    class AudioStub(nn.Module):
        def encode_audio(self, audio):
            pooled = audio.flatten(1).mean(dim=1, keepdim=True)
            return pooled.repeat(1, 16)

    model = _model()
    phi = AudioStub()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.exit_heads.parameters():
        parameter.requires_grad = True

    before_exit = {
        key: value.detach().clone()
        for key, value in model.exit_heads.state_dict().items()
    }
    before_block = {
        key: value.detach().clone()
        for key, value in model.blocks.state_dict().items()
    }
    optimizer = torch.optim.AdamW(model.exit_heads.parameters(), lr=1e-2)
    batch = {"A_seq": torch.randn(3, 8, 1, 12)}

    metrics = train_step_exit_heads_ar(
        phi,
        model,
        batch,
        optimizer=optimizer,
        device="cpu",
        kd_temperature=2.0,
    )

    assert "exit1_agreement" in metrics
    assert any(
        not torch.equal(value, before_exit[key])
        for key, value in model.exit_heads.state_dict().items()
    )
    assert all(
        torch.equal(value, before_block[key])
        for key, value in model.blocks.state_dict().items()
    )
