"""Unit tests for the isolated Task 6 experimental focal-loss component."""
import pytest
import torch
import torch.nn.functional as F

from novel_ids.classification.experimental_losses import ClassWeightedFocalLoss


# Step 1 — Gamma zero must reproduce the approved weighted cross-entropy baseline.
def test_gamma_zero_matches_weighted_cross_entropy():
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.2, 0.3], [-0.2, 0.4, 1.5]])
    targets = torch.tensor([0, 2, 1])
    weights = torch.tensor([1.0, 2.5, 4.0])
    actual = ClassWeightedFocalLoss(gamma=0.0, class_weights=weights)(logits, targets)
    expected = F.cross_entropy(logits, targets, weight=weights)
    assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-6)


# Step 2 — Positive gamma must produce finite loss and finite gradients.
def test_positive_gamma_has_finite_loss_and_gradients():
    logits = torch.randn(12, 4, requires_grad=True)
    targets = torch.randint(0, 4, (12,))
    loss = ClassWeightedFocalLoss(gamma=2.0, class_weights=torch.tensor([1.0, 1.5, 2.0, 3.0]))(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


# Step 3 — Reduction modes preserve expected output shapes and values.
def test_reduction_modes():
    logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1])
    none = ClassWeightedFocalLoss(gamma=1.5, reduction="none")(logits, targets)
    summed = ClassWeightedFocalLoss(gamma=1.5, reduction="sum")(logits, targets)
    mean = ClassWeightedFocalLoss(gamma=1.5, reduction="mean")(logits, targets)
    assert none.shape == (2,)
    assert torch.allclose(summed, none.sum())
    assert torch.allclose(mean, none.mean())


# Step 4 — Reject invalid configurations and malformed inputs.
@pytest.mark.parametrize("gamma", [-1.0, float("inf"), float("nan")])
def test_invalid_gamma_is_rejected(gamma):
    with pytest.raises(ValueError):
        ClassWeightedFocalLoss(gamma=gamma)


def test_invalid_class_weights_are_rejected():
    with pytest.raises(ValueError):
        ClassWeightedFocalLoss(class_weights=torch.tensor([1.0, 0.0]))


def test_target_range_is_validated():
    with pytest.raises(ValueError):
        ClassWeightedFocalLoss()(torch.randn(2, 3), torch.tensor([0, 3]))
