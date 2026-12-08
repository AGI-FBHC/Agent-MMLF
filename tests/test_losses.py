import torch

from src.utils.losses import MMLFLoss, pinball_loss, select_median_prediction, semantic_behavior_alignment_loss


def test_point_forecast_uses_mse():
    targets = torch.ones(2, 24, 1)
    predictions = targets.clone()
    loss = MMLFLoss()(predictions, targets)
    assert torch.isclose(loss, torch.tensor(0.0))


def test_quantile_forecast_uses_pinball_and_median():
    targets = torch.ones(2, 24, 1)
    predictions = torch.stack([
        torch.full((2, 24), 0.8),
        torch.full((2, 24), 0.9),
        torch.ones(2, 24),
        torch.full((2, 24), 1.1),
        torch.full((2, 24), 1.2),
    ], dim=-1)
    loss = MMLFLoss(pinball_weight=0.2)(predictions, targets)
    assert torch.isclose(loss, torch.tensor(0.0016), atol=1e-7)
    median = select_median_prediction(predictions)
    assert median.shape == (2, 24, 1)
    assert torch.equal(median, torch.ones(2, 24, 1))


def test_pinball_loss_is_zero_at_correct_quantiles():
    targets = torch.zeros(1, 4, 1)
    predictions = torch.zeros(1, 4, 5)
    assert torch.isclose(pinball_loss(predictions, targets), torch.tensor(0.0))


def test_semantic_behavior_alignment_loss():
    semantic = torch.randn(2, 5, 16)
    behavior = torch.randn(2, 5, 16)
    loss = semantic_behavior_alignment_loss(semantic, behavior)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
