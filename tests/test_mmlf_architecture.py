import torch

from src.models.mmlf_net import MMLF


def _new_batch(batch_size=2, nodes=5, seq_len=168):
    return {
        'history': torch.randn(batch_size, seq_len, 1),
        'exog': torch.zeros(batch_size, seq_len, 117),
        'spatial': torch.randn(batch_size, nodes, seq_len, 1),
        'semantic': torch.randn(batch_size, nodes, 32),
        'semantic_quality': torch.tensor([0, 0, 1, 2, 3]),
        'adjacency': torch.eye(nodes),
        'target_node': torch.tensor([0, 1]),
    }


def test_mmlf_point_and_quantile_shapes():
    model = MMLF(
        seq_len=168,
        pred_len=24,
        feature_dim=16,
        exog_dim=117,
        exog_mode='onehot',
        semantic_dim=32,
    )
    batch = _new_batch()
    point = model(batch)
    quantiles = model(batch, return_quantiles=True)

    assert point.shape == (2, 24, 1)
    assert quantiles.shape == (2, 24, 5)
    assert torch.all(quantiles[..., 1:] >= quantiles[..., :-1])


def test_mmlf_legacy_batch_remains_supported():
    model = MMLF(
        seq_len=168,
        pred_len=24,
        feature_dim=16,
        exog_dim=4,
        exog_mode='auto',
        semantic_dim=32,
    )
    batch = _new_batch()
    batch['exog'] = torch.stack([
        torch.randint(0, 24, (2, 168)),
        torch.randint(0, 7, (2, 168)),
        torch.randint(1, 13, (2, 168)),
        torch.randint(0, 2, (2, 168)),
    ], dim=-1)
    batch['semantic'] = torch.randn(2, 1, 32)
    batch.pop('adjacency')
    batch.pop('target_node')

    output = model(batch)
    assert output.shape == (2, 24, 1)


def test_mmlf_backward_pass():
    model = MMLF(
        seq_len=168,
        pred_len=24,
        feature_dim=16,
        exog_dim=117,
        exog_mode='onehot',
        semantic_dim=32,
    )
    batch = _new_batch()
    output = model(batch, return_quantiles=True)
    loss = output.square().mean()
    loss.backward()
    assert model.temporal_view.scale_encoders[0].net[0].conv1.weight.grad is not None
    assert model.spatial_view.layers[0].weight.grad is not None
