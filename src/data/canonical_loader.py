from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path as FilePath

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from .adapters.registry import load_benchmark_bundle
from .semantic import (
    HEEW_COMMUNITY_RANGES,
    aligned_lag_pairs,
    ensure_semantic_assets,
    validate_observed_mask,
)


@dataclass
class TargetScaler:
    kind: str
    mean: np.ndarray
    scale: np.ndarray
    node_index: int | None = None

    def inverse_transform(self, values):
        values = np.asarray(values)
        if self.kind == 'aggregate':
            mean, scale = self.mean.reshape(1), self.scale.reshape(1)
        else:
            mean, scale = self.mean.reshape(1), self.scale.reshape(1)
        if values.ndim == 3 and values.shape[-1] == 1:
            return values * scale.reshape(1, 1, 1) + mean.reshape(1, 1, 1)
        if values.ndim == 2 and values.shape[-1] == 1:
            return values * scale.reshape(1, 1) + mean.reshape(1, 1)
        return values * scale + mean


class CanonicalWindowDataset(Dataset):
    """Lazy windows over a canonical DatasetBundle."""

    def __init__(
        self,
        load_scaled,
        target_scaled,
        timestamps,
        exog,
        semantic,
        semantic_quality,
        behavior,
        adjacency,
        target_nodes,
        windows_common=None,
        windows_by_node=None,
        seq_len=168,
        pred_len=24,
        future_calendar_dim=None,
        aggregate_target=None,
    ):
        self.load_scaled = load_scaled.astype(np.float32, copy=False)
        self.target_scaled = target_scaled.astype(np.float32, copy=False)
        self.timestamps = pd.DatetimeIndex(timestamps)
        self.exog = exog.astype(np.float32, copy=False)
        self.semantic = semantic.astype(np.float32, copy=False)
        self.semantic_quality = semantic_quality.astype(np.int64, copy=False)
        self.behavior = behavior.astype(np.float32, copy=False)
        self.adjacency = adjacency.astype(np.float32, copy=False)
        self.target_nodes = list(target_nodes)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.future_calendar_dim = future_calendar_dim
        self.aggregate_target = target_scaled.shape[1] == 1 if aggregate_target is None else aggregate_target
        self.node_count = self.load_scaled.shape[1]
        self.exog_dim = self.exog.shape[1]
        self.behavior_dim = self.behavior.shape[1]

        self.windows_common = None if windows_common is None else np.asarray(windows_common, dtype=np.int64)
        self.windows_by_node = windows_by_node
        if self.windows_common is not None:
            self._length = len(self.windows_common) * len(self.target_nodes)
            self._counts = None
            self._cumulative = None
        else:
            self._counts = np.array([len(windows_by_node[node]) for node in self.target_nodes], dtype=np.int64)
            self._cumulative = np.cumsum(self._counts)
            self._length = int(self._cumulative[-1]) if len(self._cumulative) else 0

    def __len__(self):
        return self._length

    def _locate(self, index):
        if self.windows_common is not None:
            node = self.target_nodes[index % len(self.target_nodes)]
            window_index = index // len(self.target_nodes)
            start = int(self.windows_common[window_index])
            return node, start
        sample = int(index)
        node_pos = int(np.searchsorted(self._cumulative, sample, side='right'))
        previous = 0 if node_pos == 0 else int(self._cumulative[node_pos - 1])
        node = self.target_nodes[node_pos]
        start = int(self.windows_by_node[node][sample - previous])
        return node, start

    def __getitem__(self, index):
        node, start = self._locate(index)
        split = start + self.seq_len
        end = split + self.pred_len
        target_node = -1 if self.aggregate_target else int(node)

        spatial = self.load_scaled[start:split].T[:, :, None]
        if self.aggregate_target:
            history_target = self.target_scaled[start:split]
            target = self.target_scaled[split:end]
        else:
            history_target = self.load_scaled[start:split, target_node:target_node + 1]
            target = self.load_scaled[split:end, target_node:target_node + 1]

        future_exog = self.exog[split:end].copy()
        if self.future_calendar_dim is not None:
            future_exog[:, self.future_calendar_dim:] = 0.0
        return {
            'history': torch.from_numpy(history_target),
            'exog': torch.from_numpy(self.exog[start:split]),
            'future_exog': torch.from_numpy(future_exog),
            'spatial': torch.from_numpy(spatial),
            'semantic': torch.from_numpy(self.semantic),
            'semantic_quality': torch.from_numpy(self.semantic_quality),
            'behavior': torch.from_numpy(self.behavior),
            'adjacency': torch.from_numpy(self.adjacency),
            'target_node': torch.tensor(target_node, dtype=torch.long),
            'target': torch.from_numpy(target),
        }




class TargetRotationSampler(torch.utils.data.Sampler):
    """Sample node/window pairs uniformly and optionally cap one epoch."""

    def __init__(self, dataset, num_samples=None, generator=None):
        self.dataset = dataset
        self.num_samples = int(num_samples or len(dataset))
        self.generator = generator
        self.target_nodes = list(dataset.target_nodes)
        if dataset.windows_common is not None:
            self.window_count = len(dataset.windows_common)
        else:
            self.window_count = None
            self.counts = np.array([len(dataset.windows_by_node[node]) for node in self.target_nodes])
            self.cumulative = np.cumsum(self.counts)

    def __iter__(self):
        for _ in range(self.num_samples):
            node_position = int(torch.randint(len(self.target_nodes), (1,), generator=self.generator).item())
            if self.window_count is not None:
                window_position = int(torch.randint(self.window_count, (1,), generator=self.generator).item())
                yield window_position * len(self.target_nodes) + node_position
            else:
                previous = 0 if node_position == 0 else int(self.cumulative[node_position - 1])
                window_position = int(torch.randint(self.counts[node_position], (1,), generator=self.generator).item())
                yield previous + window_position

    def __len__(self):
        return self.num_samples


class CanonicalCollator:
    def __call__(self, samples):
        batch = {}
        for key in samples[0]:
            if key == 'adjacency':
                batch[key] = samples[0][key]
            else:
                batch[key] = torch.stack([sample[key] for sample in samples], dim=0)
        return batch


def _time_slot(index, steps_per_day):
    slots_per_hour = max(1, int(steps_per_day) // 24)
    return index.hour.to_numpy() * slots_per_hour + index.minute.to_numpy() // max(1, 60 // slots_per_hour)


def _holiday_mask(index, country=None):
    if not country:
        return np.zeros(len(index), dtype=np.int64)
    try:
        import holidays
        years = range(int(index.year.min()), int(index.year.max()) + 1)
        calendar = holidays.country_holidays(country, years=years)
        return np.array([date in calendar for date in index.date], dtype=np.int64)
    except Exception:
        return np.zeros(len(index), dtype=np.int64)


def build_calendar_onehot(index, steps_per_day, country=None):
    index = pd.DatetimeIndex(index)
    slot = _time_slot(index, steps_per_day)
    dow = index.dayofweek.to_numpy()
    month = index.month.to_numpy() - 1
    holiday = _holiday_mask(index, country)
    blocks = []
    for values, size in [(slot, steps_per_day), (dow, 7), (month, 12), (holiday, 2)]:
        onehot = np.zeros((len(index), size), dtype=np.float32)
        onehot[np.arange(len(index)), np.clip(values, 0, size - 1)] = 1.0
        blocks.append(onehot)
    return np.concatenate(blocks, axis=1)


def _observed_weather_series(column, excluded_values=()):
    values = pd.to_numeric(column, errors='coerce').astype(np.float64)
    return values.where(np.isfinite(values) & ~values.isin(excluded_values))


def _weather_features(bundle, cfg, train_end, *, return_metadata=False, column_offset=0):
    weather_cfg = cfg.get('weather', {})
    if not weather_cfg.get('enabled', False):
        empty = np.zeros((len(bundle.timestamps), 0), dtype=np.float32)
        return (empty, None) if return_metadata else empty

    source = FilePath(cfg['data_dir']) / weather_cfg['file']
    frame = pd.read_csv(source)
    site = None
    if weather_cfg.get('timestamp_type') == 'components':
        timestamp = pd.to_datetime(frame[['Year', 'Month', 'Day', 'Hour']])
        frame = frame.assign(timestamp=timestamp).set_index('timestamp')
    else:
        frame['timestamp'] = pd.to_datetime(frame[weather_cfg.get('align_column', 'timestamp')])
        frame = frame.set_index('timestamp')
        site_column = weather_cfg.get('site_column')
        if site_column:
            if bundle.node_metadata is None:
                raise ValueError('site-aligned weather requires node metadata')
            target = str(cfg.get('target_node'))
            metadata = bundle.node_metadata.set_index('building_id')
            if target not in metadata.index or not metadata.index.is_unique:
                raise ValueError(f'cannot resolve a unique weather site for {target!r}')
            site = metadata.loc[target, site_column]
            frame = frame[frame[site_column] == site]
            if frame.empty:
                raise ValueError(f'no weather rows for {target!r} at site {site!r}')

    frame = frame[~frame.index.duplicated(keep='first')].sort_index().reindex(bundle.timestamps)
    bins = int(weather_cfg.get('bins', 5))
    if bins < 2:
        raise ValueError('weather quantile encoding requires at least two bins')
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    blocks = []
    fields = {}
    for variable in weather_cfg.get('variables', []):
        excluded_values = weather_cfg.get('excluded_values', {}).get(variable, ())
        observed = _observed_weather_series(frame[variable], excluded_values)
        train_values = observed.iloc[:train_end].dropna().to_numpy()
        if train_values.size == 0:
            continue
        thresholds = np.quantile(train_values, quantiles)
        values = observed.ffill(limit=4).to_numpy()
        encoded = np.digitize(np.nan_to_num(values, nan=thresholds[0]), thresholds, right=False)
        onehot = np.zeros((len(values), bins), dtype=np.float32)
        onehot[np.arange(len(values)), np.clip(encoded, 0, bins - 1)] = 1.0
        start = column_offset + len(blocks) * bins
        fields[variable] = {'columns': tuple(range(start, start + bins)), 'thresholds': tuple(thresholds)}
        blocks.append(onehot)
    features = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(bundle.timestamps), 0), dtype=np.float32)
    if return_metadata:
        metadata = {
            'site': str(site) if site is not None else None, 'source_file': str(source),
            'encoding': 'train-observed-quantile-v1', 'fields': fields,
        }
        return features, metadata
    return features


def _valid_starts_for_labels(observed, seq_len, pred_len, train_end, val_end, contiguous):
    length = len(observed)
    total = max(0, length - seq_len - pred_len + 1)
    starts = np.arange(total, dtype=np.int64)
    target_start = starts + seq_len
    target_end = target_start + pred_len
    invalid_prefix = np.concatenate(([0], np.cumsum(~observed)))
    valid = invalid_prefix[target_end] == invalid_prefix[target_start]
    if contiguous is not None:
        valid &= contiguous
    split = {
        'train': starts[valid & (target_end <= train_end)],
        'val': starts[valid & (target_start >= train_end) & (target_end <= val_end)],
        'test': starts[valid & (target_start >= val_end)],
    }
    return split


def _split_windows(load_values, target_scaled, target_nodes, seq_len, pred_len, train_end, val_end,
                   *, target_observed=None, contiguous=None):
    labels = target_scaled if target_scaled.shape[1] == 1 else load_values
    if target_observed is None:
        target_observed = np.isfinite(labels)
    else:
        target_observed = validate_observed_mask(labels, target_observed)
    if target_observed.shape[1] == 1 or target_observed.all():
        split = _valid_starts_for_labels(target_observed[:, 0], seq_len, pred_len,
                                         train_end, val_end, contiguous)
        return {phase: {'common': windows, 'by_node': None} for phase, windows in split.items()}
    per_node = {phase: {} for phase in ('train', 'val', 'test')}
    for node in target_nodes:
        split = _valid_starts_for_labels(target_observed[:, node], seq_len, pred_len,
                                         train_end, val_end, contiguous)
        for phase in per_node:
            per_node[phase][node] = split[phase]
    return {phase: {'common': None, 'by_node': per_node[phase]} for phase in per_node}


def _contiguous_windows(timestamps, window_length, sample_period):
    breaks = timestamps[1:] - timestamps[:-1] != sample_period
    break_prefix = np.concatenate(([0], np.cumsum(breaks)))
    n = max(0, len(timestamps) - window_length + 1)
    return break_prefix[window_length - 1:window_length - 1 + n] == break_prefix[:n]


def _site_clock(timestamps, timezone):
    """Resolve unambiguous site-local clock values for elapsed-time eligibility."""
    if timestamps.tz is not None:
        raise ValueError('site_local_timezone requires the published naive timestamps')
    return timestamps.tz_localize(timezone, ambiguous='NaT', nonexistent='NaT')


def _normalize_adjacency(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def _topk_adjacency(similarity, top_k):
    similarity = np.asarray(similarity, dtype=np.float32)
    adjacency = np.zeros_like(similarity, dtype=np.float32)
    k = min(int(top_k), max(0, similarity.shape[0] - 1))
    if k == 0:
        return adjacency
    for row in range(similarity.shape[0]):
        candidates = similarity[row].copy()
        candidates[row] = -np.inf
        indices = np.argpartition(candidates, -k)[-k:]
        adjacency[row, indices] = candidates[indices]
    adjacency = np.maximum(adjacency, adjacency.T)
    return _normalize_adjacency(adjacency)


def build_correlation_adjacency(load_values, train_end, top_k=10, max_samples=4096, *,
                                observed_mask=None, train_timestamps=None, sample_period=None):
    values = np.asarray(load_values)[:train_end]
    if values.shape[0] < 3:
        return np.zeros((values.shape[1], values.shape[1]), dtype=np.float32)
    if train_timestamps is None:
        left, right = np.arange(len(values) - 1), np.arange(1, len(values))
    else:
        left, right = aligned_lag_pairs(train_timestamps, sample_period)
    if len(left) > max_samples:
        indices = np.linspace(0, len(left) - 1, max_samples).astype(np.int64)
        left, right = left[indices], right[indices]

    differences = np.subtract(values[right], values[left], dtype=np.float64)
    observed = np.isfinite(differences) if observed_mask is None else observed_mask[left] & observed_mask[right]
    counts = np.maximum(observed.sum(axis=0), 1)
    mean = differences.sum(axis=0, where=observed) / counts
    centered = np.where(observed, differences - mean, 0.0)
    std = np.sqrt(np.square(centered).sum(axis=0) / counts)
    z = centered / np.where(std == 0, 1.0, std)
    # Avoid a second BLAS/OpenMP runtime in the same process as PyTorch.
    corr = np.abs(np.einsum('ij,ik->jk', z, z, optimize=False) / max(1, z.shape[0]))
    np.fill_diagonal(corr, 0.0)
    return _topk_adjacency(corr, top_k)


def build_semantic_adjacency(embeddings, top_k=10):
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    normalized = embeddings / norm
    similarity = np.einsum('ij,kj->ik', normalized, normalized, optimize=False)
    np.fill_diagonal(similarity, 0.0)
    return _topk_adjacency(similarity, top_k)


def _ausgrid_postcodes(source_dir, node_ids):
    path = next(FilePath(source_dir).glob('*Solar home electricity data*.csv'))
    frame = pd.read_csv(path, header=1, usecols=['Customer', 'Postcode']).drop_duplicates('Customer')
    mapping = dict(zip(frame['Customer'].astype(str), frame['Postcode']))
    return [mapping.get(str(node), None) for node in node_ids]


def build_hierarchy_adjacency(dataset_id, bundle, cfg):
    source = cfg.get('graph', {}).get('hierarchy_source')
    if not source:
        return np.zeros((len(bundle.node_ids), len(bundle.node_ids)), dtype=np.float32)
    groups = []
    if source == 'heew_community':
        for node in bundle.node_ids:
            number = int(str(node).replace('BN', ''))
            group = next((name for name, (start, end) in HEEW_COMMUNITY_RANGES.items() if start <= number <= end), None)
            groups.append(group)
    elif source == 'bdg2_site':
        metadata = bundle.node_metadata.set_index('building_id') if bundle.node_metadata is not None else None
        groups = [metadata.loc[node, 'site_id'] if metadata is not None and node in metadata.index else None for node in bundle.node_ids]
    elif source == 'postcode':
        groups = _ausgrid_postcodes(cfg['data_dir'], bundle.node_ids)
    else:
        groups = [None] * len(bundle.node_ids)
    adjacency = np.zeros((len(groups), len(groups)), dtype=np.float32)
    for i, left in enumerate(groups):
        if left is None:
            continue
        for j, right in enumerate(groups):
            if i != j and right is not None and left == right:
                adjacency[i, j] = 1.0
    return _normalize_adjacency(adjacency)


def build_mixed_adjacency(dataset_id, bundle, semantic, cfg, train_end, *,
                          observed_mask=None, sample_period=None):
    graph_cfg = cfg.get('graph', {})
    top_k = int(graph_cfg.get('top_k', 10))
    corr = build_correlation_adjacency(
        bundle.load, train_end, top_k=top_k, observed_mask=observed_mask,
        train_timestamps=pd.DatetimeIndex(bundle.timestamps[:train_end]) if sample_period is not None else None,
        sample_period=sample_period,
    )
    semantic_graph = build_semantic_adjacency(semantic, top_k=top_k)
    hierarchy = build_hierarchy_adjacency(dataset_id, bundle, cfg)
    mixed = (
        float(graph_cfg.get('corr_weight', 1.0)) * corr
        + float(graph_cfg.get('semantic_weight', 0.0)) * semantic_graph
        + float(graph_cfg.get('hierarchy_weight', 0.0)) * hierarchy
    )
    if not np.any(mixed):
        mixed = np.eye(len(bundle.node_ids), dtype=np.float32)
    return _normalize_adjacency(mixed)


def _aggregate_target(load_values, mode):
    if mode not in {'all', None}:
        raise ValueError(f'unsupported aggregate_mode={mode!r}')
    return np.nansum(load_values, axis=1, keepdims=True).astype(np.float32)


def _fit_observed_scaler(values, observed, train_end):
    mean = np.zeros(values.shape[1], dtype=np.float32)
    scale = np.ones(values.shape[1], dtype=np.float32)
    for node, (column, valid) in enumerate(zip(values[:train_end].T, observed[:train_end].T)):
        train = column[valid]
        if len(train):
            mean[node] = train.mean(dtype=np.float64)
            scale[node] = train.std(dtype=np.float64) or 1.0
    return mean, scale


def _seasonal_mase_scale(values, observed, train_timestamps):
    left, right = aligned_lag_pairs(train_timestamps, pd.Timedelta(days=1))
    valid = observed[left] & observed[right]
    if not valid.any():
        return float('nan')
    differences = np.subtract(values[right[valid]], values[left[valid]], dtype=np.float64)
    return float(np.abs(differences).mean())


def create_canonical_dataloaders(dataset_name, cfg, processed_dir, train_ratio=0.8, val_ratio=0.1):
    source_dir = cfg['data_dir']
    adapter_options = dict(cfg.get('adapter_options') or {}, canonical_train_ratio=train_ratio)
    bundle = load_benchmark_bundle(cfg.get('adapter', dataset_name), source_dir, options=adapter_options)
    load_values = bundle.load.astype(np.float32, copy=False)
    observed_mask = validate_observed_mask(load_values, bundle.observed_mask)
    bundle.validate()
    if not bundle.node_ids or len(set(bundle.node_ids)) != len(bundle.node_ids):
        raise ValueError(f'{dataset_name}: canonical node IDs must be nonempty and unique')

    timestamps = pd.DatetimeIndex(bundle.timestamps)
    seq_len = int(cfg['seq_len'])
    pred_len = int(cfg['pred_len'])
    train_end = int(len(timestamps) * train_ratio)
    val_end = int(len(timestamps) * (train_ratio + val_ratio))
    if not 0 < train_end < val_end < len(timestamps):
        raise ValueError(f'{dataset_name}: invalid chronological split boundaries')
    if seq_len <= 0 or pred_len <= 0:
        raise ValueError(f'{dataset_name}: seq_len and pred_len must be positive')
    steps_per_day = int(cfg.get('steps_per_day', 24))
    if steps_per_day <= 0:
        raise ValueError(f'{dataset_name}: steps_per_day must be positive')
    sample_period = pd.Timedelta(days=1) / steps_per_day
    if cfg.get('freq') and pd.tseries.frequencies.to_offset(cfg['freq']).nanos != sample_period.value:
        raise ValueError(f'{dataset_name}: freq and steps_per_day disagree')
    strict = cfg.get('paper_protocol_v2', False)

    node_mean, node_scale = _fit_observed_scaler(load_values, observed_mask, train_end)
    load_scaled = ((load_values - node_mean) / node_scale).astype(np.float32)
    np.nan_to_num(load_scaled, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    target_type = cfg.get('target_type', 'node')
    if target_type == 'aggregate':
        target_nodes = [0]
        target_index = 0
        target_raw = _aggregate_target(load_values, cfg.get('aggregate_mode', 'all'))
        target_observed = observed_mask.all(axis=1, keepdims=True)
        target_mean, target_scale = _fit_observed_scaler(target_raw, target_observed, train_end)
        target_scaled = ((target_raw - target_mean) / target_scale).astype(np.float32)
        np.nan_to_num(target_scaled, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        scaler = TargetScaler('aggregate', target_mean, target_scale)
    elif target_type == 'node':
        target_nodes = list(range(load_scaled.shape[1]))
        node_name = str(cfg['target_node'])
        if node_name not in bundle.node_ids:
            raise ValueError(f'target node {node_name!r} not found in {dataset_name}')
        target_index = bundle.node_ids.index(node_name)
        target_raw = load_values
        target_observed = observed_mask
        target_scaled = load_scaled
        scaler = TargetScaler('node', node_mean[target_index], node_scale[target_index], target_index)
    else:
        raise ValueError(f'{dataset_name}: unsupported target_type={target_type!r}')

    calendar = build_calendar_onehot(timestamps, steps_per_day, cfg.get('country'))
    weather, weather_metadata = _weather_features(bundle, cfg, train_end, return_metadata=True,
                                                  column_offset=calendar.shape[1])
    exog = np.concatenate([calendar, weather], axis=1).astype(np.float32)
    expected_dim = int(cfg.get('exog_dim', exog.shape[1]))
    if exog.shape[1] != expected_dim:
        raise ValueError(f'{dataset_name}: exog_dim={expected_dim}, generated={exog.shape[1]}')

    semantic, semantic_quality, behavior, asset_metadata = ensure_semantic_assets(
        dataset_name, bundle, source_dir, processed_dir, cfg, train_end,
        allow_hash_fallback=os.environ.get('MMLF_STRICT_BERT', '0') != '1',
        return_metadata=True,
    )
    asset_metadata['weather'] = weather_metadata
    adjacency = build_mixed_adjacency(
        dataset_name, bundle, semantic, cfg, train_end, observed_mask=observed_mask,
        sample_period=sample_period,
    )

    time_for_contiguity = timestamps
    if strict and cfg.get('site_local_timezone'):
        time_for_contiguity = _site_clock(timestamps, cfg['site_local_timezone'])
    split_specs = _split_windows(
        load_values if strict else load_scaled,
        target_raw if strict else target_scaled,
        target_nodes, seq_len, pred_len, train_end, val_end,
        target_observed=target_observed if strict else None,
        contiguous=_contiguous_windows(time_for_contiguity, seq_len + pred_len, sample_period) if strict else None,
    )
    if strict:
        mase_scale = _seasonal_mase_scale(target_raw[:, target_index], target_observed[:, target_index],
                                          timestamps[:train_end])

    def make_dataset(phase):
        spec = split_specs[phase]
        if phase == 'train' and cfg.get('train_target_rotation', False) and target_type == 'node':
            nodes = [node for node in target_nodes
                     if spec['common'] is not None or len(spec['by_node'][node])]
        elif phase in {'val', 'test'} and cfg.get('evaluate_all_nodes', False) and target_type == 'node':
            nodes = target_nodes
        else:
            nodes = [target_index]
        if spec['common'] is not None:
            windows_by_node = None
            common = spec['common']
        else:
            common = None
            windows_by_node = {node: spec['by_node'][node] for node in nodes}
        dataset = CanonicalWindowDataset(
            load_scaled=load_scaled,
            target_scaled=target_scaled,
            timestamps=timestamps,
            exog=exog,
            semantic=semantic,
            semantic_quality=semantic_quality,
            behavior=behavior,
            adjacency=adjacency,
            target_nodes=nodes,
            windows_common=common,
            windows_by_node=windows_by_node,
            seq_len=seq_len,
            pred_len=pred_len,
            future_calendar_dim=calendar.shape[1] if strict else None,
            aggregate_target=target_type == 'aggregate',
        )
        dataset.asset_metadata = asset_metadata
        dataset.node_ids = tuple(bundle.node_ids)
        if strict:
            dataset.mase_scale = mase_scale
        return dataset

    collator = CanonicalCollator()
    loaders = {}
    for phase in ('train', 'val', 'test'):
        dataset = make_dataset(phase)
        if len(dataset) == 0:
            raise ValueError(f'{dataset_name}: {phase} split is empty')
        generator = torch.Generator()
        generator.manual_seed(int(cfg.get('sampler_seed', 42)))
        if phase == 'train':
            configured = int(cfg.get('train_samples_per_epoch', 100000))
            num_samples = min(len(dataset), configured) if configured > 0 else len(dataset)
            if cfg.get('train_target_rotation', False):
                sampler = TargetRotationSampler(dataset, num_samples=num_samples, generator=generator)
            else:
                sampler = RandomSampler(dataset, replacement=False, num_samples=num_samples, generator=generator)
            shuffle = False
        else:
            sampler = None
            shuffle = False
        loaders[phase] = DataLoader(
            dataset,
            batch_size=int(cfg.get('batch_size', 16)),
            shuffle=shuffle,
            sampler=sampler,
            drop_last=(phase == 'train'),
            num_workers=int(cfg.get('num_workers', 0)),
            collate_fn=collator,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders['train'], loaders['val'], loaders['test'], scaler
