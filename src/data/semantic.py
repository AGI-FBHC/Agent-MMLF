from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

QUALITY_TO_INDEX = {"rich": 0, "group": 1, "identity": 2, "unknown": 3}
HEEW_COMMUNITY_RANGES = {"CN01": (1, 11), "CN02": (12, 36), "CN03": (37, 136), "CN04": (137, 147)}
BEHAVIOR_CACHE_VERSION = 'train-observed-v1'
BEHAVIOR_DIM = 64


def _quality_code(quality):
    return QUALITY_TO_INDEX.get(str(quality), QUALITY_TO_INDEX['unknown'])


def _base_text(dataset_id, node_id, frequency):
    return f"{dataset_id} load node {node_id}, sampled at {frequency} intervals."


def _pecan_metadata(source_dir):
    archive = sorted(Path(source_dir).glob('15minute_data_*.tar.gz'))[0]
    with tarfile.open(archive, 'r:gz') as tf:
        member = next(member for member in tf.getmembers() if member.name.endswith('/metadata.csv'))
        with tf.extractfile(member) as stream:
            metadata = pd.read_csv(stream)
    # The bundled metadata begins with a row describing each column.
    data_ids = pd.to_numeric(metadata['dataid'], errors='coerce')
    valid = np.isfinite(data_ids) & data_ids.mod(1).eq(0)
    metadata = metadata.loc[valid].copy()
    metadata['dataid'] = data_ids.loc[valid].astype(np.int64)
    if metadata['dataid'].duplicated().any():
        raise ValueError('Pecan Street metadata contains duplicate household IDs')
    return metadata


def _ausgrid_metadata(source_dir):
    path = next(Path(source_dir).glob('*Solar home electricity data*.csv'))
    return pd.read_csv(path, header=1, usecols=['Customer', 'Generator Capacity', 'Postcode']).drop_duplicates('Customer')


def _heew_community(node_id):
    match = re.search(r'BN(\d{3})', str(node_id))
    if not match:
        return None
    number = int(match.group(1))
    for community, (start, end) in HEEW_COMMUNITY_RANGES.items():
        if start <= number <= end:
            return community
    return None


def _eia_names(source_dir):
    mapping = {}
    path = Path(source_dir) / 'EBA-pre2019.txt'
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            record = json.loads(line)
            series_id = record.get('series_id', '')
            if series_id.endswith('.D.H') and 'Demand' in record.get('name', ''):
                code = series_id.split('.')[1]
                mapping[code] = record.get('name', '')
    return mapping


def build_semantic_texts(dataset_id, bundle, source_dir, quality):
    source_dir = Path(source_dir)
    texts = []
    metadata = None
    aux = None

    if dataset_id == 'pecan_street':
        metadata = _pecan_metadata(source_dir).set_index('dataid')
    elif dataset_id == 'ausgrid':
        metadata = _ausgrid_metadata(source_dir).set_index('Customer')
    elif dataset_id == 'bdg2':
        metadata = bundle.node_metadata.set_index('building_id') if bundle.node_metadata is not None else None
    elif dataset_id == 'eia930':
        if bundle.node_metadata is None:
            aux = _eia_names(source_dir)
        else:
            aux = bundle.node_metadata.set_index('node_id')['name'].to_dict()

    for node_id in bundle.node_ids:
        if dataset_id == 'pecan_street':
            row = metadata.loc[int(node_id)] if not metadata.empty and int(node_id) in metadata.index else None
            parts = [_base_text('Pecan Street', node_id, '15-minute')]
            if row is not None:
                for field, label in [('building_type', 'building type'), ('city', 'city'), ('state', 'state'),
                                     ('house_construction_year', 'construction year'),
                                     ('total_square_footage', 'floor area'), ('total_amount_of_pv', 'PV capacity')]:
                    value = row.get(field)
                    if pd.notna(value):
                        parts.append(f"{label}: {value}")
            text = '. '.join(parts)
        elif dataset_id == 'ausgrid':
            row = metadata.loc[int(node_id)] if not metadata.empty and int(node_id) in metadata.index else None
            parts = [_base_text('Ausgrid', node_id, '30-minute')]
            if row is not None:
                if pd.notna(row.get('Postcode')):
                    parts.append(f"postcode: {int(row['Postcode'])}")
                if pd.notna(row.get('Generator Capacity')):
                    parts.append(f"PV generator capacity: {row['Generator Capacity']} kW")
            text = '. '.join(parts)
        elif dataset_id == 'bdg2':
            row = metadata.loc[node_id] if metadata is not None and node_id in metadata.index else None
            parts = [_base_text('BDG2', node_id, 'hourly')]
            if row is not None:
                for field, label in [('primaryspaceusage', 'primary use'), ('sub_primaryspaceusage', 'sub-use'),
                                     ('site_id', 'site'), ('sqm', 'area in square metres'),
                                     ('numberoffloors', 'number of floors'), ('yearbuilt', 'year built'),
                                     ('rating', 'energy rating')]:
                    value = row.get(field)
                    if pd.notna(value):
                        parts.append(f"{label}: {value}")
            text = '. '.join(parts)
        elif dataset_id == 'i_blend':
            text = f"IBLEND campus building {node_id}, hourly whole-building electricity load."
        elif dataset_id == 'heew':
            community = _heew_community(node_id)
            text = f"HEEW whole building {node_id}."
            if community:
                text += f" Located in community {community}."
        elif dataset_id == 'eia930':
            name = aux.get(node_id, f'EIA balancing authority {node_id}') if aux else f'EIA balancing authority {node_id}'
            text = name
        elif dataset_id == 'gefcom2012':
            text = f"GEFCom2012 anonymous load zone {node_id}, hourly regional demand."
        elif dataset_id == 'pjm':
            text = f"PJM load region {node_id}, hourly regional demand."
        else:
            text = _base_text(dataset_id, node_id, 'native')
        texts.append(text)
    qualities = np.full(len(texts), _quality_code(quality), dtype=np.int64)
    return texts, qualities


def validate_observed_mask(values, mask):
    if mask is None:
        raise ValueError('canonical load requires an original observed_mask')
    mask = np.asarray(mask)
    if mask.shape != values.shape or mask.dtype != np.bool_:
        raise ValueError('observed_mask must be Boolean and match load shape')
    if np.any(mask & ~np.isfinite(values)):
        raise ValueError('observed_mask marks a nonfinite load value as observed')
    return mask


def aligned_lag_pairs(index, elapsed):
    previous = index.get_indexer(index - elapsed)
    current = np.flatnonzero(previous >= 0)
    return previous[current], current


def _behavior_training_data(load_values, timestamps, train_end, observed_mask):
    values = np.asarray(load_values)
    if values.ndim != 2 or values.shape[1] == 0 or len(timestamps) != len(values):
        raise ValueError('behavior requires aligned timestamps and a nonempty node axis')
    if not 0 < train_end <= len(values):
        raise ValueError('behavior train_end is outside the load timeline')
    train = values[:train_end]
    index = pd.DatetimeIndex(timestamps[:train_end])
    if index.hasnans or not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError('behavior timestamps must be valid, sorted and unique')
    if observed_mask is None:
        mask = np.isfinite(train)
    else:
        mask = np.asarray(observed_mask)
        if mask.shape != values.shape:
            raise ValueError('observed_mask must be Boolean and match load shape')
        mask = validate_observed_mask(train, mask[:train_end])
    return train, index, mask


def _profile(series, groups, group_count):
    counts = np.bincount(groups, minlength=group_count)
    sums = np.bincount(groups, weights=series, minlength=group_count)
    return np.divide(sums, counts, out=np.zeros(group_count), where=counts != 0)


def _observed_lag_values(series, observed, pairs):
    left, right = pairs
    valid = observed[left] & observed[right]
    return series[left[valid]], series[right[valid]]


def _lag_correlation(series, observed, pairs):
    left, right = _observed_lag_values(series, observed, pairs)
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return 0.0
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = np.sqrt(
        np.einsum('i,i->', left_centered, left_centered, optimize=False)
        * np.einsum('i,i->', right_centered, right_centered, optimize=False)
    )
    if denominator == 0:
        return 0.0
    numerator = np.einsum('i,i->', left_centered, right_centered, optimize=False)
    return float(np.clip(numerator / denominator, -1.0, 1.0))


def _behavior_descriptors(train, index, mask, steps_per_day, target_dim):
    if steps_per_day <= 0 or target_dim <= 0:
        raise ValueError('steps_per_day and behavior target_dim must be positive')
    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()
    step = aligned_lag_pairs(index, pd.Timedelta(days=1) / steps_per_day)
    day = aligned_lag_pairs(index, pd.Timedelta(days=1))
    week = aligned_lag_pairs(index, pd.Timedelta(days=7))

    behavior = np.zeros((train.shape[1], target_dim), dtype=np.float64)
    for node, observed in enumerate(mask.T):
        if not np.any(observed):
            continue
        series = train[:, node].astype(np.float64)
        values = series[observed]
        scale = values.std()
        series[observed] = (values - values.mean()) / (scale or 1.0)
        values = series[observed]
        daily = _profile(values, hour[observed], 24)
        weekly = _profile(values, dow[observed], 7)
        left, right = _observed_lag_values(series, observed, step)
        stats = [
            0.0, float(scale != 0), values.min(), values.max(),
            np.percentile(values, 90) - np.percentile(values, 10),
            np.abs(right - left).mean() if len(left) else 0.0,
            _lag_correlation(series, observed, day),
            _lag_correlation(series, observed, week),
        ]
        descriptor = np.concatenate([daily, weekly, stats])[:target_dim]
        behavior[node, :len(descriptor)] = descriptor
    mean = behavior.mean(axis=0, keepdims=True)
    scale = behavior.std(axis=0, keepdims=True)
    scale[scale == 0] = 1.0
    return ((behavior - mean) / scale).astype(np.float32)


def build_behavior_descriptors(load_values, timestamps, train_end, target_dim=BEHAVIOR_DIM,
                               *, steps_per_day=24, observed_mask=None):
    """Build descriptors from observed training values on their original time grid."""
    train, index, mask = _behavior_training_data(load_values, timestamps, train_end, observed_mask)
    return _behavior_descriptors(train, index, mask, steps_per_day, target_dim)


def _array_cache(path, shape=None):
    try:
        values = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    if not isinstance(values, np.ndarray):
        values.close()
        return None
    if values.dtype != np.float32 or (shape is not None and values.shape != shape):
        return None
    return values if np.isfinite(values).all() else None


def _save_array_atomic(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            np.save(handle, values, allow_pickle=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _cached_behavior(output_dir, bundle, train_end, steps_per_day):
    if bundle.observed_mask is None:
        raise ValueError('canonical load requires an original observed_mask')
    train, index, mask = _behavior_training_data(bundle.load, bundle.timestamps, train_end,
                                                 bundle.observed_mask)
    metadata = {
        'version': BEHAVIOR_CACHE_VERSION, 'train_end': train_end,
        'node_ids': list(bundle.node_ids), 'timestamp_dtype': str(index.dtype),
        'steps_per_day': steps_per_day, 'dimension': BEHAVIOR_DIM,
    }
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode('utf-8'))
    digest.update(index.asi8.astype('<i8', copy=False).tobytes())
    for start in range(0, train_end, 4096):
        observed = mask[start:start + 4096]
        observed_values = np.zeros(observed.shape, dtype='<f8')
        np.copyto(observed_values, train[start:start + 4096], where=observed)
        digest.update(observed.tobytes())
        digest.update(observed_values.tobytes())

    key = digest.hexdigest()
    path = output_dir / 'behavior' / BEHAVIOR_CACHE_VERSION / f'{key}.npy'
    behavior = _array_cache(path, (train.shape[1], BEHAVIOR_DIM))
    if behavior is None:
        behavior = _behavior_descriptors(train, index, mask, steps_per_day, BEHAVIOR_DIM)
        _save_array_atomic(path, behavior)
    return behavior, key


def _hash_embedding(text, dim=768):
    vector = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode('utf-8')).digest()
        index = int.from_bytes(digest[:4], 'little') % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def build_bert_embeddings(texts, model_name='bert-base-uncased', batch_size=32, device=None, *, revision=None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision)
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors='pt')
            encoded = {key: value.to(device) for key, value in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            mask = encoded['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            outputs.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(outputs)


def _cached_embeddings(output_dir, texts, encoder, model=None, revision=None, *, allow_hash_fallback=False):
    metadata = {'encoder': encoder, 'model': model, 'revision': revision}
    digest_input = json.dumps(metadata | {'texts': texts}, sort_keys=True).encode('utf-8')
    key = hashlib.sha256(digest_input).hexdigest()
    path = output_dir / 'embeddings' / f'{key}.npy'
    values = _array_cache(path)
    if values is None or values.ndim != 2 or len(values) != len(texts):
        if encoder == 'bert_mean_pool_v1':
            try:
                values = build_bert_embeddings(texts, model, revision=revision)
            except Exception:
                if not allow_hash_fallback:
                    raise
                return _cached_embeddings(output_dir, texts, 'hash_v1')
        else:
            values = np.vstack([_hash_embedding(text) for text in texts])
        _save_array_atomic(path, values)
    return values, metadata | {'cache_key': key}


def _semantic_embeddings(output_dir, texts, semantic_cfg, allow_hash_fallback):
    force_hash = os.environ.get('MMLF_USE_HASH_SEMANTIC', '0') == '1'
    if force_hash:
        if not allow_hash_fallback:
            raise ValueError('MMLF_USE_HASH_SEMANTIC conflicts with strict BERT mode')
        return _cached_embeddings(output_dir, texts, 'hash_v1')

    model = semantic_cfg.get('model', 'bert-base-uncased')
    revision = semantic_cfg.get('revision')
    if allow_hash_fallback and 'model' not in semantic_cfg and revision is None:
        try:
            legacy_texts = json.loads((output_dir / 'texts.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            legacy_texts = None
        if legacy_texts == texts:
            values = _array_cache(output_dir / 'semantic.npy', (len(texts), 768))
            if values is not None:
                return values, {'encoder': 'legacy_unverified', 'cache_key': None}
    return _cached_embeddings(output_dir, texts, 'bert_mean_pool_v1', model, revision,
                              allow_hash_fallback=allow_hash_fallback)


def ensure_semantic_assets(dataset_id, bundle, source_dir, processed_dir, cfg, train_end,
                           allow_hash_fallback=True, *, return_metadata=False):
    output_dir = Path(processed_dir) / 'semantic' / dataset_id
    steps_per_day = int(cfg.get('steps_per_day', 24))
    behavior, behavior_key = _cached_behavior(output_dir, bundle, train_end, steps_per_day)
    semantic_cfg = cfg.get('semantic', {})
    texts, qualities = build_semantic_texts(dataset_id, bundle, source_dir,
                                            semantic_cfg.get('quality', 'identity'))
    semantic, provenance = _semantic_embeddings(output_dir, texts, semantic_cfg, allow_hash_fallback)
    if return_metadata:
        return semantic, qualities, behavior, {
            'texts': tuple(texts), 'semantic': provenance,
            'behavior': {'version': BEHAVIOR_CACHE_VERSION, 'cache_key': behavior_key},
        }
    return semantic, qualities, behavior
