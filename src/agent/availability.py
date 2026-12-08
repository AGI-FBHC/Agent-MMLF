"""Availability-aware MMLF and the fixed BDG2 historical temperature protocol."""

from __future__ import annotations

from enum import IntEnum
from hashlib import sha256
from itertools import product

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from datetime import timedelta

from ..models.mmlf_net import MMLF
HOUR = timedelta(hours=1)
GAP_OFFSETS = ((-48, -44), (-12, -8))
from .contracts import BDG2_TEMPERATURE_COLUMNS, InputStatus


class AvailabilityState(IntEnum):
    OBSERVED = 0
    RESTORED = 1
    ESTIMATED = 2
    UNKNOWN = 3


class View(IntEnum):
    TEMPORAL = 0
    EXOGENOUS = 1
    SPATIAL = 2
    SEMANTIC = 3


def temperature_input_state(status: InputStatus) -> AvailabilityState:
    return {
        InputStatus.ORIGINAL: AvailabilityState.OBSERVED,
        InputStatus.RETRIEVED: AvailabilityState.RESTORED,
        InputStatus.ESTIMATE: AvailabilityState.ESTIMATED,
        InputStatus.UNKNOWN: AvailabilityState.UNKNOWN,
        InputStatus.CONFLICT: AvailabilityState.UNKNOWN,
    }[status]


def _state_embedding(feature_dim):
    embedding = nn.Embedding(len(AvailabilityState), feature_dim, padding_idx=AvailabilityState.OBSERVED)
    with torch.no_grad():
        embedding.weight[1:].normal_(std=0.02)
    return embedding


class AvailabilityMMLF(MMLF):
    """Four VIM paths, MVCM and MSLLM with learned availability representations.

    `view_status` is an optional [B, L, 4] tensor in View order. `temperature_status`
    is a [B, L] tensor required when temperature columns are configured. Both use
    AvailabilityState codes. Full-view UNKNOWN replaces that VIM representation
    with a learned token. Masking semantic VIM also disables its temporal FiLM at
    the corresponding steps. A cached semantic-derived graph can still enter an
    available spatial path. Masking temporal VIM likewise leaves the independent
    spatial and behavior inputs in scope.
    """

    def __init__(self, *, temperature_columns=(), future_calendar_dim=None, **kwargs):
        super().__init__(**kwargs)
        self.temperature_columns = tuple(temperature_columns)
        exog_dim = self.exog_view.exog_dim
        if (len(set(self.temperature_columns)) != len(self.temperature_columns)
                or any(type(column) is not int or not 0 <= column < exog_dim for column in self.temperature_columns)):
            raise ValueError("temperature columns must be unique historical exogenous column indices")
        future_projection = self.msllm.future_exog_projection
        if future_calendar_dim is not None and (
            type(future_calendar_dim) is not int or future_projection is None
            or not 0 <= future_calendar_dim <= future_projection.in_features
        ):
            raise ValueError("future calendar width must fit the MSLLM future input projection")
        self.future_calendar_dim = future_calendar_dim
        self.view_availability = nn.ModuleList([_state_embedding(self.feature_dim) for _ in View])
        self.temperature_availability = _state_embedding(self.feature_dim) if self.temperature_columns else None
        columns = torch.zeros(exog_dim, dtype=torch.bool)
        columns[list(self.temperature_columns)] = True
        self.register_buffer("_temperature_mask", columns, persistent=False)

    @staticmethod
    def _validate_status(states, shape, device, name):
        if (not torch.is_tensor(states) or states.shape != shape
                or states.dtype != torch.long or states.device != device):
            raise ValueError(f"{name} must have shape {tuple(shape)} and dtype torch.long on the batch device")

    def forward(self, batch_data, return_quantiles=False, return_aux=False):
        history, exog, spatial = (batch_data[key] for key in ("history", "exog", "spatial"))
        batch_size, history_length = history.shape[:2]
        node_count = spatial.size(1)
        view_shape = (batch_size, history_length, len(View))
        view_status = batch_data.get("view_status")
        if view_status is None:
            view_status = history.new_zeros(view_shape, dtype=torch.long)
        self._validate_status(view_status, view_shape, history.device, "view_status")

        semantic = batch_data.get("semantic")
        if semantic is None:
            semantic = self.missing_semantic.expand(batch_size, node_count, -1)
            view_status = view_status.clone()
            view_status[..., View.SEMANTIC] = AvailabilityState.UNKNOWN
        elif semantic.ndim == 2:
            semantic = semantic.unsqueeze(0).expand(batch_size, -1, -1)

        unknown = view_status == AvailabilityState.UNKNOWN
        temporal_unknown, exog_unknown, spatial_unknown, semantic_unknown = unknown.unbind(dim=-1)
        semantic_missing = semantic_unknown.all(dim=1)
        semantic = semantic.masked_fill(semantic_missing[:, None, None], 0.0)
        quality = batch_data.get("semantic_quality")
        if quality is None:
            quality = history.new_full((node_count,), 3, dtype=torch.long)
        if quality.ndim == 1:
            quality = quality.unsqueeze(0).expand(batch_size, -1)
        quality = quality.masked_fill(semantic_missing[:, None], 3)
        target_node = batch_data.get("target_node")
        if torch.is_tensor(target_node) and target_node.numel() and bool((target_node < 0).all()):
            target_node = None
        semantic_sequence, (gamma, beta), semantic_nodes, behavior_nodes = self.semantic_view(
            semantic, semantic_quality=quality, target_node=target_node,
            num_nodes=node_count, behavior=batch_data.get("behavior"),
        )

        # Temporal and spatial encoders mix steps, so remove hidden values before encoding.
        temporal = self.temporal_view(history.masked_fill(temporal_unknown.unsqueeze(-1), 0.0))
        modulated = temporal * gamma.unsqueeze(1) + beta.unsqueeze(1)
        temporal = torch.where(semantic_unknown.unsqueeze(-1), temporal, modulated)
        spatial_mask = spatial_unknown[:, None, :]
        if spatial.ndim == 4:
            spatial_mask = spatial_mask.unsqueeze(-1)
        spatial_feature = self.spatial_view(
            spatial.masked_fill(spatial_mask, 0.0), adjacency=batch_data.get("adjacency"), target_node=target_node,
        )

        exog = exog.masked_fill(exog_unknown.unsqueeze(-1), 0.0)
        temperature_status = batch_data.get("temperature_status")
        if self.temperature_availability is not None:
            self._validate_status(temperature_status, (batch_size, history_length), history.device, "temperature_status")
            missing_temperature = (temperature_status == AvailabilityState.UNKNOWN).unsqueeze(-1)
            exog = exog.masked_fill(missing_temperature & self._temperature_mask, 0.0)
        elif temperature_status is not None:
            raise ValueError("temperature_status requires configured temperature columns")
        exogenous = self.exog_view(exog)
        if self.temperature_availability is not None:
            exogenous = exogenous + self.temperature_availability(temperature_status)

        views = (temporal, exogenous, spatial_feature, semantic_sequence)
        encoded = [
            feature.masked_fill(unknown[..., view, None], 0.0) + self.view_availability[view](view_status[..., view])
            for view, feature in zip(View, views)
        ]
        future = batch_data.get("future_exog")
        if future is not None and self.future_calendar_dim is not None:
            cutoff = self.future_calendar_dim
            future = torch.cat((future[..., :cutoff], torch.zeros_like(future[..., cutoff:])), dim=-1)
        outputs = self.msllm(self.mvcm(encoded), future_exog=future, return_quantiles=return_quantiles)
        if not return_aux:
            return outputs

        # Behavior alignment requires an available semantic representation for each included sample.
        if bool(semantic_missing.any()):
            semantic_nodes = semantic_nodes[~semantic_missing]
            if behavior_nodes is not None:
                behavior_nodes = behavior_nodes[~semantic_missing] if semantic_nodes.size(0) else None
        return outputs, {"semantic_nodes": semantic_nodes, "behavior_nodes": behavior_nodes, "target_node": target_node}


TEMPERATURE_SLICE = slice(BDG2_TEMPERATURE_COLUMNS[0], BDG2_TEMPERATURE_COLUMNS[-1] + 1)
_OBSERVED_BUCKETS = 6
_FULL_HISTORICAL_EXOG_BUCKET = _OBSERVED_BUCKETS
_GAP_PATTERNS = tuple(product((AvailabilityState.RESTORED, AvailabilityState.ESTIMATED, AvailabilityState.UNKNOWN),
                              repeat=len(GAP_OFFSETS)))
_BUCKET_COUNT = _OBSERVED_BUCKETS + 1 + len(_GAP_PATTERNS)


def availability_training_protocol(seed, *, dataset="bdg2"):
    """Serialize the predeclared augmentation used by the fixed A1 checkpoint."""
    return {
        "id": f"{dataset}_historical_availability_v1",
        "seed": seed,
        "assignment": "first eight SHA256 bytes of '<seed>:<window start row>', big-endian modulo bucket count",
        "native_buckets": _OBSERVED_BUCKETS,
        "full_historical_exogenous_unknown_buckets": 1,
        "gap_patterns": [[state.name.lower() for state in pattern] for pattern in _GAP_PATTERNS],
        "gap_offsets_hours": GAP_OFFSETS,
        "state_codes": {state.name.lower(): int(state) for state in AvailabilityState},
        "view_order": [view.name.lower() for view in View],
        "natural_temperature": "observed archive rows, up to four row-wise forward fills marked estimated, then unknown",
        "injected_temperature": "only fully observed gaps; simulated restoration retains the original value; "
                                "estimated uses the preceding observed hour when present",
        "full_view_scope": "only the historical exogenous VIM path is withheld in full-view training",
    }


def temperature_statuses(dataset, archive, *, stop=None) -> torch.Tensor:
    """Align archive provenance to canonical rows, optionally restricted to the training segment."""
    archive.validate_alignment(dataset)
    series = archive.by_site[archive.site].reindex(dataset.timestamps[:stop])
    observed = np.isfinite(series.to_numpy(dtype=np.float64))
    filled = series.where(observed).ffill(limit=4).notna().to_numpy()
    states = np.full(len(series), AvailabilityState.UNKNOWN, dtype=np.int64)
    states[filled] = AvailabilityState.ESTIMATED
    states[observed] = AvailabilityState.OBSERVED
    return torch.from_numpy(states)


class WeatherAvailabilityDataset(Dataset):
    """Add provenance to canonical samples and simulate fixed train-only history gaps."""

    def __init__(self, base_dataset, archive, *, training_cutoff=None, training_seed=None):
        if (training_cutoff is None) != (training_seed is None):
            raise ValueError("training availability requires both a cutoff and an augmentation seed")
        self.base = base_dataset
        self.training_seed = training_seed
        self.training_end = None
        if training_cutoff is not None:
            cutoff = pd.Timestamp(training_cutoff)
            training_end = int(self.base.timestamps.searchsorted(cutoff))
            if not 0 < training_end < len(self.base.timestamps) or self.base.timestamps[training_end] != cutoff:
                raise ValueError("training cutoff must be the first held-out timestamp on the canonical clock")
            if self.base.seq_len <= -min(start for start, _ in GAP_OFFSETS):
                raise ValueError("training window must include all gap offsets and their preceding hour")
            self.training_end = training_end
        self.temperature_columns = slice(archive.columns[0], archive.columns[-1] + 1)
        self.temperature_states = temperature_statuses(self.base, archive, stop=self.training_end)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        _, start = self.base._locate(index)
        end = start + self.base.seq_len
        if self.training_end is not None and end + self.base.pred_len > self.training_end:
            raise ValueError("availability augmentation can only read training windows and training targets")
        sample = self.base[index]
        states = self.temperature_states[start:end].clone()
        view_status = torch.zeros((self.base.seq_len, len(View)), dtype=torch.long)
        exog = sample["exog"].clone()
        if self.training_seed is not None:
            self._augment(start, states, exog, view_status)
        exog[:, self.temperature_columns].masked_fill_((states == AvailabilityState.UNKNOWN).unsqueeze(-1), 0.0)
        return dict(sample, exog=exog, temperature_status=states, view_status=view_status)

    def _augment(self, start, states, exog, view_status):
        digest = sha256(f"{self.training_seed}:{start}".encode("ascii")).digest()
        bucket = int.from_bytes(digest[:8], "big") % _BUCKET_COUNT
        if bucket < _OBSERVED_BUCKETS:
            return
        if bucket == _FULL_HISTORICAL_EXOG_BUCKET:
            view_status[:, View.EXOGENOUS] = AvailabilityState.UNKNOWN
            states.fill_(AvailabilityState.UNKNOWN)
            exog.zero_()
            return
        pattern = _GAP_PATTERNS[bucket - _FULL_HISTORICAL_EXOG_BUCKET - 1]
        length = self.base.seq_len
        for (gap_start, gap_end), state in zip(GAP_OFFSETS, pattern):
            left, right = length + gap_start, length + gap_end
            if not bool((states[left:right] == AvailabilityState.OBSERVED).all()):
                continue
            timestamps = self.base.timestamps[start + left - 1:start + right]
            # Prevent an ostensibly contiguous outage from spanning an irregular clock interval.
            if not ((timestamps[1:] - timestamps[:-1]) == HOUR).all():
                continue
            if state == AvailabilityState.ESTIMATED:
                if states[left - 1] == AvailabilityState.OBSERVED:
                    exog[left:right, self.temperature_columns] = exog[left - 1, self.temperature_columns]
                else:
                    state = AvailabilityState.UNKNOWN
            states[left:right] = state


def with_weather_availability(loader, archive, *, training_cutoff=None, training_seed=None) -> DataLoader:
    """Attach availability to a canonical loader without altering its sample order or batching."""
    dataset = WeatherAvailabilityDataset(loader.dataset, archive,
                                         training_cutoff=training_cutoff, training_seed=training_seed)
    return DataLoader(dataset, batch_sampler=loader.batch_sampler, collate_fn=loader.collate_fn,
                      num_workers=loader.num_workers, pin_memory=loader.pin_memory)


bdg2_temperature_statuses = temperature_statuses
BDG2AvailabilityDataset = WeatherAvailabilityDataset
with_bdg2_availability = with_weather_availability
