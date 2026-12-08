from pathlib import Path

from .tabular import (AusgridAdapter, BDG2Adapter, EIA930Adapter, GEFCom2012Adapter,
                      HEEWAdapter, IBlendAdapter, PecanStreetAdapter, PJMAdapter,
                      UCIELDAdapter)

ADAPTERS = {"uci_eld": UCIELDAdapter, "pecan_street": PecanStreetAdapter,
            "ausgrid": AusgridAdapter, "bdg2": BDG2Adapter,
            "i_blend": IBlendAdapter, "heew": HEEWAdapter,
            "gefcom2012": GEFCom2012Adapter, "pjm": PJMAdapter,
            "eia930": EIA930Adapter}


def list_dataset_ids(): return sorted(ADAPTERS)


def create_adapter(dataset_id: str, source_dir: str | Path, options=None):
    if dataset_id not in ADAPTERS:
        raise KeyError(f"unknown dataset {dataset_id!r}; available={list_dataset_ids()}")
    return ADAPTERS[dataset_id](source_dir, options=options)


def load_benchmark_bundle(dataset_id, source_dir, options=None):
    return create_adapter(dataset_id, source_dir, options=options).load()
