from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from .base import DatasetAdapter, DatasetBundle
from .common import calendar_features, safe_time_fill


def _ordered_frame(frame):
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index(kind="stable")
    if frame.index.has_duplicates:
        frame = frame[~frame.index.duplicated(keep="first")]
    return frame


def _training_frame(frame, train_ratio):
    train_end = int(len(frame) * train_ratio)
    if not 0 < train_end < len(frame):
        raise ValueError("canonical_train_ratio leaves an empty chronological partition")
    return frame.iloc[:train_end]


def _bundle(dataset_id, frame, metadata=None):
    frame = _ordered_frame(frame)
    frame, observed = safe_time_fill(frame)
    exog, names = calendar_features(pd.DatetimeIndex(frame.index))
    return DatasetBundle(dataset_id, pd.DatetimeIndex(frame.index),
                         frame.to_numpy(dtype=np.float32), [str(c) for c in frame.columns],
                         exog, names, observed.to_numpy(dtype=bool), metadata)


class UCIELDAdapter(DatasetAdapter):
    dataset_id = "uci_eld"
    def required_files(self): return ["electricity_load_2011_2014_full.parquet"]
    def load(self, sample_rows=None):
        path = self.source_dir / "electricity_load_2011_2014_full.parquet"
        if sample_rows:
            import pyarrow.parquet as pq
            frame = pq.ParquetFile(path).read_row_group(0).to_pandas().iloc[:sample_rows]
        else:
            frame = pd.read_parquet(path)
        frame.index = pd.to_datetime(frame.pop("datetime"))
        return _bundle(self.dataset_id, frame)


class PecanStreetAdapter(DatasetAdapter):
    dataset_id = "pecan_street"
    def required_files(self): return ["15minute_data_*.tar.gz"]
    def load(self, sample_rows=None):
        archive = sorted(self.source_dir.glob("15minute_data_*.tar.gz"))[0]
        with tarfile.open(archive, "r:gz") as tf:
            member = next(m for m in tf.getmembers() if m.name.endswith(".csv") and "metadata" not in m.name)
            with tf.extractfile(member) as stream:
                data = pd.read_csv(stream, usecols=["dataid", "local_15min", "grid"], nrows=sample_rows)
        data["local_15min"] = pd.to_datetime(data["local_15min"], utc=True)
        return _bundle(self.dataset_id, data.pivot_table(index="local_15min", columns="dataid",
                                                          values="grid", aggfunc="first"))


class AusgridAdapter(DatasetAdapter):
    dataset_id = "ausgrid"
    def required_files(self): return ["*Solar home electricity data*.csv"]
    def load(self, sample_rows=None):
        path = next(self.source_dir.glob("*Solar home electricity data*.csv"))
        require_actual = self.options.get("require_actual_rows", False)
        readers = {"converters": {"Row Quality": str}} if require_actual else {}
        data = pd.read_csv(path, header=1, nrows=sample_rows, **readers)
        data = data.loc[data["Consumption Category"].astype(str).str.upper().eq("CL")].copy()
        value_cols = [c for c in data.columns if ":" in str(c)]
        metadata = None
        if require_actual:
            if "Row Quality" not in data:
                raise ValueError("Ausgrid actual_rows requires the publisher's Row Quality column")
            quality = data["Row Quality"].str.strip().str.upper()
            if not quality.isin(["", "NA"]).all():
                raise ValueError("Ausgrid Row Quality must be blank or NA")
            non_actual = quality.eq("NA")
            metadata = (non_actual.groupby(data["Customer"]).sum()
                        .rename("publisher_nonactual_rows").reset_index())
            # The release does not identify which individual intervals in an NA row were replaced.
            data.loc[non_actual, value_cols] = np.nan
        long = data.melt(id_vars=["Customer", "date"], value_vars=value_cols,
                         var_name="clock", value_name="load")
        clock = long["clock"].astype(str).str.strip()
        clock = clock.where(clock.str.count(":") == 2, clock + ":00")
        elapsed = pd.to_timedelta(clock)
        # The last interval on a source date ends at the following midnight.
        elapsed = elapsed.mask(elapsed.eq(pd.Timedelta(0)), pd.Timedelta(days=1))
        long["timestamp"] = pd.to_datetime(long["date"], dayfirst=True) + elapsed
        frame = long.pivot_table(index="timestamp", columns="Customer", values="load",
                                 aggfunc="first", dropna=not require_actual)
        return _bundle(self.dataset_id, frame, metadata)


class BDG2Adapter(DatasetAdapter):
    dataset_id = "bdg2"
    def required_files(self): return ["electricity_cleaned.csv", "metadata.csv"]

    @staticmethod
    def _site_cohort(frame, metadata, site_id):
        if not isinstance(site_id, str) or not site_id.strip():
            raise ValueError("BDG2 site_id must be a nonempty string")
        required = {"building_id", "site_id", "timezone"}
        missing = required.difference(metadata.columns)
        if missing:
            raise ValueError(f"BDG2 site selection requires metadata columns {sorted(missing)}")
        site = metadata.loc[metadata["site_id"].eq(site_id)]
        if site.empty:
            raise ValueError(f"unknown BDG2 site_id {site_id!r}")
        if site["building_id"].isna().any():
            raise ValueError(f"BDG2 site {site_id!r} has missing building IDs")
        site = site.loc[site["building_id"].isin(frame.columns)]
        if site.empty:
            raise ValueError(f"BDG2 site {site_id!r} has no electricity meters")
        building_ids = site["building_id"]
        if metadata.loc[metadata["building_id"].isin(building_ids), "building_id"].duplicated().any():
            raise ValueError(f"BDG2 site {site_id!r} has ambiguous building IDs")
        timezones = site["timezone"]
        timezone = timezones.iloc[0]
        if timezones.isna().any() or timezones.nunique() != 1 or not isinstance(timezone, str) or not timezone.strip():
            raise ValueError(f"BDG2 site {site_id!r} must have one time zone for its electricity meters")
        try:
            pd.Timestamp("2000-01-01 12:00").tz_localize(timezone)
        except (KeyError, ValueError) as error:
            raise ValueError(f"BDG2 site {site_id!r} has invalid time zone {timezone!r}") from error
        return frame.loc[:, frame.columns.isin(building_ids)], site

    def load(self, sample_rows=None):
        frame = pd.read_csv(self.source_dir / "electricity_cleaned.csv", index_col=0, nrows=sample_rows)
        frame.index = pd.to_datetime(frame.index)
        metadata = pd.read_csv(self.source_dir / "metadata.csv")
        site_id = self.options.get("site_id")
        if site_id is not None:
            frame, metadata = self._site_cohort(frame, metadata, site_id)
        minimum = float(self.options.get("minimum_coverage", 0.95))
        train_ratio = self.options.get("canonical_train_ratio")
        if train_ratio is None:
            observed = frame.notna()
        else:
            frame = _ordered_frame(frame)
            observed = np.isfinite(_training_frame(frame, train_ratio))
        keep = observed.columns[observed.mean() >= minimum]
        if site_id is not None and len(keep) == 0:
            raise ValueError(f"BDG2 site {site_id!r} has no electricity meters meeting coverage {minimum}")
        return _bundle(self.dataset_id, frame.loc[:, keep],
                       metadata[metadata["building_id"].isin(keep)])


class GEFCom2012Adapter(DatasetAdapter):
    dataset_id = "gefcom2012"
    def required_files(self): return ["Load/Load_history.csv"]
    def load(self, sample_rows=None):
        data = pd.read_csv(self.source_dir / "Load" / "Load_history.csv", nrows=sample_rows)
        hours = [f"h{i}" for i in range(1, 25)]
        long = data.melt(id_vars=["zone_id", "year", "month", "day"], value_vars=hours,
                         var_name="clock", value_name="load")
        long["hour"] = long["clock"].str[1:].astype(int) - 1
        long["timestamp"] = pd.to_datetime(long[["year", "month", "day", "hour"]])
        long["load"] = pd.to_numeric(long["load"].astype(str).str.replace(",", ""), errors="coerce")
        return _bundle(self.dataset_id, long.pivot_table(index="timestamp", columns="zone_id",
                                                          values="load", aggfunc="first"))


class PJMAdapter(DatasetAdapter):
    dataset_id = "pjm"
    default_regions = ["AEP", "COMED", "DAYTON", "DEOK", "DOM", "DUQ",
                       "EKPC", "FE", "PJME", "PJMW"]
    def required_files(self): return ["AEP_hourly.csv", "PJME_hourly.csv"]
    def load(self, sample_rows=None):
        series = []
        regions = self.options.get("regions", self.default_regions)
        for region in regions:
            path = self.source_dir / f"{region}_hourly.csv"
            if not path.exists(): continue
            data = pd.read_csv(path)
            if data.shape[1] < 2: continue
            s = pd.Series(pd.to_numeric(data.iloc[:, 1], errors="coerce").values,
                          index=pd.to_datetime(data.iloc[:, 0]),
                          name=path.stem.replace("_hourly", ""))
            series.append(s[~s.index.duplicated(keep="first")])
        frame = pd.concat(series, axis=1, join="inner")
        if sample_rows: frame = frame.iloc[:sample_rows]
        return _bundle(self.dataset_id, frame)


class EIA930Adapter(DatasetAdapter):
    dataset_id = "eia930"
    def required_files(self): return ["EBA-pre2019.txt"]
    def load(self, sample_rows=None):
        records = []
        with (self.source_dir / "EBA-pre2019.txt").open("r", encoding="utf-8") as fh:
            for line in fh:
                record = json.loads(line)
                if record.get("series_id", "").endswith(".D.H") and "Demand" in record.get("name", ""):
                    records.append(record)
        if not records: raise ValueError("no UTC hourly demand series (*.D.H) found")
        series = []
        for record in records:
            # EIA stores each series newest-first. Sampling from the front keeps
            # all balancing authorities in the same recent time range.
            points = record["data"][:sample_rows] if sample_rows else record["data"]
            idx = pd.to_datetime([p[0] for p in points], format="%Y%m%dT%H", utc=True)
            values = pd.to_numeric([p[1] for p in points], errors="coerce")
            item = pd.Series(values, index=idx, name=record["series_id"].split(".")[1], dtype=np.float64)
            series.append(item[~item.index.duplicated(keep="first")])
        recency_hours = float(self.options.get("endpoint_tolerance_hours", 24))
        recency = pd.Timedelta(hours=recency_hours)
        train_ratio = self.options.get("canonical_train_ratio")
        if train_ratio is None:
            latest = max(item.index.max() for item in series)
            series = [item for item in series if item.index.max() >= latest - recency]
        # A strict inner join collapses the dataset because individual BAs have
        # occasional missing hours. Retain the union and let the canonical
        # forward-only fill preserve an observation mask without future leakage.
        frame = _ordered_frame(pd.concat(series, axis=1, join="outer"))
        minimum = float(self.options.get("minimum_coverage", 0.90))
        if train_ratio is None:
            eligible = frame.notna().mean() >= minimum
        else:
            observed = np.isfinite(_training_frame(frame, train_ratio))
            recent = observed.loc[observed.index >= observed.index[-1] - recency].any()
            eligible = (observed.mean() >= minimum) & recent
        keep = frame.columns[eligible]
        names = {record["series_id"].split(".")[1]: record["name"] for record in records}
        metadata = pd.DataFrame({"node_id": keep, "name": [names[node] for node in keep]})
        return _bundle(self.dataset_id, frame.loc[:, keep], metadata)


class IBlendAdapter(DatasetAdapter):
    dataset_id = "i_blend"

    def _quarter_hour_source(self):
        filename = self.options.get("quarter_hour_file")
        fingerprint = self.options.get("quarter_hour_sha256")
        if filename is None and fingerprint is None:
            return None
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".parquet"):
            raise ValueError("I-BLEND quarter_hour_file must be a parquet filename within the source directory")
        if filename == "IBlend-1H.parquet":
            raise ValueError("I-BLEND quarter_hour_file must be different from the hourly source")
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64
                or any(digit not in "0123456789abcdef" for digit in fingerprint.lower())):
            raise ValueError("I-BLEND complete-quarter evaluation requires quarter_hour_sha256")
        return self.source_dir / filename, fingerprint.lower()

    def required_files(self):
        source = self._quarter_hour_source()
        return ["IBlend-1H.parquet", source[0].name] if source is not None else ["IBlend-1H.parquet"]

    @staticmethod
    def _keep_complete_hours(frame, source):
        path, expected_sha256 = source
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != expected_sha256:
                raise ValueError("I-BLEND quarter-hour source SHA256 does not match its pinned release")
            stream.seek(0)
            quarters = pd.read_parquet(stream, columns=frame.columns.tolist())
        quarter_times = pd.DatetimeIndex(pd.to_datetime(quarters.index))
        if (quarter_times.hasnans or quarter_times.has_duplicates or quarter_times.tz != frame.index.tz
                or not quarter_times.equals(quarter_times.floor("15min"))):
            raise ValueError("I-BLEND quarter-hour timestamps must be unique and align to the hourly source clock")
        quarters.index = quarter_times
        resampled = quarters.where(np.isfinite(quarters)).resample("h")
        reconstructed = resampled.sum(min_count=1).reindex(frame.index).loc[:, frame.columns]
        if not np.allclose(reconstructed.to_numpy(), frame.to_numpy(), rtol=1e-7, atol=1e-7, equal_nan=True):
            raise ValueError("I-BLEND hourly values do not match sums from the pinned quarter-hour source")
        return frame.where(resampled.count().reindex(frame.index).eq(4))

    def load(self, sample_rows=None):
        path = self.source_dir / "IBlend-1H.parquet"
        if sample_rows:
            import pyarrow.parquet as pq
            frame = pq.ParquetFile(path).read_row_group(0).to_pandas().iloc[:sample_rows]
        else:
            frame = pd.read_parquet(path)
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index))
        quarter_hour_source = self._quarter_hour_source()
        if quarter_hour_source is not None:
            frame = self._keep_complete_hours(frame, quarter_hour_source)
        # EnergyBench exposes main and backup meters separately. The publication
        # defines seven buildings, so combine the two hostel feeds explicitly.
        frame["Boys"] = frame.pop("Boys_main") + frame.pop("Boys_backup")
        frame["Girls"] = frame.pop("Girls_main") + frame.pop("Girls_backup")
        return _bundle(self.dataset_id, frame)


class HEEWAdapter(DatasetAdapter):
    """HEEW building-electricity reader for the full release and legacy Mini data."""
    dataset_id = "heew"

    def required_files(self):
        if self.options.get("source_table") == "raw":
            if self.source_dir.name == "raw data":
                return ["BN001_energy.csv"]
            return ["**/raw data/BN001_energy.csv"]
        return ["**/BN001_energy.csv"]

    @staticmethod
    def _find_column(data, candidates):
        lookup = {str(column).strip().lower(): column for column in data.columns}
        for candidate in candidates:
            match = lookup.get(candidate.strip().lower())
            if match is not None:
                return match
        return None

    def _source_files(self):
        table = self.options.get("source_table", "cleaned")
        if table == "raw":
            dirs = [self.source_dir] if self.source_dir.name == "raw data" else self.source_dir.glob("**/raw data")
            sources = [sorted(path.glob("BN*_energy.csv")) for path in dirs if path.is_dir()]
            sources = [files for files in sources if files]
            if len(sources) != 1:
                raise ValueError("HEEW raw source must contain one release directory with BN*_energy.csv files")
            return sources[0], "raw"
        if table != "cleaned":
            raise ValueError("HEEW source_table must be 'raw' or 'cleaned'")
        # The official Figshare release contains both raw and cleaned copies.
        # Prefer the cleaned table exactly once per building.
        cleaned_dirs = sorted(
            (path for path in self.source_dir.glob("**/cleaned data") if path.is_dir()),
            key=lambda path: len(path.parts),
        )
        if cleaned_dirs:
            files = sorted(cleaned_dirs[0].glob("BN*_energy.csv"))
            if files:
                return files, "cleaned"
        return sorted(self.source_dir.glob("**/BN*_energy.csv")), "source"

    def _filter_raw_electricity(self, frame):
        train_ratio = float(self.options.get("canonical_train_ratio", 0.8))
        multiplier = float(self.options.get("raw_upper_quartile_multiplier", 5.0))
        if not np.isfinite(multiplier) or multiplier < 1:
            raise ValueError("HEEW raw_upper_quartile_multiplier must be finite and at least 1")
        frame = _ordered_frame(frame)
        frame = frame.where(np.isfinite(frame) & frame.ge(0))
        train = _training_frame(frame, train_ratio)
        # Fit the release's high-spike rule using only the training partition.
        quartile = train.quantile(0.75)
        ceilings = quartile.where(quartile.gt(0)) * multiplier
        frame = frame.mask(frame.gt(ceilings, axis="columns"))
        return frame, ceilings

    def load(self, sample_rows=None):
        files, source_table = self._source_files()
        if not files:
            raise FileNotFoundError(f"no HEEW BN*_energy.csv files in {self.source_dir}")
        target = self.options.get("target_column", "Electricity [kW]")
        series = []
        for path in files:
            data = pd.read_csv(path, nrows=sample_rows)
            time_columns = [
                self._find_column(data, ["year", "Year"]),
                self._find_column(data, ["month", "Month"]),
                self._find_column(data, ["day", "Day"]),
                self._find_column(data, ["hour", "Hour"]),
            ]
            target_column = self._find_column(
                data,
                [target, "Electricity [kW]", "Electricity", "electricity"],
            )
            missing = []
            if any(column is None for column in time_columns):
                missing.append("Year/Month/Day/Hour")
            if target_column is None:
                missing.append(target)
            if missing:
                raise ValueError(f"{path.name}: missing columns {missing}")
            timestamp = pd.to_datetime(data[time_columns])
            if source_table == "raw" and (timestamp.isna().any() or timestamp.duplicated().any()):
                raise ValueError(f"{path.name}: duplicate or invalid raw timestamps")
            series.append(pd.Series(pd.to_numeric(data[target_column], errors="coerce").values,
                                    index=timestamp, name=path.stem.removesuffix("_energy")))
        frame = pd.concat(series, axis=1, join="outer")
        metadata = pd.DataFrame({"building_id": frame.columns,
                                 "release_variant": "mini" if len(files) == 10 else "full",
                                 "source_table": source_table})
        if source_table == "raw":
            frame, ceilings = self._filter_raw_electricity(frame)
            metadata["training_electricity_ceiling_kw"] = ceilings.to_numpy()
        return _bundle(self.dataset_id, frame, metadata)
