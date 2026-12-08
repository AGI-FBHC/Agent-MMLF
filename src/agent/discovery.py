"""Discover public candidates and freeze independently reviewed source artifacts."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import parse_qsl, unquote, urlsplit

from .contracts import fingerprint, payload
from .llm_planner import ProviderError, TavilyDiscovery, _public_domain


DISCOVERY_VERSION = "agent-mmlf-public-discovery-v1"
CATALOG_VERSION = "agent-mmlf-public-catalog-v1"
_MAX_QUERIES = 20
_DIGEST = re.compile(r"[0-9a-f]{64}")
_CREDENTIAL_PARAMETERS = {"access_token", "api_key", "apikey", "auth", "key", "password", "sig", "signature", "token"}
_CREDENTIAL_VARIABLES = ("TAVILY_API_KEY", "DEEPSEEK_API_KEY")


def _utc_now():
    return datetime.now(timezone.utc)


def _utc(value):
    if isinstance(value, str):
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError("timestamps require ISO 8601 date and time") from None
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("timestamps require an explicit UTC offset")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class DiscoveryBudget:
    max_search_calls: int = 5
    max_results_per_search: int = 5
    max_extract_calls: int = 2
    max_urls_per_extract: int = 5

    def __post_init__(self):
        limits = (self.max_search_calls, self.max_results_per_search, self.max_urls_per_extract)
        if (any(type(value) is not int or not 1 <= value <= 20 for value in limits) or
                type(self.max_extract_calls) is not int or not 0 <= self.max_extract_calls <= 20):
            raise ValueError("discovery limits must be 1–20, with zero allowed for extraction calls")


@dataclass(frozen=True)
class SourceScope:
    dataset_id: str
    entity_id: str
    site_id: str
    station_id: str
    electrical_scope: str

    def __post_init__(self):
        for field in fields(self):
            _required_text(getattr(self, field.name), field.name, 256)


def _contains_environment_key(value):
    return any(key in unquote(value) for key in _environment_keys())


def _environment_keys():
    return tuple(key for variable in _CREDENTIAL_VARIABLES if (key := os.environ.get(variable)))


def _required_text(value, label, limit=1024):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{label} must be nonempty text of at most {limit} characters")
    if _contains_environment_key(value):
        raise ValueError(f"{label} contains a credential")
    return value


def _public_url(url, hosts):
    """Check catalog URLs without an API credential or a network request."""
    if (not isinstance(url, str) or not url.isascii() or len(url) > 2048 or
            "\\" in url or _contains_environment_key(url) or
            any(ord(character) <= 32 or ord(character) == 127 for character in url)):
        raise ValueError("invalid public artifact URL")
    try:
        parts = urlsplit(url)
        host = _public_domain(parts.hostname)
        if (parts.scheme != "https" or host not in hosts or parts.port not in (None, 443) or
                parts.username is not None or parts.password is not None or "%" in parts.netloc or parts.fragment):
            raise ValueError
        for key, _ in parse_qsl(parts.query):
            key = key.lower().replace("-", "_")
            if key in _CREDENTIAL_PARAMETERS or key.startswith(("x_amz_", "x_goog_")):
                raise ValueError
    except ValueError:
        raise ValueError("public artifact URL must use an exact allowlisted HTTPS host without credentials") from None
    return url


@contextmanager
def _new_output(output: Path):
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError("output directory already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary) / "run"
        staged.mkdir()
        yield staged
        if os.path.lexists(output):
            raise FileExistsError("output directory already exists")
        staged.rename(output)


def _write_manifest(directory, name, document):
    manifest = dict(document, manifest_id=fingerprint(document))
    with (directory / name).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
    return manifest


def _read_object(path):
    with Path(path).open(encoding="utf-8") as stream:
        document = json.load(stream)
    if not isinstance(document, dict):
        raise ValueError("expected a JSON object")
    return document


def _read_manifest(path, version):
    manifest = _read_object(path)
    data = {key: value for key, value in manifest.items() if key != "manifest_id"}
    if data.get("version") != version or manifest.get("manifest_id") != fingerprint(data):
        raise ValueError("manifest version or digest differs")
    return manifest


def _error(error):
    return {"outcome": "error", "code": error.code, "status": error.status}


def _text_digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _reported_date(value, client):
    if value is None:
        return None
    decoded = unquote(value)
    if client._text(decoded, 128) != decoded or _contains_environment_key(value):
        return None
    return value


def discover_sources(*, client: TavilyDiscovery, queries: Iterable[str], output: Path,
                     budget: DiscoveryBudget = DiscoveryBudget(), clock=_utc_now) -> dict:
    """Write search/extract metadata as candidates, with no acquisition-time assertions."""
    queries = (queries,) if isinstance(queries, str) else queries
    queries = tuple(islice(queries, _MAX_QUERIES + 1))
    if not 1 <= len(queries) <= _MAX_QUERIES:
        raise ValueError("provide one to twenty public discovery queries")
    if any(not isinstance(query, str) or not query.strip() or len(query) > 512 for query in queries):
        raise ValueError("discovery queries require 1–512 characters")
    calls_before = len(client.calls)
    searches, extractions, candidates = [], [], {}

    with _new_output(output) as staged:
        for query in queries[:budget.max_search_calls]:
            query = query.strip()
            decoded = unquote(query)
            if client._text(decoded, 512) != decoded or _contains_environment_key(query):
                searches.append({"query": None, "outcome": "error", "code": "credential_in_request_content",
                                 "status": None, "candidate_urls": []})
                continue
            search = {"query": query, "candidate_urls": []}
            searches.append(search)
            try:
                hits = client.search(query, max_results=budget.max_results_per_search)
            except ProviderError as error:
                search.update(_error(error))
                if error.code == "credential_in_request_content":
                    search["query"] = None
                continue
            timestamp = _utc(clock()).isoformat()
            search.update(outcome="ok", retrieved_at_utc=timestamp)
            for hit in hits:
                try:
                    url = _public_url(hit.url, client.allowed_domains)
                except ValueError:
                    search["excluded_url_count"] = search.get("excluded_url_count", 0) + 1
                    continue
                candidate = candidates.setdefault(url, {
                    "state": "discovered", "url": url, "search_hits": [],
                    "extraction": {"outcome": "not_requested"},
                })
                candidate["search_hits"].append({
                    "search_index": len(searches) - 1, "retrieved_at_utc": timestamp,
                    "reported_published_at": _reported_date(hit.reported_published_at, client), "score": hit.score,
                    "snippet_sha256": _text_digest(hit.snippet),
                })
                search["candidate_urls"].append(url)

        urls = tuple(candidates)
        batch_size = budget.max_urls_per_extract
        count = min(len(urls), budget.max_extract_calls * batch_size)
        for start in range(0, count, batch_size):
            batch = urls[start:min(start + batch_size, count)]
            extraction = {"urls": batch}
            extractions.append(extraction)
            try:
                result = client.extract(batch)
            except ProviderError as error:
                extraction.update(_error(error))
                for url in batch:
                    candidates[url]["extraction"] = _error(error)
                continue
            timestamp = _utc(clock()).isoformat()
            documents = {document.url: document for document in result.documents}
            extraction.update(outcome="partial" if result.failed_urls else "ok", completed_at_utc=timestamp,
                              failed_urls=result.failed_urls)
            for url in batch:
                document = documents.get(url)
                candidates[url]["extraction"] = {"outcome": "missing_document"} if document is None else {
                    "outcome": "ok", "retrieved_at_utc": timestamp, "content_sha256": _text_digest(document.text),
                    "content_digest_basis": "provider_extracted_text_utf8",
                    "content_bytes": len(document.text.encode("utf-8")),
                    "reported_published_at": _reported_date(document.reported_published_at, client),
                }

        calls = client.calls[calls_before:]
        credits = [call.credits for call in calls if call.credits is not None]
        call_logs = payload(calls)
        for call in call_logs:
            for key in ("request_id", "response_model"):
                if call[key] and _contains_environment_key(call[key]):
                    call[key] = None
        return _write_manifest(staged, "discovery.json", {
            "version": DISCOVERY_VERSION, "allowed_hosts": list(client.allowed_domains),
            "recorded_at_utc": _utc(clock()).isoformat(), "budget": payload(budget),
            "skipped_queries": len(queries) - len(searches), "searches": searches, "extractions": payload(extractions),
            "candidates": list(candidates.values()), "provider_calls": call_logs,
            "cost": {
                "search_calls": sum(call.operation == "search" for call in calls),
                "extract_calls": sum(call.operation == "extract" for call in calls),
                "reported_credits": sum(credits) if credits else None,
                "calls_without_reported_credits": len(calls) - len(credits),
            },
        })


def _file_digest(source, copy_to=None):
    digest = sha256()
    count = 0
    credentials = tuple(key.encode("utf-8") for key in _environment_keys()) if copy_to is not None else ()
    overlap = max((len(key) - 1 for key in credentials), default=0)
    tail = b""
    while block := source.read(1024 * 1024):
        if credentials:
            inspected = tail + block
            if any(key in inspected for key in credentials):
                raise ValueError("public artifact contains a provider credential")
            tail = inspected[-overlap:] if overlap else b""
        digest.update(block)
        count += len(block)
        if copy_to is not None:
            copy_to.write(block)
    return digest.hexdigest(), count


def _accepted_record(review, *, scope, known_candidates, hosts, frozen, artifacts, input_dir):
    candidate_url = _public_url(review["candidate_url"], hosts)
    if candidate_url not in known_candidates:
        raise ValueError("accepted source must identify a discovered candidate")
    if SourceScope(**review["scope"]) != scope:
        raise ValueError("reviewed station or electrical scope does not match the catalog scope")
    artifact_url = _public_url(review["artifact_url"], hosts)
    published = _utc(review["published_at"])
    dated = _utc(review["artifact_dated_at"])
    if not published <= dated <= frozen:
        raise ValueError("checked timestamps must satisfy publication <= dated artifact <= review")
    expected = review["artifact_sha256"]
    if not isinstance(expected, str) or not _DIGEST.fullmatch(expected.lower()):
        raise ValueError("review requires the expected SHA-256 of the dated artifact")
    expected = expected.lower()
    for field in ("scope_evidence", "publication_evidence", "artifact_date_evidence"):
        _required_text(review[field], field)
    local_artifact = input_dir / _required_text(review["artifact_file"], "artifact file", 2048)
    if not local_artifact.is_file():
        raise ValueError("reviewed artifact file is missing")
    name = fingerprint((candidate_url, expected)) + ".artifact"
    with local_artifact.open("rb") as source, (artifacts / name).open("xb") as target:
        observed, size = _file_digest(source, target)
    if not size or observed != expected:
        raise ValueError("reviewed artifact is empty or its SHA-256 differs")
    return {
        "state": "accepted", "candidate_url": candidate_url, "artifact_url": artifact_url,
        "discovered_at_utc": known_candidates[candidate_url]["search_hits"][0]["retrieved_at_utc"],
        "published_at_utc": published.isoformat(), "artifact_dated_at_utc": dated.isoformat(),
        "available_at_utc": dated.isoformat(), "artifact_path": f"artifacts/{name}",
        "artifact_sha256": observed, "artifact_bytes": size,
        "scope_evidence": review["scope_evidence"], "publication_evidence": review["publication_evidence"],
        "artifact_date_evidence": review["artifact_date_evidence"],
    }


def freeze_catalog(*, discovery: Path, review: Path, output: Path, clock=_utc_now) -> dict:
    """Freeze reviewed sources and their exact independently dated public artifacts.

    Review JSON requires a reviewer, scope and sources. Each source repeats the
    checked scope and identifies a candidate, artifact URL, local artifact file
    and SHA-256. The reviewer records published_at, artifact_dated_at and the
    evidence for the scope and both timestamps. The artifact date attests when
    these exact bytes were publicly available. For an undated current copy,
    use the independently confirmed capture time.
    """
    manifest = _read_manifest(Path(discovery) / "discovery.json", DISCOVERY_VERSION)
    review = Path(review)
    review_data = _read_object(review)
    reviewer = _required_text(review_data["reviewer"], "reviewer", 128)
    scope = SourceScope(**review_data["scope"])
    sources = review_data["sources"]
    if not isinstance(sources, list):
        raise ValueError("review sources must be a list")
    frozen = _utc(clock())
    if frozen < _utc(manifest["recorded_at_utc"]):
        raise ValueError("review cannot precede discovery")
    known_candidates = {candidate["url"]: candidate for candidate in manifest["candidates"]
                        if candidate["state"] == "discovered"}
    with _new_output(output) as staged:
        artifacts = staged / "artifacts"
        artifacts.mkdir()
        accepted = [_accepted_record(source, scope=scope, known_candidates=known_candidates,
                                     hosts=manifest["allowed_hosts"], frozen=frozen,
                                     artifacts=artifacts, input_dir=review.parent) for source in sources]
        return _write_manifest(staged, "catalog.json", {
            "version": CATALOG_VERSION, "discovery_manifest_id": manifest["manifest_id"],
            "allowed_hosts": manifest["allowed_hosts"], "frozen_at_utc": frozen.isoformat(),
            "reviewer": reviewer, "scope": payload(scope), "accepted_sources": accepted,
        })


def load_catalog(directory: Path, *, scope: SourceScope, origin: datetime) -> tuple[dict, ...]:
    """Verify a frozen catalog and return sources with checked availability by origin."""
    directory = Path(directory)
    origin = _utc(origin)
    manifest = _read_manifest(directory / "catalog.json", CATALOG_VERSION)
    if SourceScope(**manifest["scope"]) != scope:
        raise ValueError("catalog scope differs from the replay scope")
    frozen = _utc(manifest["frozen_at_utc"])
    available = []
    for record in manifest["accepted_sources"]:
        url = _public_url(record["candidate_url"], manifest["allowed_hosts"])
        _public_url(record["artifact_url"], manifest["allowed_hosts"])
        name = fingerprint((url, record["artifact_sha256"])) + ".artifact"
        expected = f"artifacts/{name}"
        if record["state"] != "accepted" or record["artifact_path"] != expected:
            raise ValueError("invalid accepted artifact record")
        published = _utc(record["published_at_utc"])
        dated = _utc(record["artifact_dated_at_utc"])
        known_at = _utc(record["available_at_utc"])
        if not published <= dated == known_at <= frozen:
            raise ValueError("catalog availability differs from the reviewed artifact date")
        artifact = directory / expected
        if not artifact.is_file() or artifact.is_symlink() or artifact.parent.is_symlink():
            raise ValueError("catalog artifact is missing or not frozen locally")
        with artifact.open("rb") as source:
            if _file_digest(source) != (record["artifact_sha256"], record["artifact_bytes"]):
                raise ValueError("catalog artifact digest or size differs")
        if known_at <= origin:
            available.append(record)
    return tuple(available)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    discover = commands.add_parser("discover", help="search and extract public candidates")
    discover.add_argument("--output", type=Path, required=True)
    discover.add_argument("--allow-host", action="append", required=True)
    discover.add_argument("--query", action="append", required=True)
    discover.add_argument("--search-budget", type=int, default=5)
    discover.add_argument("--results", type=int, default=5)
    discover.add_argument("--extract-budget", type=int, default=2)
    discover.add_argument("--extract-batch-size", type=int, default=5)
    discover.add_argument("--timeout", type=float, default=30)
    freeze = commands.add_parser("freeze", help="freeze independently reviewed artifacts in a new directory")
    freeze.add_argument("--discovery", type=Path, required=True)
    freeze.add_argument("--review", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "discover":
            client = TavilyDiscovery.from_environment(allowed_domains=args.allow_host, timeout=args.timeout)
            budget = DiscoveryBudget(args.search_budget, args.results, args.extract_budget, args.extract_batch_size)
            result = discover_sources(client=client, queries=args.query, output=args.output, budget=budget)
        else:
            result = freeze_catalog(discovery=args.discovery, review=args.review, output=args.output)
    except ProviderError as error:
        parser.exit(2, f"discovery configuration failed ({error.code})\n")
    except (OSError, KeyError, TypeError, ValueError):
        parser.exit(2, "invalid inputs, artifact verification failure or output already exists\n")
    print(result["manifest_id"])
    if args.command == "discover" and any(
        item["outcome"] != "ok" for item in (*result["searches"], *result["extractions"])
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
