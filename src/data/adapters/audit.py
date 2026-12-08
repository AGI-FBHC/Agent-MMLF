import argparse
import json
from pathlib import Path

import yaml

from .registry import create_adapter


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sample-rows", type=int, default=256)
    args = parser.parse_args()
    registry = yaml.safe_load((args.data_root / "registry.yaml").read_text(encoding="utf-8"))
    results = []
    for dataset_id, entry in registry["datasets"].items():
        source = args.data_root / "raw" / entry["group"] / dataset_id / "source"
        adapter = create_adapter(dataset_id, source)
        missing = adapter.check_source()
        result = {"dataset": dataset_id, "source": str(source), "missing": missing}
        if args.smoke and not missing:
            try:
                bundle = adapter.smoke_test(args.sample_rows)
                result.update({"smoke": "pass", "shape": list(bundle.load.shape)})
            except NotImplementedError as exc:
                result.update({"smoke": "schema_pending", "detail": str(exc)})
            except Exception as exc:
                result.update({"smoke": "fail", "detail": f"{type(exc).__name__}: {exc}"})
        results.append(result)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 1 if any(item.get("smoke") == "fail" for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
