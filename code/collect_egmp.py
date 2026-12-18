"""Collect the three configured E-GMP cohorts from NHTSA, on explicit request."""
import argparse
import json
from pathlib import Path

from safevoc.collection import collect, collection_manifest_path, stage2_settings_path, visible_summary
from safevoc.data import SETTINGS, root_from
from safevoc.io import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path(__file__).resolve().parent.parent)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Report saved counts only (default).")
    mode.add_argument("--collect", action="store_true", help="Fetch and save a new snapshot.")
    args = parser.parse_args()

    root = root_from(args.root)
    config = read_json(root / SETTINGS)
    settings = read_json(stage2_settings_path(root, config))
    path = root / collection_manifest_path(config)
    if args.collect:
        manifest = collect(settings, path.parent)
    else:
        manifest = read_json(path) if path.is_file() else None
    if args.collect and manifest["state"] == "stopped_after_retry":
        print(json.dumps({"failure_reason": manifest["failure_reason"]}, ensure_ascii=False))
        return 2
    display = visible_summary(settings, manifest, counts_only=not args.collect)
    print(json.dumps(display, ensure_ascii=False, indent=2))
    return 2 if args.collect and any(row["failure_count"] for row in display.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
