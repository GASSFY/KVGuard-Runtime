"""T04 numerical compare CLI stub built on kvguard.compare."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from runtime_work.kvguard.compare import compare_records, load_thresholds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    thresholds = load_thresholds(args.thresholds) if args.thresholds else None
    result = compare_records(ref, cand, thresholds=thresholds, out_dir=args.out_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
