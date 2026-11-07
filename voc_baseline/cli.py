from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .runner import run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fixed-budget Qwen3 CoT baseline")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Override selected problem count (recorded in manifest)")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.limit is not None:
            config.data.limit = args.limit
        result = run(config, args.output)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 2 if any(row["runtime_errors"] or row["grading_errors"] for row in result["summary"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
