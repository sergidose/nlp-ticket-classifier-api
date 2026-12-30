"""Command line: train and evaluate, or serve the API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from . import data, train


def main() -> int:
    parser = argparse.ArgumentParser(prog="ticket-classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train", help="train, evaluate and save")
    fit.add_argument("--csv", type=Path, help="your messages. By default, the public example")
    fit.add_argument("--test-csv", type=Path, help="by default, 20%% of --csv is kept for testing")
    fit.add_argument("--text-column", default="text")
    fit.add_argument("--label-column", default="category")
    fit.add_argument("--models", type=Path, default=Path("models"))
    fit.add_argument("--report", type=Path, help="write the evaluation here, in Markdown")
    fit.add_argument("--target", type=float, default=0.97, help="accuracy wanted when automated")
    fit.add_argument("--min-f1", type=float, default=0.0, help="fail if test macro F1 is lower")
    serve = sub.add_parser("serve", help="run the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    if args.command == "serve":
        uvicorn.run(
            "ticket_classifier.api:create_app", factory=True, host=args.host, port=args.port
        )
        return 0

    try:
        if args.csv:
            sets = data.load(args.csv, args.test_csv, args.text_column, args.label_column)
        else:
            folder = Path("data")
            data.download(folder)
            sets = data.load(folder / "train.csv", folder / "test.csv")
        result = train.train(*sets, target=args.target)
    except (data.DataError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    train.save(result, args.models)
    text = train.report(result["info"])
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    macro_f1 = result["info"]["test"]["macro_f1"]
    if macro_f1 < args.min_f1:
        print(f"GATE FAILED: macro F1 {macro_f1:.3f} < {args.min_f1}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
