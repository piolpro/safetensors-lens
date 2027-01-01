import argparse
import json
import sys
from .core import inspect_file, summarize


def main(argv=None):
    parser = argparse.ArgumentParser(prog="safetensors-lens")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("path")
    inspect.add_argument("--json", dest="json_out")
    inspect.add_argument("--tensors", action="store_true")
    args = parser.parse_args(argv)
    report = inspect_file(args.path)
    output = report if args.tensors else {k: v for k, v in report.items() if k != "tensors"}
    text = json.dumps(output, indent=2)
    if args.json_out:
        open(args.json_out, "w", encoding="utf-8").write(text + "\n")
    if not args.json_out:
        print(text if args.tensors else json.dumps(summarize(report), indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
