"""Recompute APAC results from the files in this directory, without cluster access."""

import argparse
import hashlib
import json
from pathlib import Path

from ai.analysis import analyze as analyze_ai
from hpc.analysis import analyze as analyze_hpc
from preparation.analysis import analyze as analyze_preparation
from profiles.analysis import analyze as plan

ROOT = Path(__file__).resolve().parent
READERS = {"preparation": analyze_preparation, "ai": analyze_ai, "hpc": analyze_hpc, "profiles": plan}


def verify_inputs(root):
    """The inventory detects changed input bytes, not authorship or authenticity."""
    expected = json.loads((root / "inputs.sha256.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(root).as_posix(): p for p in root.glob("*/data/**/*") if p.is_file()}
    if not actual or actual.keys() != expected.keys():
        raise ValueError(f"Missing or extra data: {sorted(actual.keys() ^ expected.keys())}")
    for name, path in actual.items():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected[name]:
                raise ValueError(f"Measurement checksum mismatch: {name}")
    return len(actual)


def write_json(path, result):
    text = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results", help="Directory for derived output"
    )
    parser.add_argument(
        "--figures", action="store_true", help="Render quantitative comparisons with Matplotlib"
    )
    parser.add_argument(
        "--planes", action="store_true", help="Analyze and render the two exported CFD planes"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if any(out.is_relative_to(directory.resolve()) for directory in ROOT.glob("*/data")):
        parser.error("Select an output directory outside input datasets")
    print(f"Checked {verify_inputs(ROOT)} input files")
    results = {name: reader(ROOT / name / "data") for name, reader in READERS.items()}
    if not results["profiles"]["validation"]["all_valid"]:
        raise ValueError(results["profiles"]["validation"]["errors"])
    results["preparation"]["incomplete_probe"] = json.loads(
        (ROOT / "preparation/data/interrupted.json").read_text(encoding="utf-8")
    )
    if args.planes:
        from visualization.analysis import analyze as fields, render

        results["visualization"] = fields(ROOT / "visualization/data")
    out.mkdir(exist_ok=True, parents=True)
    for name, result in results.items():
        write_json(out / (name + ".json"), result)
    if args.figures:
        from figures import draw

        draw(results, out)
    if args.planes:
        render(ROOT / "visualization/data", out)
    ai = results["ai"]
    print(
        f"ASPIRE 2A+ | {len(ai['runs'])} team exports, {len(ai['request_audit'])} audited from individual requests"
    )
    print(
        f"Presentation | {ai['runs']['presentation']['good_tokens_s']:.2f} good output tokens/s (latency only)"
    )
    print(f"Offline output: {out}")


if __name__ == "__main__":
    main()
