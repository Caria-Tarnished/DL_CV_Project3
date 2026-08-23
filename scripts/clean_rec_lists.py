from __future__ import annotations

from pathlib import Path
import argparse


def load_charset(path: str) -> set[str]:
    tokens = [
        line.strip("\n")
        for line in Path(path).read_text(encoding="utf-8").splitlines()
    ]
    return {t for t in tokens if t and t != "-"}


def clean_one(
    input_path: Path, output_path: Path, allowed: set[str]
) -> tuple[int, int]:
    lines = input_path.read_text(encoding="utf-8").splitlines()
    kept, dropped = [], []
    for line in lines:
        if not line.strip():
            continue
        try:
            rel_path, label = line.split("\t", 1)
        except ValueError:
            dropped.append(line)
            continue
        if all((ch in allowed) for ch in label):
            kept.append(f"{rel_path}\t{label}")
        else:
            dropped.append(line)

    output_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return len(kept), len(dropped)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clean recognition list files by removing lines with characters "
            "not present in the given charset."
        )
    )
    parser.add_argument(
        "--charset",
        type=str,
        required=True,
        help="Path to charset file (first line should be '-')",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help=(
            "Input list file to clean (e.g., CarDatabase/rec_train.txt). "
            "If omitted, defaults to cleaning train/val/test."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Output list file. If --input is omitted, outputs are written "
            "to CarDatabase/rec_{split}_clean.txt."
        ),
    )

    args = parser.parse_args()
    allowed = load_charset(args.charset)

    if args.input:
        if not args.output:
            raise SystemExit("--output is required when --input is provided.")
        kept, dropped = clean_one(Path(args.input), Path(args.output), allowed)
        print(f"{args.input} -> kept {kept}, dropped {dropped}")
        return

    # Default: process standard splits
    base = Path("CarDatabase")
    pairs = [
        (base / "rec_train.txt", base / "rec_train_clean.txt"),
        (base / "rec_val.txt", base / "rec_val_clean.txt"),
        (base / "rec_test.txt", base / "rec_test_clean.txt"),
    ]
    for src, dst in pairs:
        if not src.exists():
            print(f"Warning: {src} not found, skipping.")
            continue
        kept, dropped = clean_one(src, dst, allowed)
        print(f"{src} -> kept {kept}, dropped {dropped}")


if __name__ == "__main__":
    main()
