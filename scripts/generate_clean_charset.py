from __future__ import annotations

from pathlib import Path
import argparse


def build_allowed_charset(include_special: str | None) -> list[str]:
    digits = list("0123456789")
    # Exclude I, O to reduce confusion with 1/0; keep others A-Z
    letters = [
        ch for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in {"I", "O"}
    ]
    provinces = [
        "京", "津", "沪", "渝", "冀", "晋", "辽", "吉", "黑",
        "苏", "浙", "皖", "闽", "赣", "鲁", "豫", "鄂", "湘",
        "粤", "桂", "琼", "川", "贵", "云", "陕", "甘", "青",
        "蒙", "宁", "藏", "新",
    ]
    specials_default = list("港澳学警使领挂试临应")
    specials = list(include_special) if include_special else specials_default

    allowed = digits + letters + provinces + specials
    # Remove duplicates while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for ch in allowed:
        if ch not in seen:
            seen.add(ch)
            uniq.append(ch)
    return uniq


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a clean charset for LPR (first line is CTC blank '-')"
        )
    )
    parser.add_argument(
        "--output",
        type=str,
        default="configs/rec/charset_clean.txt",
        help="Output charset file path",
    )
    parser.add_argument(
        "--include-special",
        type=str,
        default=None,
        help=(
            "Additional special characters to include "
            "(default: 港澳学警使领挂试临应)"
        ),
    )

    args = parser.parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tokens = ["-"] + build_allowed_charset(args.include_special)
    out_path.write_text("\n".join(tokens) + "\n", encoding="utf-8")
    print(
        f"Wrote clean charset with {len(tokens)} tokens to: {out_path}"
    )


if __name__ == "__main__":
    main()
