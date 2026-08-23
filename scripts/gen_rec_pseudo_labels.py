from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from src.recognition.model import CRNN
from src.recognition.dataset import LabelConverterCTC
from src.recognition.preprocess import PreprocessOptions
from src.recognition.infer_rec import (
    load_checkpoint,
    preprocess_image,
    ctc_beam_search,
)


def build_split_image_stems(data_root: Path) -> Dict[str, set[str]]:
    stems: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for split in ("train", "val", "test"):
        img_dir = data_root / split / "images"
        if not img_dir.exists():
            continue
        for p in img_dir.glob("*.jpg"):
            stems[split].add(p.stem)
    return stems


def group_crops_by_split(rec_crops_dir: Path, stems: Dict[str, set[str]]) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {"train": [], "val": [], "test": []}
    for crop in sorted(rec_crops_dir.glob("*.jpg")):
        # crop file is like: <orig_stem>_<idx>.jpg
        stem = crop.stem
        if "_" in stem:
            orig_stem = stem.rsplit("_", 1)[0]
        else:
            orig_stem = stem
        for split in ("train", "val", "test"):
            if orig_stem in stems.get(split, set()):
                groups[split].append(crop)
                break
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate pseudo recognition labels from rec_crops using a CRNN checkpoint.",
    )
    parser.add_argument(
        "--data-root", type=str, default="./CarDatabase", help="Dataset root (contains train/val/test)"
    )
    parser.add_argument(
        "--rec-crops", type=str, default="./CarDatabase/rec_crops", help="Directory of cropped plate images"
    )
    parser.add_argument(
        "--weights", type=str, required=True, help="Path to recognition checkpoint (e.g., outputs/rec/run1/best.pt)"
    )
    parser.add_argument("--height", type=int, default=48, help="Recognizer input height")
    parser.add_argument("--width", type=int, default=160, help="Recognizer input width")
    parser.add_argument("--beam-size", type=int, default=10, help="CTC beam size (1=greedy)")
    parser.add_argument("--threshold", type=float, default=0.50, help="Min confidence to keep a pseudo label")
    # Optional preprocessing similar to infer_rec
    parser.add_argument("--denoise", type=str, default="none", choices=["none", "bilateral", "nlm"], help="Denoise method")
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE")
    parser.add_argument("--sharpen", action="store_true", help="Apply unsharp mask")
    parser.add_argument("--gamma", type=float, default=1.0, help="Gamma correction value")
    parser.add_argument("--adaptive-thresh", action="store_true", help="Apply adaptive thresholding")

    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    crops_dir = Path(args.rec_crops).resolve()
    if not crops_dir.exists():
        raise FileNotFoundError(f"Crops directory not found: {crops_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load recognizer and charset tokens
    weights_path = Path(args.weights)
    ckpt, charset = load_checkpoint(weights_path)

    model = CRNN(num_classes=len(charset)).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    # Build converter via a temporary charset file
    tmp_charset_path = Path(".tmp_charset_pseudo.txt")
    tmp_charset_path.write_text("\n".join(charset), encoding="utf-8")
    converter = LabelConverterCTC(tmp_charset_path)

    # Build preprocessing options
    pp_opts = PreprocessOptions(
        denoise=args.denoise,
        clahe=args.clahe,
        sharpen=args.sharpen,
        gamma=args.gamma,
        adaptive_thresh=args.adaptive_thresh,
    )

    # Reconstruct split mapping from original image stems
    stems = build_split_image_stems(data_root)
    groups = group_crops_by_split(crops_dir, stems)

    counts: Dict[str, Tuple[int, int]] = {"train": (0, 0), "val": (0, 0), "test": (0, 0)}

    try:
        for split in ("train", "val", "test"):
            out_list = data_root / f"rec_{split}.txt"
            kept = 0
            total = 0
            with out_list.open("w", encoding="utf-8") as w:
                for crop in groups.get(split, []):
                    total += 1
                    try:
                        img_np = preprocess_image(crop, args.height, args.width, opts=pp_opts)
                        img_tensor = torch.from_numpy(img_np).unsqueeze(0).to(device)
                        with torch.no_grad():
                            logits = model(img_tensor)  # [T, B=1, C]
                            log_probs = logits.log_softmax(dim=-1)
                            probs = log_probs.exp()
                            if args.beam_size > 1:
                                text = ctc_beam_search(log_probs[:, 0, :], converter, beam_size=args.beam_size)
                            else:
                                text = converter.greedy_decode(logits)
                            conf = probs.max(dim=-1).values[:, 0].mean().item()
                    except Exception:
                        continue

                    if conf >= args.threshold and text:
                        rel_path = crop.relative_to(data_root)
                        w.write(f"{rel_path}\t{text}\n")
                        kept += 1
            counts[split] = (kept, total)

        print("Pseudo-label generation done.")
        for split in ("train", "val", "test"):
            kept, total = counts[split]
            print(f"{split}: kept {kept}/{total} ({(kept/max(1,total))*100:.1f}%)")
        print(f"Lists written under: {data_root}")
    finally:
        try:
            tmp_charset_path.unlink(missing_ok=True)
        except TypeError:
            if tmp_charset_path.exists():
                tmp_charset_path.unlink()


if __name__ == "__main__":
    main()
