from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

from .model import CRNN
from .dataset import LabelConverterCTC
from .preprocess import PreprocessOptions, apply_preprocess


def load_checkpoint(weights_path: Path) -> Tuple[dict, List[str]]:
    ckpt = torch.load(str(weights_path), map_location="cpu")
    if "model_state" not in ckpt:
        raise ValueError("Invalid checkpoint: missing 'model_state'")
    charset = ckpt.get("charset")
    if not charset:
        raise ValueError("Checkpoint missing 'charset'.")
    return ckpt, charset


def preprocess_image(
    img_path: Path,
    height: int,
    width: int,
    opts: PreprocessOptions | None = None,
) -> np.ndarray:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    # Optional preprocessing prior to resize/pad
    img = apply_preprocess(img, opts)

    h, w = img.shape[:2]
    scale = height / float(h)
    new_w = max(1, int(round(w * scale)))
    img_resized = cv2.resize(
        img, (new_w, height), interpolation=cv2.INTER_LINEAR
    )
    if new_w < width:
        pad_right = width - new_w
        img_resized = cv2.copyMakeBorder(
            img_resized, 0, 0, 0, pad_right, cv2.BORDER_CONSTANT, value=0
        )
    elif new_w > width:
        start = (new_w - width) // 2
        img_resized = img_resized[:, start: start + width]

    img_resized = img_resized.astype(np.float32) / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)  # [1, H, W]
    return img_resized


def collect_images_from_source(source: Path) -> List[Path]:
    if source.is_file():
        if source.suffix.lower() == ".txt":
            paths: List[Path] = []
            for line in source.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                # Support optional labels in list files: path\tlabel
                parts = line.split("\t", 1)
                paths.append((source.parent / parts[0]).resolve())
            return paths
        return [source]
    else:
        # Directory
        return sorted([p for p in source.glob("*.jpg")])


def ctc_beam_search(
    log_probs: torch.Tensor,
    converter: LabelConverterCTC,
    beam_size: int = 5,
) -> str:
    """Simple CTC beam search decoder using log probabilities."""

    blank = converter.blank_index
    T, C = log_probs.shape
    neg_inf = float('-inf')

    beams = {(): (0.0, neg_inf)}  # seq -> (log_prob_blank, log_prob_non_blank)

    for t in range(T):
        probs_t = log_probs[t]
        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

        for seq, (lp_b, lp_nb) in beams.items():
            # transition with blank
            prob_blank = probs_t[blank].item()
            total_blank = math.logaddexp(lp_b + prob_blank, lp_nb + prob_blank)
            cur_blank, cur_nb = next_beams.get(seq, (neg_inf, neg_inf))
            cur_blank = math.logaddexp(cur_blank, total_blank)
            next_beams[seq] = (cur_blank, cur_nb)

            for c in range(C):
                if c == blank:
                    continue
                prob_c = probs_t[c].item()
                if seq and c == seq[-1]:
                    new_seq = seq
                    new_lp_nb = lp_b + prob_c
                else:
                    new_seq = seq + (c,)
                    new_lp_nb = math.logaddexp(lp_b + prob_c, lp_nb + prob_c)

                cur_blank, cur_nb = next_beams.get(new_seq, (neg_inf, neg_inf))
                cur_nb = math.logaddexp(cur_nb, new_lp_nb)
                next_beams[new_seq] = (cur_blank, cur_nb)

        # prune to top beams
        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda item: math.logaddexp(item[1][0], item[1][1]),
                reverse=True,
            )[:beam_size]
        )

    best_seq, (lp_b, lp_nb) = max(
        beams.items(), key=lambda item: math.logaddexp(item[1][0], item[1][1])
    )
    return ''.join(converter.tokens[idx] for idx in best_seq)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CRNN recognition inference"
    )
    parser.add_argument(
        "--weights", type=str, default="outputs/rec/run1/best.pt",
        help="Path to recognition checkpoint"
    )
    parser.add_argument(
        "--source", type=str, default="CarDatabase/rec_test.txt",
        help="Image file, directory, or a .txt list"
    )
    parser.add_argument("--height", type=int, default=48, help="Input height")
    parser.add_argument("--width", type=int, default=160, help="Input width")
    parser.add_argument(
        "--device", type=str, default=None, help="cuda:id or cpu"
    )
    parser.add_argument(
        "--beam-size", type=int, default=10,
        help="Beam size for CTC beam search (1 = greedy)"
    )
    # Preprocess controls
    parser.add_argument(
        "--denoise", type=str, default="none",
        choices=["none", "bilateral", "nlm"],
        help="Denoise method for recognition crops"
    )
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE")
    parser.add_argument("--sharpen", action="store_true", help="Unsharp mask")
    parser.add_argument(
        "--gamma", type=float, default=1.0, help="Gamma correction value"
    )
    parser.add_argument(
        "--adaptive-thresh", action="store_true",
        help="Apply adaptive thresholding"
    )

    args = parser.parse_args()

    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    ))

    weights_path = Path(args.weights)
    ckpt, charset = load_checkpoint(weights_path)

    model = CRNN(num_classes=len(charset)).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    # Build converter from charset tokens
    # Write tokens to a temporary buffer-like file replacement
    tmp_charset_path = Path(".tmp_charset.txt")
    tmp_charset_path.write_text("\n".join(charset), encoding="utf-8")
    converter = LabelConverterCTC(tmp_charset_path)
    try:
        source_path = Path(args.source)
        images = collect_images_from_source(source_path)
        if not images:
            print("No images found.")
            return

        # Build preprocessing options
        pp_opts = PreprocessOptions(
            denoise=args.denoise,
            clahe=args.clahe,
            sharpen=args.sharpen,
            gamma=args.gamma,
            adaptive_thresh=args.adaptive_thresh,
        )

        for img_path in images:
            img_np = preprocess_image(
                img_path, args.height, args.width, opts=pp_opts
            )
            img_tensor = torch.from_numpy(img_np).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(img_tensor)  # [T, B=1, C]
                log_probs = logits.log_softmax(dim=-1)
                probs = log_probs.exp()

                if args.beam_size > 1:
                    text = ctc_beam_search(
                        log_probs[:, 0, :], converter, beam_size=args.beam_size
                    )
                else:
                    text = converter.greedy_decode(logits)

                # Confidence as mean max probability across time
                conf = probs.max(dim=-1).values[:, 0].mean().item()

            print(f"{img_path.name}\t{text}\t{conf:.3f}")
    finally:
        try:
            tmp_charset_path.unlink(missing_ok=True)
        except TypeError:
            # Python <3.8 compatibility for missing_ok
            if tmp_charset_path.exists():
                tmp_charset_path.unlink()


if __name__ == "__main__":
    main()
