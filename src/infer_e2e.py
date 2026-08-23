from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.recognition.model import CRNN
from src.recognition.dataset import LabelConverterCTC
from src.recognition.preprocess import (
    PreprocessOptions,
    apply_preprocess,
)


def load_recognizer(weights_path: Path) -> Tuple[CRNN, LabelConverterCTC]:
    ckpt = torch.load(str(weights_path), map_location="cpu")
    charset = ckpt.get("charset")
    if not charset:
        raise ValueError("Recognition checkpoint missing 'charset'.")

    # Build model
    model = CRNN(num_classes=len(charset))
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    # Build converter from tokens
    tmp_charset_path = Path(".tmp_charset_e2e.txt")
    tmp_charset_path.write_text("\n".join(charset), encoding="utf-8")
    converter = LabelConverterCTC(tmp_charset_path)
    try:
        tmp_charset_path.unlink(missing_ok=True)
    except TypeError:
        if tmp_charset_path.exists():
            tmp_charset_path.unlink()

    return model, converter


def preprocess_for_rec(
    img: np.ndarray,
    height: int = 48,
    width: int = 160,
    opts: PreprocessOptions | None = None,
) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    # Apply optional preprocessing before resize/pad
    gray = apply_preprocess(gray, opts)
    h, w = gray.shape[:2]
    scale = height / float(h)
    new_w = max(1, int(round(w * scale)))
    resized = cv2.resize(gray, (new_w, height), interpolation=cv2.INTER_LINEAR)
    if new_w < width:
        pad_right = width - new_w
        resized = cv2.copyMakeBorder(
            resized, 0, 0, 0, pad_right, cv2.BORDER_CONSTANT, value=0
        )
    elif new_w > width:
        start = (new_w - width) // 2
        resized = resized[:, start: start + width]
    norm = resized.astype(np.float32) / 255.0
    norm = np.expand_dims(norm, axis=0)  # [1, H, W]
    return norm


def crop_with_padding(
    img: np.ndarray,
    box: np.ndarray,
    pad: float = 0.12,
    left_extra: float = 0.0,
    right_extra: float = 0.0,
    top_extra: float = 0.0,
    bottom_extra: float = 0.0,
) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box.astype(int)
    bw = x2 - x1
    bh = y2 - y1
    x1 = max(0, int(x1 - (pad + left_extra) * bw))
    y1 = max(0, int(y1 - (pad + top_extra) * bh))
    x2 = min(w - 1, int(x2 + (pad + right_extra) * bw))
    y2 = min(h - 1, int(y2 + (pad + bottom_extra) * bh))
    return img[y1:y2, x1:x2]


def _find_usable_font(requested_font: str | None) -> str | None:
    """
    Return a usable TTF/TTC/OTF font path for Chinese rendering
    if available.
    """
    from pathlib import Path as _Path

    if requested_font:
        p = _Path(requested_font)
        if p.exists():
            return str(p)

    # Common Chinese fonts on Windows/macOS/Linux
    candidates = [
        # Windows
        "C:/Windows/Fonts/msyh.ttc",  # Î¢ÈíÑÅºÚ
        "C:/Windows/Fonts/msyh.ttf",
        "C:/Windows/Fonts/simhei.ttf",  # ºÚÌå
        "C:/Windows/Fonts/simsun.ttc",  # ËÎÌå
        # macOS
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        # Linux (Noto CJK)
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for c in candidates:
        if _Path(c).exists():
            return c
    return None


PROVINCE_CHARS: set[str] = {
    "京", "津", "沪", "渝", "冀", "晋", "辽", "吉", "黑",
    "苏", "浙", "皖", "闽", "赣", "鲁", "豫", "鄂", "湘",
    "粤", "桂", "琼", "川", "贵", "云", "陕", "甘", "青",
    "蒙", "宁", "藏", "新",
}


def ctc_beam_search_constrained(
    log_probs: torch.Tensor,
    converter: LabelConverterCTC,
    beam_size: int = 5,
    allowed_first_indices: set[int] | None = None,
    strict_layout: bool = False,
) -> str:
    """
    CTC beam search with optional constraint on the first non-blank token.

    Args:
        log_probs: [T, C] log probabilities.
        converter: Label converter (tokens + blank idx).
        beam_size: number of beams to keep.
        allowed_first_indices: if provided, restrict the first emitted
            non-blank token to be in this set.
    Returns:
        Decoded string.
    """
    import math

    blank = converter.blank_index
    T, C = log_probs.shape
    neg_inf = float("-inf")

    def logaddexp(x: float, y: float) -> float:
        if x == neg_inf:
            return y
        if y == neg_inf:
            return x
        if x > y:
            return x + math.log1p(math.exp(y - x))
        return y + math.log1p(math.exp(x - y))

    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}

    # Precompute positional constraint index sets if enabled
    allowed_second: set[int] | None = None
    allowed_rest: set[int] | None = None
    if strict_layout:
        letters = {
            ch
            for ch in [
                "A","B","C","D","E","F","G","H","J","K","L",
                "M","N","P","Q","R","S","T","U","V","W","X",
                "Y","Z",
            ]
        }
        digits = {str(d) for d in range(10)}
        allowed_second = {
            idx for ch, idx in converter.char_to_index.items() if ch in letters
        }
        allowed_rest = {
            idx
            for ch, idx in converter.char_to_index.items()
            if (ch in letters or ch in digits)
        }

    for t in range(T):
        probs_t = log_probs[t]
        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

        for seq, (lp_b, lp_nb) in beams.items():
            # transition with blank
            prob_blank = probs_t[blank].item()
            total_blank = logaddexp(lp_b + prob_blank, lp_nb + prob_blank)
            cur_blank, cur_nb = next_beams.get(seq, (neg_inf, neg_inf))
            cur_blank = logaddexp(cur_blank, total_blank)
            next_beams[seq] = (cur_blank, cur_nb)

            for c in range(C):
                if c == blank:
                    continue
                # Positional constraints
                if not seq:
                    if allowed_first_indices is not None and c not in allowed_first_indices:
                        continue
                elif len(seq) == 1 and strict_layout and allowed_second is not None:
                    if c not in allowed_second:
                        continue
                elif len(seq) >= 2 and strict_layout and allowed_rest is not None:
                    if c not in allowed_rest:
                        continue
                prob_c = probs_t[c].item()
                if seq and c == seq[-1]:
                    new_seq = seq
                    new_lp_nb = lp_b + prob_c
                else:
                    new_seq = seq + (c,)
                    new_lp_nb = logaddexp(lp_b + prob_c, lp_nb + prob_c)

                cur_blank, cur_nb = next_beams.get(new_seq, (neg_inf, neg_inf))
                cur_nb = logaddexp(cur_nb, new_lp_nb)
                next_beams[new_seq] = (cur_blank, cur_nb)

        # prune to top beams
        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda item: logaddexp(item[1][0], item[1][1]),
                reverse=True,
            )[: beam_size]
        )

    best_seq, (lp_b, lp_nb) = max(
        beams.items(), key=lambda item: logaddexp(item[1][0], item[1][1])
    )
    return "".join(converter.tokens[idx] for idx in best_seq)


def annotate(
    img: np.ndarray,
    box: np.ndarray,
    text: str,
    conf: float,
    font_path: str | None = None,
    font_size: int = 22,
) -> None:
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    label = f"{text} {conf:.2f}"

    # Try to draw with Pillow for Unicode (Chinese) support
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore

        usable_font = _find_usable_font(font_path)
        if usable_font is None:
            # Fallback to OpenCV if no font found (Chinese may appear as '???')
            cv2.putText(
                img,
                label,
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            return

        # Convert to PIL, draw text, then convert back
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        font = ImageFont.truetype(usable_font, size=font_size)
        # Slight shadow for readability
        text_pos = (x1, max(0, y1 - font_size - 2))
        shadow_offset = (1, 1)
        draw.text(
            (text_pos[0] + shadow_offset[0], text_pos[1] + shadow_offset[1]),
            label,
            font=font,
            fill=(0, 0, 0),
        )
        draw.text(text_pos, label, font=font, fill=(0, 255, 0))
        img[:, :, :] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        # Pillow not installed or failed ¡ª fallback to OpenCV (ASCII only)
        cv2.putText(
            img,
            label,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end license plate detection + recognition"
    )
    parser.add_argument(
        "--det-weights", type=str, default="outputs/det/run1/best.pt",
        help="YOLO detection weights"
    )
    parser.add_argument(
        "--rec-weights", type=str, default="outputs/rec/run1/best.pt",
        help="Recognition checkpoint"
    )
    parser.add_argument(
        "--source", type=str, default="CarDatabase/val/images",
        help="Image file or directory"
    )
    parser.add_argument(
        "--rec-height", type=int, default=48, help="Recognizer input height"
    )
    parser.add_argument(
        "--rec-width", type=int, default=160, help="Recognizer input width"
    )
    parser.add_argument(
        "--imgsz", type=int, default=640, help="Detection image size"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="Detection conf"
    )
    parser.add_argument(
        "--iou", type=float, default=0.45, help="Detection IoU"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="cuda:id or cpu"
    )
    parser.add_argument(
        "--save-dir", type=str, default="outputs/e2e", help="Save dir"
    )
    parser.add_argument(
        "--font",
        type=str,
        default=None,
        help=(
            "Path to a TTF/TTC/OTF font file for Chinese text"
        ),
    )
    parser.add_argument(
        "--font-size", type=int, default=22, help="Font size for overlay text"
    )
    parser.add_argument(
        "--ban-chars",
        type=str,
        default="字",
        help=(
            "Characters to forbid during decoding (e.g., '字'). "
            "Set empty string to disable."
        ),
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=10,
        help=(
            "CTC beam size (1 = greedy decode)."
        ),
    )
    # Province and layout constraints
    parser.add_argument(
        "--enforce-province",
        dest="enforce_province",
        action="store_true",
        help="Restrict first char to province set",
    )
    parser.add_argument(
        "--no-enforce-province",
        dest="enforce_province",
        action="store_false",
        help="Disable province constraint",
    )
    parser.set_defaults(enforce_province=True)
    parser.add_argument(
        "--strict-layout",
        action="store_true",
        help=(
            "Apply positional constraints: 1st=province, 2nd=letter (no I/O), "
            "rest=letter/digit (no I/O)."
        ),
    )
    parser.add_argument(
        "--province-whitelist",
        type=str,
        default="",
        help=("Optional subset of province chars to allow as the first char, e.g. '京津沪渝川鲁'."
        ),
    )
    parser.add_argument(
        "--crop-pad", type=float, default=0.12,
        help="Relative padding around detected box for recognition crop"
    )
    parser.add_argument("--left-extra-pad", type=float, default=0.0)
    parser.add_argument("--right-extra-pad", type=float, default=0.0)
    parser.add_argument("--top-extra-pad", type=float, default=0.0)
    parser.add_argument("--bottom-extra-pad", type=float, default=0.0)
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

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Load models
    det_model = YOLO(args.det_weights)
    rec_model, converter = load_recognizer(Path(args.rec_weights))
    rec_model = rec_model.to(device)

    results = det_model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=False,
        verbose=True,
        stream=True,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Build preprocessing options
    pp_opts = PreprocessOptions(
        denoise=args.denoise,
        clahe=args.clahe,
        sharpen=args.sharpen,
        gamma=args.gamma,
        adaptive_thresh=args.adaptive_thresh,
    )

    # Detect if input is a video and prepare a writer
    video_exts = {
        ".mp4", ".avi", ".mov", ".mkv", ".wmv",
        ".flv", ".mpeg", ".mpg", ".m4v",
    }
    source_path = Path(args.source)
    is_video = (
        source_path.is_file()
        and source_path.suffix.lower() in video_exts
    )
    writer = None
    out_video_path = None
    fps = 25.0
    if is_video:
        try:
            cap = cv2.VideoCapture(str(source_path))
            fps_read = cap.get(cv2.CAP_PROP_FPS)
            if fps_read and fps_read > 1e-3:
                fps = float(fps_read)
        finally:
            try:
                cap.release()
            except Exception:
                pass

    frame_idx = 0
    for res in results:
        img_bgr = res.orig_img.copy()
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            out = img_bgr
        else:
            xyxy = boxes.xyxy.cpu().numpy()
            out = img_bgr
            for i, box in enumerate(xyxy):
                crop = crop_with_padding(
                    img_bgr,
                    box,
                    pad=args.crop_pad,
                    left_extra=args.left_extra_pad,
                    right_extra=args.right_extra_pad,
                    top_extra=args.top_extra_pad,
                    bottom_extra=args.bottom_extra_pad,
                )
                if crop.size == 0:
                    continue
                inp = preprocess_for_rec(
                    crop,
                    height=args.rec_height,
                    width=args.rec_width,
                    opts=pp_opts,
                )
                inp_t = torch.from_numpy(inp).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = rec_model(inp_t)
                    # Optionally forbid some characters by suppressing logits
                    if args.ban_chars:
                        for ch in args.ban_chars:
                            if ch == converter.blank_token:
                                continue
                            idx = converter.char_to_index.get(ch)
                            if idx is not None:
                                logits[:, :, idx] = -1e9

                    # Probabilities for confidence only
                    prob = logits.softmax(dim=-1)
                    conf = prob.max(dim=-1).values[:, 0].mean().item()

                    # Decode
                    if args.beam_size > 1 or args.enforce_province:
                        log_probs = logits.log_softmax(dim=-1)[:, 0, :]
                        allowed_first: set[int] | None = None
                        if args.enforce_province:
                            allowed_chars = (
                                set(args.province_whitelist)
                                if args.province_whitelist
                                else PROVINCE_CHARS
                            )
                            allowed_first = {
                                idx
                                for ch, idx in converter.char_to_index.items()
                                if ch in allowed_chars
                            }
                            if not allowed_first:
                                allowed_first = None
                        text = ctc_beam_search_constrained(
                            log_probs,  # [T, C]
                            converter,
                            beam_size=max(1, args.beam_size),
                            allowed_first_indices=allowed_first,
                            strict_layout=args.strict_layout,
                        )
                    else:
                        text = converter.greedy_decode(logits)
                annotate(
                    out,
                    box,
                    text,
                    conf,
                    font_path=args.font,
                    font_size=args.font_size,
                )

        if is_video:
            if writer is None:
                h, w = out.shape[:2]
                # Try MP4 first
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_video_path = save_dir / f"{source_path.stem}_e2e.mp4"
                writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))
                # Fallback to AVI if MP4 writer cannot open
                if not writer.isOpened():
                    try:
                        writer.release()
                    except Exception:
                        pass
                    fourcc = cv2.VideoWriter_fourcc(*"XVID")
                    out_video_path = save_dir / f"{source_path.stem}_e2e.avi"
                    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))
            writer.write(out)
            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"E2E writing... {frame_idx} frames")
        else:
            in_path = Path(res.path)
            out_path = save_dir / f"{in_path.stem}_e2e.jpg"
            cv2.imwrite(str(out_path), out)

    if writer is not None:
        writer.release()
        print(f"Saved E2E video to: {out_video_path}")
    print(f"Saved E2E results to: {save_dir}")


if __name__ == "__main__":
    main()
