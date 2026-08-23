from ultralytics import YOLO
from pathlib import Path
import argparse
import cv2
from typing import List, Optional


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_prediction_txt(save_path: Path, result) -> None:
    """
    Save detections to a YOLO txt file (class xc yc w h, normalized).
    """
    lines: List[str] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        save_path.write_text("")
        return

    xywhn = boxes.xywhn.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    for (xc, yc, w, h), c in zip(xywhn, clss):
        lines.append(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    save_path.write_text("\n".join(lines))


def run(
    weights: str,
    source: str,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    device: Optional[str] = None,
    save_dir: str = "outputs/det/infer",
    save_txt: bool = False,
) -> None:
    """
    Run YOLOv8 inference and save annotated images and optional
    prediction txt files.
    """
    model = YOLO(weights)

    save_dir_path = Path(save_dir)
    ensure_dir(save_dir_path)

    results = model.predict(
        source=source,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        save=False,
        verbose=True,
    )

    for result in results:
        img_bgr = result.plot()  # annotated image (BGR)
        in_path = Path(result.path)
        out_img_path = save_dir_path / f"{in_path.stem}_det.jpg"
        cv2.imwrite(str(out_img_path), img_bgr)

        if save_txt:
            out_txt_path = save_dir_path / f"{in_path.stem}.txt"
            save_prediction_txt(out_txt_path, result)

    print(f"Saved results to: {save_dir_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLOv8 detection inference"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="outputs/det/run1/weights/best.pt",
        help=(
            "Path to weights or model name "
            "(e.g., yolov8s.pt)"
        ),
    )
    parser.add_argument(
        "--source",
        type=str,
        default="CarDatabase/val/images",
        help="Path to an image, directory, or glob",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640, help="Inference image size"
    )
    parser.add_argument(
        "--conf", type=float, default=0.25, help="Confidence threshold"
    )
    parser.add_argument(
        "--iou", type=float, default=0.45, help="NMS IoU threshold"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="CUDA device id or cpu"
    )
    parser.add_argument(
        "--save-dir", type=str, default="outputs/det/infer", help="Save dir"
    )
    parser.add_argument(
        "--save-txt", action="store_true",
        help="Save predictions to YOLO txt files"
    )

    args = parser.parse_args()

    run(
        weights=args.weights,
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save_dir=args.save_dir,
        save_txt=args.save_txt,
    )
