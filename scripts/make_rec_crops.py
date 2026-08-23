from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np
from tqdm import tqdm


def parse_label_file(label_path: Path) -> List[dict]:
    """Read quadrilateral annotations and plate text from a label file."""
    annotations: List[dict] = []
    if not label_path.exists():
        return annotations

    with label_path.open('r', encoding='utf-8') as handle:
        for line in handle:
            parts = line.strip().split()
            # Expect format: x1 y1 x2 y2 x3 y3 x4 y4 <plate_text>
            # i.e., at least 9 tokens (8 coords + text)
            if len(parts) < 9:
                continue

            coord_block = ''.join(parts[:8])
            if not all(ch.isdigit() or ch == '.' for ch in coord_block):
                continue

            coords = [float(value) for value in parts[:8]]
            points = np.array(coords, dtype=np.float32).reshape(4, 2)
            plate_text = parts[-1]
            annotations.append({'points': points, 'text': plate_text})

    return annotations


def order_points(points: np.ndarray) -> np.ndarray:
    """Order quadrilateral points as (tl, tr, br, bl)."""
    rectangle = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    rectangle[0] = points[np.argmin(sums)]
    rectangle[2] = points[np.argmax(sums)]

    diffs = np.diff(points, axis=1)
    rectangle[1] = points[np.argmin(diffs)]
    rectangle[3] = points[np.argmax(diffs)]
    return rectangle


def perspective_transform(
    image: np.ndarray,
    points: np.ndarray,
    output_size: tuple[int, int] = (160, 48),
) -> np.ndarray:
    """Warp the plate quadrilateral into a rectified rectangle."""
    rect = order_points(points)
    dst = np.array(
        [
            [0, 0],
            [output_size[0] - 1, 0],
            [output_size[0] - 1, output_size[1] - 1],
            [0, output_size[1] - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, output_size)
    return warped


def main(
    data_root: str,
    output_dir: str,
    config_dir: str,
    crop_width: int = 160,
    crop_height: int = 48,
) -> None:
    """Generate rectified crops and label files for recognition training."""
    data_root_path = Path(data_root)
    output_path = Path(output_dir)
    config_path = Path(config_dir)

    output_path.mkdir(parents=True, exist_ok=True)
    config_path.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("IMPORTANT: This script requires the ORIGINAL label files with")
    print("8 coordinate points and the license plate text.")
    print("If you already ran 'convert_to_yolo_detect.py', restore the")
    print("original labels from a backup before proceeding.")
    print("=" * 50)
    confirmation = input("Are the original labels in place? (y/n): ")
    if confirmation.strip().lower() != 'y':
        print("Operation cancelled.")
        return

    output_size = (int(crop_width), int(crop_height))
    charset_characters: set[str] = set()

    for split in ('train', 'val', 'test'):
        print(f"Processing '{split}' split for recognition data...")
        image_dir = data_root_path / split / 'images'
        label_dir = data_root_path / split / 'labels'

        if not image_dir.exists() or not label_dir.exists():
            print(f"Warning: '{split}' directory not found, skipping.")
            continue

        list_file = data_root_path / f"rec_{split}.txt"
        with list_file.open('w', encoding='utf-8') as writer:
            images = sorted(image_dir.glob('*.jpg'))
            desc = f"Generating crops for {split}"
            for image_path in tqdm(images, desc=desc):
                label_path = label_dir / f"{image_path.stem}.txt"
                image = cv2.imread(str(image_path))
                if image is None:
                    continue

                annotations = parse_label_file(label_path)
                for index, annotation in enumerate(annotations):
                    try:
                        crop = perspective_transform(
                            image, annotation['points'], output_size
                        )
                    except cv2.error as error:  # pragma: no cover
                        plate_text = annotation.get('text', 'N/A')
                        print(
                            "Could not warp plate "
                            f"'{plate_text}' in {label_path}: {error}"
                        )
                        continue

                    crop_name = f"{image_path.stem}_{index}.jpg"
                    crop_path = output_path / crop_name
                    cv2.imwrite(str(crop_path), crop)

                    relative_path = crop_path.relative_to(data_root_path)
                    writer.write(f"{relative_path}\t{annotation['text']}\n")
                    charset_characters.update(annotation['text'])

    charset_file = config_path / 'charset.txt'
    with charset_file.open('w', encoding='utf-8') as handle:
        handle.write('-\n')  # Blank token for CTC
        for character in sorted(charset_characters):
            handle.write(f"{character}\n")

    print(f"\nFinished processing. Cropped images are in '{output_path}'.")
    print(
        "Dataset list files created: rec_train.txt, rec_val.txt, "
        f"rec_test.txt in '{data_root_path}'."
    )
    print(
        f"Character set saved to '{charset_file}'. Total characters: "
        f"{len(charset_characters)}"
    )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Generate rectified license-plate crops and annotation lists "
            "for recognition training."
        )
    )
    parser.add_argument(
        '--data-root',
        type=str,
        default='./CarDatabase',
        help='Path to the root of the CarDatabase dataset.',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./CarDatabase/rec_crops',
        help='Directory to save cropped plate images.',
    )
    parser.add_argument(
        '--config-dir',
        type=str,
        default='./configs/rec',
        help='Directory to save the charset.txt file.',
    )
    parser.add_argument(
        '--crop-width',
        type=int,
        default=160,
        help='Width of the rectified crop in pixels.',
    )
    parser.add_argument(
        '--crop-height',
        type=int,
        default=48,
        help='Height of the rectified crop in pixels.',
    )

    arguments = parser.parse_args()
    main(
        arguments.data_root,
        arguments.output_dir,
        arguments.config_dir,
        crop_width=arguments.crop_width,
        crop_height=arguments.crop_height,
    )
