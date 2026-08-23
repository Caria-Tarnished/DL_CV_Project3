import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def parse_label_file(label_path):
    """
    Parses a label file to extract quadrilateral points, class IDs, and plate texts.
    Each line format: x1 y1 x2 y2 x3 y3 x4 y4 [class_id] plate_text
    """
    annotations = []
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            points = np.array([float(p) for p in parts[:8]], dtype=np.float32).reshape((4, 2))
            class_id = 0 # Unify class_id to 0 for 'plate'
            plate_text = parts[-1]
            annotations.append({'points': points, 'class_id': class_id, 'text': plate_text})
    return annotations

def convert_to_yolo_detect(annotations, img_width, img_height):
    """
    Converts quadrilateral points to YOLO detection format (class_id, xc, yc, w, h).
    Calculates the horizontal bounding rectangle for the points.
    """
    yolo_lines = []
    for ann in annotations:
        points = ann['points']
        
        # Calculate horizontal bounding rectangle
        x_min = np.min(points[:, 0])
        y_min = np.min(points[:, 1])
        x_max = np.max(points[:, 0])
        y_max = np.max(points[:, 1])
        
        # Clamp coordinates to be within image boundaries
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(img_width, x_max)
        y_max = min(img_height, y_max)

        # Convert to YOLO format (center_x, center_y, width, height) and normalize
        box_w = x_max - x_min
        box_h = y_max - y_min
        center_x = x_min + box_w / 2
        center_y = y_min + box_h / 2
        
        # Normalize
        center_x /= img_width
        center_y /= img_height
        box_w /= img_width
        box_h /= img_height
        
        # class_id xc yc w h
        yolo_line = f"{ann['class_id']} {center_x:.6f} {center_y:.6f} {box_w:.6f} {box_h:.6f}"
        yolo_lines.append(yolo_line)
        
    return yolo_lines

def process_dataset(data_root: Path):
    """
    Processes a whole dataset split (e.g., train, val, test).
    Reads original labels and images, creates new YOLO-formatted labels.
    """
    for split in ['train', 'val', 'test']:
        print(f"Processing '{split}' split...")
        image_dir = data_root / split / 'images'
        label_dir = data_root / split / 'labels'
        
        if not image_dir.exists() or not label_dir.exists():
            print(f"Warning: '{split}' directory not found, skipping.")
            continue

        image_files = sorted(list(image_dir.glob('*.jpg')))
        
        for img_path in tqdm(image_files, desc=f"Converting {split} labels"):
            # Get corresponding label path
            label_path = label_dir / f"{img_path.stem}.txt"
            
            if not label_path.exists():
                # If label doesn't exist, create an empty one
                label_path.touch()
                continue

            # Read image to get its dimensions
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    print(f"Warning: Could not read image {img_path}, skipping.")
                    continue
                img_height, img_width, _ = img.shape
            except Exception as e:
                print(f"Error reading image {img_path}: {e}")
                continue

            # Parse original labels and convert to YOLO format
            annotations = parse_label_file(label_path)
            if not annotations:
                # If file is empty or invalid, ensure an empty label file exists
                label_path.write_text("")
                continue

            yolo_lines = convert_to_yolo_detect(annotations, img_width, img_height)
            
            # Overwrite the original label file with the new format
            # IMPORTANT: This is a destructive operation. Backup original labels if needed.
            with open(label_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(yolo_lines))


if __name__ == '__main__':
    # It's recommended to make a backup of the CarDatabase/ directory before running.
    # This script will overwrite the label files in place.
    import argparse
    parser = argparse.ArgumentParser(description="Convert CCPD-style labels to YOLO detection format.")
    parser.add_argument('--data-root', type=str, default='./CarDatabase',
                        help='Path to the root of the CarDatabase dataset.')
    args = parser.parse_args()

    data_root_path = Path(args.data_root)
    
    # Simple user confirmation to prevent accidental overwrite
    print("="*50)
    print("WARNING: This script will OVERWRITE the label files in:")
    print(f"  - {data_root_path / 'train' / 'labels'}")
    print(f"  - {data_root_path / 'val' / 'labels'}")
    print(f"  - {data_root_path / 'test' / 'labels'}")
    print("\nPlease ensure you have a backup if you want to keep the original labels.")
    print("="*50)
    
    user_input = input("Continue? (y/n): ").strip().lower()

    if user_input == 'y':
        print("Starting conversion...")
        process_dataset(data_root_path)
        print("Conversion complete.")
    else:
        print("Conversion cancelled.")
