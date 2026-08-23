from ultralytics import YOLO
import argparse
import torch


def train_yolo(
    data_config_path,
    model_name='yolov8n.pt',
    epochs=100,
    batch_size=16,
    imgsz=640,
    project_name='det_training',
    run_name='exp',
    num_workers=2,
    device=None,
    cache_images=False,
):
    """
    Train a YOLOv8 model.

    Args:
        data_config_path (str): Path to the dataset YAML file.
        model_name (str): The YOLOv8 model to use
            (e.g., 'yolov8n.pt', 'yolov8s.pt').
        epochs (int): Number of training epochs.
        batch_size (int): Batch size for training.
        imgsz (int): Image size for training.
        project_name (str): Name of the project to save results.
        run_name (str): Name of the specific run.
        num_workers (int): Number of dataloader workers.
        device (str | None): Device to use, defaults to auto-detect.
        cache_images (bool): Whether to cache images in memory.
    """
    # Load a pretrained YOLO model
    model = YOLO(model_name)

    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    # Train the model
    print("Starting YOLOv8 training...")
    print(f"  - Data config: {data_config_path}")
    print(f"  - Model: {model_name}")
    print(f"  - Epochs: {epochs}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Image size: {imgsz}")
    print(f"  - Device: {device}")
    print(f"  - Dataloader workers: {num_workers}")

    model.train(
        data=data_config_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        workers=num_workers,
        device=device,
        cache=cache_images,
        project=project_name,
        name=run_name,
        exist_ok=True  # Allow overwriting existing run
    )

    print("\nTraining complete.")
    print(f"Results saved to '{project_name}/{run_name}'")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train a YOLOv8 detection model.'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='configs/det/data_detect.yaml',
        help='Path to the dataset configuration YAML file.',
    )
    parser.add_argument(
        '--model',
        type=str,
        default='yolov8n.pt',
        help='YOLOv8 model name (e.g., yolov8n.pt, yolov8s.pt).',
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=20,
        help='Number of training epochs.',
    )
    parser.add_argument(
        '--batch',
        type=int,
        default=8,
        help='Batch size for training.',
    )
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Image size for training.',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=2,
        help='Number of DataLoader workers (set <=2 for limited CPUs).',
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help=(
            "Device to use (e.g., 'cuda:0' or 'cpu'). "
            "Defaults to auto-detect."
        ),
    )
    parser.add_argument(
        '--cache-images',
        action='store_true',
        help='Cache images in memory to speed up training (uses more RAM).',
    )
    parser.add_argument(
        '--project',
        type=str,
        default='outputs/det',
        help='Project directory to save training results.',
    )
    parser.add_argument(
        '--name',
        type=str,
        default='run1',
        help='Name for the specific training run.',
    )

    args = parser.parse_args()

    train_yolo(
        data_config_path=args.data,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        project_name=args.project,
        run_name=args.name,
        num_workers=args.workers,
        device=args.device,
        cache_images=args.cache_images,
    )
