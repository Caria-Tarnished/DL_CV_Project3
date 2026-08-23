from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import (
    LPRDataset,
    LabelConverterCTC,
    default_collate_fn,
)
from .model import CRNN


def evaluate(
    model: CRNN,
    dataloader: DataLoader,
    converter: LabelConverterCTC,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluate sequence accuracy and average loss on the validation set.
    Returns (avg_loss, seq_acc).
    """
    model.eval()
    ctc_loss = nn.CTCLoss(blank=converter.blank_index, zero_infinity=True)
    total_loss = 0.0
    total_cnt = 0
    correct = 0

    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            logits = model(images)  # [T, B, C]
            log_probs = logits.log_softmax(dim=-1)
            T, B, _ = log_probs.size()
            input_lengths = torch.full(
                size=(B,), fill_value=T, dtype=torch.long, device=device
            )

            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
            total_loss += loss.item() * B
            total_cnt += B

            # Sequence accuracy (greedy decode)
            for i in range(B):
                pred_text = converter.greedy_decode(logits[:, i, :])
                if pred_text == batch["labels"][i]:
                    correct += 1

    avg_loss = total_loss / max(1, total_cnt)
    seq_acc = correct / max(1, total_cnt)
    return avg_loss, seq_acc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train CRNN for license plate recognition (CTC)."
    )
    parser.add_argument(
        "--train-list", type=str, default="CarDatabase/rec_train.txt",
        help="Training list file"
    )
    parser.add_argument(
        "--val-list", type=str, default="CarDatabase/rec_val.txt",
        help="Validation list file"
    )
    parser.add_argument(
        "--charset", type=str, default="configs/rec/charset.txt",
        help="Charset file path"
    )
    parser.add_argument("--epochs", type=int, default=50, help="Num epochs")
    parser.add_argument("--batch", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--height", type=int, default=48, help="Image height")
    parser.add_argument("--width", type=int, default=160, help="Image width")
    parser.add_argument(
        "--num-workers", type=int, default=4, help="DataLoader workers"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="cuda:id or cpu"
    )
    parser.add_argument(
        "--save-dir", type=str, default="outputs/rec", help="Save dir"
    )
    parser.add_argument(
        "--name", type=str, default="run1", help="Run name"
    )

    args = parser.parse_args()

    device = torch.device(args.device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    ))

    converter = LabelConverterCTC(args.charset)

    train_ds = LPRDataset(
        list_file=args.train_list,
        charset_path=args.charset,
        image_height=args.height,
        image_width=args.width,
        augment=True,
    )
    val_ds = LPRDataset(
        list_file=args.val_list,
        charset_path=args.charset,
        image_height=args.height,
        image_width=args.width,
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=default_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=default_collate_fn,
    )

    model = CRNN(num_classes=converter.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc_loss = nn.CTCLoss(blank=converter.blank_index, zero_infinity=True)

    save_root = Path(args.save_dir) / args.name
    save_root.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_cnt = 0

        for batch in train_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            logits = model(images)  # [T, B, C]
            log_probs = logits.log_softmax(dim=-1)
            T, B, _ = log_probs.size()
            input_lengths = torch.full(
                size=(B,), fill_value=T, dtype=torch.long, device=device
            )

            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            running_loss += loss.item() * B
            running_cnt += B
            global_step += 1

            if global_step % 50 == 0:
                avg_loss = running_loss / max(1, running_cnt)
                print(
                    f"Epoch {epoch}/{args.epochs} | Step {global_step} "
                    f"| Train Loss: {avg_loss:.4f}"
                )
                running_loss = 0.0
                running_cnt = 0

        # Validation
        val_loss, val_acc = evaluate(model, val_loader, converter, device)
        print(
            f"Epoch {epoch}: val_loss={val_loss:.4f}, "
            f"val_seq_acc={val_acc:.4f}"
        )

        # Save last
        ckpt = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "charset": converter.tokens,
            "args": vars(args),
            "epoch": epoch,
        }
        torch.save(ckpt, save_root / "last.pt")

        # Save best
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(ckpt, save_root / "best.pt")
            print("Saved new best model.")

    print("Training complete.")


if __name__ == "__main__":
    main()
