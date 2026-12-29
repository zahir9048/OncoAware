"""Train CAMELYON17 ResNet-18 on the official training and ID validation splits."""

import argparse
import hashlib
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from wilds import get_dataset


ROOT = Path(__file__).resolve().parent.parent
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class HEStainJitter:
    """Scale hematoxylin and eosin optical densities independently per patch."""

    def __init__(self, device, seed, strength, probability=0.5):
        self.strength = strength
        self.probability = probability
        self.rng = torch.Generator(device=device).manual_seed(seed)
        # Rows are the H, E, and third basis vectors of the fixed HED basis.
        self.basis = torch.tensor(
            [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]],
            device=device,
        )
        self.inverse_basis = torch.linalg.inv(self.basis)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def __call__(self, images):
        rgb = images.permute(0, 2, 3, 1)
        batch = rgb.shape[0]
        random_values = torch.rand((batch, 3), device=rgb.device, generator=self.rng)
        apply = random_values[:, 0] < self.probability
        he = 1 + self.strength * (2 * random_values[:, 1:] - 1)
        scale = torch.cat((he, torch.ones_like(he[:, :1])), dim=1)
        matrix = (self.inverse_basis[None] * scale[:, None, :]) @ self.basis
        density = -rgb.clamp_min(1 / 255).log()
        changed = (-torch.bmm(density.reshape(batch, -1, 3), matrix)).exp()
        changed = changed.reshape_as(rgb).clamp(0, 1)
        rgb = torch.where(apply[:, None, None, None], changed, rgb)
        return (rgb.permute(0, 3, 1, 2) - self.mean) / self.std


def log(message):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}", flush=True)


def save_checkpoint(state, path):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    # Accumulate on the GPU and synchronize once, after the validation pass.
    counts = torch.zeros(4, device=device, dtype=torch.int64)
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            predictions = model(images).argmax(dim=1)
        positive = labels == 1
        negative = labels == 0
        counts += torch.stack((
            ((predictions == 1) & positive).sum(), positive.sum(),
            ((predictions == 0) & negative).sum(), negative.sum(),
        ))
    true_positive, positives, true_negative, negatives = counts.tolist()
    sensitivity = true_positive / positives
    specificity = true_negative / negatives
    return (sensitivity + specificity) / 2, sensitivity, specificity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stain-strength", type=float, default=0.0,
                        help="Maximum fractional change in H and E stain intensity")
    parser.add_argument("--init-checkpoint", type=Path, help="Warm-start weights from a trained checkpoint")
    parser.add_argument("--dropout-rate", type=float, default=0.0, help="Dropout before the linear classifier")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    if not 0 <= args.dropout_rate < 1:
        parser.error("dropout rate must be in [0, 1)")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be positive and finite")
    if not 0 <= args.stain_strength < 1:
        parser.error("stain strength must be in [0, 1)")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive, and workers must be nonnegative")

    run_dir = args.run_dir.resolve()
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Training requires the RTX 5070.")
    device = torch.device("cuda:0")
    log(f"GPU: {torch.cuda.get_device_name(device)} | Torch: {torch.__version__}")
    log(f"Epochs: {args.epochs} | batch size: {args.batch_size} | workers: {args.workers} | seed: {args.seed}")

    augmentation = None
    train_transforms = [
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.ToTensor(),
    ]
    if args.stain_strength:
        augmentation = HEStainJitter(device, args.seed, args.stain_strength)
        log(f"H&E optical-density jitter | strength +/-{args.stain_strength:.0%} "
            f"| applies to {augmentation.probability:.0%} of training patches")
    else:
        train_transforms.append(transforms.Normalize(MEAN, STD))
    train_transform = transforms.Compose(train_transforms)
    val_transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    dataset = get_dataset(
        dataset="camelyon17", version="1.0", root_dir=str(ROOT / "dataset"),
        download=False, split_scheme="official",
    )
    training = dataset.get_subset("train", transform=train_transform)
    validation = dataset.get_subset("id_val", transform=val_transform)
    train_centers = set(training.metadata_array[:, 0].tolist())
    validation_centers = set(validation.metadata_array[:, 0].tolist())
    if len(train_centers) != 3 or not validation_centers <= train_centers:
        raise RuntimeError("Unexpected train or in-distribution validation hospital membership.")
    log(f"Official split | training: {len(training):,} | ID validation: {len(validation):,} | hospitals: {sorted(train_centers)}")

    loader_options = {
        "batch_size": args.batch_size, "num_workers": args.workers,
        "pin_memory": True, "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        training, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
        **loader_options,
    )
    val_loader = DataLoader(validation, shuffle=False, **loader_options)

    torch.hub.set_dir(str(ROOT / ".cache" / "torch"))
    weights = ResNet18_Weights.DEFAULT
    source = None
    if args.init_checkpoint:
        init_path = args.init_checkpoint.resolve()
        with init_path.open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        initial = torch.load(init_path, map_location="cpu", weights_only=True)
        if initial.get("dropout_rate", 0.0) or initial["split_scheme"] != "official":
            raise ValueError("Expected an official, non-dropout source checkpoint.")
        source = {"path": str(init_path), "sha256": source_hash, "epoch": initial["epoch"]}
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(initial["model"])
        log(f"Warm start from epoch {source['epoch']} | SHA-256: {source_hash}")
    else:
        log("Loading ImageNet-pretrained ResNet-18 weights")
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)
    if args.dropout_rate:
        model.fc = nn.Sequential(nn.Dropout(args.dropout_rate), model.fc)
        log(f"Dropout before final linear layer | rate {args.dropout_rate:.2f}")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    learning_rate = args.learning_rate
    log(f"AdamW learning rate: {learning_rate:g}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -math.inf
    batches = len(train_loader)
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.monotonic()
        last_update = epoch_start
        total_loss = torch.zeros((), device=device)
        example_count = 0
        log(f"Epoch {epoch}/{args.epochs} started | {batches:,} training batches")
        for step, (images, labels, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if augmentation is not None:
                images = augmentation(images)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            count = labels.size(0)
            total_loss += loss.detach() * count
            example_count += count

            now = time.monotonic()
            if step == 1 or step == batches or now - last_update >= 10:
                mean_loss = total_loss.item() / example_count
                if not math.isfinite(mean_loss):
                    raise RuntimeError("Training loss became non-finite.")
                remaining = (now - epoch_start) / step * (batches - step)
                log(f"Epoch {epoch}/{args.epochs} | batch {step:,}/{batches:,} "
                    f"({step / batches:.1%}) | mean loss {mean_loss:.4f} | epoch ETA {remaining / 60:.1f} min")
                last_update = now

        log(f"Epoch {epoch}/{args.epochs} | running ID validation")
        score, sensitivity, specificity = validate(model, val_loader, device)
        is_best = score > best_score
        if is_best:
            best_score = score
        state = {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "id_val_balanced_accuracy": score,
            "best_id_val_balanced_accuracy": best_score,
            "seed": args.seed, "batch_size": args.batch_size, "learning_rate": learning_rate,
            "dataset": "camelyon17_v1.0", "split_scheme": "official",
            "training_split": "train", "checkpoint_selection_split": "id_val",
            "pretrained_weights": str(weights), "normalization": {"mean": MEAN, "std": STD},
            "dropout_rate": args.dropout_rate, "source_checkpoint": source,
            "stain_augmentation": None if augmentation is None else {
                "method": "independent H and E optical-density intensity scaling",
                "strength": augmentation.strength, "probability": augmentation.probability,
            },
        }
        save_checkpoint(state, checkpoint_dir / "last.pt")
        if is_best:
            save_checkpoint(state, checkpoint_dir / "best.pt")
        log(f"Epoch {epoch}/{args.epochs} | ID val balanced accuracy {score:.4f} | "
            f"sensitivity {sensitivity:.4f} | specificity {specificity:.4f} | "
            f"checkpoint {'best.pt and last.pt' if is_best else 'last.pt'}")

    log(f"Training complete | best ID val balanced accuracy {best_score:.4f} | elapsed {(time.monotonic() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
