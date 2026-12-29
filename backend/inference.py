from dataclasses import dataclass
from io import BytesIO
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

from dotenv import load_dotenv
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.models import resnet18

from .download_model import (
    DIGESTS, RESEARCH_DIGESTS, RESEARCH_MANIFEST, ROOT, model_directory, read_json, read_verified_json, sha256,
)

load_dotenv(Path(__file__).with_name(".env"))

ModelId = Literal["stain", "original", "dropout_off", "dropout"]
InferenceMode = Literal["deterministic", "mc"]
Objective = Literal["sensitivity_focused", "balanced_accuracy"]
Policy = Literal["general", "uncertain_normal", "random_normal", "hybrid"]
MAX_FILE_BYTES = 1024 * 1024
MAX_BATCH = 32
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PATCH_SIZE = (96, 96)
TUMOR_INDEX = 1
OBJECTIVES = ("sensitivity_focused", "balanced_accuracy")
LOG = logging.getLogger(__name__)

STAIN_ASSET = "oncoaware-stain-resnet18.pt"
ORIGINAL_ASSET = "oncoaware-original-resnet18-best.pt"
DROPOUT_ASSET = "oncoaware-mc-dropout-resnet18-best.pt"


class ModelUnavailable(Exception):
    pass


class InvalidPatch(Exception):
    pass


@dataclass(frozen=True)
class ModelSpec:
    label: str
    family: str
    mode: InferenceMode = "deterministic"


MODELS: dict[ModelId, ModelSpec] = {
    "stain": ModelSpec("Stain-augmented ResNet-18", "stain"),
    "original": ModelSpec("Original ResNet-18", "original"),
    "dropout_off": ModelSpec("Fine-tuned ResNet-18 · Deterministic", "mc_dropout"),
    "dropout": ModelSpec("Fine-tuned ResNet-18 · MC dropout", "mc_dropout", "mc"),
}


@dataclass(frozen=True)
class ModelConfig:
    checkpoint: Path
    digest: str
    thresholds: dict[str, float]
    dropout_rate: float
    passes: int
    source_files: tuple[Path, ...]

    def signature(self) -> tuple:
        return tuple((path, stat.st_size, stat.st_mtime_ns)
                     for path in (self.checkpoint, *self.source_files) for stat in (path.stat(),))


def checkpoint_path(asset: str, override: str, previous: Path) -> Path:
    configured = os.getenv(override)
    if configured:
        return ROOT / configured
    published = model_directory() / asset
    return previous if not published.exists() and previous.is_file() else published


def validate_input(meta: dict) -> None:
    shape = meta["input"]
    normalization = shape["normalization"]
    if ((shape["width"], shape["height"]) != PATCH_SIZE or shape["color_mode"] != "RGB"
            or tuple(normalization["mean"]) != MEAN or tuple(normalization["std"]) != STD
            or meta["class_indices"] != {"normal": 0, "tumor": TUMOR_INDEX}):
        raise ValueError("Release metadata differs from configured input processing")


def resolve_config(spec: ModelSpec) -> ModelConfig:
    directory = model_directory()
    if spec.family == "stain":
        manifest = directory / "oncoaware-inference.json"
        document = read_verified_json(manifest, DIGESTS[manifest.name])
        validate_input(document)
        if document["asset"] != STAIN_ASSET or document["sha256"] != DIGESTS[STAIN_ASSET]:
            raise ValueError("Published stain metadata has an unexpected checkpoint")
        return ModelConfig(directory / STAIN_ASSET, document["sha256"], document["operating_points"], 0, 0, (manifest,))

    manifest = directory / RESEARCH_MANIFEST
    if spec.family == "original":
        asset = ORIGINAL_ASSET
        path = checkpoint_path(asset, "ONCOAWARE_ORIGINAL_CHECKPOINT",
                               ROOT / "runs/resnet18-20261209-004502/checkpoints/best.pt")
    else:
        asset = DROPOUT_ASSET
        path = checkpoint_path(asset, "ONCOAWARE_DROPOUT_CHECKPOINT", directory / "oncoaware-mc-dropout.pt")
    if not path.is_file():
        raise ModelUnavailable("Checkpoint unavailable")

    if manifest.is_file():
        document = read_verified_json(manifest, RESEARCH_DIGESTS[manifest.name])
        validate_input(document)
        checkpoint = document["models"][spec.family]
        if checkpoint["asset"] != asset or checkpoint["sha256"] != RESEARCH_DIGESTS[asset]:
            raise ValueError("Published research metadata has an unexpected checkpoint")
        return ModelConfig(
            path, checkpoint["sha256"], checkpoint["thresholds"][spec.mode], checkpoint["dropout_rate"],
            checkpoint.get("mc_passes", 0) if spec.mode == "mc" else 0, (manifest,),
        )

    # Older installations can retain the exact research checkpoints at their original paths.
    if spec.family == "original":
        return ModelConfig(path, RESEARCH_DIGESTS[asset],
                           {"balanced_accuracy": 0.6782180070877075, "sensitivity_focused": 0.3914440870285034},
                           0, 0, ())
    evaluation = ROOT / os.environ.get("ONCOAWARE_DROPOUT_RESULTS", directory / "hospital1_mc_dropout_comparison.json")
    if not evaluation.is_file():
        raise ModelUnavailable("Research release metadata unavailable")
    document = read_verified_json(evaluation, RESEARCH_DIGESTS["oncoaware-hospital1-mc-dropout-evaluation.json"])
    key = "fine_tuned_mc_dropout" if spec.mode == "mc" else "fine_tuned_dropout_disabled"
    values = document["modes"][key]["thresholds"]
    thresholds = {"balanced_accuracy": values["balanced_accuracy"]["threshold"],
                  "sensitivity_focused": values["sensitivity_at_85pct_specificity"]["threshold"]}
    return ModelConfig(path, RESEARCH_DIGESTS[asset], thresholds, document["dropout_rate"],
                       document["mc_passes"] if spec.mode == "mc" else 0, (evaluation,))


def model_config(spec: ModelSpec) -> ModelConfig:
    try:
        config = resolve_config(spec)
        if not config.checkpoint.is_file():
            raise ModelUnavailable("Checkpoint unavailable")
        if not all(0 <= config.thresholds[key] <= 1 for key in OBJECTIVES):
            raise ValueError("Decision thresholds must be in [0, 1]")
        if spec.mode == "mc" and config.passes < 2:
            raise ValueError("MC inference needs stochastic head passes")
        return config
    except FileNotFoundError as exc:
        raise ModelUnavailable("Inference metadata unavailable") from exc
    except (OSError, ValueError, TypeError, KeyError) as exc:
        LOG.warning("Invalid %s model metadata: %s", spec.label, exc)
        raise ModelUnavailable("Model metadata could not be verified") from exc


def patch_tensor(contents: bytes) -> torch.Tensor:
    if not contents or len(contents) > MAX_FILE_BYTES:
        raise InvalidPatch("Each patch must be between 1 byte and 1 MiB.")
    try:
        with Image.open(BytesIO(contents), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.size != PATCH_SIZE:
                raise InvalidPatch("Upload a 96 × 96 patch. Images are kept at their native size.")
            if getattr(image, "n_frames", 1) != 1:
                raise InvalidPatch("Upload a single-frame image.")
            return PREPROCESS(image.convert("RGB"))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
        raise InvalidPatch("Unreadable image. Use a PNG, JPEG, or WebP patch.") from exc


PREPROCESS = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
MODEL_LOCK = Lock()
LOADED: dict[ModelId, "Predictor"] = {}
NETWORKS: dict[str, tuple[tuple, "Network"]] = {}
LOAD_ERRORS: dict[str, tuple[tuple, str]] = {}


def preferred_device() -> str:
    return "cuda" if os.getenv("ONCOAWARE_DEVICE", "auto").lower() != "cpu" and torch.cuda.is_available() else "cpu"


def entropy(probability: np.ndarray) -> np.ndarray:
    complement = 1 - probability
    return -(probability * np.log(np.where(probability > 0, probability, 1))
             + complement * np.log(np.where(complement > 0, complement, 1)))


class Network:
    def __init__(self, config: ModelConfig):
        if sha256(config.checkpoint) != config.digest:
            raise ValueError("Checkpoint SHA-256 differs from the published release")
        checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
        self.model = resnet18(weights=None)
        head = nn.Linear(self.model.fc.in_features, 2)
        self.dropout_rate = config.dropout_rate
        if self.dropout_rate:
            if checkpoint["dropout_rate"] != self.dropout_rate:
                raise ValueError("Checkpoint dropout rate differs from the published release")
            self.model.fc = nn.Sequential(nn.Dropout(self.dropout_rate), head)
        else:
            self.model.fc = head
        self.model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
        self.model.eval()
        self.device = preferred_device()
        if self.device == "cuda":
            try:
                self.model.to("cuda")
                with torch.inference_mode():
                    self.model(torch.zeros(1, 3, *PATCH_SIZE, device="cuda"))
                    torch.cuda.synchronize()
            except (RuntimeError, AssertionError, OSError) as exc:
                LOG.warning("CUDA warm-up failed. Using CPU: %s", exc)
                self.device = "cpu"
                self.model.to("cpu")
        self.backbone = nn.Sequential(*list(self.model.children())[:-1]).eval() if self.dropout_rate else None

    def mc_samples(self, inputs: torch.Tensor, passes: int, seed: int | None) -> np.ndarray:
        features = self.backbone(inputs).flatten(1)
        expanded = features.unsqueeze(0).expand(passes, -1, -1)
        if seed is None:
            masked = F.dropout(expanded, p=self.dropout_rate, training=True)
        else:
            # A private generator makes external evaluation reproducible across requests.
            generator = torch.Generator(device=features.device).manual_seed(seed)
            keep = 1 - self.dropout_rate
            mask = torch.empty_like(expanded).bernoulli_(keep, generator=generator).div_(keep)
            masked = expanded * mask
        scores = self.model.fc[1](masked).softmax(dim=-1)[:, :, TUMOR_INDEX]
        return scores.cpu().numpy().astype(np.float64)


class Predictor:
    def __init__(self, model_id: ModelId, spec: ModelSpec, config: ModelConfig, network: Network, signature: tuple):
        self.model_id = model_id
        self.mode = spec.mode
        self.thresholds = config.thresholds
        self.passes = config.passes
        self.network = network
        self.signature = signature
        self.device = network.device

    @torch.inference_mode()
    def predict(self, tensors: list[torch.Tensor], objective: Objective, mc_seed: int | None = None) -> tuple[list[dict], float]:
        start = perf_counter()
        inputs = torch.stack(tensors).to(self.device)
        samples = self.network.mc_samples(inputs, self.passes, mc_seed) if self.passes else None
        if samples is not None:
            scores = samples.mean(axis=0)
        else:
            scores = self.network.model(inputs).softmax(dim=-1)[:, TUMOR_INDEX].cpu().numpy().astype(np.float64)
        elapsed = (perf_counter() - start) * 1000
        threshold = self.thresholds[objective]
        uncertainty = entropy(scores)
        deviation = samples.std(axis=0) if samples is not None else None
        disagreement = np.maximum(uncertainty - entropy(samples).mean(axis=0), 0) if samples is not None else None
        return ([
            {
                "model": self.model_id,
                "mode": self.mode,
                "objective": objective,
                "predicted_class": "Tumor" if score >= threshold else "Normal",
                "tumor_probability": float(score),
                "mean_tumor_probability": float(score) if self.passes else None,
                "normal_probability": float(1 - score),
                "predictive_entropy": float(uncertainty[i]),
                "predictive_std": float(deviation[i]) if deviation is not None else None,
                "mutual_information": float(disagreement[i]) if disagreement is not None else None,
                "mc_passes": self.passes or None,
                "threshold": threshold,
                "threshold_distance": float(abs(score - threshold)),
                "device": self.device,
            }
            for i, score in enumerate(scores)
        ], elapsed)


def models_payload() -> list[dict]:
    result = []
    for model_id, spec in MODELS.items():
        thresholds = {}
        reason = None
        try:
            config = model_config(spec)
            thresholds = config.thresholds
            prior = LOAD_ERRORS.get(spec.family)
            if prior and prior[0] == config.signature():
                reason = prior[1]
        except (ModelUnavailable, FileNotFoundError) as exc:
            reason = str(exc) if isinstance(exc, ModelUnavailable) else "Checkpoint unavailable"
        result.append({"id": model_id, "label": spec.label, "mode": spec.mode, "available": reason is None,
                       "thresholds": thresholds, "reason": reason})
    return result


def get_model(model_id: ModelId) -> Predictor:
    with MODEL_LOCK:
        spec = MODELS[model_id]
        config = model_config(spec)
        try:
            signature = config.signature()
        except FileNotFoundError as exc:
            raise ModelUnavailable("Checkpoint unavailable") from exc
        loaded = LOADED.get(model_id)
        if loaded is not None and loaded.signature == signature:
            return loaded
        error = LOAD_ERRORS.get(spec.family)
        if error and error[0] == signature:
            raise ModelUnavailable(error[1])
        cached = NETWORKS.get(spec.family)
        if cached is not None and cached[0] == signature:
            network = cached[1]
        else:
            try:
                network = Network(config)
            except Exception as exc:
                LOG.exception("Unable to load model %s", model_id)
                message = "Checkpoint could not be verified or loaded"
                LOAD_ERRORS[spec.family] = (signature, message)
                raise ModelUnavailable(message) from exc
            NETWORKS[spec.family] = (signature, network)
        predictor = Predictor(model_id, spec, config, network, signature)
        LOADED[model_id] = predictor
        return predictor


def review_queue(rows: list[dict], budget: int, policy: Policy, seed: int) -> dict:
    """Apply the study's distance ranking and quota rules to one upload batch."""
    distances = np.array([row["threshold_distance"] for row in rows])
    ranks = np.lexsort((np.arange(len(rows)), distances))
    normal = np.array([row["predicted_class"] == "Normal" for row in rows])
    ranked_normal = ranks[normal[ranks]]
    quota = budget * len(rows) // 100
    comparable_quota = min(quota, len(ranked_normal))
    match policy:
        case "general":
            selected = ranks[:comparable_quota]
        case "uncertain_normal":
            selected = ranked_normal[:comparable_quota]
        case "random_normal":
            selected = np.random.default_rng(seed).permutation(np.flatnonzero(normal))[:comparable_quota]
        case "hybrid":
            normal_slots = 70 * quota // 100
            selected = np.concatenate((ranked_normal[:normal_slots], ranks[~normal[ranks]][:quota - normal_slots]))
    for position, index in enumerate(ranks, start=1):
        rows[index]["uncertainty_rank"] = position
    order = {int(index): rank for rank, index in enumerate(selected, start=1)}
    for index, row in enumerate(rows):
        row["review_priority"] = order.get(index)
        row["referred"] = index in order
    return {"target_budget_pct": budget, "target_slots": quota, "policy": policy,
            "referred_count": len(selected), "coverage": 1 - len(selected) / len(rows),
            "random_seed": seed if policy == "random_normal" else None}
