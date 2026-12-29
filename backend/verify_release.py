"""Smoke-test the running service against a separately loaded release reference model."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from PIL import Image
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.models import resnet18

from .download_model import (
    DIGESTS, RESEARCH_DIGESTS, RESEARCH_MANIFEST, ROOT, model_directory, read_json, sha256, verify_metadata,
)


def request(base, path, fields=None, files=(), expected=200):
    headers = {}
    payload = None
    if fields is not None:
        boundary = uuid4().hex
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        entries = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
                   for key, value in fields.items()]
        for name, filename, data in files:
            entries += [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                        'Content-Type: image/png\r\n\r\n'.encode(), data, b"\r\n"]
        payload = b"".join([*entries, f"--{boundary}--\r\n".encode()])
    try:
        response = urlopen(Request(base + path, headers=headers, data=payload), timeout=90)
    except HTTPError as error:
        response = error
    with response:
        decoded = json.load(response)
        assert response.status == expected, (path, response.status, decoded)
        return decoded



def binary_entropy(probability):
    p = np.asarray(probability, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(-p * np.log(p)) + np.nan_to_num(-(1 - p) * np.log1p(-p))


def verify_research(base, model_dir, patches, transform):
    for filename, digest in RESEARCH_DIGESTS.items():
        assert sha256(model_dir / filename) == digest, filename
    verify_metadata(model_dir)
    research = read_json(model_dir / RESEARCH_MANIFEST)["models"]
    probe = request(base, "/predict/compare", {}, [("file", *patches[0])])
    outputs = {entry["model"]: entry["prediction"] for entry in probe["results"]}
    assert set(outputs) == {"original", "stain", "dropout_off", "dropout"} and all(outputs.values())
    device = torch.device(outputs["dropout"]["device"])
    for source_name, modes in (("original", (("original", "deterministic"),)),
                               ("mc_dropout", (("dropout_off", "deterministic"), ("dropout", "mc")))):
        spec = research[source_name]
        state = torch.load(model_dir / spec["asset"], map_location="cpu", weights_only=True)
        network = resnet18(weights=None)
        head = nn.Linear(network.fc.in_features, 2)
        network.fc = nn.Sequential(nn.Dropout(spec["dropout_rate"]), head) if spec["dropout_rate"] else head
        network.load_state_dict(state["model"], strict=True)
        network.to(device).eval()
        model_backbone = nn.Sequential(*list(network.children())[:-1]).eval()
        seed = spec.get("reported_evaluation_seed", 2026)
        for name, image_data in patches:
            with Image.open(BytesIO(image_data)) as image:
                tensor = transform(image.convert("RGB"))[None].to(device)
            with torch.inference_mode():
                ordinary = network(tensor).softmax(dim=-1)[0, 1].item()
                if spec["dropout_rate"]:
                    features = model_backbone(tensor).flatten(1)
                    repeated = features.expand(spec["mc_passes"], -1)
                    if device.type == "cpu":
                        with torch.random.fork_rng(devices=[]):
                            torch.manual_seed(seed)
                            masked = F.dropout(repeated, p=spec["dropout_rate"], training=True)
                    else:
                        generator = torch.Generator(device=device).manual_seed(seed)
                        keep = 1.0 - spec["dropout_rate"]
                        mask = torch.empty_like(repeated).bernoulli_(keep, generator=generator)
                        masked = repeated * (mask / keep)
                    draws = head(masked).softmax(dim=-1)[:, 1].cpu().numpy().astype(np.float64)
                    average = float(draws.mean())
                    deviation = float(draws.std())
                    mutual_information = max(float(binary_entropy(average) - binary_entropy(draws).mean()), 0)
            assert not any(module.training for module in network.modules() if isinstance(module, nn.BatchNorm2d))
            for model_id, mode in modes:
                for objective, threshold in spec["thresholds"][mode].items():
                    result = request(base, "/predict", {"model": model_id, "objective": objective, "mc_seed": seed},
                                     [("file", name, image_data)])
                    expected = average if mode == "mc" else ordinary
                    assert result["mode"] == mode and result["threshold"] == threshold
                    assert math.isclose(result["tumor_probability"], expected, abs_tol=2e-5)
                    assert math.isclose(result["predictive_entropy"], float(binary_entropy(expected)), abs_tol=3e-5)
                    assert result["predicted_class"] == ("Tumor" if expected >= threshold else "Normal")
                    if mode == "mc":
                        assert result["mc_passes"] == 30
                        assert math.isclose(result["mean_tumor_probability"], average, abs_tol=2e-5)
                        assert math.isclose(result["predictive_std"], deviation, abs_tol=2e-5)
                        assert math.isclose(result["mutual_information"], mutual_information, abs_tol=2e-5)
                    else:
                        assert result["mc_passes"] is None and result["predictive_std"] is None
                print(f"Verified {model_id} on {name} against direct checkpoint inference")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    base = parser.parse_args().api.rstrip("/")
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).with_name(".env"))
    model_dir = model_directory()
    for filename, digest in DIGESTS.items():
        assert sha256(model_dir / filename) == digest, filename
    config = json.loads((model_dir / "oncoaware-inference.json").read_text())
    normal = config["input"]["normalization"]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(normal["mean"], normal["std"])])
    reference = resnet18(weights=None)
    reference.fc = nn.Linear(reference.fc.in_features, 2)
    reference.load_state_dict(torch.load(model_dir / config["asset"], map_location="cpu", weights_only=True))
    reference.eval()
    torch.set_num_threads(2)
    samples = ROOT / "frontend/public/samples"
    health = request(base, "/health")
    assert health["status"] == "ok"
    models = {model["id"]: model for model in request(base, "/models")["models"]}
    assert models["stain"]["available"]
    headline = request(base, "/metrics")["headline"]
    assert headline["misses"] == [20842, 8263, 2172]
    patches = []
    for name in ("patch-275147.png", "patch-47170.png"):
        image_data = (samples / name).read_bytes()
        patches.append((name, image_data))
        with Image.open(BytesIO(image_data)) as image, torch.inference_mode():
            expected_probability = reference(transform(image.convert("RGB"))[None]).softmax(dim=1)[0, 1].item()
        for objective, threshold in config["operating_points"].items():
            result = request(base, "/predict", {"objective": objective}, [("file", name, image_data)])
            assert result["threshold"] == threshold
            assert result["predicted_class"] == ("Tumor" if expected_probability >= threshold else "Normal")
            assert math.isclose(result["tumor_probability"], expected_probability, abs_tol=2e-5)
            assert math.isclose(result["tumor_probability"] + result["normal_probability"], 1, abs_tol=1e-12)
            assert result["device"] in {"cpu", "cuda"}
            print(f"{name}: {objective}, {result['predicted_class']}, p={result['tumor_probability']:.8f}, {result['device']}")
    failed = request(base, "/predict", {}, [("file", "corrupt.png", b"not a PNG")], expected=422)
    assert "Unreadable image" in failed["detail"]
    wrong_size = BytesIO()
    Image.new("RGB", (64, 64)).save(wrong_size, format="PNG")
    failed = request(base, "/predict", {}, [("file", "size.png", wrong_size.getvalue())], expected=422)
    assert "96 × 96" in failed["detail"]
    failed = request(base, "/predict", {}, [("file", "large.png", b"x" * (1024 * 1024 + 1))], expected=422)
    assert "1 MiB" in failed["detail"]
    for model_id in ("original", "dropout_off", "dropout"):
        if not models[model_id]["available"]:
            request(base, "/predict", {"model": model_id}, [("file", *patches[0])], expected=503)
    batch_inputs = [("files", f"{i}-{patches[i % 2][0]}", patches[i % 2][1]) for i in range(10)]
    for policy in ("general", "uncertain_normal", "random_normal", "hybrid"):
        result = request(base, "/predict/batch", {"budget": "20", "policy": policy}, batch_inputs)
        rows, review = result["predictions"], result["review"]
        assert len(rows) == 10 and review["target_slots"] == 2
        assert sorted(row["uncertainty_rank"] for row in rows) == list(range(1, 11))
        reviewed = [row for row in rows if row["referred"]]
        ordered = sorted(rows, key=lambda row: row["uncertainty_rank"])
        normal = [row for row in ordered if row["predicted_class"] == "Normal"]
        assert math.isclose(review["coverage"], 1 - len(reviewed) / 10)
        if policy == "general":
            assert {row["filename"] for row in reviewed} == {row["filename"] for row in ordered[:min(2, len(normal))]}
        elif policy == "uncertain_normal":
            assert {row["filename"] for row in reviewed} == {row["filename"] for row in normal[:2]}
        elif policy == "random_normal":
            assert all(row["predicted_class"] == "Normal" for row in reviewed)
            assert review["random_seed"] == 42
        print(f"Batch {policy}: {review['referred_count']} referred, {review['coverage']:.0%} automatic coverage")
    request(base, "/predict/batch", {"budget": "20"}, batch_inputs[:1], expected=422)
    request(base, "/predict/batch", {"budget": "20"}, batch_inputs * 4, expected=422)
    if (model_dir / RESEARCH_MANIFEST).exists():
        verify_research(base, model_dir, patches, transform)
    print("Release, preprocessing, live API, validation, and batch checks passed.")


if __name__ == "__main__":
    main()
