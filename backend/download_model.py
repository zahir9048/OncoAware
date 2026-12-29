"""Download and verify the GitHub release assets for all live models."""
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

RELEASE = "https://github.com/zahir9048/OncoAware/releases/download"
DIGESTS = {
    "oncoaware-inference.json": "95a380babdcbb6664ea0db221c873205f944c1b99b63fb6837be417c22395ade",
    "oncoaware-stain-resnet18.pt": "4a819664dc857781560038d8ec4694230a796a49dcc37e6c0a54e56f15fff1fe",
}
RESEARCH_DIGESTS = {
    "oncoaware-research-inference.json": "1f47afbc16a7c8a8b214994c3d6a2c53a23ec7d68e0d509b56eefd0bb983d38d",
    "oncoaware-fastapi-integration.md": "a26a4dc657e568685f8accc2415db97693a76cc4771282b5842a3b933d586b00",
    "oncoaware-hospital1-mc-dropout-evaluation.json": "e78847c90409ff104f10ac4e67c0b89fbc8d570e1d6ca08dd63e66e1253809bd",
    "SHA256SUMS.txt": "d99b68da4a558198dfd4a782b38ded4e2e6f3703d0e0294b49673b62b9a0fb44",
    "oncoaware-original-resnet18-best.pt": "17958fbada04bbc15756129b742d33776ab128ad75251f534e0bc6ff65daccbb",
    "oncoaware-mc-dropout-resnet18-best.pt": "81955080f02894930981aa31b059fbda78c381689524b76ce824af513cd29358",
}
RESEARCH_MANIFEST = "oncoaware-research-inference.json"
RESEARCH_EVALUATION = "oncoaware-hospital1-mc-dropout-evaluation.json"
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def model_directory() -> Path:
    return ROOT / os.environ.get("ONCOAWARE_MODEL_DIR", "backend/models")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_verified_json(path: Path, digest: str) -> dict:
    if sha256(path) != digest:
        raise ValueError(f"Published SHA-256 mismatch for {path.name}")
    return read_json(path)


def verify_metadata(target: Path) -> None:
    sums = {name: digest for digest, name in
            (line.split() for line in (target / "SHA256SUMS.txt").read_text().splitlines() if line.strip())}
    if sums != {name: digest for name, digest in RESEARCH_DIGESTS.items() if name != "SHA256SUMS.txt"}:
        raise ValueError("The uploaded SHA256SUMS.txt and GitHub asset digests differ")

    stain = read_json(target / "oncoaware-inference.json")
    manifest = read_json(target / RESEARCH_MANIFEST)
    dropout = manifest["models"]["mc_dropout"]
    evaluation = read_json(target / RESEARCH_EVALUATION)
    specs = (stain, *manifest["models"].values(), manifest["mc_evaluation"])
    for spec in specs:
        if {**DIGESTS, **RESEARCH_DIGESTS}[spec["asset"]] != spec["sha256"]:
            raise ValueError(f"Published checkpoint or evaluation digest differs for {spec['asset']}")
    if (evaluation["dropout_checkpoint_sha256"] != dropout["sha256"]
            or evaluation["source_checkpoint_sha256"] != dropout["source_checkpoint_sha256"]
            or evaluation["mc_passes"] != dropout["mc_passes"]
            or evaluation["dropout_rate"] != dropout["dropout_rate"]
            or evaluation["mc_seed"] != dropout["reported_evaluation_seed"]):
        raise ValueError("Published dropout configuration differs from the experiment JSON")
    for mode, name in (("deterministic", "fine_tuned_dropout_disabled"), ("mc", "fine_tuned_mc_dropout")):
        recorded = evaluation["modes"][name]["thresholds"]
        if dropout["thresholds"][mode] != {
            "balanced_accuracy": recorded["balanced_accuracy"]["threshold"],
            "sensitivity_focused": recorded["sensitivity_at_85pct_specificity"]["threshold"],
        }:
            raise ValueError(f"Published {mode} thresholds differ from the experiment JSON")
    stain_record = evaluation["modes"]["existing_stain_deterministic"]["thresholds"]
    if stain["operating_points"] != {
        "balanced_accuracy": stain_record["balanced_accuracy"]["threshold"],
        "sensitivity_focused": stain_record["sensitivity_at_85pct_specificity"]["threshold"],
    }:
        raise ValueError("Stain release thresholds differ from the experiment JSON")


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
    target = model_directory()
    target.mkdir(parents=True, exist_ok=True)
    releases = (("model-v1.0.0", DIGESTS), ("research-checkpoints-v1.0.0", RESEARCH_DIGESTS))
    with tempfile.TemporaryDirectory(dir=target) as staging:
        for tag, assets in releases:
            for filename, digest in assets.items():
                destination = target / filename
                if destination.is_file() and sha256(destination) == digest:
                    print(f"Verified {destination}")
                    continue
                pending = Path(staging) / filename
                with urlopen(f"{RELEASE}/{tag}/{filename}", timeout=60) as response, pending.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
                if sha256(pending) != digest:
                    raise ValueError(f"SHA-256 mismatch for {filename}")
                pending.replace(destination)
                print(f"Installed and verified {destination}")
    verify_metadata(target)


if __name__ == "__main__":
    main()
