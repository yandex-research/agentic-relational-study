"""Restore Astra's PubMedBERT checkpoint."""

import hashlib
import sys
from pathlib import Path

from safetensors.torch import load, save

REVISION = "b79526d6ef3645e0df4530322e266f24c829f5ef"
SOURCE = "929ddc16369bb4ff6f8e92a6ee9f5e0748f2bef33989b5617533dd50beebe4ef"
OUTPUT = "5bff0ca80755fd343beb36b12bd192b19704d8398d3eb444360606e57717f56b"


def convert(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Unexpected NeuML checkpoint")
    weights = load(raw)
    data = save({k: v.half() for k, v in weights.items() if not k.startswith("pooler")})
    if hashlib.sha256(data).hexdigest() != OUTPUT:
        raise ValueError("Conversion differs. Use the recorded Linux environment.")
    return data


def restore(root, source=None):
    targets = [
        root.parent / line.split("  ", 1)[1]
        for line in (root / "checksums.sha256").read_text().splitlines()
        if line.startswith(OUTPUT + "  ")
    ]
    if not targets:
        raise ValueError("Missing PubMedBERT entries in the submission manifest")
    missing = []
    data = None
    for target in targets:
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Unexpected checkpoint path {target}")
        if target.exists():
            data = target.read_bytes()
            if hashlib.sha256(data).hexdigest() != OUTPUT:
                raise ValueError(f"Unexpected weights at {target}")
        else:
            missing.append(target)
    if not missing:
        return
    if data is None:
        if source is None:
            from huggingface_hub import hf_hub_download

            source = hf_hub_download(
                "NeuML/pubmedbert-base-embeddings", "model.safetensors", revision=REVISION
            )
        data = convert(Path(source).read_bytes())
    for target in missing:
        with target.open("xb") as file:
            file.write(data)


if __name__ == "__main__":
    restore(Path(__file__).resolve().parents[1] / "experiments", *sys.argv[1:])
