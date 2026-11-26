"""Project paths and the model registry (configs/models.toml)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
MODELS_DIR = REPO_ROOT / "models"
RUNS_DIR = REPO_ROOT / "runs"
REPORTS_DIR = REPO_ROOT / "reports"
DB_PATH = RUNS_DIR / "asd.duckdb"


@dataclass(frozen=True)
class GeneratorSpec:
    name: str
    role: str
    cli: str
    base_model: str
    hf_repo: str
    license: str
    gated: bool
    steps: int
    quantize: int
    saved_path: str

    @property
    def saved_dir(self) -> Path:
        return REPO_ROOT / self.saved_path

    def model_arg(self) -> list[str]:
        """`--model` flags for the mflux CLI: the saved quantized copy if present, else the Hub."""
        if self.saved_dir.is_dir():
            return ["--model", str(self.saved_dir), "--base-model", self.base_model]
        return ["--model", self.base_model, "-q", str(self.quantize)]


def load_registry(path: Path | None = None) -> dict:
    with open(path or CONFIG_DIR / "models.toml", "rb") as f:
        return tomllib.load(f)


def generators(path: Path | None = None) -> dict[str, GeneratorSpec]:
    reg = load_registry(path)
    return {name: GeneratorSpec(name=name, **spec) for name, spec in reg["generators"].items()}
