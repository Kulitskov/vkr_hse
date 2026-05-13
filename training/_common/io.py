from pathlib import Path


def project_root():
    return Path(__file__).resolve().parents[2]


def weights_dir():
    return project_root() / "models_weights"
