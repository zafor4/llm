"""Keep every test away from the real hub data in results/.

Without this, tests that include datasets, register models or create domains write into
the live registry, activity log and checkpoints folder, and can strip roles and locks
from models you actually use.
"""

import sys

import pytest

import src.api.main  # noqa: F401  (loads every module that holds a storage path)
from src.hub import paths

# Names defined in src/hub/paths.py that modules copy with `from ... import`.
_PATH_NAMES = (
    "RESULTS_DIR",
    "CHECKPOINTS_DIR",
    "REGISTRY_PATH",
    "ACTIVITY_PATH",
    "JOBS_PATH",
    "KEYS_PATH",
    "DATASETS_DIR",
    "DATASETS_REGISTRY_PATH",
    "DOMAINS_DIR",
    "MANIFEST_PATH",
)


@pytest.fixture(autouse=True)
def isolated_hub_storage(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("hub_storage")
    mapping = {}
    for name in _PATH_NAMES:
        real = getattr(paths, name, None)
        if real is None:
            continue
        mapping[real] = root / real.relative_to(paths.RESULTS_DIR) if name != "RESULTS_DIR" else root

    for module in list(sys.modules.values()):
        mod_name = getattr(module, "__name__", "")
        if not mod_name.startswith("src."):
            continue
        for name in _PATH_NAMES:
            value = getattr(module, name, None)
            if value in mapping:
                monkeypatch.setattr(module, name, mapping[value], raising=False)
    # The sample manifest lives beside the other hub files.
    sample = sys.modules.get("src.hub.sample")
    if sample is not None and hasattr(sample, "MANIFEST_PATH"):
        monkeypatch.setattr(sample, "MANIFEST_PATH", root / "sample_manifest.json", raising=False)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)
    yield root
