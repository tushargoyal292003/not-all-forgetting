import pytest

from ctail.utils.paths import DATA_DIR, SPLITS_DIR


def _data_ready() -> bool:
    return (DATA_DIR / "cifar-100-python").is_dir() and (SPLITS_DIR / "manifest.json").exists()


def pytest_collection_modifyitems(config, items):
    if _data_ready():
        return
    skip = pytest.mark.skip(reason="datasets/splits missing: run `python scripts/make_splits.py`")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
