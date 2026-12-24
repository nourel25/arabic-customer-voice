import os

import pytest

# Tests never touch the GPU: another project may be using it.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["USE_TF"] = "0"


@pytest.fixture(scope="session")
def tiny_trained(tmp_path_factory):
    from tiny_model import save_tiny_model

    return save_tiny_model(tmp_path_factory.mktemp("tiny") / "trained")


@pytest.fixture(scope="session")
def tiny_exported(tiny_trained):
    """Exporting takes seconds, so all tests share one."""
    from acv.export import export_model

    return export_model(tiny_trained, tiny_trained.parent / "exported", version="tiny-1")
