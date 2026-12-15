import os
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--require-model", action="store_true", help="fail instead of skipping when the model bundle is missing")


@pytest.fixture(scope="session")
def model_dir(request) -> Path:
    path = os.environ.get("DARK_FLEET_MODEL_DIR", "")
    if not path or not (Path(path) / "manifest.json").is_file():
        msg = "set DARK_FLEET_MODEL_DIR to the core model bundle directory"
        if request.config.getoption("--require-model"):
            pytest.fail(msg)
        pytest.skip(msg)
    return Path(path)


@pytest.fixture(scope="session")
def core_model(model_dir):
    from dark_fleet import CoreModel

    m = CoreModel.load(model_dir)
    m.set_n_jobs(2)
    return m


@pytest.fixture(scope="session")
def scenario():
    from dark_fleet.synthetic import make_scenario

    return make_scenario()


@pytest.fixture(scope="session")
def scenario_features(scenario):
    from dark_fleet.features import build_feature_tables, model_input

    pings, ctx, train_ids, _ = scenario
    return model_input(build_feature_tables(pings, ctx, train_ids, ("test",))["test"])
