import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xgmodel.data import GeneratorConfig, generate_shots, train_test_split_by_match  # noqa: E402
from xgmodel.model import XGModel  # noqa: E402


@pytest.fixture(scope="session")
def shots_and_roster():
    return generate_shots(GeneratorConfig(n_shots=4000, seed=11))


@pytest.fixture(scope="session")
def shots(shots_and_roster):
    return shots_and_roster[0]


@pytest.fixture(scope="session")
def roster(shots_and_roster):
    return shots_and_roster[1]


@pytest.fixture(scope="session")
def split(shots):
    return train_test_split_by_match(shots, test_frac=0.25, seed=3)


@pytest.fixture(scope="session")
def logistic_model(split):
    return XGModel("logistic").fit(split[0])


@pytest.fixture(scope="session")
def gbm_model(split):
    return XGModel("gbm", seed=1).fit(split[0])


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, logistic_model):
    return logistic_model.save(tmp_path_factory.mktemp("model") / "m.pkl")
