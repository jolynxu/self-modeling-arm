from collections.abc import Iterator

import pytest

from self_model_arm.sim import ArmSim


@pytest.fixture(scope="session")
def sim() -> Iterator[ArmSim]:
    arm = ArmSim()
    yield arm
    arm.close()
