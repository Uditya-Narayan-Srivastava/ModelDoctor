import dataclasses

import pytest

from app.ml.dataset.diagnostics.config import DiagnosticConfig, SeverityLadder
from app.ml.dataset.diagnostics.findings import Severity


# --- SeverityLadder ---------------------------------------------------

def test_ladder_returns_highest_step_reached():
    ladder = SeverityLadder(((5.0, Severity.LOW), (20.0, Severity.MEDIUM), (50.0, Severity.HIGH)))

    assert ladder.severity_for(5.0) is Severity.LOW
    assert ladder.severity_for(19.99) is Severity.LOW
    assert ladder.severity_for(20.0) is Severity.MEDIUM
    assert ladder.severity_for(1000.0) is Severity.HIGH


def test_ladder_floor_and_reached():
    ladder = SeverityLadder(((5.0, Severity.LOW), (20.0, Severity.HIGH)))

    assert ladder.floor == 5.0
    assert ladder.reached(5.0) is True
    assert ladder.reached(4.99) is False


def test_ladder_accepts_string_severities():
    ladder = SeverityLadder(((1, "LOW"), (2, "HIGH")))

    assert ladder.severity_for(2) is Severity.HIGH


def test_ladder_rejects_empty_steps():
    with pytest.raises(ValueError):
        SeverityLadder(())


def test_ladder_rejects_descending_steps():
    with pytest.raises(ValueError):
        SeverityLadder(((20.0, Severity.HIGH), (5.0, Severity.LOW)))


def test_ladder_rejects_invalid_severity():
    with pytest.raises(ValueError):
        SeverityLadder(((1.0, "SEVERE"),))


# --- DiagnosticConfig defaults ---------------------------------------

def test_config_default_values():
    config = DiagnosticConfig()

    assert config.missing_value_ladder.floor == 0.0
    assert config.near_constant_ladder.floor == 0.95
    assert config.high_cardinality_ladder.floor == 50
    assert config.id_uniqueness_threshold == 0.95
    assert config.outlier_iqr_multiplier == 1.5
    assert config.imbalance_ladder.floor == 3.0
    assert config.classification_max_unique_values == 20
    assert config.constant_column_severity is Severity.MEDIUM
    assert config.target_high_cardinality_severity is Severity.HIGH


def test_config_default_ladders_are_all_valid_severity_ladders():
    ladders = [v for v in vars(DiagnosticConfig()).values() if isinstance(v, SeverityLadder)]

    assert len(ladders) == 7
    for ladder in ladders:
        thresholds = [t for t, _ in ladder.steps]
        assert thresholds == sorted(thresholds)
        assert all(isinstance(s, Severity) for _, s in ladder.steps)


def test_config_default_imbalance_example():
    ladder = DiagnosticConfig().imbalance_ladder

    assert ladder.reached(1.0) is False          # balanced: not flagged
    assert ladder.severity_for(15.67) is Severity.MEDIUM   # ~94/6 split
    assert ladder.severity_for(150.0) is Severity.CRITICAL


def test_two_default_configs_are_equal():
    assert DiagnosticConfig() == DiagnosticConfig()


# --- Overrides --------------------------------------------------------

def test_config_override_single_value_without_changing_original():
    original = DiagnosticConfig()
    custom = dataclasses.replace(original, id_uniqueness_threshold=0.9)

    assert custom.id_uniqueness_threshold == 0.9
    assert original.id_uniqueness_threshold == 0.95
    assert custom.outlier_iqr_multiplier == original.outlier_iqr_multiplier


def test_config_override_a_ladder():
    custom = dataclasses.replace(
        DiagnosticConfig(), missing_value_ladder=SeverityLadder(((1.0, Severity.HIGH),))
    )

    assert custom.missing_value_ladder.severity_for(1.0) is Severity.HIGH
    assert DiagnosticConfig().missing_value_ladder.severity_for(1.0) is Severity.LOW


def test_config_is_immutable():
    config = DiagnosticConfig()

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.id_uniqueness_threshold = 0.5


def test_config_accepts_severity_override_as_string():
    custom = dataclasses.replace(DiagnosticConfig(), constant_column_severity="HIGH")

    assert custom.constant_column_severity is Severity.HIGH


def test_config_rejects_invalid_severity_override():
    with pytest.raises(ValueError):
        DiagnosticConfig(constant_column_severity="SEVERE")


@pytest.mark.parametrize(
    "overrides",
    [
        {"id_uniqueness_threshold": 0},
        {"id_uniqueness_threshold": 1.5},
        {"outlier_iqr_multiplier": 0},
        {"outlier_min_unique_values": 0},
        {"classification_max_unique_values": 1},
        {"max_string_length": 3},
    ],
)
def test_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        DiagnosticConfig(**overrides)