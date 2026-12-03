import pandas as pd
import pytest

from app.ml.dataset.validator import DatasetValidator


@pytest.fixture
def validator() -> DatasetValidator:
    return DatasetValidator()


def test_valid_dataset_passes(validator):
    df = pd.DataFrame({
        "age": [25, 30, 45],
        "income": [50000, 60000, 80000],
        "city": ["Kanpur", "Delhi", "Mumbai"],
    })
    result = validator.validate(df)

    assert result.valid is True
    assert result.errors == []
    assert result.metadata.row_count == 3
    assert result.metadata.column_count == 3
    assert "age" in result.metadata.numeric_columns
    assert "city" in result.metadata.categorical_columns


def test_empty_dataset_is_invalid(validator):
    df = pd.DataFrame({"age": pd.Series(dtype="int64"), "income": pd.Series(dtype="int64")})
    result = validator.validate(df)

    assert result.valid is False
    assert "EMPTY_DATASET" in [e.code for e in result.errors]



def test_missing_values_recorded_without_severity(validator):
    df = pd.DataFrame({"age": [25, 30, None], "income": [50000, None, 80000]})
    result = validator.validate(df)

    assert result.valid is True
    assert result.metadata.has_missing_values is True


def test_boolean_column_detected(validator):
    df = pd.DataFrame({"active": [True, False, True], "age": [25, 30, 45]})
    result = validator.validate(df)

    assert "active" in result.metadata.boolean_columns
    assert "age" in result.metadata.numeric_columns


def test_large_dataset_triggers_warning(validator):
    validator._large_dataset_row_threshold = 2
    df = pd.DataFrame({"age": [25, 30, 45]})
    result = validator.validate(df)

    assert result.valid is True
    assert "VERY_LARGE_DATASET" in [w.code for w in result.warnings]