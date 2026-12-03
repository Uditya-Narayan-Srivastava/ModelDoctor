from pathlib import Path

import pytest

from app.ml.dataset.exceptions import DatasetLoadError
from app.ml.dataset.loader import DatasetLoader

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def test_load_valid_csv():
    df = DatasetLoader().load(str(FIXTURES / "valid_dataset.csv"))
    assert df.shape == (4, 4)


def test_load_missing_file_raises_file_not_found():
    with pytest.raises(DatasetLoadError) as exc_info:
        DatasetLoader().load(str(FIXTURES / "does_not_exist.csv"))
    assert exc_info.value.code == "FILE_NOT_FOUND"


def test_load_empty_file_raises_empty_file():
    with pytest.raises(DatasetLoadError) as exc_info:
        DatasetLoader().load(str(FIXTURES / "empty_dataset.csv"))
    assert exc_info.value.code == "EMPTY_FILE"


def test_load_malformed_csv_raises_invalid_csv():
    with pytest.raises(DatasetLoadError) as exc_info:
        DatasetLoader().load(str(FIXTURES / "malformed_dataset.csv"))
    assert exc_info.value.code == "INVALID_CSV"


def test_load_header_only_csv_succeeds_with_zero_rows():
    df = DatasetLoader().load(str(FIXTURES / "header_only.csv"))
    assert df.shape == (0, 3)

def test_load_duplicate_column_names_raises_error():
    with pytest.raises(DatasetLoadError) as exc_info:
        DatasetLoader().load(str(FIXTURES / "duplicate_columns.csv"))
    assert exc_info.value.code == "DUPLICATE_COLUMN_NAMES"