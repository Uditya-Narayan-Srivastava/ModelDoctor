import numpy as np
import pandas as pd

from app.ml.dataset.diagnostics.config import DiagnosticConfig
from app.ml.dataset.diagnostics.target_task import CLASSIFICATION, REGRESSION, infer_target_task


def infer(values):
    return infer_target_task(pd.Series(values), DiagnosticConfig())


def test_boolean_target_is_classification():
    assert infer([True, False, True]) == CLASSIFICATION


def test_whole_number_target_with_few_values_is_classification():
    assert infer([0, 1, 0, 1, 1]) == CLASSIFICATION


def test_whole_number_float_target_with_missing_is_classification():
    assert infer([0.0, 1.0, np.nan, 1.0]) == CLASSIFICATION


def test_continuous_numeric_target_is_regression():
    assert infer([1.5, 2.25, 3.0, 4.75]) == REGRESSION


def test_whole_numbers_with_many_distinct_values_are_regression():
    assert infer(list(range(100))) == REGRESSION


def test_boundary_of_max_unique_values():
    assert infer(list(range(20)) * 2) == CLASSIFICATION  # 20 distinct
    assert infer(list(range(21)) * 2) == REGRESSION      # 21 distinct


def test_text_target_with_few_values_is_classification():
    assert infer(["yes", "no", "yes"]) == CLASSIFICATION


def test_text_target_with_many_values_is_unsupported():
    assert infer([f"label{i}" for i in range(50)]) is None


def test_entirely_missing_target_has_no_task():
    assert infer([np.nan, np.nan]) is None
    assert infer([]) is None


def test_single_value_numeric_target():
    assert infer([0, 0, 0]) == CLASSIFICATION
    assert infer([2.5, 2.5]) == REGRESSION