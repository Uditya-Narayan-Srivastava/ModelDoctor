import pandas as pd

from app.ml.dataset.diagnostics.config import DiagnosticConfig

CLASSIFICATION = "classification"
REGRESSION = "regression"


def infer_target_task(series: pd.Series, config: DiagnosticConfig) -> str | None:
    """
    Heuristic guess at whether a target column is classification or
    regression. It is an inference, not knowledge, and is recorded in
    the diagnostic evidence so it can be reviewed.

      no non-missing values                        -> None
      boolean                                      -> classification
      numeric, whole numbers, <= max distinct      -> classification
      numeric otherwise                            -> regression
      text, <= max distinct values                 -> classification
      text, more than max distinct values          -> None (unsupported)

    "max distinct" is config.classification_max_unique_values.
    Missing values are ignored, so an integer 0/1 target stored as
    float because of NaN is still classification.
    """
    non_null = series.dropna()
    unique_count = int(non_null.nunique())

    if unique_count == 0:
        return None
    if pd.api.types.is_bool_dtype(series):
        return CLASSIFICATION
    if pd.api.types.is_numeric_dtype(series):
        is_whole = bool((non_null == non_null.round()).all())
        if is_whole and unique_count <= config.classification_max_unique_values:
            return CLASSIFICATION
        return REGRESSION
    if unique_count <= config.classification_max_unique_values:
        return CLASSIFICATION
    return None