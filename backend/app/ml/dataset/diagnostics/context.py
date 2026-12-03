from dataclasses import dataclass

from app.ml.dataset.diagnostics.config import DiagnosticConfig


@dataclass(frozen=True)
class DiagnosticContext:
    """
    Everything a diagnostic needs to know about a dataset besides the
    DataFrame itself: the configuration, the column-type classification
    (produced by the M4 validator and consumed here, never recomputed),
    and the optional target.

    `target_task` is "classification", "regression" or None (unknown,
    unsupported, or no usable values). It is inferred once by
    target_task.infer_target_task and read by the target diagnostics,
    so there is a single source of truth. None makes
    classification-only checks skip, never misfire.

    Building a context from a real DataFrame is the engine's job
    (M5.5); here it is a plain, easily constructed value object.
    """

    config: DiagnosticConfig
    row_count: int
    column_names: tuple[str, ...]
    numeric_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    boolean_columns: tuple[str, ...] = ()
    datetime_columns: tuple[str, ...] = ()
    target_column: str | None = None
    target_task: str | None = None

    @property
    def has_target(self) -> bool:
        return self.target_column is not None

    @property
    def feature_columns(self) -> list[str]:
        return [c for c in self.column_names if c != self.target_column]

    @property
    def feature_numeric_columns(self) -> list[str]:
        return [c for c in self.numeric_columns if c != self.target_column]

    @property
    def feature_categorical_columns(self) -> list[str]:
        return [c for c in self.categorical_columns if c != self.target_column]