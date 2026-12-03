from dataclasses import dataclass

from app.ml.dataset.diagnostics.findings import Severity


@dataclass(frozen=True)
class SeverityLadder:
    """
    Maps a measured value to a Severity.

    `steps` is an ascending tuple of (threshold, severity). A value
    reaches a step when value >= threshold, and the severity is that
    of the highest step reached. The first threshold is the "floor":
    the value at which a check starts flagging at all. Callers should
    test `reached(value)` before calling `severity_for(value)`.
    Keeping floor and severities in one object means each number is
    written exactly once.
    """

    steps: tuple[tuple[float, Severity], ...]

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("SeverityLadder needs at least one step.")
        thresholds = [threshold for threshold, _ in self.steps]
        if thresholds != sorted(thresholds):
            raise ValueError("SeverityLadder steps must be in ascending order.")
        object.__setattr__(
            self,
            "steps",
            tuple((float(threshold), Severity(severity)) for threshold, severity in self.steps),
        )

    @property
    def floor(self) -> float:
        return self.steps[0][0]

    def reached(self, value: float) -> bool:
        return value >= self.floor

    def severity_for(self, value: float) -> Severity:
        result = self.steps[0][1]
        for threshold, severity in self.steps:
            if value >= threshold:
                result = severity
        return result


@dataclass(frozen=True)
class DiagnosticConfig:
    """
    Every heuristic threshold used by the dataset diagnostics.

    These are DEFAULTS, not ML laws: "5% missing" is not universally
    MEDIUM. They live here so they can be reviewed, tuned and tested in
    one place; no diagnostic module may hardcode its own numbers.
    Override with dataclasses.replace(config, field=value).
    """

    # Missing values: ladder on the highest per-column missing percentage.
    missing_value_ladder: SeverityLadder = SeverityLadder(
        ((0.0, Severity.LOW), (5.0, Severity.MEDIUM), (20.0, Severity.HIGH), (50.0, Severity.CRITICAL))
    )

    # Duplicate rows: ladder on duplicate percentage of all rows.
    duplicate_ladder: SeverityLadder = SeverityLadder(
        ((0.0, Severity.LOW), (5.0, Severity.MEDIUM), (20.0, Severity.HIGH))
    )

    # Constant columns: a fixed severity (no gradation is possible).
    constant_column_severity: Severity = Severity.MEDIUM

    # Near-constant columns: ladder on the share (0..1) of the most common value.
    near_constant_ladder: SeverityLadder = SeverityLadder(
        ((0.95, Severity.LOW), (0.99, Severity.MEDIUM))
    )

    # High-cardinality categorical columns: ladder on distinct-value count.
    high_cardinality_ladder: SeverityLadder = SeverityLadder(
        ((50, Severity.LOW), (200, Severity.MEDIUM), (1000, Severity.HIGH))
    )

    # Potential ID columns: uniqueness ratio at/above which a column is a candidate.
    id_uniqueness_threshold: float = 0.95
    id_name_tokens: frozenset[str] = frozenset({"id", "uuid", "guid", "identifier", "idx"})
    # Uniqueness is meaningless on tiny samples (every column of a 5-row
    # dataset is "unique"), so ID detection needs at least this many
    # non-missing values in a column.
    id_min_non_null_rows: int = 20
    # Strong evidence = near-unique AND (id-like name OR consecutive integers).
    # Weak evidence = near-unique text column with neither signal.
    potential_id_strong_severity: Severity = Severity.MEDIUM
    potential_id_weak_severity: Severity = Severity.LOW

    # Numerical outliers (IQR method).
    outlier_iqr_multiplier: float = 1.5
    # Numeric columns with fewer distinct values are treated as codes/flags and skipped.
    outlier_min_unique_values: int = 10
    # Ladder on the highest per-column outlier percentage (INFO below 1%).
    outlier_ladder: SeverityLadder = SeverityLadder(
        ((0.0, Severity.INFO), (1.0, Severity.LOW), (5.0, Severity.MEDIUM), (10.0, Severity.HIGH))
    )

    # Target checks.
    classification_max_unique_values: int = 20
    target_missing_ladder: SeverityLadder = SeverityLadder(
        ((0.0, Severity.LOW), (1.0, Severity.MEDIUM), (10.0, Severity.HIGH), (50.0, Severity.CRITICAL))
    )
    target_high_cardinality_severity: Severity = Severity.HIGH

    # Class imbalance: ladder on majority_count / minority_count.
    imbalance_ladder: SeverityLadder = SeverityLadder(
        ((3.0, Severity.LOW), (9.0, Severity.MEDIUM), (19.0, Severity.HIGH), (99.0, Severity.CRITICAL))
    )

    # Evidence formatting: longest string stored in evidence before truncation.
    max_string_length: int = 100

    def __post_init__(self) -> None:
        if not 0 < self.id_uniqueness_threshold <= 1:
            raise ValueError("id_uniqueness_threshold must be in (0, 1].")
        if self.outlier_iqr_multiplier <= 0:
            raise ValueError("outlier_iqr_multiplier must be greater than 0.")
        if self.outlier_min_unique_values < 1:
            raise ValueError("outlier_min_unique_values must be at least 1.")
        if self.classification_max_unique_values < 2:
            raise ValueError("classification_max_unique_values must be at least 2.")
        if self.max_string_length < 4:
            raise ValueError("max_string_length must be at least 4.")
        if self.id_min_non_null_rows < 2:
            raise ValueError("id_min_non_null_rows must be at least 2.")

        for name in (
            "constant_column_severity",
            "target_high_cardinality_severity",
            "potential_id_strong_severity",
            "potential_id_weak_severity",
        ):
            object.__setattr__(self, name, Severity(getattr(self, name)))