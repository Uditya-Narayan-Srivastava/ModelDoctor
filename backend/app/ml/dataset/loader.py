import csv
import logging
from pathlib import Path

import pandas as pd

from app.ml.dataset.exceptions import DatasetLoadError

logger = logging.getLogger(__name__)


class DatasetLoader:
    """
    Loads a CSV file from disk into a pandas DataFrame.

    Deliberately knows nothing about FastAPI, SQLAlchemy, or Dataset
    database records — it operates purely on a file path, so later ML
    code can call it directly and independently of the web framework.

    Every failure mode is raised as DatasetLoadError with a stable
    `code`, never as a raw pandas/OS exception.
    """

    def load(self, file_path: str) -> pd.DataFrame:
        path = Path(file_path)

        if not path.exists() or not path.is_file():
            raise DatasetLoadError(
                code="FILE_NOT_FOUND",
                message="The dataset file could not be found in storage.",
            )

        if path.stat().st_size == 0:
            raise DatasetLoadError(
                code="EMPTY_FILE",
                message="The dataset file is empty.",
            )

        # IMPORTANT: pandas.read_csv silently renames duplicate column
        # headers itself (e.g. "income" -> "income.1") before we ever
        # see them. If we checked df.columns for duplicates after
        # loading, this check could never fire. So we check the raw
        # header row here, before pandas gets a chance to mangle it.
        self._check_raw_header_for_duplicates(path)

        try:
            return pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning("UTF-8 decode failed for %s, retrying as latin-1", file_path)
            try:
                return pd.read_csv(path, encoding="latin-1")
            except Exception as exc:
                raise DatasetLoadError(
                    code="INVALID_CSV",
                    message=f"The file could not be decoded as text: {exc}",
                ) from exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetLoadError(
                code="INVALID_CSV",
                message="The CSV file contains no parsable data.",
            ) from exc
        except pd.errors.ParserError as exc:
            raise DatasetLoadError(
                code="INVALID_CSV",
                message=f"The CSV file is malformed and could not be parsed: {exc}",
            ) from exc
        except OSError as exc:
            raise DatasetLoadError(
                code="FILE_NOT_FOUND",
                message=f"The dataset file could not be read: {exc}",
            ) from exc

    def _check_raw_header_for_duplicates(self, path: Path) -> None:
        try:
            with path.open("r", encoding="utf-8", newline="") as f:
                header = next(csv.reader(f), None)
        except UnicodeDecodeError:
            with path.open("r", encoding="latin-1", newline="") as f:
                header = next(csv.reader(f), None)

        if not header:
            return

        seen: set[str] = set()
        duplicates: set[str] = set()
        for name in header:
            if name in seen:
                duplicates.add(name)
            seen.add(name)

        if duplicates:
            raise DatasetLoadError(
                code="DUPLICATE_COLUMN_NAMES",
                message=f"The dataset has duplicate column names: {sorted(duplicates)}.",
            )