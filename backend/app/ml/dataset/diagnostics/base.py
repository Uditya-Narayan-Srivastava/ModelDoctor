from abc import ABC, abstractmethod

import pandas as pd

from app.ml.dataset.diagnostics.context import DiagnosticContext
from app.ml.dataset.diagnostics.findings import DiagnosticFinding


class Diagnostic(ABC):
    """
    Interface every dataset diagnostic implements.

    A diagnostic is a pure function of (DataFrame, context): it must
    never modify the DataFrame, touch the database, or call an LLM.
    Adding a new check means writing one subclass and registering it
    with the engine; nothing else changes.

    Diagnostics that only make sense when a target column was supplied
    set `requires_target = True`; the engine will skip them otherwise.
    """

    name: str
    requires_target: bool = False

    @abstractmethod
    def diagnose(self, df: pd.DataFrame, context: DiagnosticContext) -> list[DiagnosticFinding]:
        """Returns zero or more findings; an empty list means 'no issue'."""