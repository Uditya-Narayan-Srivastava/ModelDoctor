import logging
import sys


def setup_logging(debug: bool = False) -> None:
    """
    Configures the root logger once, at application startup.

    We deliberately do NOT use print() anywhere in the app. Logging
    gives us levels (INFO/WARNING/ERROR), timestamps, and the ability
    to redirect output (e.g. to a file or log aggregator) later without
    touching business logic.
    """
    level = logging.DEBUG if debug else logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )

    # Quiet down noisy third-party loggers at DEBUG level.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)