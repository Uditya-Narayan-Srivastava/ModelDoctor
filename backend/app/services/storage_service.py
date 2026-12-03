import uuid
from pathlib import Path

from app.core.config import get_settings
from app.core.exceptions import DatasetStorageError


class LocalDatasetStorage:
    """
    Local-filesystem implementation of dataset storage.

    Every other layer talks to this class, never to `open()`/`Path`
    directly — swapping this for S3/MinIO later means writing one new
    class with the same `save`/`delete` interface, not touching the
    service or repository layers.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._base_dir = Path(settings.upload_directory)
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, file_bytes: bytes, extension: str) -> tuple[str, str]:
        """Writes the file under a random, non-user-controlled name.
        Returns (stored_filename, file_path)."""
        stored_filename = f"{uuid.uuid4().hex}{extension}"
        destination = self._base_dir / stored_filename
        try:
            destination.write_bytes(file_bytes)
        except OSError as exc:
            raise DatasetStorageError(f"Failed to store dataset file: {exc}") from exc
        return stored_filename, str(destination)

    def delete(self, file_path: str) -> None:
        try:
            Path(file_path).unlink(missing_ok=True)
        except OSError as exc:
            raise DatasetStorageError(f"Failed to delete dataset file: {exc}") from exc

    def delete_managed(self, file_path: str) -> bool:
        """
        Deletes a stored dataset file ONLY if it lives directly inside the
        upload directory (symlinks and ".." are resolved first), so a bad
        or tampered database value can never make us delete an arbitrary
        file. Returns True if a file was removed, False if nothing was
        deleted (outside the upload directory, or already gone).
        Raises DatasetStorageError on filesystem errors.
        """
        try:
            path = Path(file_path).resolve()
            if path.parent != self._base_dir.resolve():
                return False
            existed = path.is_file()
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise DatasetStorageError(f"Failed to delete dataset file: {exc}") from exc
        return existed