import logging
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.exceptions import DatasetStorageError, ProjectNotFoundError
from app.models.project import Project
from app.repositories.dataset_repository import DatasetRepository
from app.repositories.project_repository import ProjectRepository
from app.services.storage_service import LocalDatasetStorage

logger = logging.getLogger(__name__)


class ProjectService:
    """
    Business rules for Project live here. The router never talks to
    ProjectRepository directly.
    """

    def __init__(self, db: Session) -> None:
        self._repo = ProjectRepository(db)
        self._dataset_repo = DatasetRepository(db)

    def create_project(self, name: str, description: str | None) -> Project:
        return self._repo.create(name=name, description=description)

    def get_project(self, project_id: uuid.UUID) -> Project:
        project = self._repo.get_by_id(project_id)
        if project is None:
            raise ProjectNotFoundError(project_id)
        return project

    def list_projects(self) -> list[Project]:
        return self._repo.list_all()

    def delete_project(self, project_id: uuid.UUID) -> None:
        project = self.get_project(project_id)

        # Collect the stored files while the dataset rows still exist.
        file_paths = list(dict.fromkeys(dataset.file_path for dataset in project.datasets))

        # Database first. If this raises, nothing on disk has been touched.
        self._repo.delete(project)
        logger.info("Project deleted project_id=%s dataset_files=%s", project_id, len(file_paths))

        self._remove_dataset_files(project_id, file_paths)

    def _remove_dataset_files(self, project_id: uuid.UUID, file_paths: list[str]) -> None:
        """
        Best-effort cleanup AFTER the database deletion has committed.
        The database is the source of truth, so a file that cannot be
        removed is logged and left behind rather than failing (or
        undoing) a deletion that already succeeded.
        """
        if not file_paths:
            return

        storage = LocalDatasetStorage()
        for file_path in file_paths:
            name = Path(file_path).name

            # Never delete a file another dataset record still points at.
            if self._dataset_repo.count_by_file_path(file_path) > 0:
                logger.warning(
                    "Dataset file kept: still referenced by another dataset "
                    "project_id=%s file=%s", project_id, name,
                )
                continue

            try:
                removed = storage.delete_managed(file_path)
            except DatasetStorageError as exc:
                logger.error(
                    "Dataset file could not be removed project_id=%s file=%s error=%s",
                    project_id, name, exc,
                )
                continue

            if not removed:
                logger.warning(
                    "Dataset file not removed (already missing or outside the "
                    "upload directory) project_id=%s file=%s", project_id, name,
                )