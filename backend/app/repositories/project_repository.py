import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.project import Project


class ProjectRepository:
    """
    Owns every direct database interaction for Project. Nothing outside
    this class should write a SQLAlchemy query against `projects`.
    """

    def __init__(self, db: Session) -> None:
        self._db = db

    def create(self, name: str, description: str | None) -> Project:
        project = Project(name=name, description=description)
        self._db.add(project)
        self._db.commit()
        self._db.refresh(project)
        return project

    def get_by_id(self, project_id: uuid.UUID) -> Project | None:
        return self._db.get(Project, project_id)

    def list_all(self) -> list[Project]:
        stmt = select(Project).order_by(Project.created_at.desc())
        return list(self._db.scalars(stmt).all())

    def delete(self, project: Project) -> None:
        self._db.delete(project)
        self._db.commit()