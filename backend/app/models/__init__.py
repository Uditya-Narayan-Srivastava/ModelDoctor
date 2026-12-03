"""
Importing this package registers every SQLAlchemy model on
Base.metadata, which is what Alembic's autogenerate diffs against.
"""
from app.models.project import Project  # noqa: F401
from app.models.dataset import Dataset  # noqa: F401