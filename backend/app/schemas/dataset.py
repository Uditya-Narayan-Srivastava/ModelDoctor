import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DatasetResponse(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID
    original_filename: str
    file_size: int
    file_type: str
    row_count: int
    column_count: int
    status: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)