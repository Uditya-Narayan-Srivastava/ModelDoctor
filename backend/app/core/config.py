from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    debug: bool = True

    database_url: str

    max_upload_size: int = 10 * 1024 * 1024  # 10 MB
    upload_directory: str = "uploads"

    # Dataset validation thresholds (M4). Kept configurable here rather
    # than hardcoded inside DatasetValidator, per the "no magic numbers
    # scattered in code" rule.
    large_dataset_row_threshold: int = 100_000
    high_column_count_threshold: int = 100

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()