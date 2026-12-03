from fastapi import APIRouter

from app.api.v1 import datasets, diagnostics, health, projects

api_router = APIRouter()
api_router.include_router(health.router, prefix="/v1")
api_router.include_router(projects.router, prefix="/v1")
api_router.include_router(datasets.router, prefix="/v1")
api_router.include_router(diagnostics.router, prefix="/v1")