import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .router import router as client

logger = logging.getLogger(__name__)


logger.info("Initializing Scrapybara OSS Act API")
app = FastAPI(title="Scrapybara OSS Act API")
logger.info("FastAPI application created")

logger.debug("Adding CORS middleware")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
logger.info("CORS middleware configured with allow_origins=*")

logger.debug("Including client router with prefix /v1")
app.include_router(client, prefix="/v1")
logger.info("API routes registered successfully")
