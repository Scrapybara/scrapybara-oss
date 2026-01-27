from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .router import router as client


app = FastAPI(title="Scrapybara OSS Act API - Powered by beer and good vibes")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(client, prefix="/v1")
