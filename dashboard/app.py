import json
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger("sentinel-mlops.dashboard")

dashboard_app = FastAPI(title="Sentinel-MLOps Dashboard")
dashboard_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMPLATE_DIR = Path(__file__).parent / "templates"

dashboard_app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

@dashboard_app.get("/", response_class=HTMLResponse)
async def serve_dashboard():

    template_path = TEMPLATE_DIR / "index.html"
    if template_path.exists():
        return HTMLResponse(content=template_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Dashboard template not found</h1>")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(dashboard_app, host="0.0.0.0", port=config.DASHBOARD_PORT)
