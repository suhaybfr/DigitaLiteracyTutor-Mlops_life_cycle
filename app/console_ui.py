"""MLOps Console: the operator-facing lifecycle UI (separate from the student Study Room)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse

router = APIRouter(prefix="/console", include_in_schema=False)
ASSETS = Path(__file__).with_name("static") / "console"

_ALLOWED_ASSETS = {
    "console.css": "text/css; charset=utf-8",
    "console.js": "application/javascript; charset=utf-8",
    "charts.js": "application/javascript; charset=utf-8",
}


@router.get("")
def console_redirect():
    return RedirectResponse(url="/console/")


@router.get("/")
def console_home():
    return FileResponse(
        ASSETS / "index.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/assets/{name}")
def console_asset(name: str):
    media_type = _ALLOWED_ASSETS.get(name)
    if media_type is None:
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(ASSETS / name, media_type=media_type, headers={"Cache-Control": "no-cache"})
