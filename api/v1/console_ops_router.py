# File: api/v1/console_ops_router.py
# Purpose: The console routes of the Ops page. They read committed files; no bank and no database is involved.

from fastapi import APIRouter
from fastapi.responses import FileResponse

from api.v1.console_ops import OpsResponse, chart_picture_path, get_ops_page

router = APIRouter(prefix="/v1/console", tags=["console"])


@router.get("/ops", response_model=OpsResponse)
def read_ops_page() -> OpsResponse:
    """
    Returns the committed SIMULATED load run: times, answers and peak of every configuration, the overload, and how
    old the live facts were. `report` is null when no run was committed yet; an incomplete one answers 503.
    """
    return get_ops_page()


@router.get("/ops/charts/{configuration}", response_class=FileResponse)
def read_saved_charts(configuration: str) -> FileResponse:
    """Returns the saved charts of one configuration as an SVG picture. Unknown configuration -> 404."""
    return FileResponse(
        chart_picture_path(configuration), media_type="image/svg+xml",
        # A picture must never run a script or load anything, even if somebody replaced the file.
        headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"},
    )
