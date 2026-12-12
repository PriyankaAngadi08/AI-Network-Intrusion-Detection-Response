from fastapi import APIRouter, Depends, HTTPException

from backend.auth import get_current_admin
from backend.live_capture import live_capture

router = APIRouter(
    prefix="/api/v1/live",
    tags=["Live Network Monitoring"],
    dependencies=[Depends(get_current_admin)],
)


@router.post("/start")
def start_monitoring():
    result = live_capture.start()

    if live_capture.error:
        raise HTTPException(status_code=500, detail=live_capture.error)

    return result


@router.post("/stop")
def stop_monitoring():
    return live_capture.stop()


@router.get("/status")
def get_monitoring_status():
    return live_capture.status()