from fastapi import APIRouter, HTTPException, UploadFile, File
from pathlib import Path
import uuid
import shutil
import json

router = APIRouter()

# Base directory for testing sessions
BASE_SESSIONS = Path("testing_outputs")
BASE_SESSIONS.mkdir(parents=True, exist_ok=True)

@router.post("/sessions", summary="Create a new testing session")
async def create_session():
    session_id = f"session_{uuid.uuid4().hex[:8]}"
    session_dir = BASE_SESSIONS / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    # Store empty metadata file for future extension
    (session_dir / "metadata.json").write_text(json.dumps({"status": "created"}), encoding="utf-8")
    return {"session_id": session_id}

@router.post("/sessions/{session_id}/upload", summary="Upload a video file for the session")
async def upload_video(session_id: str, file: UploadFile = File(...)):
    session_dir = BASE_SESSIONS / session_id
    if not session_dir.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    dest = session_dir / file.filename
    with dest.open("wb") as out:
        while content := await file.read(1024 * 1024):
            out.write(content)
    return {"filename": file.filename}

@router.post("/sessions/{session_id}/start", summary="Start inference on the uploaded source")
async def start_session(session_id: str, source: str = ""):
    """Launch inference in the background.
    ``source`` can be a path to the uploaded video (relative to the session folder) or an empty string for webcam.
    """
    session_dir = BASE_SESSIONS / session_id
    if not session_dir.is_dir():
        raise HTTPException(status_code=404, detail="Session not found")
    # Update metadata status
    meta_path = session_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["status"] = "running"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    # The actual inference will be started by InferenceService (imported lazily to avoid circular deps)
    from ..services.inference_service import InferenceService
    InferenceService.start_background(session_id, source)
    return {"message": "Inference started"}

@router.post("/sessions/{session_id}/stop", summary="Signal the running inference to stop")
async def stop_session(session_id: str):
    from ..services.inference_service import InferenceService
    InferenceService.stop_background(session_id)
    # Update metadata
    meta_path = BASE_SESSIONS / session_id / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["status"] = "stopped"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return {"message": "Stop signal sent"}

@router.get("/sessions", summary="List all testing sessions")
async def list_sessions():
    sessions = []
    for d in BASE_SESSIONS.iterdir():
        if d.is_dir():
            meta_path = d / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            sessions.append({"session_id": d.name, "status": meta.get("status", "unknown")})
    return sessions

@router.get("/sessions/{session_id}/metrics", summary="Retrieve metrics JSON for a completed session")
async def get_metrics(session_id: str):
    metrics_path = BASE_SESSIONS / session_id / "metrics.json"
    if not metrics_path.is_file():
        raise HTTPException(status_code=404, detail="Metrics not found")
    return json.loads(metrics_path.read_text(encoding="utf-8"))

@router.get("/sessions/{session_id}/results", summary="Download inspection CSV as JSON list")
async def get_results(session_id: str):
    csv_path = BASE_SESSIONS / session_id / "inspection_results.csv"
    if not csv_path.is_file():
        raise HTTPException(status_code=404, detail="CSV not found")
    # Simple CSV -> list of dict conversion
    import csv as pycsv
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = pycsv.DictReader(f)
        rows = list(reader)
    return rows

@router.get("/sessions/{session_id}/video", summary="Serve the annotated video file")
async def get_video(session_id: str):
    from fastapi.responses import FileResponse
    video_path = BASE_SESSIONS / session_id / "annotated_video.mp4"
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(str(video_path), media_type="video/mp4")
