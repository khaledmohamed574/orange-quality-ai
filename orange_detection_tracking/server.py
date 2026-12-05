from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
import uvicorn, uuid, threading, time, pathlib, shutil, os

# Import the existing CV pipeline class
from orange_detection_tracking.main import OrangeTrackingSystem

app = FastAPI(title="Orange CV Video Service")

# In‑memory job store
jobs = {}

# ---------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------
def _run_pipeline(job_id: str, video_path: pathlib.Path):
    """Run the CV pipeline in a background thread and update job dict."""
    # Initialise CV system – use existing default configs
    system = OrangeTrackingSystem(
        weights=os.path.abspath("weights/yolo11n.pt"),
        tracking_config=os.path.abspath("configs/tracking.yaml"),
        line_config=os.path.abspath("configs/line.yaml"),
        freshguard_config=None,
        quality_config=None,
    )

    # Attach a simple progress reporter that updates the shared job dict
    def progress(frame_idx, total_frames, fps, stage, good, bad, latency):
        job = jobs.get(job_id)
        if not job:
            return
        job.update({
            "total_frames": total_frames,
            "processed_frames": frame_idx,
            "fps": round(fps, 2) if fps else 0,
            "elapsed": int(time.time() - job.get("start_time", time.time())),
            "stage": stage,
            "stats": {"good": good, "bad": bad, "latency": round(latency, 2) if latency else 0},
        })

    # The existing OrangeTrackingSystem does not have a built‑in hook for progress.
    # We'll monkey‑patch a method that gets called each frame in its main loop.
    # The class has a `detect_and_track` method that is called for each frame.
    # We'll wrap it to report progress.
    original_detect = system.detect_and_track

    def wrapped_detect(frame):
        # Call the original detection
        objects = original_detect(frame)
        # After processing one frame we can update progress
        # Estimate total frames from video capture length (stored in system instance)
        total = getattr(system, "total_frames", 0)
        processed = system.frame_index
        # Determine current stage – for simplicity we use the last stage processed
        stage = "detect" if any(o.get('crossed_line') for o in objects) else "load"
        # Collect simple stats (good/bad counts are stored elsewhere in system)
        good = getattr(system, "good_count", 0)
        bad = getattr(system, "bad_count", 0)
        latency = getattr(system, "avg_latency", 0)
        fps = getattr(system, "fps", 0)
        progress(processed, total, fps, stage, good, bad, latency)
        return objects

    system.detect_and_track = wrapped_detect

    # Record start time
    jobs[job_id]["start_time"] = time.time()
    try:
        # Run inference – the method expects a source path (video file)
        system.run_inference(str(video_path))
        # When finished, expose result files (assume they are saved under outputs/<job_id>/)
        out_dir = pathlib.Path("outputs") / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        # For demo purposes copy the annotated video (if any) to out_dir
        # The pipeline writes results to `outputs/` by default; we just reference them.
        # Build URLs relative to FastAPI static serving
        jobs[job_id].update({
            "stage": "done",
            "video_url": f"/output/{job_id}/annotated.mp4",
            "json_url": f"/output/{job_id}/results.json",
            "csv_url": f"/output/{job_id}/results.csv",
        })
    except Exception as exc:
        jobs[job_id].update({"stage": "failed", "error": str(exc)})

# ---------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------
@app.post("/process_video")
async def process_video(video: UploadFile = File(...)):
    if video.content_type not in {"video/mp4", "video/avi", "video/mov"}:
        raise HTTPException(status_code=400, detail="Unsupported video format")
    job_id = str(uuid.uuid4())
    upload_dir = pathlib.Path("uploads")
    upload_dir.mkdir(exist_ok=True)
    video_path = upload_dir / f"{job_id}_{video.filename}"
    with video_path.open("wb") as out:
        shutil.copyfileobj(video.file, out)
    # Initialise job entry
    jobs[job_id] = {
        "total_frames": 0,
        "processed_frames": 0,
        "fps": 0,
        "elapsed": 0,
        "stage": "load",
        "stats": {"good": 0, "bad": 0, "latency": 0},
    }
    # Start background processing thread
    threading.Thread(target=_run_pipeline, args=(job_id, video_path), daemon=True).start()
    return JSONResponse({"job_id": job_id})

@app.get("/status/{job_id}")
def get_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

# Serve result files from the outputs folder
@app.get("/output/{job_id}/{filename}")
def get_output(job_id: str, filename: str):
    file_path = pathlib.Path("outputs") / job_id / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path)

if __name__ == "__main__":
    uvicorn.run("orange_detection_tracking.server:app", host="0.0.0.0", port=8000, reload=False)
