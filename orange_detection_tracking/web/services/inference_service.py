import threading
import uuid
from pathlib import Path
from typing import Dict

from ..api.websocket import send_update

# Global registry of running sessions
_sessions: Dict[str, Dict] = {}

class InferenceService:
    @classmethod
    def _session_dir(cls, session_id: str) -> Path:
        return Path("testing_outputs") / session_id

    @classmethod
    def start_background(cls, session_id: str, source: str) -> None:
        """Start inference for ``session_id`` in a background thread.

        ``source`` is either an empty string (webcam) or the filename of a previously
        uploaded video within the session directory.
        """
        if session_id in _sessions:
            raise RuntimeError(f"Session {session_id} is already running")

        session_dir = cls._session_dir(session_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        # Resolve absolute source path
        if source:
            source_path = str(session_dir / source)
        else:
            source_path = ""  # webcam (default 0) handled by run_inference

        # Paths to config files (project‑relative)
        weights = str(Path("orange_detection_tracking/weights/yolo11n.pt"))
        tracking_cfg = str(Path("configs/tracking.yaml"))
        line_cfg = str(Path("configs/line_config.yaml"))
        freshguard_cfg = None

        stop_event = threading.Event()

        def _run():
            try:
                # Send start notification
                # The run_inference function writes artefacts directly under ``session_dir``
                from orange_detection_tracking.main import run_inference
                run_inference(
                    weights,
                    source_path,
                    tracking_cfg,
                    line_cfg,
                    freshguard_cfg,
                    output_dir=session_dir,
                )
                # Upon normal completion signal finished status
                import asyncio
                asyncio.run(send_update(session_id, {"status": "finished"}))
            except Exception as exc:
                import traceback, json, asyncio
                tb = traceback.format_exc()
                asyncio.run(send_update(session_id, {"status": "error", "error": str(exc), "traceback": tb}))
            finally:
                _sessions.pop(session_id, None)

        thread = threading.Thread(target=_run, name=f"Inference-{session_id}", daemon=True)
        _sessions[session_id] = {"thread": thread, "stop_event": stop_event, "dir": session_dir}
        thread.start()

    @classmethod
    def stop_background(cls, session_id: str) -> None:
        """Request graceful termination of a running session.
        The underlying ``run_inference`` loop does not currently honour a stop flag,
        so this implementation simply marks the session as stopped in metadata.
        Future improvements could inject a stop flag into the capture loop.
        """
        info = _sessions.get(session_id)
        if not info:
            raise RuntimeError(f"Session {session_id} is not running")
        # Set the stop flag – currently unused by run_inference.
        info["stop_event"].set()
        # Update metadata file to indicate stop request
        meta_path = cls._session_dir(session_id) / "metadata.json"
        if meta_path.is_file():
            import json
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["status"] = "stopped"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
        # Attempt to join thread (will finish when video ends)
        info["thread"].join(timeout=1)
