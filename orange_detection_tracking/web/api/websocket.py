from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Dict

router = APIRouter()

# Simple in‑memory manager of active websockets per session.
_active_sockets: Dict[str, WebSocket] = {}

@router.websocket("/{session_id}")
async def websocket_endpoint(session_id: str, websocket: WebSocket):
    await websocket.accept()
    _active_sockets[session_id] = websocket
    try:
        while True:
            # Keep connection alive; real messages are pushed by InferenceService.
            await websocket.receive_text()
    except WebSocketDisconnect:
        _active_sockets.pop(session_id, None)

# Helper that InferenceService can import to push updates.
async def send_update(session_id: str, payload: dict):
    ws = _active_sockets.get(session_id)
    if ws:
        await ws.send_json(payload)
