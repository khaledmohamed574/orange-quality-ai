import importlib
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# Ensure optional dependencies are present – if not, import will fail gracefully when the user starts the server.
try:
    from .api.routes import router as api_router
    from .api.websocket import router as ws_router
except Exception as e:
    raise ImportError(f"Web API modules could not be imported: {e}")

app = FastAPI(title="Orange Inspection Testing Interface", version="0.1")

# Allow browser access from any origin (development mode).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets (CSS/JS) and Jinja2 templates.
BASE_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Include API routers.
app.include_router(api_router, prefix="/api")
app.include_router(ws_router, prefix="/ws")

# Root endpoint serves the UI.
@app.get("/", include_in_schema=False)
async def root(request):
    return templates.TemplateResponse("index.html", {"request": request})
