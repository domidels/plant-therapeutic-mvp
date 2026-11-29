from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from app.api.routes import router
from pathlib import Path
from fastapi.templating import Jinja2Templates
from app.services.turso_db import init_db

BASE_DIR = Path(__file__).resolve().parent

@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="Natural Therapeutics MVP", version="0.1", lifespan=lifespan)


# Static
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Templates
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

def render_index(request: Request):
    # index.html must be placed in templates/
    return templates.TemplateResponse(request, "index.html")

@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return render_index(request)


app.include_router(router, prefix="/api", tags=["recommendations"])
