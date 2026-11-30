"""FastAPI application factory, lifespan management, middleware, and route mounting."""

from contextlib import asynccontextmanager
from threading import BoundedSemaphore
from uuid import uuid4
from app.observability import record_error, request_id, safe_rollback
from pathlib import Path
from fastapi import FastAPI, Request, Depends
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes_analytics import router as analytics_router
from app.api.routes_history import router as history_router
from app.api.routes_prediction import router as prediction_router
from app.database.connection import init_db, get_db
from app.schemas.prediction import HealthResponseSchema
from src.config import settings
from src.models.predict import get_prediction_engine
from src.problem_definition import problem_definition


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler initializing DB tables and preloading ML model."""
    if settings.HISTORY_ENABLED:
        print("Initializing private history tables...")
        try:
            init_db()
        except Exception as exc:
            record_error("database_startup_failed", exc)
            raise RuntimeError("Private history initialization failed") from None

    print("Preloading Machine Learning inference pipeline...")
    try:
        engine = get_prediction_engine()
        print(f"Model successfully loaded: {engine.metadata.get('model_name')}")
    except Exception as exc:
        record_error("model_startup_failed", exc)

    yield
    print("Application shutdown complete.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Research API for classification of historical UCI disease-presence labels, "
        "model comparison and SHAP explanations. Scores are uncalibrated model outputs; "
        "no future-event prediction horizon or clinical validity is established."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "Idempotency-Key"],
)

# Include API Routers
app.include_router(prediction_router)
app.include_router(history_router)
app.include_router(analytics_router)

# Mount static assets and templates
BASE_APP_DIR = Path(__file__).resolve().parent
static_dir = BASE_APP_DIR / "static"
templates_dir = BASE_APP_DIR / "templates"

static_dir.mkdir(parents=True, exist_ok=True)
templates_dir.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))


@app.get("/health", response_model=HealthResponseSchema, tags=["Health"])
def health_check(db: Session = Depends(get_db)):
    """Report actual required dependencies without disclosing exception details."""
    try:
        model_loaded = get_prediction_engine().pipeline is not None
    except Exception as exc:
        record_error("model_health_failed", exc)
        model_loaded = False
    connected = None
    if settings.HISTORY_ENABLED:
        try:
            db.execute(text("SELECT 1"))
            connected = True
        except Exception as exc:
            record_error("database_health_failed", exc)
            safe_rollback(db)
            connected = False
    ready = model_loaded and connected is not False
    payload = {"status": "ok" if ready else "unavailable", "model_loaded": model_loaded,
               "database_connected": connected, "version": settings.APP_VERSION}
    return payload if ready else JSONResponse(status_code=503, content=payload)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index_view(request: Request):
    """Serve the single-page application dashboard."""
    index_file = templates_dir / "index.html"
    if not index_file.exists():
        return HTMLResponse(
            "<h1>Explainable Heart Disease Classification</h1><p>Research API is running. Visit <a href='/docs'>/docs</a> for the API contract.</p>"
        )
    return templates.TemplateResponse(request=request, name="index.html", context={"problem_definition": problem_definition(), "history_enabled": settings.HISTORY_ENABLED})
 
 
@app.get("/favicon.ico", include_in_schema=False)
def favicon_view():
    """Serve favicon.ico directly to prevent browser 404 logs."""
    favicon_file = static_dir / "favicon.ico"
    if favicon_file.exists():
        return FileResponse(favicon_file, media_type="image/x-icon")
    return HTMLResponse(status_code=204)



@app.exception_handler(RequestValidationError)
async def safe_validation_error(request, exc):
    # Do not echo submitted measurements/credentials in validation details.
    errors = [{k: error[k] for k in ("loc", "msg", "type") if k in error} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.exception_handler(Exception)
async def safe_unhandled_error(request, exc):
    record_error("request_failed", exc)
    return JSONResponse(status_code=500, content={"detail": "The request could not be completed. Please retry."},
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


prediction_slots = BoundedSemaphore(settings.MAX_CONCURRENT_PREDICTIONS)


@app.middleware("http")
async def privacy_headers(request: Request, call_next):
    identifier = uuid4().hex
    token = request_id.set(identifier)
    inference = request.method == "POST" and request.url.path.rstrip("/") in ("/api/v1/predict", "/api/v1/predict/batch")
    admitted = not inference or prediction_slots.acquire(blocking=False)
    try:
        if not admitted:
            response = JSONResponse(status_code=503, content={"detail": "Prediction service is busy. Please retry later."}, headers={"Retry-After": "2"})
        else:
            try:
                response = await call_next(request)
            except Exception as exc:
                # Catch before the server can log a traceback with private values.
                response = await safe_unhandled_error(request, exc)
    finally:
        if inference and admitted:
            prediction_slots.release()
        request_id.reset(token)
    response.headers["X-Request-ID"] = identifier
    if request.url.path in ("/", "/health") or request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
            "base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
        )
    return response


# Inference is public without persistence; the same operation requires a bearer
# credential only when persist=true. Express both alternatives in OpenAPI.
def privacy_openapi():
    from fastapi.openapi.utils import get_openapi
    if app.openapi_schema is None:
        schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
        for path in ("/api/v1/predict", "/api/v1/predict/batch"):
            schema["paths"][path]["post"]["security"] = [{}, {"HistoryOperator": []}]
        app.openapi_schema = schema
    return app.openapi_schema


app.openapi = privacy_openapi
