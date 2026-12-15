import asyncio
import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.admin_ace_gate import router as admin_ace_gate_router
from app.api.admin_inquiries import router as admin_inquiries_router
from app.api.admin_metrics import router as admin_metrics_router
from app.api.ai_drafts import router as ai_drafts_router
from app.api.chat import router as chat_router
from app.api.faqs import router as faqs_router
from app.api.health import router as health_router
from app.api.inquiries import router as inquiries_router
from app.api.inquiry_categories import router as inquiry_categories_router
from app.api.stores import router as stores_router
from app.core.config import get_settings
from app.core.exception_handlers import register_exception_handlers

settings = get_settings()
# Uvicorn configures this logger at INFO level.  Using it for lifespan events
# keeps deployment-critical warm-up status visible in the server console.
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Optionally complete BGE-M3 warm-up before the API accepts traffic.

    It is opt-in because local development and lightweight API tests should not
    need the model.  A demo or deployment that enables it fails fast when the
    RAG runtime cannot prepare a compatible query embedder.
    """
    if settings.rag_warmup_on_startup:
        from app.ai.runtime import get_rag_agent_runtime

        started = perf_counter()
        logger.info("Starting BGE-M3 retrieval warm-up")
        await asyncio.to_thread(get_rag_agent_runtime().warmup)
        logger.info(
            "BGE-M3 retrieval warm-up completed in %.0f ms",
            (perf_counter() - started) * 1000,
        )
    yield

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    docs_url="/docs",
    redoc_url=None,
    lifespan=lifespan,
)

cors_origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)

app.include_router(health_router)
app.include_router(ai_drafts_router)
app.include_router(faqs_router)
app.include_router(inquiry_categories_router)
app.include_router(stores_router)
app.include_router(inquiries_router)
app.include_router(admin_inquiries_router)
app.include_router(admin_metrics_router)
app.include_router(admin_ace_gate_router)
app.include_router(chat_router)
