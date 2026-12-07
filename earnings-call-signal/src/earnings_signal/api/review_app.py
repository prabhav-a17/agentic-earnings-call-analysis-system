"""Standalone Review Copilot app: no database needed. Run scripts/run_review_app.py."""

from fastapi import FastAPI

from earnings_signal.api.brief_routes import router as brief_router
from earnings_signal.api.review_routes import mount_root_redirect, router


app = FastAPI(title="Earnings Call Review Copilot", version="1.0.0")
app.include_router(brief_router)
app.include_router(router)
mount_root_redirect(app)
