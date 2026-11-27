"""Optional API-key authentication."""

from __future__ import annotations

import secrets

from fastapi import HTTPException, Request, status
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(request: Request, provided: str | None) -> None:
    expected = request.app.state.settings.api_key
    if expected is None:
        return
    if not provided or not secrets.compare_digest(provided, expected.get_secret_value()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")
