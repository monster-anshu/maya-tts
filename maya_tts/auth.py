import hmac

from fastapi import HTTPException, Request

from .config import settings


def authorized(headers) -> bool:
    """True when no MAYA_API_KEY is set, or the request carries "Authorization: Bearer <key>"."""
    if not settings.api_key:
        return True
    return hmac.compare_digest(headers.get("authorization", ""), f"Bearer {settings.api_key}")


def require_auth(request: Request) -> None:
    if not authorized(request.headers):
        raise HTTPException(401, "invalid or missing API key")
