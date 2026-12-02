import hmac

from fastapi import Header, HTTPException

from api.settings import MIN_API_KEY_LENGTH, get_api_key


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Tüm /api/v1 uç noktaları için X-API-Key doğrulaması. Anahtar tanımsız/zayıfsa sunucu isteği reddeder."""
    expected = get_api_key()
    if len(expected) < MIN_API_KEY_LENGTH:
        raise HTTPException(
            status_code=503,
            detail=f"API_KEY tanımlı değil veya {MIN_API_KEY_LENGTH} karakterden kısa; güvenli olmayan modda hizmet verilmez.",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Geçersiz veya eksik API anahtarı.", headers={"WWW-Authenticate": "ApiKey"})
