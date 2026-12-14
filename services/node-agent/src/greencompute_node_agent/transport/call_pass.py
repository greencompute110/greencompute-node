"""Signed call passes from the gateway.

Each call the gateway makes carries a pass made for this machine, for that
one request (method, path and body) and for a minute, signed with the
gateway's private key. This machine holds only the public key
(GREENCOMPUTE_GATEWAY_PUBLIC_KEY), so nothing stored here can be used to
call a machine, this one included.

The middleware checks the pass before any route runs. A good pass is swapped
for a value only this process knows, which validate_auth accepts; a bad one
is dropped, and the request is then judged as if it carried none.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import time
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

PREFIX = "gct1."
HEADER = b"x-agent-auth"
FALLBACK_HEADER = b"x-agent-auth-fallback"
CLOCK_SKEW_SECONDS = 30
MAX_LIFETIME_SECONDS = 300
MAX_BODY_BYTES = 256 * 1024 * 1024
MAX_REMEMBERED = 50_000

# What a verified pass is swapped for. Made at start-up, never sent anywhere.
LOCAL_PASS = secrets.token_urlsafe(32)

_seen: dict[str, float] = {}
_last_warning: dict[str, float] = {}


# Settings a restart applies: a container's own environment is fixed when it
# is created, so these are read again from the .env beside the agent.
RESTART_SETTINGS = (
    "GREENCOMPUTE_GATEWAY_PUBLIC_KEY",
    "GREENCOMPUTE_NODE_CALL_AUDIENCES",
    "GREENCOMPUTE_INFERENCE_AUTH_SECRET",
)


def apply_settings_file(path: str = ".env") -> list[str]:
    """Take RESTART_SETTINGS from `path` when it has them (the file wins,
    an empty value included). Returns the names taken."""
    taken = []
    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return taken
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, equals, value = line.partition("=")
        name = name.strip()
        if not equals or name not in RESTART_SETTINGS:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ[name] = value
        taken.append(name)
    return taken


class PassRefused(Exception):
    """The pass is not good for this request; str() says why."""


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def public_keys() -> list:
    """The gateway keys this machine trusts (several while one is replaced)."""
    raw = os.environ.get("GREENCOMPUTE_GATEWAY_PUBLIC_KEY", "")
    keys = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            from nacl.signing import VerifyKey

            keys.append(VerifyKey(base64.b64decode(part + "=" * (-len(part) % 4), altchars=b"-_", validate=True)))
        except (ImportError, binascii.Error, ValueError, TypeError) as exc:
            _warn("key", "GREENCOMPUTE_GATEWAY_PUBLIC_KEY has an unusable entry (%s)", type(exc).__name__)
    return keys


def passes_configured() -> bool:
    return bool(os.environ.get("GREENCOMPUTE_GATEWAY_PUBLIC_KEY", "").strip())


def audiences() -> set[str]:
    """The names a pass may be addressed to: this machine's own address, as
    the gateway reaches it."""
    names = {urlsplit(os.environ.get("GREENCOMPUTE_MINER_API_BASE_URL", "")).netloc.lower()}
    names.update(part.strip().lower() for part in os.environ.get("GREENCOMPUTE_NODE_CALL_AUDIENCES", "").split(","))
    names.discard("")
    return names


def forget() -> None:
    _seen.clear()
    _last_warning.clear()


def _warn(kind: str, message: str, *args) -> None:
    now = time.monotonic()
    if now - _last_warning.get(kind, -1e9) >= 30:
        _last_warning[kind] = now
        logger.warning(message, *args)


def _remember(nonce: str, until: float, now: float) -> None:
    if len(_seen) >= MAX_REMEMBERED:
        for key in [k for k, exp in _seen.items() if exp < now]:
            del _seen[key]
        if len(_seen) >= MAX_REMEMBERED:
            raise PassRefused("too many calls at once")
    _seen[nonce] = until


def verify(token: str, *, method: str, selector: str, body: bytes, now: float | None = None) -> None:
    """Raise PassRefused unless `token` is a pass for exactly this request."""
    now = time.time() if now is None else now
    keys = public_keys()
    if not keys:
        raise PassRefused("no gateway key is configured")
    signed, dot, signature = token.rpartition(".")
    if not dot or not signed.startswith(PREFIX):
        raise PassRefused("malformed")
    try:
        signature_bytes = _unb64(signature)
        claims = json.loads(_unb64(signed[len(PREFIX):]))
    except (binascii.Error, ValueError, UnicodeDecodeError) as exc:
        raise PassRefused("malformed") from exc
    from nacl.exceptions import BadSignatureError

    for key in keys:
        try:
            key.verify(signed.encode(), signature_bytes)
            break
        except (BadSignatureError, ValueError, TypeError):
            continue
    else:
        raise PassRefused("bad signature")
    if not isinstance(claims, dict):
        raise PassRefused("malformed")
    issued, expires, nonce = claims.get("iat"), claims.get("exp"), claims.get("n")
    if not isinstance(issued, int) or not isinstance(expires, int) or not isinstance(nonce, str) or not nonce:
        raise PassRefused("malformed")
    if expires - issued > MAX_LIFETIME_SECONDS or expires < issued:
        raise PassRefused("lifetime too long")
    if now > expires + CLOCK_SKEW_SECONDS:
        raise PassRefused("expired")
    if issued > now + CLOCK_SKEW_SECONDS:
        raise PassRefused("not valid yet")
    if claims.get("aud") not in audiences():
        raise PassRefused("made for another machine")
    if claims.get("m") != method.upper() or claims.get("p") != selector:
        raise PassRefused("made for another request")
    if not hmac.compare_digest(str(claims.get("bh")), hashlib.sha256(body).hexdigest()):
        raise PassRefused("made for another body")
    if _seen.get(nonce, 0) >= now:
        raise PassRefused("already used")
    _remember(nonce, expires + CLOCK_SKEW_SECONDS, now)


class CallPassMiddleware:
    """Checks a signed pass before the routes run (see the module text)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = list(scope.get("headers") or [])
        presented = next((v for k, v in headers if k == HEADER), b"").decode("latin-1")
        if not presented.startswith(PREFIX):
            if any(k == FALLBACK_HEADER for k, _ in headers):
                scope = {**scope, "headers": [(k, v) for k, v in headers if k != FALLBACK_HEADER]}
            return await self.app(scope, receive, send)

        body = b""
        if scope["type"] == "http":
            chunks, size, more = [], 0, True
            while more:
                message = await receive()
                if message["type"] != "http.request":
                    return None
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > MAX_BODY_BYTES:
                    await send({"type": "http.response.start", "status": 413,
                                "headers": [(b"content-type", b"application/json")]})
                    await send({"type": "http.response.body", "body": b'{"detail":"request body too large"}'})
                    return None
                chunks.append(chunk)
                more = message.get("more_body", False)
            body = b"".join(chunks)

        raw_path = scope.get("raw_path") or scope.get("path", "").encode()
        selector = raw_path.decode("latin-1")
        if scope.get("query_string"):
            selector += "?" + scope["query_string"].decode("latin-1")
        method = scope.get("method", "GET") if scope["type"] == "http" else "GET"

        fallback = next((v for k, v in headers if k == FALLBACK_HEADER), None)
        try:
            verify(presented, method=method, selector=selector, body=body)
            replacement = LOCAL_PASS.encode()
        except PassRefused as exc:
            _warn(str(exc), "call pass refused: %s (%s %s)%s", exc, method, selector.split("?", 1)[0],
                  "; judging the request by its fallback secret" if fallback else "")
            replacement = fallback
        kept = [(k, v) for k, v in headers if k not in (HEADER, FALLBACK_HEADER)]
        if replacement:
            kept.append((HEADER, replacement))
        scope = {**scope, "headers": kept}

        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)


def local_caller(request) -> bool:
    """True when the request comes from this machine itself (loopback)."""
    client = getattr(request, "client", None)
    host = getattr(client, "host", None) or ""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
