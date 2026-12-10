"""Optional HTTP authentication for the streamable HTTP transport.

Upstream ships static bearer authentication.  This fork accepts a bearer token
*or* an HTTP Basic pair:

* Bearer token -- ``TELEGRAM_MCP_HTTP_TOKEN``.  The older ``MCP_AUTH_TOKEN``
  name is still honoured as an alias so existing deployments keep working.
* HTTP Basic -- ``MCP_AUTH_USER`` together with ``MCP_AUTH_PASSWORD``.

Configuring both lets a request authenticate with either scheme.  With neither
configured the transport stays unauthenticated, exactly as before.  Nothing
here affects the stdio transport.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
import hmac
import logging
import os
from typing import Any, Iterable, Optional

from mcp.server.auth.middleware.bearer_auth import (
    AuthenticatedUser,
    BearerAuthBackend,
    RequireAuthMiddleware,
)
from mcp.server.auth.provider import AccessToken
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

# Kept for callers written before per-credential principals existed.
STATIC_PRINCIPAL = "telegram-mcp-owner"

AUTH_TOKEN_ENV = "TELEGRAM_MCP_HTTP_TOKEN"
AUTH_TOKEN_ALIAS_ENV = "MCP_AUTH_TOKEN"
AUTH_USER_ENV = "MCP_AUTH_USER"
AUTH_PASSWORD_ENV = "MCP_AUTH_PASSWORD"
REALM = "telegram-mcp"

MEDIA_ROUTE_PREFIX = "/media/"
UPLOAD_ROUTE_PREFIX = "/upload/"

_BASIC_SCHEME = b"basic"
_BEARER_SCHEME = b"bearer"


def _printable_token(token: str) -> bool:
    return len(token) >= 32 and all(33 <= ord(char) <= 126 for char in token)


def _active_token() -> tuple[Optional[str], bool]:
    """Return ``(token, strict)`` for the configured bearer token.

    ``strict`` is True only for the upstream variable name, which advertises
    (and upstream tests assert) the 32 printable-ASCII-character minimum.
    """

    value = os.getenv(AUTH_TOKEN_ENV)
    if value is not None:
        # A set-but-empty upstream token is a configuration error, not "off":
        # it must fail loudly instead of silently serving without auth.
        return value, True
    value = os.getenv(AUTH_TOKEN_ALIAS_ENV)
    if value and value.strip():
        return value.strip(), False
    return None, False


def _active_basic() -> Optional[tuple[str, str]]:
    user = os.getenv(AUTH_USER_ENV)
    password = os.getenv(AUTH_PASSWORD_ENV)
    if not user and not password:
        return None
    if not user or not password:
        raise ValueError(
            f"{AUTH_USER_ENV} and {AUTH_PASSWORD_ENV} must be set together; "
            "a half-configured Basic pair would leave the transport unauthenticated"
        )
    return user, password


def auth_enabled(environ: Optional[dict[str, str]] = None) -> bool:
    """Return True when at least one authentication scheme is configured."""

    if environ is not None:
        return HttpAuthConfig.from_env(environ) is not None
    token, _ = _active_token()
    if token is not None:
        return True
    try:
        return _active_basic() is not None
    except ValueError:
        # A half-configured pair still means "authentication is intended".
        return True


def static_auth_configured() -> bool:
    """Backwards-compatible alias for :func:`auth_enabled`."""

    return auth_enabled()


class StaticTokenVerifier:
    """Compare a bearer token against one configured value."""

    def __init__(self, token: str, *, strict: bool = True):
        if not _printable_token(token):
            if strict:
                raise ValueError(
                    "TELEGRAM_MCP_HTTP_TOKEN must contain at least 32 printable "
                    "ASCII characters"
                )
            logger.warning(
                "%s is shorter than 32 printable ASCII characters; consider "
                "rotating it for a stronger token",
                AUTH_TOKEN_ALIAS_ENV,
            )
        self.token = token
        # Persist only an opaque, purpose-specific identity for this credential.
        binding = hmac.digest(token.encode(), b"telegram-mcp/webhook-owner/v1", "sha256")
        self.principal = "telegram-mcp-owner-" + binding.hex()

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        if not hmac.compare_digest(token.encode(), self.token.encode()):
            return None
        return AccessToken(
            token=token, client_id=self.principal, subject=self.principal, scopes=[]
        )


def principal(request):
    """Return the authenticated webhook owner for ``request``, if any."""

    if request is None:
        return None
    user = request.scope.get("user")
    owner = getattr(request.app.state, "telegram_static_principal", None)
    if not isinstance(user, AuthenticatedUser) or user.access_token.subject != owner:
        return None
    return owner


def _header_value(headers: Iterable[tuple[bytes, bytes]], name: bytes) -> Optional[bytes]:
    for key, value in headers:
        if key.lower() == name:
            return value
    return None


def _basic_matches(raw: bytes, user: str, password: str) -> bool:
    """Return True when ``raw`` is a valid Basic credential for this pair."""

    scheme, _, payload = raw.partition(b" ")
    if scheme.lower() != _BASIC_SCHEME:
        return False
    try:
        decoded = base64.b64decode(payload.strip(), validate=True)
    except (ValueError, binascii.Error):
        return False
    try:
        text = decoded.decode("utf-8")
    except UnicodeDecodeError:
        return False
    name, separator, secret = text.partition(":")
    if not separator:
        return False
    return hmac.compare_digest(name.encode(), user.encode()) and hmac.compare_digest(
        secret.encode(), password.encode()
    )


class _BasicToBearerMiddleware:
    """Translate a valid Basic credential into the configured bearer token.

    Used when both schemes are enabled: the SDK bearer middleware keeps sole
    responsibility for rejecting unauthenticated requests, and Basic simply
    rewrites the header so the same code path authenticates it.
    """

    def __init__(self, app: ASGIApp, user: str, password: str, token: str):
        self.app = app
        self._user = user
        self._password = password
        self._bearer = (b"authorization", b"Bearer " + token.encode())

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = scope.get("headers") or []
            value = _header_value(headers, b"authorization")
            if value is not None and _basic_matches(value, self._user, self._password):
                scope = dict(scope)
                scope["headers"] = [
                    (key, item) for key, item in headers if key.lower() != b"authorization"
                ] + [self._bearer]
        await self.app(scope, receive, send)


@dataclass(frozen=True)
class HttpAuthConfig:
    """Credentials for the standalone Basic-or-Bearer middleware."""

    basic_user: Optional[str] = None
    basic_password: Optional[str] = None
    bearer_token: Optional[str] = None

    @property
    def basic_enabled(self) -> bool:
        return self.basic_user is not None and self.basic_password is not None

    @property
    def bearer_enabled(self) -> bool:
        return self.bearer_token is not None

    @property
    def enabled(self) -> bool:
        return self.basic_enabled or self.bearer_enabled

    def schemes(self) -> tuple[str, ...]:
        found = []
        if self.basic_enabled:
            found.append("basic")
        if self.bearer_enabled:
            found.append("bearer")
        return tuple(found)

    @classmethod
    def from_env(cls, environ: Optional[dict[str, str]] = None) -> Optional["HttpAuthConfig"]:
        environ = os.environ if environ is None else environ
        user = environ.get(AUTH_USER_ENV) or None
        password = environ.get(AUTH_PASSWORD_ENV) or None
        raw_token = environ.get(AUTH_TOKEN_ENV) or environ.get(AUTH_TOKEN_ALIAS_ENV)
        token = (raw_token or "").strip() or None
        if (user is None) != (password is None):
            raise ValueError(
                f"{AUTH_USER_ENV} and {AUTH_PASSWORD_ENV} must be set together; "
                "a half-configured Basic pair would leave the transport unauthenticated"
            )
        if user is None and token is None:
            return None
        return cls(basic_user=user, basic_password=password, bearer_token=token)


class HttpAuthMiddleware:
    """Reject unauthenticated HTTP requests with 401 and a challenge header.

    This is the Basic-only path, where no SDK bearer middleware is installed.
    A successful request is given the static principal so event webhooks keep
    working without a bearer token.
    """

    def __init__(self, app: ASGIApp, config: HttpAuthConfig):
        self.app = app
        self.config = config
        challenges = []
        if config.basic_enabled:
            challenges.append(f'Basic realm="{REALM}"')
        if config.bearer_enabled:
            challenges.append(f'Bearer realm="{REALM}"')
        self._challenge = ", ".join(challenges)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "").upper()
        path = scope.get("path") or "/"
        if method == "OPTIONS" or path.startswith(MEDIA_ROUTE_PREFIX) or path.startswith(
            UPLOAD_ROUTE_PREFIX
        ):
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers") or []
        authorized = False
        value = _header_value(headers, b"authorization")
        if value is not None:
            scheme, _, payload = value.partition(b" ")
            scheme = scheme.lower()
            payload = payload.strip()
            if scheme == _BEARER_SCHEME and self.config.bearer_enabled:
                authorized = hmac.compare_digest(
                    payload, self.config.bearer_token.encode()
                )
            elif scheme == _BASIC_SCHEME and self.config.basic_enabled:
                authorized = _basic_matches(
                    value, self.config.basic_user, self.config.basic_password
                )
        if authorized:
            scope = dict(scope)
            scope["user"] = AuthenticatedUser(
                AccessToken(
                    token="basic",
                    client_id=STATIC_PRINCIPAL,
                    subject=STATIC_PRINCIPAL,
                    scopes=[],
                )
            )
            await self.app(scope, receive, send)
            return

        response = JSONResponse(
            {"error": "unauthorized", "message": "Authentication required."},
            status_code=401,
        )
        response.headers.append("WWW-Authenticate", self._challenge)
        await response(scope, receive, send)


def wrap_with_auth(app: ASGIApp, environ: Optional[dict[str, str]] = None) -> ASGIApp:
    """Wrap ``app`` in :class:`HttpAuthMiddleware` when credentials exist.

    Kept for call sites (and tests) written before :func:`with_http_auth`
    existed; the streamable HTTP transport uses :func:`with_http_auth`.
    """

    config = HttpAuthConfig.from_env(environ)
    if config is None:
        return app
    logger.info("HTTP authentication enabled for %s", ", ".join(config.schemes()))
    return HttpAuthMiddleware(app, config)


def with_http_auth(app, server=None, paths=None):
    """Install authentication on ``app`` for ``paths``.

    Bearer tokens use the MCP SDK middleware so that event webhooks keep the
    per-credential principal.  A Basic pair is supported either on its own
    (standalone middleware) or alongside a bearer token (header translation).
    """

    token, strict = _active_token()
    basic = _active_basic()

    if token is None and basic is None:
        return app

    # The same Starlette app is reached both through the patched
    # ``streamable_http_app`` and through ``create_streamable_http_app``;
    # installing the middleware twice would stack two challenges.
    if getattr(app.state, "telegram_auth_applied", False):
        return app

    if server is not None and getattr(server, "_token_verifier", None) is not None:
        raise ValueError(
            "Configure either static HTTP authentication or SDK authentication, not both"
        )

    if token is not None:
        verifier = StaticTokenVerifier(token, strict=strict)
        app.state.telegram_static_principal = verifier.principal
        app.user_middleware.insert(
            0, Middleware(AuthenticationMiddleware, backend=BearerAuthBackend(verifier))
        )
        if basic is not None:
            user, password = basic
            app.user_middleware.insert(
                0,
                Middleware(
                    _BasicToBearerMiddleware, user=user, password=password, token=token
                ),
            )
        for route in getattr(app, "routes", []):
            if paths is None or route.path in paths:
                route.app = RequireAuthMiddleware(route.app, required_scopes=[])
        logger.info(
            "HTTP authentication enabled for %s",
            ", ".join(["bearer"] + (["basic"] if basic is not None else [])),
        )
        app.state.telegram_auth_applied = True
        return app

    user, password = basic
    app.state.telegram_static_principal = STATIC_PRINCIPAL
    config = HttpAuthConfig(basic_user=user, basic_password=password, bearer_token=None)
    app.user_middleware.insert(0, Middleware(HttpAuthMiddleware, config=config))
    logger.info("HTTP authentication enabled for basic")
    app.state.telegram_auth_applied = True
    return app
