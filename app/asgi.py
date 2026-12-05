"""Application implementation - ASGI."""

import math
import os
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.config import config
from app.controllers import base
from app.models.exception import HttpException
from app.router import root_api_router
from app.utils import utils


@asynccontextmanager
async def application_lifespan(_: FastAPI):
    """Handle API process startup recovery and shutdown logging in one place."""
    logger.info("startup event")

    configured_api_key = config.app.get("api_key", "")
    if configured_api_key in (None, ""):
        logger.warning(
            "API key authentication is disabled; keep the API on a trusted network"
        )
    elif isinstance(configured_api_key, str):
        # Log only the protected scope. Never output the key, its length or a digest,
        # so credentials do not end up in the logging system.
        logger.info("API key authentication is enabled for /api/v1 and /tasks")
    else:
        logger.error(
            "API key authentication is misconfigured: app.api_key must be a string"
        )

    # Cross-posting runs in this process's thread pool and does not resume after a
    # service restart. On startup, mark active Redis states whose executing process
    # is confirmed gone as failed, so those tasks do not become undeletable forever.
    from app.services import task as task_service

    task_service.recover_interrupted_cross_posts()

    # Redis queue entries persist across API restarts. No task_done callback
    # exists in the new process to dispatch them, so fill its worker slots now.
    from app.controllers.manager.redis_manager import RedisTaskManager
    from app.controllers.v1 import video as video_controller

    redis_task_manager = None
    if isinstance(video_controller.task_manager, RedisTaskManager):
        redis_task_manager = video_controller.task_manager
        redis_task_manager.resume_queued_tasks()
        redis_task_manager.start_queue_dispatcher()
    try:
        yield
    finally:
        if redis_task_manager is not None:
            redis_task_manager.stop_queue_dispatcher()
        logger.info("shutdown event")


def exception_handler(request: Request, e: HttpException):
    return JSONResponse(
        status_code=e.status_code,
        content=utils.get_response(e.status_code, e.data, e.message),
    )


def validation_exception_handler(request: Request, e: RequestValidationError):
    # Rejected inputs can contain NaN/Infinity, and custom validators attach
    # exception objects to ctx. Neither can be emitted by JSONResponse directly.
    errors = jsonable_encoder(
        e.errors(),
        custom_encoder={
            float: lambda value: value if math.isfinite(value) else str(value),
            Exception: str,
        },
    )
    # Describe the first rejected field instead of always claiming a missing
    # field: out-of-range values and malformed JSON are not "field required".
    message = "invalid request parameters"
    if errors and isinstance(errors[0], dict):
        location = ".".join(str(part) for part in errors[0].get("loc") or ())
        detail = errors[0].get("msg") or message
        message = f"{location}: {detail}" if location else str(detail)
    return JSONResponse(
        status_code=400,
        content=utils.get_response(status=400, data=errors, message=message),
    )


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _normalize_allowed_origin(raw_origin: str) -> str | None:
    """Fold a configured value into the Origin form that browsers actually send.

    RFC 6454 fixes the Origin header as ``scheme://host[:port]``: no path, no trailing
    slash, scheme and host already normalized to lowercase, and the protocol's default
    port omitted. ``https://frontend.example/`` copied from the browser address bar,
    or ``https://frontend.example:443`` with the default port written out, is not
    character-for-character equal to the ``https://frontend.example`` the browser
    sends, so the allowlist silently stops working: the frontend only sees a CORS
    error, the server only logs a single "blocked" line, and neither side points at
    the configuration itself.

    Returning ``None`` means the value can never match any Origin (missing scheme,
    scheme other than http/https, empty host or host containing whitespace, malformed
    IPv6 literal, invalid or out-of-range port); the caller should drop it and log a
    warning. Parse failures must collapse to ``None``: this function runs at module
    import time, so letting a ``ValueError`` from ``urlsplit()`` escape would stop the
    whole API from starting.
    """

    if raw_origin == "*":
        return raw_origin

    try:
        parsed = urlsplit(raw_origin)
        scheme = parsed.scheme.lower()
        # netloc is only validated when hostname / port are read: urlsplit() raises
        # for malformed IPv6 literals, and reading port raises for non-numeric ports
        # and ports outside 0-65535.
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None

    # Only http/https have browser Origin semantics, and both have a default port
    # that can be omitted.
    if scheme not in _DEFAULT_PORTS or not host:
        return None
    if any(character.isspace() for character in host):
        return None

    # Lowercase explicitly instead of relying on how urlsplit handles case across
    # Python versions.
    host = host.lower()
    # Browsers keep the square brackets around IPv6 literals when serializing Origin.
    # Default-port forms such as ``:443``, ``:0443`` and ``:80`` must be folded into
    # the portless form to match the real frontend.
    if ":" in host:
        host = f"[{host}]"
    if port is None or port == _DEFAULT_PORTS[scheme]:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def parse_cors_allowed_origins(raw_origins: str | None) -> list[str]:
    """Parse the allowlist of browser cross-origin sources.

    CORS only restricts cross-origin JavaScript in browsers; it does not affect curl,
    Postman, n8n or server-side SDKs. When nothing is configured, an empty list is
    returned, meaning cross-origin access is closed by default; users who really do
    deploy a separate web frontend enable it explicitly through
    ``CORS_ALLOWED_ORIGINS``.

    Each origin is first folded into the canonical form of the Origin header, so
    ``https://a.example/``, ``HTTPS://A.Example`` and ``https://a.example:443`` with an
    explicit default port all produce the same result, and values that cannot match
    any Origin are dropped with a warning. A malformed entry only drops itself and
    does not abort parsing here: this function is called at module import time, and a
    parse exception would stop the API from starting.
    """

    if not raw_origins:
        return []

    # Strip whitespace around comma-separated items and skip empty items, so the
    # common environment-variable form ``https://a.example, https://b.example,``
    # does not produce origins that can never match.
    origins: list[str] = []
    for candidate in raw_origins.split(","):
        item = candidate.strip()
        if not item:
            continue
        origin = _normalize_allowed_origin(item)
        if origin is None:
            logger.warning(
                f"ignoring configured CORS origin that cannot match a browser "
                f"Origin header: {item!r}"
            )
            continue
        if origin not in origins:
            origins.append(origin)
    return origins


def configure_cors(instance: FastAPI, allowed_origins: list[str]) -> None:
    """Configure CORS from an explicit allowlist; an empty list keeps the default
    same-origin policy."""

    if not allowed_origins:
        logger.info(
            "browser cross-origin API access is disabled; set "
            "CORS_ALLOWED_ORIGINS to enable trusted origins"
        )
        return

    allow_all_origins = "*" in allowed_origins
    configured_api_key = config.app.get("api_key", "")
    if allow_all_origins and configured_api_key in (None, ""):
        # ``*`` is a compatibility mode the user chose explicitly, so startup is not
        # refused. Without authentication, though, it lets any web page read and call
        # the API, so a security warning that points to the cause must be logged.
        logger.warning(
            "CORS allows every browser origin while API key authentication is "
            "disabled; configure app.api_key or restrict CORS_ALLOWED_ORIGINS"
        )

    instance.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        # Starlette reflects any Origin when ``*`` and credentials are both enabled.
        # Wildcard mode does not need cookie authentication, so credentials are turned
        # off deliberately; explicit origins keep the old behavior so existing separate
        # web frontends that send credentialed requests are not affected.
        allow_credentials=not allow_all_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        # When a remote HTTPS frontend calls an API on localhost or the LAN, modern
        # browsers also send a Private Network Access preflight. Only exact allowlisted
        # origins are granted it; wildcard mode still refuses, so arbitrary sites
        # cannot probe the user's private network services.
        allow_private_network=not allow_all_origins,
    )


def is_browser_origin_allowed(
    request: Request, allowed_origins: list[str]
) -> bool:
    """Check whether a browser request comes from the same origin or an explicitly
    allowlisted origin."""

    origin = request.headers.get("origin")
    if not origin:
        # curl, Postman, n8n and server-side SDKs usually do not send Origin. Allow
        # these requests so the security fix does not wrongly change the calling
        # contract of existing API clients.
        return True
    if "*" in allowed_origins or origin in allowed_origins:
        return True

    # Browsers may also send Origin on same-origin POSTs. Compare only scheme +
    # authority and ignore path and query. Reverse-proxy deployments that do not
    # forward the public scheme/host correctly can declare the external origin
    # through an explicit CORS_ALLOWED_ORIGINS instead of relying on untrusted
    # forwarded headers.
    request_url = urlsplit(str(request.url))
    request_origin = f"{request_url.scheme}://{request_url.netloc}"
    return origin == request_origin


def configure_browser_access(instance: FastAPI, allowed_origins: list[str]) -> None:
    """Configure both the server-side Origin guard and the browser CORS response
    policy."""

    @instance.middleware("http")
    async def reject_untrusted_browser_origin(request: Request, call_next):
        """Reject untrusted browser origins, covering simple requests that skip the
        CORS preflight."""

        if not is_browser_origin_allowed(request, allowed_origins):
            origin = request.headers.get("origin", "")
            logger.warning(
                f"blocked untrusted browser origin: method={request.method}, "
                f"path={request.url.path}, origin={origin}"
            )
            return JSONResponse(
                status_code=403,
                content=utils.get_response(
                    status=403,
                    message="cross-origin browser request is not allowed",
                ),
            )

        return await call_next(request)

    # Registered last, the CORS middleware sits outside the Origin guard: trusted
    # preflights succeed directly, untrusted preflights are refused by CORS, and actual
    # requests that need no preflight still reach the 403 guard above.
    configure_cors(instance, allowed_origins)


def get_application() -> FastAPI:
    """Initialize FastAPI application.

    Returns:
       FastAPI: Application object instance.

    """
    instance = FastAPI(
        title=config.project_name,
        description=config.project_description,
        version=config.project_version,
        debug=False,
        lifespan=application_lifespan,
    )
    instance.include_router(root_api_router)
    instance.add_exception_handler(HttpException, exception_handler)
    instance.add_exception_handler(RequestValidationError, validation_exception_handler)
    return instance


app = get_application()


@app.middleware("http")
async def protect_generated_task_files(request: Request, call_next):
    """Protect the static route for task outputs so it cannot bypass API auth.

    ``/tasks`` is mounted separately through StaticFiles and cannot reuse the APIRouter
    dependencies, so the middleware calls the same verify_token. The auth function lets
    requests through when api_key is not configured; OPTIONS preflight requests are
    also left to the CORS middleware.
    """

    request_path = request.url.path
    is_task_file = request_path == "/tasks" or request_path.startswith("/tasks/")
    if is_task_file and request.method != "OPTIONS":
        try:
            base.verify_token(request)
        except HttpException as exception:
            return exception_handler(request, exception)

    return await call_next(request)


# Follow the browser same-origin policy by default; open cross-origin access only
# when the user explicitly configures trusted web origins.
cors_allowed_origins = parse_cors_allowed_origins(
    os.getenv("CORS_ALLOWED_ORIGINS", "")
)
configure_browser_access(app, cors_allowed_origins)

task_dir = utils.task_dir()
app.mount("/tasks", StaticFiles(directory=task_dir, html=True), name="")

public_dir = utils.public_dir()
app.mount("/", StaticFiles(directory=public_dir, html=True), name="")
