"""Secure, composable ASGI route registration for the live voice call."""
from __future__ import annotations

from typing import Any

from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket


VOICE_PATH = "/voice"


def _origin_environ(scope: Scope) -> dict[str, Any]:
    headers = {
        key.decode("latin-1").lower(): value.decode("latin-1")
        for key, value in scope.get("headers", [])
    }
    server = scope.get("server") or (None, None)
    return {
        "HTTP_ORIGIN": headers.get("origin"),
        "HTTP_REFERER": headers.get("referer"),
        "HTTP_HOST": headers.get("host"),
        "HTTP_X_FORWARDED_HOST": headers.get("x-forwarded-host"),
        "HTTP_X_FORWARDED_PROTO": headers.get("x-forwarded-proto"),
        "SERVER_NAME": server[0],
        "SERVER_PORT": server[1],
    }


class VoiceGatewayRoute:
    """Dispatch only ``/voice`` and delegate every other ASGI scope unchanged."""

    def __init__(self, app: ASGIApp, flask_app: Any) -> None:
        self.app = app
        self.flask_app = flask_app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "websocket" or scope.get("path") != VOICE_PATH:
            await self.app(scope, receive, send)
            return

        websocket = WebSocket(scope, receive=receive, send=send)
        if not self._authorized(scope) or not self._same_origin(scope):
            await websocket.close(code=1008)
            return

        from usr.plugins.unified_voice.api.voice_ws import voice_websocket

        await voice_websocket(websocket)

    def _authorized(self, scope: Scope) -> bool:
        # Reuse the upstream session-cookie implementation rather than growing
        # a second authentication scheme in this transport plugin.
        from helpers.virtual_desktop_routes import VirtualDesktopGateway

        return VirtualDesktopGateway(self.flask_app).is_authorized(scope)

    @staticmethod
    def _same_origin(scope: Scope) -> bool:
        from helpers.ws import validate_ws_origin

        valid, _reason = validate_ws_origin(_origin_environ(scope))
        return valid


def install_route_hooks() -> None:
    """Wrap the currently installed UI builder, preserving other route hooks."""
    from helpers.ui_server import UiServerRuntime

    if getattr(UiServerRuntime, "_voice_gateway_route_hooks_installed", False):
        return

    original_build_asgi_app = UiServerRuntime.build_asgi_app

    def build_asgi_app(self, startup_monitor):
        app = original_build_asgi_app(self, startup_monitor)
        return VoiceGatewayRoute(app, self.webapp)

    UiServerRuntime.build_asgi_app = build_asgi_app
    UiServerRuntime._voice_gateway_route_hooks_installed = True
    UiServerRuntime._voice_gateway_original_build_asgi_app = original_build_asgi_app


def is_installed() -> bool:
    from helpers.ui_server import UiServerRuntime

    return bool(getattr(UiServerRuntime, "_voice_gateway_route_hooks_installed", False))
