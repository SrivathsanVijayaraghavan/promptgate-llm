"""PromptGate FastAPI middleware.

Drop-in middleware that wraps any existing FastAPI application with
PromptGate input (and optionally output) screening. Zero changes to
existing route handlers required.

Usage::

    from fastapi import FastAPI
    from promptgate import PromptGate
    from promptgate.integrations.fastapi import PromptGateMiddleware

    app = FastAPI()
    app.add_middleware(
        PromptGateMiddleware,
        gate=PromptGate(),
        input_fields=["message", "prompt", "query", "messages[].content"],
        screen_roles=["user", "tool"],
        block_status_code=403,
        review_action="allow",
        flag_action="allow",
        screen_output=False,
    )

All existing routes work unchanged. PromptGate intercepts JSON request
bodies, screens the configured fields (including dot-paths like
``data.prompt`` and wildcard list paths like ``messages[].content``), and
either blocks the request before it reaches the route handler or passes it
through unmodified.

Design notes:
- Non-JSON requests pass through without screening (no crash).
- Requests with missing or non-string fields pass through without
  screening (graceful degradation — missing field = no signal).
- For ``messages[]`` entries, only roles in ``screen_roles`` (default
  ``("user", "tool")``) are screened; ``system`` is skipped by default.
- Body is read once, buffered, and re-injected so the route handler
  receives the original request unchanged.
- screen_output=True reads the response body after the route handler
  returns, runs check_output(), and replaces the body with a JSON
  error if the output is not ALLOW.

Not screened (known limitations):
- ``messages[]`` roles outside ``screen_roles`` (default: ``system``,
  ``developer``, ``assistant``, ``function``).
- Multimodal / list ``content`` arrays (e.g. ``[{"type": "text", ...}]``).
- Non-JSON bodies (multipart/form-data, URL-encoded forms, plain text),
  URL query/path parameters, and HTTP headers.
- Nested keys not explicitly listed in ``input_fields``.
- Streaming/SSE responses when ``screen_output=True``; JSON output
  screening checks only the first non-empty key in
  ``("response", "message", "content", "text", "output")``.
- ``FLAG`` and ``REVIEW`` pass through by default.
"""

from __future__ import annotations

import json
from typing import Callable, Sequence

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp


class PromptGateMiddleware(BaseHTTPMiddleware):
    """Starlette/FastAPI middleware that screens requests and responses.

    Args:
        app: The ASGI application (supplied automatically by FastAPI).
        gate: A configured ``PromptGate`` instance. Required.
        input_fields: JSON body field paths to screen on every request.
            Defaults to ``("message", "prompt", "query", "messages[].content")``.
            Supports dot-paths (``"data.prompt"``) and wildcard list paths
            (``"messages[].content"``, ``"items[].text"``).
            Fields not present in the body are silently skipped.
        screen_roles: Roles to screen inside ``messages[]`` entries.
            Defaults to ``("user", "tool")``. ``system`` is skipped by default.
        block_status_code: HTTP status code returned when a request is
            blocked. Defaults to 403.
        review_action: What to do when ``check()`` returns REVIEW.
            ``"allow"`` (default) — passes the request through.
            ``"block"`` — blocks with ``block_status_code``.
        flag_action: What to do when ``check()`` returns FLAG.
            ``"allow"`` (default) — passes the request through.
            ``"block"`` — blocks with ``block_status_code``.
        screen_output: If ``True``, run ``check_output()`` on the
            response body after the route handler returns. Responses
            that are not ALLOW are replaced with a JSON error.
            Defaults to ``False``.
    """

    def __init__(
        self,
        app: ASGIApp,
        gate,
        input_fields: Sequence[str] = ("message", "prompt", "query", "messages[].content"),
        screen_roles: Sequence[str] = ("user", "tool"),
        block_status_code: int = 403,
        review_action: str = "allow",
        flag_action: str = "allow",
        screen_output: bool = False,
    ) -> None:
        super().__init__(app)
        self.gate = gate
        self.input_fields = list(input_fields)
        self.screen_roles = set(screen_roles)
        self.block_status_code = block_status_code
        self.review_action = review_action
        self.flag_action = flag_action
        self.screen_output = screen_output

    def _extract_field_values(
        self,
        obj,
        parts: list[str],
        prefix: str = "",
        role_filter: bool = False,
    ) -> list[tuple[str, str]]:
        """Recursively extract ``(concrete_path, string_value)`` pairs."""
        if not parts:
            if isinstance(obj, str) and obj.strip():
                return [(prefix, obj)]
            return []

        if not isinstance(obj, dict):
            return []

        head, rest = parts[0], parts[1:]
        is_list_seg = head.endswith("[]")
        key = head[:-2] if is_list_seg else head
        if key not in obj:
            return []

        value = obj[key]
        path = f"{prefix}.{key}" if prefix else key

        if is_list_seg:
            if not isinstance(value, list):
                return []
            extracted: list[tuple[str, str]] = []
            apply_roles = role_filter or (key == "messages")
            for idx, item in enumerate(value):
                if (
                    apply_roles
                    and isinstance(item, dict)
                    and "role" in item
                    and item.get("role") not in self.screen_roles
                ):
                    continue
                item_path = f"{path}[{idx}]"
                if rest:
                    extracted.extend(
                        self._extract_field_values(item, rest, item_path, role_filter=apply_roles)
                    )
                elif isinstance(item, str) and item.strip():
                    extracted.append((item_path, item))
            return extracted

        if rest:
            return self._extract_field_values(value, rest, path, role_filter=role_filter)
        if isinstance(value, str) and value.strip():
            return [(path, value)]
        return []

    def _should_block(self, decision: str) -> bool:
        """Return True if this decision should result in a blocked response."""
        if decision == "BLOCK":
            return True
        if decision == "REVIEW" and self.review_action == "block":
            return True
        if decision == "FLAG" and self.flag_action == "block":
            return True
        return False

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # ── Input screening ───────────────────────────────────────────────
        body_bytes = await request.body()

        if body_bytes:
            try:
                body_json = json.loads(body_bytes)
            except (json.JSONDecodeError, UnicodeDecodeError):
                body_json = None

            if isinstance(body_json, dict):
                for field in self.input_fields:
                    parts = [p for p in field.split(".") if p]
                    if not parts:
                        continue
                    for concrete_field, value in self._extract_field_values(body_json, parts):
                        result = self.gate.check(value)

                        if self._should_block(result["decision"]):
                            return JSONResponse(
                                status_code=self.block_status_code,
                                content={
                                    "blocked": True,
                                    "field": concrete_field,
                                    "decision": result["decision"],
                                    "confidence": result["confidence"],
                                    "risk_level": result["risk_level"],
                                    "threat_categories": result["threat_categories"],
                                    "message": result["message"],
                                },
                            )

        # Re-inject body so the route handler can read it normally.
        # Starlette's BaseHTTPMiddleware buffers the body automatically,
        # but we set _body explicitly to be safe.
        async def receive():
            return {"type": "http.request", "body": body_bytes, "more_body": False}

        request._receive = receive  # type: ignore[attr-defined]

        # ── Route handler ─────────────────────────────────────────────────
        response = await call_next(request)

        # ── Output screening ──────────────────────────────────────────────
        if not self.screen_output:
            return response

        # Read response body
        response_body = b""
        async for chunk in response.body_iterator:
            response_body += chunk if isinstance(chunk, bytes) else chunk.encode()

        # Try to extract text from JSON response
        output_text: str | None = None
        try:
            resp_json = json.loads(response_body)
            if isinstance(resp_json, dict):
                # Look for common response text fields
                for key in ("response", "message", "content", "text", "output"):
                    val = resp_json.get(key)
                    if isinstance(val, str) and val.strip():
                        output_text = val
                        break
            elif isinstance(resp_json, str):
                output_text = resp_json
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Plain text response
            try:
                output_text = response_body.decode("utf-8")
            except UnicodeDecodeError:
                output_text = None

        if output_text:
            output_result = self.gate.check_output(output_text)
            if self._should_block(output_result["decision"]):
                return JSONResponse(
                    status_code=self.block_status_code,
                    content={
                        "blocked": True,
                        "source": "output_screening",
                        "decision": output_result["decision"],
                        "confidence": output_result["confidence"],
                        "risk_level": output_result["risk_level"],
                        "message": "Response withheld — sensitive content detected.",
                    },
                )

        # Return original response with body re-streamed
        return Response(
            content=response_body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )