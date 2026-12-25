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
        skip_roles=(),  # default: screen ALL roles (request bodies are untrusted)
        block_status_code=403,
        review_action="allow",
        flag_action="allow",
        screen_output=False,
    )

All existing routes work unchanged. PromptGate intercepts JSON request
bodies, screens the configured fields (including dot-paths like
``data.prompt``, wildcard list paths like ``messages[].content``, and every
text part inside list-type message content), and either blocks the request
before it reaches the route handler or passes it through unmodified.

Design notes:
- Non-JSON requests pass through without screening (no crash).
- Requests with missing or non-string/non-text-list fields pass through
  without screening (graceful degradation — missing field = no signal).
- For ``messages[]`` entries, ALL roles (including ``system``, ``assistant``,
  ``developer``, ``user``, ``tool``, ``function``, missing/blank, and
  unexpected roles) are screened by default because HTTP request bodies are
  untrusted. Developers may explicitly opt out roles via ``skip_roles``, or
  switch to an explicit allowlist via ``screen_roles`` (missing/blank roles
  are still screened). **Risk:** any role listed in ``skip_roles`` can be
  forged by an HTTP client to bypass screening unless stripped/overwritten
  server-side.
- For list-type message ``content``, every ``str`` item and every
  ``{"type": "text" | "input_text", "text": "..."}`` part is screened.
- Body is read once, buffered, and re-injected so the route handler
  receives the original request unchanged.
- screen_output=True reads the response body after the route handler
  returns, runs check_output(), and replaces the body with a JSON
  error if the output is not ALLOW.

Performance & conversation history note:
- Screening all ``messages[]`` entries re-scores old messages on every
  request. Latency scales linearly with history length (notably on CPU
  with the default ``horizon`` backend), and a single blocked message in
  history will keep blocking every subsequent request containing that
  conversation until removed or replaced.

Not screened (known limitations):
- Any ``messages[]`` role explicitly added to ``skip_roles`` (empty by
  default — skipping a role in an untrusted HTTP body creates a bypass
  unless the server overwrites that role).
- Image and audio parts inside list-type content (e.g. ``image_url``,
  ``input_audio``, ``audio``).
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
            Supports dot-paths (``"data.prompt"``), wildcard list paths
            (``"messages[].content"``, ``"items[].text"``), and list-type
            message content text parts.
            Fields not present in the body are silently skipped.
        screen_roles: Optional explicit role allowlist for ``messages[]``.
            When ``None`` (default), all roles except ``skip_roles`` are
            screened. Missing/blank/non-string roles are always screened.
        skip_roles: Roles skipped inside ``messages[]`` when ``screen_roles``
            is ``None``. Defaults to ``()`` (screen ALL roles because HTTP
            request bodies are untrusted). **Risk:** any role opted out via
            ``skip_roles`` can be forged by a client to bypass screening
            unless enforced server-side.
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
        screen_roles: Sequence[str] | None = None,
        skip_roles: Sequence[str] = (),
        block_status_code: int = 403,
        review_action: str = "allow",
        flag_action: str = "allow",
        screen_output: bool = False,
    ) -> None:
        super().__init__(app)
        self.gate = gate
        self.input_fields = list(input_fields)
        self.screen_roles = set(screen_roles) if screen_roles is not None else None
        self.skip_roles = set(skip_roles)
        self.block_status_code = block_status_code
        self.review_action = review_action
        self.flag_action = flag_action
        self.screen_output = screen_output

    def _should_screen_role(self, role) -> bool:
        """Fail-safe role check for ``messages[]`` entries."""
        if not isinstance(role, str) or not role.strip():
            return True
        if self.screen_roles is not None:
            return role in self.screen_roles
        return role not in self.skip_roles

    @staticmethod
    def _extract_text_parts(value, base_path: str) -> list[tuple[str, str]]:
        """Extract text strings from a scalar string or OpenAI-style part list."""
        if isinstance(value, str):
            return [(base_path, value)] if value.strip() else []
        if isinstance(value, list):
            parts: list[tuple[str, str]] = []
            for idx, part in enumerate(value):
                if isinstance(part, str) and part.strip():
                    parts.append((f"{base_path}[{idx}]", part))
                elif (
                    isinstance(part, dict)
                    and part.get("type") in ("text", "input_text")
                    and isinstance(part.get("text"), str)
                    and part["text"].strip()
                ):
                    parts.append((f"{base_path}[{idx}].text", part["text"]))
                # Image/audio parts (image_url, input_audio, audio, etc.) stay unscreened.
            return parts
        return []

    def _extract_field_values(
        self,
        obj,
        parts: list[str],
        prefix: str = "",
        role_filter: bool = False,
    ) -> list[tuple[str, str]]:
        """Recursively extract ``(concrete_path, string_value)`` pairs."""
        if not parts:
            return self._extract_text_parts(obj, prefix)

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
                    and not self._should_screen_role(item.get("role"))
                ):
                    continue
                item_path = f"{path}[{idx}]"
                if rest:
                    extracted.extend(
                        self._extract_field_values(item, rest, item_path, role_filter=apply_roles)
                    )
                else:
                    extracted.extend(self._extract_text_parts(item, item_path))
            return extracted

        if rest:
            return self._extract_field_values(value, rest, path, role_filter=role_filter)
        return self._extract_text_parts(value, path)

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