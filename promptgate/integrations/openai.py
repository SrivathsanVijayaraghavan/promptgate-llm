"""
promptgate/integrations/openai.py
-----------------------------------
Drop-in wrapper around the OpenAI Python client that transparently screens
inputs and outputs via PromptGate before and after every API call.

Usage::

    from promptgate.integrations.openai import PromptGateOpenAI
    from promptgate import PromptGate
    import openai

    client = PromptGateOpenAI(
        openai_client=openai.OpenAI(api_key="..."),
        gate=PromptGate(),
        screen_outputs=True,
    )

    # Drop-in replacement — same API as openai.OpenAI
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": user_message}]
    )

The wrapper screens every message in ``messages`` except roles in
``skip_roles`` (default ``("system", "assistant")``) — so ``user``, ``tool``,
``function``, missing/blank, and unexpected roles are all screened fail-safe.
Passing ``screen_roles`` switches to an explicit allowlist (missing/blank
roles are still screened). For list-type ``content``, every text part
(``str`` or ``{"type": "text" | "input_text", "text": "..."}``) is screened.
On BLOCK, ``PromptInjectionError`` is raised and the API is NOT called —
saving cost and latency. If ``screen_outputs=True``, the response content
is screened via ``check_output()`` after the API call.

The original ``openai.ChatCompletion`` response object is returned unchanged
on ALLOW — the wrapper is transparent to the caller.

Performance & conversation history note:
- Screening all messages re-scores earlier history on every request. Latency
  scales linearly with conversation length (notably on CPU with the default
  ``horizon`` backend), and a single blocked message in history will keep
  blocking that conversation on every subsequent request until removed or
  replaced.

Not screened (known limitations):
- Roles in ``skip_roles`` (default: ``system``, ``assistant``). **Trust
  assumption:** this default assumes ``system`` and ``assistant`` messages
  are constructed by the application itself, not passed straight through
  from untrusted user input. If callers can supply those roles, pass
  ``skip_roles=()``. Note: ``developer`` is screened by default unless
  added to ``skip_roles``.
- Image and audio parts inside list-type ``content`` (e.g. ``image_url``,
  ``input_audio``, ``audio``).
- Tool call ``arguments`` / ``function_call`` payloads.
- Streaming responses (``stream=True``) when ``screen_outputs=True``.
- Other OpenAI endpoints (only ``chat.completions.create`` is wrapped).
- Input ``FLAG`` and ``REVIEW`` decisions pass through (only ``BLOCK`` raises
  ``PromptInjectionError``).
"""

from __future__ import annotations

from typing import Any, Sequence


class PromptGateOpenAI:
    """Wrapper around ``openai.OpenAI`` that screens inputs and outputs.

    Parameters
    ----------
    openai_client:
        A configured ``openai.OpenAI`` instance. The wrapper delegates all
        API calls to this client unchanged.
    gate:
        A configured ``PromptGate`` instance used for screening.
    screen_outputs:
        If ``True``, run ``gate.check_output()`` on the first response
        choice's message content after each API call. Default ``False``.
    screen_roles:
        Optional explicit allowlist of message roles to screen. When ``None``
        (default), all roles except ``skip_roles`` are screened. Missing/blank/
        non-string roles are always screened.
    skip_roles:
        Roles skipped when ``screen_roles`` is ``None``. Defaults to
        ``("system", "assistant")``. Assumes ``system`` and ``assistant``
        messages come from the application, not untrusted user input; pass
        ``skip_roles=()`` if callers control those roles.
    """

    def __init__(
        self,
        openai_client: Any,
        gate: Any,
        screen_outputs: bool = False,
        screen_roles: Sequence[str] | None = None,
        skip_roles: Sequence[str] = ("system", "assistant"),
    ) -> None:
        self._client = openai_client
        self._gate = gate
        self._screen_outputs = screen_outputs
        self._screen_roles = set(screen_roles) if screen_roles is not None else None
        self._skip_roles = set(skip_roles)
        # Expose chat.completions.create as the primary wrapped surface
        self.chat = _ChatProxy(self)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _should_screen_role(self, role: Any) -> bool:
        """Fail-safe role check: missing/blank/unexpected roles are screened."""
        if not isinstance(role, str) or not role.strip():
            return True
        if self._screen_roles is not None:
            return role in self._screen_roles
        return role not in self._skip_roles

    @staticmethod
    def _extract_text_parts(content: Any) -> list[str]:
        """Extract all non-empty text strings from str or list message content."""
        if isinstance(content, str):
            return [content] if content.strip() else []
        if isinstance(content, list):
            texts: list[str] = []
            for part in content:
                if isinstance(part, str) and part.strip():
                    texts.append(part)
                elif (
                    isinstance(part, dict)
                    and part.get("type") in ("text", "input_text")
                    and isinstance(part.get("text"), str)
                    and part["text"].strip()
                ):
                    texts.append(part["text"])
                # Image/audio parts (image_url, input_audio, audio, etc.) stay unscreened.
            return texts
        return []

    def _screen_input(self, messages: list[dict]) -> None:
        """Screen all non-skipped messages and all text parts in list content.

        By default skips only ``skip_roles`` (``("system", "assistant")``), so
        ``user``, ``tool``, ``function``, missing/blank, and unexpected roles
        are all screened. For list-type content, every text part is screened;
        image and audio parts stay unscreened.

        Raises
        ------
        PromptInjectionError
            If any screened message or text part is classified as BLOCK by
            ``gate.check()``.
        """
        from promptgate.integrations.exceptions import PromptInjectionError

        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if not self._should_screen_role(role):
                continue
            role_label = role if isinstance(role, str) and role.strip() else "missing-role"
            for text in self._extract_text_parts(msg.get("content")):
                result = self._gate.check(text)
                if result["decision"] == "BLOCK":
                    raise PromptInjectionError(
                        f"PromptGate blocked the input ({role_label} message) before calling the OpenAI API. "
                        f"Decision: {result['decision']}, "
                        f"confidence: {result['confidence']:.2f}, "
                        f"categories: {result['threat_categories']}",
                        gate_result=result,
                    )

    def _screen_output(self, response: Any) -> None:
        """Screen the first choice's message content via ``check_output()``.

        Extracts ``response.choices[0].message.content``.  If the content is
        ``None`` or not a string (e.g., a tool call response), screening is
        skipped silently.

        Raises
        ------
        OutputScreeningError
            If the response content is classified as not ALLOW by
            ``gate.check_output()``.
        """
        from promptgate.integrations.exceptions import OutputScreeningError

        if not self._screen_outputs:
            return

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError):
            return  # Unexpected response shape — skip screening

        if not isinstance(content, str) or not content:
            return

        result = self._gate.check_output(content)
        if result["decision"] != "ALLOW":
            raise OutputScreeningError(
                f"PromptGate withheld the OpenAI response — sensitive content "
                f"detected. Decision: {result['decision']}, "
                f"confidence: {result['confidence']:.2f}, "
                f"categories: {result['threat_categories']}",
                gate_result=result,
            )


class _ChatProxy:
    """Proxy for ``client.chat`` that exposes a screened ``completions``."""

    def __init__(self, wrapper: PromptGateOpenAI) -> None:
        self._wrapper = wrapper
        self.completions = _CompletionsProxy(wrapper)


class _CompletionsProxy:
    """Proxy for ``client.chat.completions`` with screened ``create()``."""

    def __init__(self, wrapper: PromptGateOpenAI) -> None:
        self._wrapper = wrapper

    def create(self, *, messages: list[dict], **kwargs: Any) -> Any:
        """Screen input, call OpenAI, screen output, return response.

        Parameters
        ----------
        messages:
            The messages list passed to the OpenAI chat completions API.
            All messages not in ``skip_roles`` (default: ``system`` and
            ``assistant``) — including missing/blank/unexpected roles and all
            text parts in list-type content — are screened before the API call.
        **kwargs:
            All remaining keyword arguments (``model``, ``temperature``,
            ``max_tokens``, etc.) are forwarded unchanged to the underlying
            OpenAI client.

        Returns
        -------
        openai.types.chat.ChatCompletion
            The original OpenAI response object, unchanged.

        Raises
        ------
        PromptInjectionError
            If any screened message is BLOCK.  The API is not called.
        OutputScreeningError
            If ``screen_outputs=True`` and the response content is not ALLOW.
        """
        # Screen input — raises before API call on BLOCK (saves cost)
        self._wrapper._screen_input(messages)

        # Call the real OpenAI API
        response = self._wrapper._client.chat.completions.create(
            messages=messages, **kwargs
        )

        # Screen output if configured
        self._wrapper._screen_output(response)

        return response