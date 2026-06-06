"""Provider abstraction over the per-task model matrix.

Each LangGraph node calls :func:`chat` with a *role* (one of
``clinical_reasoning``, ``rag_synthesis``, ``planning``, ``ddi``,
``patient_explanation``, ``research``, ``vision_extraction``). The role
is resolved to a model name via env config, then routed to the configured
backend (``stub`` for offline demos, ``openai`` for any OpenAI-compatible
endpoint such as vLLM-served Gemma 3 / GPT-OSS / Meditron, etc.).
"""
from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

Role = Literal[
    "clinical_reasoning",
    "rag_synthesis",
    "planning",
    "ddi",
    "patient_explanation",
    "research",
    "vision_extraction",
]


@dataclass
class ChatMessage:
    role: str
    content: Any  # str or list of OpenAI vision content parts


def _model_for(role: Role, settings: Settings) -> str:
    mapping = {
        "clinical_reasoning": settings.model_clinical_reasoning,
        "rag_synthesis": settings.model_rag_synthesis,
        "planning": settings.model_planning,
        "ddi": settings.model_ddi,
        "patient_explanation": settings.model_patient_explanation,
        "research": settings.model_research,
        "vision_extraction": settings.model_vision_extraction,
    }
    return mapping[role]


def _role_route(role: Role, settings: Settings) -> str:
    """Return 'primary' or 'secondary' for the requested role."""
    mapping = {
        "clinical_reasoning": settings.role_provider_clinical_reasoning,
        "rag_synthesis": settings.role_provider_rag_synthesis,
        "planning": settings.role_provider_planning,
        "ddi": settings.role_provider_ddi,
        "patient_explanation": settings.role_provider_patient_explanation,
        "research": settings.role_provider_research,
        "vision_extraction": settings.role_provider_vision_extraction,
    }
    v = (mapping.get(role) or "primary").strip().lower()
    return "secondary" if v == "secondary" else "primary"


def _secondary_model_override(role: Role, settings: Settings) -> str:
    """Per-role model name on the secondary provider; '' = no override."""
    mapping = {
        "clinical_reasoning": settings.model_clinical_reasoning_2,
        "rag_synthesis": settings.model_rag_synthesis_2,
        "planning": settings.model_planning_2,
        "ddi": settings.model_ddi_2,
        "patient_explanation": settings.model_patient_explanation_2,
        "research": settings.model_research_2,
        "vision_extraction": settings.model_vision_extraction_2,
    }
    return (mapping.get(role) or "").strip()


class LLMProvider:
    def chat(
        self,
        role: Role,
        messages: list[ChatMessage],
        *,
        response_format: dict | None = None,
        temperature: float = 0.2,
    ) -> str:
        raise NotImplementedError


class OpenAIProvider(LLMProvider):
    """OpenAI-compatible client (works for OpenAI cloud and vLLM)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = httpx.Client(
            base_url=settings.openai_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            timeout=120.0,
        )

    def chat(self, role, messages, *, response_format=None, temperature=0.2) -> str:
        payload: dict[str, Any] = {
            "model": _model_for(role, self.settings),
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if response_format:
            payload["response_format"] = response_format
        r = self.client.post("/chat/completions", json=payload)
        if r.status_code >= 400:
            logger.error("LLM error %s: %s", r.status_code, r.text[:500])
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class AzureOpenAIProvider(LLMProvider):
    """Azure OpenAI, supporting both URL styles.

    Auth header: ``api-key``. ``?api-version=<azure_api_version>`` appended.

    Two URL styles are auto-detected from ``OPENAI_BASE_URL``:

    * **v1 style** — ``https://<resource>.openai.azure.com/openai/v1``
      Posts to ``/chat/completions`` with the *deployment name* in the
      ``model`` field. Supports per-role routing to different deployments.

    * **Deployment style** — anything else (e.g.
      ``https://<resource>.cognitiveservices.azure.com``). The deployment
      from the role's configured model name is substituted into
      ``/openai/deployments/<deployment>/chat/completions``. Per-role
      routing to different deployments still works.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base = settings.openai_base_url.rstrip("/")
        self._v1_style = self.base.endswith("/openai/v1")
        self.client = httpx.Client(
            base_url=self.base,
            headers={"api-key": settings.openai_api_key},
            params={"api-version": settings.azure_api_version},
            timeout=180.0,
        )

    def _chat_path(self, deployment: str) -> str:
        if self._v1_style:
            return "/chat/completions"
        return f"/openai/deployments/{deployment}/chat/completions"

    def _payload(self, deployment: str, messages, response_format, temperature) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        # The v1 style needs `model`; the deployment-path style doesn't, but
        # including it is harmless and helps when behind a router.
        if self._v1_style:
            payload["model"] = deployment
        if response_format:
            payload["response_format"] = response_format
        return payload

    def chat(self, role, messages, *, response_format=None, temperature=0.2) -> str:
        deployment = _model_for(role, self.settings)
        r = self.client.post(self._chat_path(deployment), json=self._payload(deployment, messages, response_format, temperature))
        if r.status_code >= 400:
            logger.error("Azure LLM error %s [%s/%s]: %s", r.status_code, role, deployment, r.text[:500])
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class AzureResponsesProvider(LLMProvider):
    """Azure OpenAI **Responses API** — for reasoning models (GPT-5 Pro, o1, o3, o4).

    Endpoint: ``/openai/v1/responses?api-version=<azure_api_version>``
    (the resource root should be the bare host, e.g.
    ``https://<resource>.cognitiveservices.azure.com`` — *not* the
    ``/openai/v1`` suffix; the path is added here).

    Key differences from chat completions:

    * Reasoning models reject ``temperature`` other than the default,
      so it's omitted from the payload.
    * Response shape is an ``output`` array: ``[{type: "reasoning", ...},
      {type: "message", content: [{type: "output_text", text: ...}]}]``.
    * ``response_format`` translates to ``text.format`` (``json_object``
      or ``json_schema``).
    * Vision content parts use ``input_text`` / ``input_image`` instead
      of the chat-completions ``text`` / ``image_url`` types.

    Calls can take 5-60+ seconds depending on reasoning budget — the
    HTTP timeout is generous (600 s).
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # Drop any trailing `/openai/v1` so we can construct the path ourselves.
        base = settings.openai_base_url.rstrip("/")
        if base.endswith("/openai/v1"):
            base = base[: -len("/openai/v1")]
        self.base = base
        # Generous per-phase timeouts — connect 30 s, read 600 s, write 30 s.
        # Reasoning models stream nothing while thinking, so a single long
        # read window is what we need.
        timeout = httpx.Timeout(600.0, connect=30.0, read=600.0, write=30.0)
        self.client = httpx.Client(
            base_url=self.base,
            headers={"api-key": settings.openai_api_key},
            params={"api-version": settings.azure_api_version},
            timeout=timeout,
        )

    @staticmethod
    def _convert_content(content) -> Any:
        """Convert chat-completions content (str or part list) to Responses API shape."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            out = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                t = p.get("type")
                if t == "text":
                    out.append({"type": "input_text", "text": p.get("text", "")})
                elif t == "image_url":
                    url = (p.get("image_url") or {}).get("url") or p.get("image_url") or ""
                    out.append({"type": "input_image", "image_url": url})
                else:
                    # Pass-through (e.g. already in Responses API format)
                    out.append(p)
            return out
        return str(content)

    def _payload(self, deployment: str, messages, response_format) -> dict[str, Any]:
        input_items = [
            {"role": m.role, "content": self._convert_content(m.content)} for m in messages
        ]
        payload: dict[str, Any] = {
            "model": deployment,
            "input": input_items,
            "max_output_tokens": int(self.settings.azure_responses_max_output_tokens or 4000),
        }
        effort = (self.settings.azure_responses_reasoning_effort or "").lower().strip()
        if effort in ("minimal", "low", "medium", "high", "xhigh"):
            payload["reasoning"] = {"effort": effort}
        if response_format:
            t = response_format.get("type")
            if t == "json_object":
                payload["text"] = {"format": {"type": "json_object"}}
            elif t == "json_schema":
                payload["text"] = {
                    "format": {
                        "type": "json_schema",
                        "json_schema": response_format.get("json_schema", {}),
                    }
                }
        return payload

    @staticmethod
    def _is_unsupported_effort(r) -> bool:
        """Detect Azure's 'reasoning.effort not supported' error so the
        caller can auto-bump the effort up to a value the model accepts."""
        try:
            err = r.json().get("error", {}) or {}
        except Exception:
            return False
        code = (err.get("code") or "").lower()
        msg = (err.get("message") or "").lower()
        param = (err.get("param") or "").lower()
        return (
            code == "unsupported_value"
            and ("effort" in param or "effort" in msg or "reasoning" in msg)
        )

    @staticmethod
    def _extract_text(data: dict) -> str:
        # Prefer the convenience helper if present
        helper = data.get("output_text")
        if helper:
            return str(helper)
        for item in data.get("output", []) or []:
            if item.get("type") == "message":
                for c in item.get("content", []) or []:
                    if c.get("type") in ("output_text", "text"):
                        return str(c.get("text", ""))
        return ""

    # Bump-up chain used when the deployment rejects the requested effort
    # with `unsupported_value`. gpt-5.4-pro for example only accepts
    # medium / high / xhigh — we walk up from "low" until the model is
    # happy, then keep that value for the rest of the process.
    _EFFORT_BUMP_UP = {
        "minimal": "low",
        "low": "medium",
        "medium": "high",
        "high": "xhigh",
    }

    def chat(self, role, messages, *, response_format=None, temperature=0.2) -> str:
        deployment = _model_for(role, self.settings)
        last_exc: Exception | None = None
        # Up to 5 attempts: 1 normal + room for up to 4 effort bumps and
        # one transient-error retry. Most calls finish on the first try.
        for attempt in range(5):
            payload = self._payload(deployment, messages, response_format)
            try:
                r = self.client.post("/openai/v1/responses", json=payload)
                # 400 with code="unsupported_value" on reasoning.effort
                # => bump effort up one notch and retry.
                if r.status_code == 400 and self._is_unsupported_effort(r):
                    current = (self.settings.azure_responses_reasoning_effort or "low").lower()
                    new = self._EFFORT_BUMP_UP.get(current)
                    if new and new != current:
                        self.settings.azure_responses_reasoning_effort = new
                        logger.warning(
                            "Model %s rejected reasoning_effort=%s; bumping up to %s and retrying.",
                            deployment, current, new,
                        )
                        continue
                if r.status_code >= 400:
                    logger.error(
                        "Azure Responses error %s [%s/%s]: %s",
                        r.status_code, role, deployment, r.text[:500],
                    )
                r.raise_for_status()
                return self._extract_text(r.json())
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as e:
                last_exc = e
                logger.warning(
                    "Azure Responses transient error [%s/%s] attempt %d: %s",
                    role, deployment, attempt + 1, e,
                )
                # On retry, drop reasoning_effort one notch (capped at floor)
                # so the second attempt is faster and more likely to land.
                if attempt == 0:
                    cur = (self.settings.azure_responses_reasoning_effort or "medium").lower()
                    floor = (getattr(self.settings, "azure_responses_min_effort", "medium") or "medium").lower()
                    chain = ["xhigh", "high", "medium", "low", "minimal"]
                    if cur in chain and floor in chain:
                        new = chain[min(chain.index(cur) + 1, chain.index(floor))]
                        if new != cur:
                            self.settings.azure_responses_reasoning_effort = new
                            logger.warning("Retry: reasoning_effort %s -> %s", cur, new)
        # Both attempts failed
        raise last_exc if last_exc else RuntimeError("Azure Responses call failed")


class StubProvider(LLMProvider):
    """Deterministic offline provider. Returns canned responses keyed by role.

    Good enough to demo end-to-end without API keys, while preserving the
    JSON-shape contracts the rest of the app depends on.
    """

    def chat(self, role, messages, *, response_format=None, temperature=0.2) -> str:
        user_text = ""
        for m in messages:
            if m.role == "user" and isinstance(m.content, str):
                user_text = m.content
                break

        if role == "vision_extraction":
            return json.dumps(
                {
                    "summary": "Stub extraction — replace LLM_PROVIDER with openai/vllm for real data.",
                    "observations": [
                        {
                            "category": "glycemic",
                            "observed_on": "2026-05-20",
                            "source": "document",
                            "confidence": 0.7,
                            "metrics": {
                                "avg_glucose_mgdl": 152,
                                "time_in_range_pct": 58,
                                "glucose_cv_pct": 34,
                                "hba1c_pct": 7.4,
                            },
                        },
                        {
                            "category": "body_composition",
                            "observed_on": "2026-05-20",
                            "source": "document",
                            "confidence": 0.8,
                            "metrics": {
                                "weight_kg": 96.4,
                                "bmi": 32.1,
                                "waist_cm": 108,
                            },
                        },
                    ],
                }
            )
        if role == "ddi":
            return json.dumps(
                {
                    "interactions": [],
                    "contraindications": [],
                    "monitoring": ["Renal function at baseline and 3 months", "Symptoms of pancreatitis"],
                    "severity": "low",
                }
            )
        if role == "patient_explanation":
            return (
                "Based on your recent labs, sleep, and activity, your body is showing patterns "
                "we often see respond well to a combination plan: a structured 16:8 eating window, "
                "30 minutes of brisk walking 5 days/week, and discussion with your clinician about "
                "a low-dose GLP-1 agent. We'll track HbA1c, weight, and your CGM time-in-range every "
                "3 months — most people see meaningful change by month 3."
            )
        if role == "rag_synthesis":
            return (
                "Per ADA 2024 Standards of Care, first-line therapy for adults with T2D and BMI ≥30 "
                "favors lifestyle intervention combined with GLP-1 receptor agonist when weight loss "
                "is a co-primary goal (Level A). Metformin remains first-line where weight is not the "
                "primary concern. See NICE NG28 for stepwise pharmacotherapy."
            )
        if role == "clinical_reasoning":
            return (
                "Patient profile shows insulin-resistant phenotype with elevated postprandial "
                "excursions and reduced TIR, modest sleep restriction, low activity, and central "
                "adiposity. Highest predicted response is combination therapy."
            )
        if role == "planning":
            return json.dumps(
                {
                    "plan": [
                        {"step": "Retrieve guideline evidence (ADA, NICE)"},
                        {"step": "Run prediction model on patient feature vector"},
                        {"step": "Simulate alternative pharmacotherapy classes"},
                        {"step": "Run DDI/safety check"},
                        {"step": "Generate patient-facing explanation"},
                    ]
                }
            )
        if role == "research":
            return (
                "Recent RCT evidence (STEP and SURMOUNT programs, 2021-2024) supports GLP-1 / "
                "GIP-GLP-1 dual agonists as adjuncts to lifestyle for sustained weight loss in "
                "patients with BMI ≥27 and comorbidities."
            )
        return "stub response"


def _build_single_provider(provider_name: str, s: Settings) -> LLMProvider:
    pn = (provider_name or "stub").lower()
    if pn in ("azure_responses", "azure-responses", "responses"):
        return AzureResponsesProvider(s)
    if pn == "azure":
        return AzureOpenAIProvider(s)
    if pn in ("openai", "vllm"):
        return OpenAIProvider(s)
    return StubProvider()


_EFFORT_CHAIN: tuple[str, ...] = ("xhigh", "high", "medium", "low", "minimal")


def _downgrade_one(current: str, floor: str) -> str:
    """Step one notch down the effort chain, stopping at ``floor``.

    Unknown values stay unchanged.
    """
    chain = list(_EFFORT_CHAIN)
    cur = (current or "medium").lower()
    flr = (floor or "medium").lower()
    try:
        cur_idx = chain.index(cur)
        flr_idx = chain.index(flr)
    except ValueError:
        return cur
    return chain[min(cur_idx + 1, flr_idx)]


class RoutedProvider(LLMProvider):
    """Routes each role to either the primary or secondary provider.

    The mapping comes from ``ROLE_PROVIDER_<ROLE>`` in env. Used to keep
    most roles on a fast chat model (GPT-4.1) while sending
    reasoning-heavy roles (typically ``patient_explanation``) to a slow
    deep-thinking model (GPT-5.4 Pro on the Responses API).

    Adaptive watchdog: a secondary call slower than
    ``azure_responses_slow_threshold_seconds`` triggers a one-notch
    reasoning-effort downgrade that sticks for the lifetime of this
    process. So if patient_explanation takes >60 s at ``medium`` effort,
    subsequent calls run at ``low``.
    """

    def __init__(self, primary: LLMProvider, secondary: LLMProvider | None, settings: Settings) -> None:
        self.primary = primary
        self.secondary = secondary
        self.settings = settings
        self._floor_warned = False

    def _maybe_downgrade_effort(self, elapsed: float, role: str) -> None:
        threshold = float(getattr(self.settings, "azure_responses_slow_threshold_seconds", 0) or 0)
        if threshold <= 0 or elapsed <= threshold:
            return
        if not self.secondary or not hasattr(self.secondary, "settings"):
            return
        sec = self.secondary.settings
        current = (getattr(sec, "azure_responses_reasoning_effort", "medium") or "medium").lower()
        # The secondary's own _2 floor was projected onto the canonical name
        # via _build_secondary_settings.
        floor = (getattr(sec, "azure_responses_min_effort", None)
                 or getattr(self.settings, "azure_responses_min_effort_2", "medium")
                 or "medium").lower()
        new = _downgrade_one(current, floor)
        if new == current:
            if not self._floor_warned:
                logger.warning(
                    "Secondary role=%s took %.1fs (>%.0fs) but reasoning_effort=%s is already at the configured floor (%s); cannot reduce further.",
                    role, elapsed, threshold, current, floor,
                )
                self._floor_warned = True
            return
        sec.azure_responses_reasoning_effort = new
        logger.warning(
            "Secondary role=%s took %.1fs (>%.0fs); reasoning_effort %s → %s for the rest of the process.",
            role, elapsed, threshold, current, new,
        )

    def chat(self, role, messages, *, response_format=None, temperature=0.2) -> str:
        import time

        route = _role_route(role, self.settings)
        if route == "secondary" and self.secondary is not None:
            override = _secondary_model_override(role, self.settings)
            old_model = None
            if override and hasattr(self.secondary, "settings"):
                old_model = getattr(self.secondary.settings, f"model_{role}", None)
                setattr(self.secondary.settings, f"model_{role}", override)
            t0 = time.time()
            try:
                return self.secondary.chat(
                    role, messages, response_format=response_format, temperature=temperature
                )
            finally:
                elapsed = time.time() - t0
                if old_model is not None:
                    setattr(self.secondary.settings, f"model_{role}", old_model)
                self._maybe_downgrade_effort(elapsed, role)
        return self.primary.chat(role, messages, response_format=response_format, temperature=temperature)


def _build_secondary_settings(s: Settings) -> Settings:
    """Project the secondary _2 fields onto the canonical names so that
    AzureOpenAIProvider / AzureResponsesProvider read them as if they
    were the primary configuration.
    """
    overrides = {
        "llm_provider": s.llm_provider_2,
        "openai_api_key": s.openai_api_key_2,
        "openai_base_url": s.openai_base_url_2,
        "azure_api_version": s.azure_api_version_2,
        "azure_responses_max_output_tokens": s.azure_responses_max_output_tokens_2,
        "azure_responses_reasoning_effort": s.azure_responses_reasoning_effort_2,
        "azure_responses_min_effort": s.azure_responses_min_effort_2,
    }
    return s.model_copy(update={k: v for k, v in overrides.items() if v not in (None, "")})


def get_provider(settings: Settings | None = None) -> LLMProvider:
    s = settings or get_settings()
    primary = _build_single_provider(s.llm_provider, s)
    if not s.llm_provider_2:
        return primary
    sec_settings = _build_secondary_settings(s)
    secondary = _build_single_provider(s.llm_provider_2, sec_settings)
    # Quick check: if no role is set to "secondary", skip the wrapper.
    any_secondary = any(
        (_role_route(r, s) == "secondary") for r in (
            "clinical_reasoning", "rag_synthesis", "planning", "ddi",
            "patient_explanation", "research", "vision_extraction",
        )
    )
    if not any_secondary:
        return primary
    return RoutedProvider(primary, secondary, s)


def encode_image_for_vision(image_bytes: bytes, mime: str = "image/png") -> dict:
    """Encode bytes to the OpenAI vision content-part shape."""
    b64 = base64.b64encode(image_bytes).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
