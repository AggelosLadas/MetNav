"""Patched Marker Gemini service with broader transient-error retries.

Marker's upstream ``BaseGeminiService.__call__`` (marker/services/gemini.py)
only retries on HTTP ``[429, 443, 503]``. Real Gemini outages also surface
as ``500``, ``502``, ``504`` and occasionally ``408``, and giving up on
those leaves table-correction unfinished on a single transient blip.

This module subclasses ``GoogleGeminiService`` and re-implements ``__call__``
with the same control flow as upstream, but with an extended retry set.
Pass the fully-qualified class name as ``llm_service`` when constructing
``PdfConverter`` (see ``study_rag._get_marker_converter``).

The body of ``__call__`` is a near-verbatim copy of the upstream method —
keep an eye on it when bumping marker-pdf, in case upstream evolves.
"""

from __future__ import annotations

import json
import time
import traceback
from typing import List

import PIL
from google.genai.errors import APIError
from pydantic import BaseModel

from marker.logger import get_logger
from marker.schema.blocks import Block
from marker.services.gemini import GoogleGeminiService

logger = get_logger()

# Codes worth retrying. Upstream uses {429, 443, 503}; we add the common
# transient server-side errors (500, 502, 504) and request-timeout (408).
_RETRY_CODES: frozenset[int] = frozenset({408, 429, 443, 500, 502, 503, 504})


class RetryingGoogleGeminiService(GoogleGeminiService):
    """GoogleGeminiService that retries on a broader set of transient errors."""

    def __call__(
        self,
        prompt: str,
        image: "PIL.Image.Image | List[PIL.Image.Image] | None",
        block: Block | None,
        response_schema: type[BaseModel],
        max_retries: int | None = None,
        timeout: int | None = None,
    ):
        if max_retries is None:
            max_retries = self.max_retries
        if timeout is None:
            timeout = self.timeout

        client = self.get_google_client(timeout=timeout)
        image_parts = self.format_image_for_llm(image)

        from google.genai import types  # local import — matches upstream

        total_tries = max_retries + 1
        temperature = 0
        for tries in range(1, total_tries + 1):
            config: dict = {
                "temperature": temperature,
                "response_schema": response_schema,
                "response_mime_type": "application/json",
            }
            if self.max_output_tokens:
                config["max_output_tokens"] = self.max_output_tokens
            if self.thinking_budget is not None:
                config["thinking_config"] = types.ThinkingConfig(
                    thinking_budget=self.thinking_budget
                )

            try:
                responses = client.models.generate_content(
                    model=self.gemini_model_name,
                    contents=image_parts + [prompt],
                    config=config,
                )
                output = responses.candidates[0].content.parts[0].text
                total_tokens = responses.usage_metadata.total_token_count
                if block:
                    block.update_metadata(
                        llm_tokens_used=total_tokens, llm_request_count=1
                    )
                return json.loads(output)
            except APIError as e:
                if e.code in _RETRY_CODES:
                    if tries == total_tries:
                        logger.error(
                            f"APIError: {e}. Max retries reached. Giving up. "
                            f"(Attempt {tries}/{total_tries})",
                        )
                        break
                    wait_time = tries * self.retry_wait_time
                    logger.warning(
                        f"APIError: {e}. Retrying in {wait_time}s. "
                        f"(Attempt {tries}/{total_tries})",
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"APIError (non-retryable): {e}")
                    break
            except json.JSONDecodeError as e:
                temperature = 0.2
                if tries == total_tries:
                    logger.error(
                        f"JSONDecodeError: {e}. Max retries reached. Giving up. "
                        f"(Attempt {tries}/{total_tries})",
                    )
                    break
                logger.warning(
                    f"JSONDecodeError: {e}. Retrying. (Attempt {tries}/{total_tries})",
                )
            except Exception as e:
                logger.error(f"Exception: {e}")
                traceback.print_exc()
                break

        return {}
