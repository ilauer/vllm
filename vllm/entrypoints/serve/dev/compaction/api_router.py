# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dev endpoint for prefix-cache-backed prompt compaction.

Rolling compaction replaces a long conversation middle with a summary. With
contiguous per-slot KV (e.g. llama.cpp) this can be done by editing KV cells
in place. Paged prefix-cached KV cannot: blocks are content-addressed by a
chained hash over their tokens *and* their position in the request, so a
summary that never appeared at the start of a request has no cached blocks.

This endpoint implements the two-request warm-then-hit protocol instead:

1. Warm: prefill the summary as a standalone request (``max_warm_tokens``
   generated tokens, output discarded). On completion its full blocks are
   inserted into the prefix cache under the hash chain of the summary tokens
   starting at position 0.
2. Hit: the caller resubmits ``compacted_prompt_token_ids``
   (summary + kept tail). The prefix-cache lookup hits the warmed summary
   blocks, so only the tail is prefilled.

The endpoint returns the compacted token IDs for the caller to resubmit; it
never mutates or frees blocks belonging to live requests, so it is safe to
call while other requests are running.

Limitations (see docs/design/prefix_cache_compaction.md):

* Plain text only. Block hashes fold in extra keys (multimodal data, LoRA,
  cache salt, prompt embeds); a warmed plain-text chain only matches a
  resubmission with the same empty extra keys.
* Prefix caching must be enabled (the V1 default).
* The summary is tokenized with ``add_special_tokens=False``; callers that
  need special tokens around the summary should pass them inside
  ``tail_token_ids``-style pre-tokenized input instead (not supported here).
"""

import uuid
from http import HTTPStatus

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams

logger = init_logger(__name__)

router = APIRouter()


def engine_client(request: Request):
    return request.app.state.engine_client


def serving_tokenization(request: Request):
    return request.app.state.serving_tokenization


class CompactPrefixRequest(BaseModel):
    summary: str = Field(
        ...,
        description=(
            "Text that replaces the compacted conversation middle. "
            "Tokenized without special tokens."
        ),
    )
    tail_token_ids: list[int] = Field(
        ...,
        description=(
            "Token IDs of the kept conversation tail (everything after the "
            "compacted middle), e.g. the most recent turns."
        ),
    )
    max_warm_tokens: int = Field(
        1,
        ge=1,
        description=(
            "Number of tokens to generate for the warm prefill request. "
            "The output is discarded; only the prefill matters."
        ),
    )


class CompactPrefixResponse(BaseModel):
    compacted_prompt_token_ids: list[int] = Field(
        ...,
        description=(
            "Submit this as a new completion request (pass it as the "
            "`prompt` token-ID list). The summary prefix should hit the "
            "warmed prefix-cache blocks."
        ),
    )
    n_summary_tokens: int
    n_tail_tokens: int
    warm_request_id: str
    warm_finished: bool = Field(
        ...,
        description=(
            "True once the warm request finished, i.e. its full blocks are "
            "in the prefix cache and the resubmission will hit them."
        ),
    )


@router.post("/compact_prefix")
async def compact_prefix(raw_request: Request, body: CompactPrefixRequest):
    """Warm the prefix cache with a compaction summary.

    Returns the compacted prompt (summary + kept tail) for the caller to
    resubmit; the resubmission reuses the warmed summary blocks and only
    prefills the tail.

    Example:
        POST /compact_prefix
        {"summary": "...", "tail_token_ids": [1, 2, 3]}
    """
    if not body.summary:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="`summary` must be a non-empty string",
        )

    tokenizer = serving_tokenization(raw_request).renderer.get_tokenizer()
    summary_ids = tokenizer.encode(body.summary, add_special_tokens=False)
    if not summary_ids:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="`summary` tokenized to zero tokens",
        )

    warm_request_id = f"kv-compact-warm-{uuid.uuid4().hex}"
    params = SamplingParams(max_tokens=body.max_warm_tokens)

    logger.info(
        "Warming prefix cache with %d summary tokens (request %s)",
        len(summary_ids),
        warm_request_id,
    )
    last = None
    try:
        async for out in engine_client(raw_request).generate(
            {"prompt_token_ids": summary_ids}, params, warm_request_id
        ):
            # Drain until finished; the final output carries finished=True.
            last = out
    except Exception as e:
        logger.exception("Warm prefill for compaction failed")
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
            detail=f"warm prefill failed: {e}",
        ) from e

    warm_finished = bool(getattr(last, "finished", False))
    return JSONResponse(
        content=CompactPrefixResponse(
            compacted_prompt_token_ids=summary_ids + body.tail_token_ids,
            n_summary_tokens=len(summary_ids),
            n_tail_tokens=len(body.tail_token_ids),
            warm_request_id=warm_request_id,
            warm_finished=warm_finished,
        ).model_dump()
    )


def attach_router(app: FastAPI):
    app.include_router(router)