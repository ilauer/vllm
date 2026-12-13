# Prefix-cache-backed prompt compaction (dev endpoint)

Status: experimental (dev-mode only)

## Problem

Long-lived chat agents grow their prompt monotonically. Rolling compaction
replaces an old conversation middle with a summary so the next request is
shorter. Engines with contiguous per-slot KV (e.g. llama.cpp's
`/kv/edit`) can do this by rewriting KV cells in place. vLLM's paged,
content-addressed KV cannot:

* A block's identity is a chained hash over its tokens, its position, and
  per-request "extra keys" (multimodal data, LoRA adapters, cache salt,
  prompt embeds). Blocks are only reusable as a *contiguous prefix* whose
  hash chain matches exactly.
* A summary that never appeared at the start of a previous request has no
  cached blocks, and re-hashing existing blocks under a new chain would be
  unsound: their KV values were computed against the old context and old
  positions.

## Protocol: warm, then hit

Compaction is therefore a two-request protocol exposed by the dev endpoint
`POST /compact_prefix` (enabled with `VLLM_SERVER_DEV_MODE=1`):

1. **Warm.** The endpoint submits an internal completion request whose prompt
   is the summary text (tokenized with `add_special_tokens=False`) and whose
   output is discarded (`max_warm_tokens`, default 1). When the request
   finishes, its full blocks are inserted into the prefix cache under the
   hash chain of the summary tokens starting at position 0.
2. **Hit.** The endpoint returns `compacted_prompt_token_ids` = summary +
   kept tail. The caller resubmits it as a normal completion request. The
   prefix-cache lookup matches the warmed summary blocks, so only the tail
   is prefilled.

The endpoint never mutates or frees blocks belonging to live requests; it is
safe to call while other requests are running. Failures are returned as
errors, and clients should fall back to a plain resubmission of the compacted
prompt (a cache miss, but still correct).

### Why the chains match

For plain-text requests (no multimodal inputs, no LoRA, no cache salt, no
prompt embeds), `extra_keys` is empty for every block, so the hash chain is
fully determined by token IDs and positions. The warmed request computes the
summary at positions `0..n_summary`, exactly where it sits in the compacted
request, so the chains agree prefix-for-prefix and the lookup hits. Only
full blocks are cached; the partial block straddling the summary/tail
boundary is recomputed on resubmission, which is correct and cheap.

## Scope and limitations

* **Plain text only.** Any extra key on either side (images, LoRA,
  `cache_salt`, prompt embeds) changes the hash chain and silently downgrades
  the resubmission to a full prefill. Callers that need those features should
  not use this endpoint.
* **Prefix caching must be enabled** (the V1 default). With caching off the
  warm request still runs but nothing is cached.
* **The summary must span at least one full block.** Only full blocks are
  cached; a summary shorter than the block size (or the partial block
  straddling the summary/tail boundary) is recomputed on resubmission.
* **No special tokens.** The summary is tokenized without special tokens;
  templates that require role markers around the summary must be handled by
  the caller passing pre-tokenized input (not supported by the endpoint yet).
* **Dev-mode only.** The endpoint is registered by
  `register_vllm_dev_api_routers` alongside `/reset_prefix_cache` and friends,
  behind the same `VLLM_SERVER_DEV_MODE` gate.

## Relationship to in-place KV editing

An in-place variant (rewriting block hashes of cached blocks under a new
chain, cf. `BlockPool.move_block_hashes`) is only sound when the blocks' KV
values were computed at the same positions and over the same preceding
context as under the new chain. For rolling compaction the summary is new
content at new positions, so a fresh prefill (the warm request) is required
anyway; re-keying adds no reuse on top of the warm-then-hit protocol. The
warm-then-hit protocol is deliberately kept entirely in the HTTP layer, with
no changes to the scheduler, block pool, or engine core.

## Example

```bash
# 1. Warm + get compacted ids
curl -s localhost:8000/compact_prefix -H 'content-type: application/json' \
  -d '{"summary": "The user asked about X. Key facts: ...", "tail_token_ids": [7342, 1915, ...]}'

# 2. Resubmit the compacted prompt (hits warmed blocks; a list of token
#    IDs is accepted as the completions `prompt`).
curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"model": "...", "prompt": [<summary ids + tail>], "max_tokens": 64}'
```