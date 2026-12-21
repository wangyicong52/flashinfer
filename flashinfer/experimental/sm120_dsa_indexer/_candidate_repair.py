# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate scoring with optional repair through the caller's selector."""

from collections.abc import Callable

import triton
import triton.language as tl
import torch

from ._api import dsa_indexer_det_topk_paged
from ...utils import is_sm120f_supported


@triton.jit
def _audit_rows(
    logits,
    scores,
    lengths,
    virtual_lens,
    fallback_lens,
    output,
    LOGITS_STRIDE: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    vlen = tl.load(virtual_lens + row)
    ids = tl.arange(0, BLOCK_K)
    if length <= K:
        tl.store(
            output + row * K + ids,
            tl.where(ids < length, ids, -1),
            ids < K,
        )
        tl.store(fallback_lens + row, 0)
    else:
        selected = tl.load(scores + row * K + ids, ids < K, other=float("inf"))
        cutoff = tl.min(selected, 0)
        cols = tl.arange(0, BLOCK_N)
        visible = (cols < N) & (cols < vlen)
        values = tl.load(
            logits + row * LOGITS_STRIDE + cols, visible, other=-float("inf")
        )
        above = tl.sum((visible & (values > cutoff)).to(tl.int32), 0)
        equal = tl.sum((visible & (values == cutoff)).to(tl.int32), 0)
        nonfinite = tl.sum(
            (visible & ((values != values) | (tl.abs(values) == float("inf")))).to(
                tl.int32
            ),
            0,
        )
        flagged = (
            (vlen < K)
            | (nonfinite > 0)
            | (above > K)
            | (above + equal < K)
            | ((above < K) & (above + equal > K))
        )
        tl.store(fallback_lens + row, tl.where(flagged, length, 0))


@triton.jit
def _fill_flagged(logits, lengths, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    length = tl.minimum(tl.load(lengths + row), WIDTH)
    start = tl.program_id(1) * BLOCK
    for offset in range(start, length, tl.num_programs(1) * BLOCK):
        cols = offset + tl.arange(0, BLOCK)
        tl.store(logits + row * WIDTH + cols, -float("inf"), cols < length)


@triton.jit
def _scatter_flagged(
    compact,
    blocks,
    virtual_lens,
    lengths,
    logits,
    COMPACT_STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    if length > 0:
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        vlen = tl.load(virtual_lens + row)
        valid = (cols < N) & (cols < vlen)
        block = tl.load(blocks + row * NUM_BLOCKS + cols // BLOCK_SIZE, valid, other=-1)
        logical_ids = block * BLOCK_SIZE + cols % BLOCK_SIZE
        valid = valid & (logical_ids >= 0) & (logical_ids < length)
        values = tl.load(compact + row * COMPACT_STRIDE + cols, valid, other=0)
        tl.store(logits + row * WIDTH + logical_ids, values, valid)


@triton.jit
def _merge_flagged(fallback, lengths, output, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(lengths + row) > 0:
        ids = tl.arange(0, BLOCK)
        values = tl.load(fallback + row * K + ids, ids < K, other=-1)
        tl.store(output + row * K + ids, values, ids < K)


def select_candidate_topk(
    compact_logits: torch.Tensor,
    sorted_blocks: torch.Tensor,
    virtual_lens: torch.Tensor,
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    block_size: int,
    stock_width: int,
    fallback_select: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
) -> torch.Tensor:
    """Preserve short prefixes; reuse scores for rows with ambiguous cutoffs."""
    rows, top_k = output.shape
    candidate_keys = min(stock_width, sorted_blocks.shape[1] * block_size)
    lengths = torch.empty(rows, dtype=torch.int32, device=output.device)
    _audit_rows[(rows,)](
        compact_logits,
        scores,
        seq_lens,
        virtual_lens,
        lengths,
        output,
        compact_logits.stride(0),
        top_k,
        candidate_keys,
        triton.next_power_of_2(top_k),
        triton.next_power_of_2(candidate_keys),
        num_warps=8,
    )
    stock_logits = torch.empty(
        (rows, stock_width), dtype=torch.float32, device=output.device
    )
    fallback = torch.empty_like(output)
    # The selector reads only the flagged prefix. Bound the grid even when
    # the captured logits buffer spans a million tokens per row.
    tiles = triton.cdiv(stock_width, 1024)
    if rows >= 8:
        tiles = min(tiles, 128)
    _fill_flagged[(rows, tiles)](stock_logits, lengths, stock_width, 1024)
    _scatter_flagged[(rows, triton.cdiv(candidate_keys, 1024))](
        compact_logits,
        sorted_blocks,
        virtual_lens,
        lengths,
        stock_logits,
        compact_logits.stride(0),
        sorted_blocks.shape[1],
        block_size,
        stock_width,
        candidate_keys,
        1024,
    )
    fallback_select(stock_logits, lengths.view(-1, 1), fallback)
    _merge_flagged[(rows,)](
        fallback, lengths, output, top_k, triton.next_power_of_2(top_k)
    )
    return lengths


def try_tk300_candidate_topk(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    output: torch.Tensor,
    fallback_select: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    q_scale: torch.Tensor | None = None,
) -> bool:
    """Try the retained single-token SM120 candidate scorer.

    The publisher must cover the full prefix on short rows. For an ambiguous
    cutoff the caller's selector ranks the compact scores scattered back to
    logical positions. False means the caller should use its normal scorer.
    """
    if q.ndim != 4 or kv_cache.ndim < 3 or block_table.ndim != 2 or output.ndim != 2:
        return False
    rows, top_k = output.shape
    page_rows = kv_cache.shape[1]
    row_bytes = 68 if q_scale is not None else 132
    num_heads = q.shape[2]
    if (
        not q.is_cuda
        or not is_sm120f_supported(q.device)
        or q.shape[:2] != (rows, 1)
        or num_heads not in (32, 64)
        or rows == 0
        or top_k not in (512, 1024, 2048)
        or (q_scale is None and (q.dtype != torch.float8_e4m3fn or q.shape[-1] != 128))
        or (
            q_scale is not None
            and (
                q.dtype not in (torch.int8, torch.uint8)
                or q.shape[-1] != 64
                or q_scale.dtype != torch.int32
                or q_scale.shape != q.shape[:-1]
            )
        )
        or weights.shape != (rows, num_heads)
        or weights.dtype != torch.float32
        or seq_lens.shape != (rows, 1)
        or seq_lens.dtype != torch.int32
        or not kv_cache.shape[0]
        or page_rows not in (32, 64, 128, 256)
        or kv_cache.dtype != torch.uint8
        or not kv_cache[0].is_contiguous()
        or kv_cache[0].numel() < page_rows * row_bytes
        or kv_cache.stride(0) < page_rows * row_bytes
        or kv_cache.stride(0) % 16
        or kv_cache.data_ptr() % 16
        or block_table.shape[0] != rows
        or block_table.dtype != torch.int32
        or block_table.stride(1) != 1
        or candidate_blocks.ndim != 2
        or candidate_blocks.shape[0] != rows
        or candidate_blocks.dtype != torch.int32
        or not 8 <= block_size <= min(page_rows, 128)
        or block_size & (block_size - 1)
        or not top_k + block_size - 1 <= candidate_blocks.shape[1] * block_size <= 16384
        or output.dtype != torch.int32
        or not output.is_contiguous()
        or any(
            tensor is not None and tensor.device != q.device
            for tensor in (
                q_scale,
                kv_cache,
                weights,
                seq_lens,
                block_table,
                candidate_blocks,
                output,
            )
        )
    ):
        return False
    stock_width = block_table.shape[1] * page_rows
    if stock_width < top_k or stock_width > 1 << 20:
        return False
    compact_width = min(stock_width, candidate_blocks.shape[1] * block_size)
    compact = torch.empty(
        (rows, triton.cdiv(compact_width, 4) * 4),
        dtype=torch.float32,
        device=q.device,
    )
    sorted_blocks = torch.empty_like(
        candidate_blocks, memory_format=torch.contiguous_format
    )
    virtual_lens = torch.empty(rows, dtype=torch.int32, device=q.device)
    _, scores = dsa_indexer_det_topk_paged(
        q,
        kv_cache,
        weights,
        seq_lens,
        block_table,
        top_k=top_k,
        max_context_len=stock_width,
        page_rows=kv_cache.shape[1],
        indices=output,
        return_scores=True,
        enable_pdl=False,
        candidate_blocks=candidate_blocks,
        candidate_block_size=block_size,
        candidate_scratch=(compact, sorted_blocks, virtual_lens),
        q_scale=q_scale,
    )
    assert scores is not None
    select_candidate_topk(
        compact,
        sorted_blocks,
        virtual_lens,
        scores,
        seq_lens,
        output,
        block_size,
        stock_width,
        fallback_select,
    )
    return True
