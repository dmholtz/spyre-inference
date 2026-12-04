# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MRV2: host implementations of upstream's suffix-decoding Triton kernels
(vllm/v1/worker/gpu/spec_decode/suffix/speculator.py), bound over the launch
sites by kernels.py so the V2 suffix speculator runs with host kernels like
every other MRV2 launch site.

Each function takes the launch grid and then the Triton kernel's own arguments
by name, as kernels.py's HostKernel passes them, and computes the whole batch
at once with torch ops on the host tensors the speculator already holds. The
per-program loops of the Triton originals collapse into batched tensor math
with the same semantics and tie-breaks: longer matches win, then later
positions; duplicate candidates and match lengths keep their first slot; vote
ties go to the newest candidate; chains compare by exact integer fraction,
ties by longer match. The hash folds int64 tokens with a signed multiplier and
relies on two's-complement wraparound, which torch's int64 arithmetic gives on
every supported platform (Triton's int64 multiply is modular as well).
"""

import torch


def _bucket(hv: torch.Tensor, num_buckets: int) -> torch.Tensor:
    return ((hv >> 29) ^ hv) & (num_buckets - 1)


def _suffix_local_scan_kernel(
    grid,
    token_ids_ptr,
    token_ids_stride,
    idx_mapping_ptr,
    total_len_ptr,
    num_sampled_ptr,
    scratch_ptr,
    scratch_stride,
    Lp1,
    MAX_DEPTH,
    BLOCK,
):
    """Per batch row: the best (match_len, end_pos) packed into int64, per block.

    The whole (batch, position) space is scanned at once; the kernel's block
    axis only parallelizes it. Rows that sampled nothing score zero everywhere,
    and blocks past a row's length stay zero, as the kernel stores explicitly.
    """
    num_reqs, num_blocks = grid
    out = torch.zeros(num_reqs, num_blocks, dtype=torch.int64, device=token_ids_ptr.device)
    if num_reqs == 0:
        _store_scan(scratch_ptr, scratch_stride, out)
        return

    req = idx_mapping_ptr[:num_reqs].to(torch.int64)
    seq_len = total_len_ptr.to(torch.int64)[req]
    sampled = num_sampled_ptr[:num_reqs] > 0
    rows = token_ids_ptr[req].to(torch.int64)
    sel = sampled.nonzero(as_tuple=True)[0]
    if sel.numel() == 0:
        _store_scan(scratch_ptr, scratch_stride, out)
        return

    seq_s = seq_len[sel]
    rows_s = rows[sel]
    width = rows_s.shape[1]
    max_len = min(int(seq_s.max()), num_blocks * BLOCK)
    if max_len < 1:
        _store_scan(scratch_ptr, scratch_stride, out)
        return

    pos = torch.arange(max_len, device=rows_s.device)
    active = (pos >= 1) & (pos < seq_s[:, None])
    match = torch.zeros(len(sel), max_len, dtype=torch.int32, device=rows_s.device)
    for t in range(MAX_DEPTH):
        tail_pos = seq_s - 1 - t
        tail_ok = tail_pos >= 0
        tail = torch.where(
            tail_ok,
            rows_s.gather(1, tail_pos.clamp(min=0).unsqueeze(1)).squeeze(1),
            torch.full_like(tail_pos, -2),
        )
        src_pos = (pos - 1 - t).unsqueeze(0).expand(len(sel), -1)
        ok = active & (src_pos >= 0) & tail_ok.unsqueeze(1)
        src = torch.where(ok, rows_s.gather(1, src_pos.clamp(min=0, max=width - 1)), -1)
        active = ok & (src == tail.unsqueeze(1))
        match += active.to(torch.int32)

    score = torch.where(match > 0, match.to(torch.int64) * Lp1 + pos.unsqueeze(0), 0)
    padded = -max_len % BLOCK
    if padded:
        score = torch.nn.functional.pad(score, (0, padded))
    blocks_used = score.shape[1] // BLOCK
    out[sel, :blocks_used] = score.view(len(sel), blocks_used, BLOCK).amax(dim=2)
    _store_scan(scratch_ptr, scratch_stride, out)


def _store_scan(scratch, scratch_stride, out):
    num_reqs, num_blocks = out.shape
    b = torch.arange(num_reqs, device=out.device).unsqueeze(1)
    blk = torch.arange(num_blocks, device=out.device)
    flat_index = (b * scratch_stride + blk).view(-1)
    scratch.reshape(-1)[flat_index] = out.reshape(-1)


def _corpus_draft(
    rows,
    seq_len,
    table_ptr,
    corpus_ptr,
    corpus_len,
    HASH_MUL,
    NUM_BUCKETS,
    SLOTS,
    MAX_DEPTH,
    DEPTH_PO2,
    K,
    K_PO2,
):
    """(match_len [B], draft [B, K_PO2], num_tokens [B]) from the corpus."""
    batch = rows.shape[0]
    device = rows.device
    c_iota = torch.arange(2 * SLOTS, device=device)
    d_iota = torch.arange(DEPTH_PO2, device=device)
    k_iota = torch.arange(K_PO2, device=device)
    width = rows.shape[1]
    corpus = corpus_ptr

    tail_pos = seq_len.unsqueeze(1) - 1 - d_iota
    tail_ok = (d_iota < MAX_DEPTH) & (tail_pos >= 0)
    tail = torch.where(
        tail_ok,
        rows.gather(1, tail_pos.clamp(min=0, max=width - 1)),
        torch.full_like(tail_pos, -2),
    )

    # Hash the trailing tokens newest-first, as ingestion does.
    hv = torch.zeros(batch, dtype=torch.int64, device=device)
    for d in range(4):
        p = seq_len - 1 - d
        tok = torch.where(
            p >= 0,
            rows.gather(1, p.clamp(min=0, max=width - 1).unsqueeze(1)).squeeze(1),
            0,
        )
        hv = (hv ^ tok) * HASH_MUL
        if d == 1:
            bucket2 = _bucket(hv, NUM_BUCKETS)
    bucket4 = _bucket(hv, NUM_BUCKETS)

    is4 = c_iota < SLOTS
    key_len = torch.where(is4, 4, 2)
    slot = torch.where(
        is4[None, :],
        bucket4.unsqueeze(1) * SLOTS + c_iota,
        (NUM_BUCKETS + bucket2.unsqueeze(1)) * SLOTS + c_iota - SLOTS,
    )
    vals = table_ptr.reshape(-1)[slot]
    cpos = vals & 0xFFFFFFFF

    src_pos = cpos.unsqueeze(2) - 1 - d_iota
    src_ok = (vals.unsqueeze(2) >= 0) & (src_pos >= 0) & (d_iota < MAX_DEPTH)[None, None, :]
    src_ok = src_ok & (src_pos < corpus_len)
    src = torch.where(src_ok, corpus[src_pos.clamp(0, max(corpus_len - 1, 0))], -1)
    miss = (src != tail.unsqueeze(1)).to(torch.int32)
    c_len = (miss.cumsum(dim=2) == 0).sum(dim=2)
    nxt = torch.where(
        (vals >= 0) & (cpos < corpus_len),
        corpus[cpos.clamp(0, max(corpus_len - 1, 0))],
        torch.full_like(cpos, -1),
    )
    ok = (
        (vals >= 0)
        & (nxt >= 0)
        & (c_len >= key_len[None, :])
        & (seq_len.unsqueeze(1) >= key_len[None, :])
    )
    # Both buckets often hold the same position; count it once (first slot wins).
    dup = (
        (cpos.unsqueeze(2) == cpos.unsqueeze(1)) & ok.unsqueeze(2) & (c_iota.unsqueeze(1) < c_iota)
    )
    ok = ok & ~dup.any(dim=1)

    # Continuations, cut at the first document separator.
    cont_pos = cpos.unsqueeze(2) + k_iota
    cont_ok = ok.unsqueeze(2) & (k_iota < K)[None, None, :] & (cont_pos < corpus_len)
    cont = torch.where(cont_ok, corpus[cont_pos.clamp(0, max(corpus_len - 1, 0))], -1)
    cont = torch.where((cont < 0).cumsum(dim=2) == 0, cont, -1)

    # Candidates sharing a match length draft identical chains; score each
    # distinct length once (its first slot).
    same_len = (
        (c_len.unsqueeze(2) == c_len.unsqueeze(1))
        & ok.unsqueeze(2)
        & (c_iota.unsqueeze(1) < c_iota)
    )
    first = ok & ~same_len.any(dim=1)

    # A token's probability is its vote count over the candidates still alive,
    # so a chain's score telescopes to (sum of its vote counts) / (candidates at
    # the start). Compared as exact integer fractions; ties go to longer matches.
    best_num = torch.full((batch,), -1, dtype=torch.int64, device=device)
    best_den = torch.ones(batch, dtype=torch.int64, device=device)
    best_len = torch.zeros(batch, dtype=torch.int64, device=device)
    best_n = torch.zeros(batch, dtype=torch.int64, device=device)
    best_chain = torch.zeros(batch, K_PO2, dtype=torch.int64, device=device)
    for i in range(2 * SLOTS):
        is_first = first[:, i]
        if not bool(is_first.any()):
            continue
        lengths = c_len[:, i]
        alive = ok & (c_len >= lengths.unsqueeze(1))
        den = alive.sum(dim=1).clamp(min=1)
        go = lengths > 0
        num = torch.zeros(batch, dtype=torch.int64, device=device)
        n_emit = torch.zeros(batch, dtype=torch.int64, device=device)
        chain = torch.zeros(batch, K_PO2, dtype=torch.int64, device=device)
        for d in range(K):
            col = cont[:, :, d]
            has = alive & (col >= 0)
            cnt = ((col.unsqueeze(2) == col.unsqueeze(1)) & has.unsqueeze(1)).sum(dim=2)
            cnt = torch.where(has, cnt, 0)
            cmax = cnt.amax(dim=1)
            # Most frequent next token; ties go to the newest candidate.
            newest = torch.where(has & (cnt == cmax.unsqueeze(1)), vals, -1).amax(dim=1)
            next_tok = torch.where(has & (vals == newest.unsqueeze(1)), col, 0).sum(dim=1)
            go = go & (cmax > 0)
            num = torch.where(go, num + cmax, num)
            chain[:, d] = torch.where(go, next_tok, chain[:, d])
            n_emit += go.to(torch.int64)
            alive = alive & has & (col == next_tok.unsqueeze(1))
        lhs = num * best_den
        rhs = best_num * den
        take = is_first & ((lhs > rhs) | ((lhs == rhs) & (best_len < lengths)))
        best_num = torch.where(take, num, best_num)
        best_den = torch.where(take, den, best_den)
        best_len = torch.where(take, lengths, best_len)
        best_n = torch.where(take, n_emit, best_n)
        best_chain = torch.where(take.unsqueeze(1), chain, best_chain)
    return best_len, best_chain, best_n


def _suffix_finalize_kernel(
    grid,
    token_ids_ptr,
    token_ids_stride,
    idx_mapping_ptr,
    total_len_ptr,
    num_sampled_ptr,
    last_sampled_ptr,
    scratch_ptr,
    scratch_stride,
    num_blocks,
    Lp1,
    corpus_ptr,
    corpus_len,
    table_ptr,
    drafts_ptr,
    num_valid_ptr,
    stats_ptr,
    last_bucket_ptr,
    last_valid_ptr,
    conf_ptr,
    HAS_CORPUS,
    ADAPTIVE,
    HASH_MUL,
    NUM_BUCKETS,
    SLOTS,
    MAX_DEPTH,
    DEPTH_PO2,
    K,
    K_PO2,
    NB_PO2,
):
    if ADAPTIVE:
        raise NotImplementedError(
            "adaptive verification has no Spyre host implementation; the platform "
            "rejects enable_adaptive_verification."
        )
    (num_reqs,) = grid
    device = token_ids_ptr.device
    b = torch.arange(num_reqs, device=device)
    req = idx_mapping_ptr[:num_reqs].to(torch.int64)
    seq_len = total_len_ptr.to(torch.int64)[req]
    sampled = num_sampled_ptr[:num_reqs] > 0
    last_tok = last_sampled_ptr.reshape(-1)[req].to(torch.int64)
    rows = token_ids_ptr[req].to(torch.int64)
    width = rows.shape[1]

    # Best match in the request's own history.
    blk = torch.arange(num_blocks, device=device)
    l_score = scratch_ptr.reshape(-1)[b.unsqueeze(1) * scratch_stride + blk].amax(dim=1)
    l_len = l_score // Lp1
    l_pos = l_score - l_len * Lp1

    k_iota = torch.arange(K_PO2, device=device)
    k_mask = k_iota < K
    idx = l_pos.unsqueeze(1) + k_iota
    draft_ok = k_mask & (idx < seq_len.unsqueeze(1)) & (l_len > 0).unsqueeze(1)
    draft = torch.where(draft_ok, rows.gather(1, idx.clamp(0, max(width - 1, 0))), 0)

    if HAS_CORPUS:
        g_len, g_draft, g_n = _corpus_draft(
            rows,
            seq_len,
            table_ptr,
            corpus_ptr,
            corpus_len,
            HASH_MUL,
            NUM_BUCKETS,
            SLOTS,
            MAX_DEPTH,
            DEPTH_PO2,
            K,
            K_PO2,
        )
        # The longer match wins; ties go to the request's own history.
        use_corpus = g_len > l_len
        draft = torch.where(use_corpus.unsqueeze(1), g_draft, draft)
        draft_ok = torch.where(use_corpus.unsqueeze(1), k_iota < g_n.unsqueeze(1), draft_ok)

    draft_ok = draft_ok & sampled.unsqueeze(1)
    num_valid = draft_ok.sum(dim=1, dtype=torch.int32)
    # Invalid slots fall back to the last sampled token; they are verified as
    # ordinary (rejectable) drafts, so the fill value only affects efficiency.
    out = torch.where(draft_ok, draft, last_tok.unsqueeze(1))
    drafts_ptr[:num_reqs, :K] = out[:, :K]
    num_valid_ptr[:num_reqs] = num_valid


def _suffix_ingest_kernel(
    grid,
    token_ids_ptr,
    token_ids_stride,
    docs_ptr,
    num_docs,
    total_len_ptr,
    corpus_ptr,
    corpus_len,
    head_ptr,
    doc_seq_ptr,
    head_out_ptr,
    doc_seq_out_ptr,
    table_ptr,
    HASH_MUL,
    NUM_BUCKETS,
    SLOTS,
    BLOCK,
):
    """Append finished responses to the corpus ring and index them.

    The Triton original places every document from every program by replaying
    the batch; sequentially the placement is one pass, where a later document
    simply overwrites an earlier one it covers. Index entries are written for
    overwritten positions too: they go stale and verification rejects them.
    """
    cap = int(corpus_len)
    if num_docs == 0 or cap == 0:
        return
    head = int(head_ptr[0])
    seq_start = int(doc_seq_ptr[0])
    table_flat = table_ptr.reshape(-1)
    device = corpus_ptr.device

    for f in range(num_docs):
        # docs is a flat [2 * num_docs] tensor of (slot, start) pairs, as the
        # kernel reads it.
        req = int(docs_ptr[2 * f])
        end = int(total_len_ptr[req])
        # Keep the newest cap - 1 tokens of an over-long response.
        start = max(int(docs_ptr[2 * f + 1]), end - (cap - 1))
        n = max(end - start, 0)
        if head + n + 1 > cap:
            head = 0
        doc_seq = seq_start + f

        corpus_ptr[head + n] = -1
        if n:
            row = token_ids_ptr[req].to(torch.int64)
            corpus_ptr[head : head + n] = row[start:end].to(torch.int32)

            j = torch.arange(n, device=device)
            val = (doc_seq << 32) | (head + j)
            slot = doc_seq % SLOTS
            hv = torch.zeros(n, dtype=torch.int64, device=device)
            for d in range(4):
                p = start + j - 1 - d
                tok = torch.where(p >= 0, row[p.clamp(min=0)], 0)
                hv = (hv ^ tok) * HASH_MUL
                if d == 1:
                    index = (NUM_BUCKETS + _bucket(hv, NUM_BUCKETS)) * SLOTS + slot
                    mask = j >= 2
                    table_flat.scatter_reduce_(
                        0, index[mask], val[mask], reduce="amax", include_self=True
                    )
                if d == 3:
                    index = _bucket(hv, NUM_BUCKETS) * SLOTS + slot
                    mask = j >= 4
                    table_flat.scatter_reduce_(
                        0, index[mask], val[mask], reduce="amax", include_self=True
                    )
        head += n + 1

    head_out_ptr[0] = head
    doc_seq_out_ptr[0] = seq_start + num_docs
