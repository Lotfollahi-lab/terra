"""
Dropping genes from tokenized rows: inference restricted to a model's
training genes (`terra.tokenizers.training_genes`), or any other decision
which genes of a row to keep, which may differ from row to row.

The rule: in each STORED segment of a row, the entries whose token is a
dropped gene are removed and the other entries (genes and padding) keep their
order; the segment is padded at its end. The cell dataset then reads the row
as before (the first `seq_len_cell` entries of each segment it reads):

- compact rows (`terra.datasets.compact`) store up to a segment length of
  entries per segment, e.g. 512 of the 16 x 512 corpus read as 10 x 256: the
  segment is refilled from its stored genes (`drop_tokens_compact`, before
  the row is expanded);
- padded rows are compacted per window of the stride the cell dataset reads
  them with (`drop_tokens_padded`, before the layout cut): rows whose stored
  segments are longer than the read window are refilled like compact rows,
  rows stored at the read window (e.g. the legacy 11 x 256 corpus) lose the
  genes without refill.

For the corpus settings (sparse ranking path, stable rank ties with a
per-gene tie-break, shifted-log values: each gene's rank key and value depend
on the gene alone) this gives the model input of a tokenization with the
kept genes only, except in read segments whose stored segment was full and
kept fewer entries than the model reads: their input is a prefix of it (the
same genes, order and values, missing the kept genes the cell ranks beyond
the stored segment). `scan_dataset` counts these segments ('short'); a
neighbour segment among them that keeps no gene at all is skipped as an
empty neighbour, so the later neighbours of the row move up.

Other settings: without `stable_rank_ties` (numpy's unstable sort, e.g. the
released models), the stored order of tied genes is kept, which a new
tokenization may order differently; on the dense ranking path, padding
between genes stays where it is; without `pad_empty_neighbors`, a neighbour
left without genes keeps its (empty) segment, which a new tokenization
would drop, lengthening the other segments.

The decision: `drop` is a numpy bool lookup table over the token ids (`True`
for a dropped gene; padding, id 0, is never dropped). It is a decision over
genes, so a row loses the same genes in every segment (the cell and its
neighbours). It can be the same for every row (a model's training genes,
`TrainingGenes.untrained_token_lut`) or made for each row, e.g. from the
row's stored genes (`token_lut` builds one from token ids): the functions
take it per call, and the cell datasets take a function of the row that
returns it (`CellBaseDataset(drop_gene_tokens=...)`). `drop_entries_compact`
and `drop_entries_padded` take the decision per stored entry instead (a bool
mask aligned with the row's `gene_tokens`).
"""

from __future__ import annotations

import numpy as np


def _check_range(tokens: np.ndarray, drop: np.ndarray) -> None:
    if tokens.size and int(tokens.max()) >= drop.size:
        raise ValueError(
            f'Token id {int(tokens.max())} is outside the gene lookup table '
            f'({drop.size} ids): the dataset was tokenized with another token '
            'dictionary than the model.')


def token_lut(tokens, size: int) -> np.ndarray:
    """
    Lookup table over the token ids 0..size-1 that is `True` at `tokens` (an
    iterable of token ids), e.g. a row's genes to drop. Padding (0) stays
    `False`.
    """
    lut = np.zeros(int(size), dtype=bool)
    tokens = np.asarray(list(tokens) if not isinstance(tokens, np.ndarray)
                        else tokens, dtype=np.int64).ravel()
    if tokens.size:
        if int(tokens.min()) < 0 or int(tokens.max()) >= lut.size:
            raise ValueError(f'Token ids outside 0..{lut.size - 1}.')
        lut[tokens] = True
    lut[0] = False
    return lut


def _entry_mask(tokens: np.ndarray, dropped) -> np.ndarray:
    dropped = np.asarray(dropped, dtype=bool)
    if dropped.shape != tokens.shape:
        raise ValueError(
            f'The mask of dropped entries has shape {dropped.shape}, the '
            f'row has {tokens.shape} gene_tokens entries.')
    # Padding is never dropped
    return dropped & (tokens != 0)


def drop_tokens_compact(item: dict, drop: np.ndarray) -> dict:
    """
    Remove the dropped genes from the stored entries of a compact row (in
    place), before `expand_compact_item` rebuilds the padded row.

    Parameters
    ----------
    item:
        A compact row ('gene_tokens', 'gene_expr', 'segment_lengths', ...;
        numpy arrays or tensors).
    drop:
        Lookup table over the token ids (the decision for this row).

    Returns
    ----------
    item:
        The row, with the kept entries and the new segment lengths (numpy
        arrays) if an entry was dropped.
    """
    tokens = np.asarray(item['gene_tokens'])
    if tokens.size == 0:
        return item
    _check_range(tokens, drop)
    return drop_entries_compact(item, drop[tokens])


def drop_entries_compact(item: dict, dropped) -> dict:
    """
    `drop_tokens_compact` with the decision per stored entry: `dropped` is a
    bool mask aligned with the row's stored `gene_tokens` (padding entries
    are kept whatever it says).
    """
    tokens = np.asarray(item['gene_tokens'])
    if tokens.size == 0:
        return item
    keep = ~_entry_mask(tokens, dropped)
    if keep.all():
        return item
    seg_lens = np.asarray(item['segment_lengths'], dtype=np.int64)
    if int(seg_lens.sum()) != tokens.size:
        raise ValueError(
            f'Compact row with {tokens.size} gene_tokens entries, but its '
            f'segment lengths {seg_lens.tolist()} give {int(seg_lens.sum())}.')
    seg_of = np.repeat(np.arange(len(seg_lens)), seg_lens)
    item['segment_lengths'] = np.bincount(seg_of[keep],
                                          minlength=len(seg_lens))
    item['gene_tokens'] = tokens[keep]
    if 'gene_expr' in item:
        item['gene_expr'] = np.asarray(item['gene_expr'])[keep]
    return item


def _windows(n: int, window) -> list[tuple[int, int]]:
    """(start, end) of the windows of a row of `n` entries."""
    if isinstance(window, (int, np.integer)):
        window = int(window)
        if window <= 0 or n % window != 0:
            raise ValueError(
                f'stored gene_tokens length {n} is not a multiple of '
                f'tokenized_seq_len_cell {window}; set tokenized_seq_len_cell '
                "to the dataset's per-segment token count.")
        return [(start, start + window) for start in range(0, n, window)]
    bounds = [int(b) for b in window]
    if bounds[-1] > n or any(b > a for a, b in zip(bounds[1:], bounds)):
        raise ValueError(f'Segment bounds {bounds} do not fit a row of {n} '
                         'entries.')
    return list(zip(bounds[:-1], bounds[1:]))


def drop_tokens_padded(item: dict, drop: np.ndarray, window) -> dict:
    """
    Remove the dropped genes from each window of a padded row (in place): the
    other entries of the window keep their order and the window is padded at
    its end.

    Parameters
    ----------
    item:
        A padded row (torch tensors, as the torch format returns them).
    drop:
        Lookup table over the token ids (the decision for this row).
    window:
        The stored segment length the cell dataset reads the row with (its
        stride, an int dividing the row length), or the bounds of the
        segments, e.g. ``[0, seq_len_cell, seq_len_cell +
        seq_len_neighborhood]`` (entries after the last bound are kept as
        they are).

    Returns
    ----------
    item:
        The row. Per-entry columns ('gene_tokens', 'gene_expr' and, in rows
        of earlier formats, 'seg_tokens' and per-entry coordinates) are
        reordered; dropped positions are 0.
    """
    import torch
    tokens = item['gene_tokens']
    t = (tokens.numpy() if isinstance(tokens, torch.Tensor)
         else np.asarray(tokens))
    if len(t) == 0:
        return item
    _check_range(t, drop)
    return drop_entries_padded(item, drop[t], window)


def drop_entries_padded(item: dict, dropped, window) -> dict:
    """
    `drop_tokens_padded` with the decision per entry: `dropped` is a bool
    mask aligned with the row's `gene_tokens` (padding entries are kept
    whatever it says).
    """
    import torch
    tokens = item['gene_tokens']
    t = (tokens.numpy() if isinstance(tokens, torch.Tensor)
         else np.asarray(tokens))
    n = len(t)
    if n == 0:
        return item
    dropped = _entry_mask(t, dropped)
    if not dropped.any():
        return item
    order = np.arange(n)
    zero = np.zeros(n, dtype=bool)
    for start, end in _windows(n, window):
        d = dropped[start:end]
        if not d.any():
            continue
        local = np.concatenate([np.flatnonzero(~d), np.flatnonzero(d)])
        order[start:end] = start + local
        zero[end - int(d.sum()):end] = True
    for key in ('gene_tokens', 'gene_expr', 'seg_tokens', 'rel_x_coord',
                'rel_y_coord'):
        if key not in item:
            continue
        value = item[key]
        is_tensor = isinstance(value, torch.Tensor)
        array = value.numpy() if is_tensor else np.asarray(value)
        if array.ndim != 1 or len(array) != n:
            continue  # e.g. one coordinate per segment
        out = array[order]
        if key in ('gene_tokens', 'gene_expr', 'seg_tokens'):
            out[zero] = 0
        item[key] = torch.from_numpy(out) if is_tensor else out
    return item


def _iter_tables(dataset, columns, batch_rows):
    """Record batches (pyarrow tables) of the rows `dataset` selects."""
    formatted = dataset.with_format('arrow', columns=list(columns))
    yield from formatted.iter(batch_size=batch_rows)


def _flat(column):
    """Values and per-row lengths of a list column (pyarrow)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    lengths = pc.list_value_length(column).to_numpy(
        zero_copy_only=False).astype(np.int64)
    values = pc.list_flatten(column).to_numpy(
        zero_copy_only=False).astype(np.int64)
    return values, lengths


class _Totals:
    """Running counts of `scan_dataset`."""

    def __init__(self, size: int):
        self.seen = np.zeros(size, dtype=bool)
        self.excluded = np.zeros(size, dtype=np.int64)
        self.n_rows = 0
        self.n_read = 0
        self.n_changed = 0
        self.n_short = 0
        self.genes_before = 0
        self.genes_after = 0
        # Rows the drop leaves without a gene: in their own segment (the
        # cell embedding is empty), and in every segment read
        self.n_cell_emptied = 0
        self.n_all_emptied = 0

    def add_segment0(self, rows, tokens, dropped, size):
        """Genes of the index cells (each row once)."""
        nonpad = tokens != 0
        self.seen[tokens[nonpad]] = True
        sel = dropped & nonpad
        if sel.any():
            pairs = np.unique(rows[sel] * size + tokens[sel])
            np.add.at(self.excluded, pairs % size, 1)

    def add_segments(self, read, changed, short, before, after):
        self.n_read += int(read.sum())
        self.n_changed += int((changed & read).sum())
        self.n_short += int((short & read).sum())
        self.genes_before += int(before[read].sum())
        self.genes_after += int(after[read].sum())

    def add_emptied(self, cell_before, cell_after, row_before, row_after):
        """Rows with read genes before the drop and none after it."""
        self.n_cell_emptied += int(((cell_before > 0)
                                    & (cell_after == 0)).sum())
        self.n_all_emptied += int(((row_before > 0)
                                   & (row_after == 0)).sum())


def _scan_compact(table, drop, totals, seq_len_cell, n_read_segments):
    tokens, n_tok_row = _flat(table.column('gene_tokens'))
    seg_lens, n_seg_row = _flat(table.column('segment_lengths'))
    mis = np.asarray(table.column('model_input_size').to_numpy(
        zero_copy_only=False), dtype=np.int64)
    n_rows = len(n_seg_row)
    seg_start = np.cumsum(n_seg_row) - n_seg_row
    stored_per_row = np.bincount(np.repeat(np.arange(n_rows), n_seg_row),
                                 weights=seg_lens, minlength=n_rows)
    if not np.array_equal(np.rint(stored_per_row).astype(np.int64),
                          n_tok_row):
        raise ValueError('Compact rows whose segment lengths do not give '
                         'their number of stored entries.')
    _check_range(tokens, drop)
    n_seg = len(seg_lens)
    seg_row = np.repeat(np.arange(n_rows), n_seg_row)
    seg_index = np.arange(n_seg) - np.repeat(seg_start, n_seg_row)
    entry_seg = np.repeat(np.arange(n_seg), seg_lens)
    entry_start = np.cumsum(seg_lens) - seg_lens
    entry_pos = np.arange(len(tokens)) - np.repeat(entry_start, seg_lens)
    dropped = drop[tokens]
    nonpad = tokens != 0
    first = seg_index[entry_seg] == 0
    totals.add_segment0(seg_row[entry_seg[first]], tokens[first],
                        dropped[first], drop.size)
    # Positions of the kept entries in their segment after the drop
    kept = ~dropped
    n_kept = np.bincount(entry_seg[kept], minlength=n_seg)
    kept_before_seg = np.cumsum(n_kept) - n_kept
    new_pos = (np.cumsum(kept) - kept) - np.repeat(kept_before_seg, seg_lens)
    in_read = entry_pos < seq_len_cell
    before = np.bincount(entry_seg[nonpad & in_read], minlength=n_seg)
    after = np.bincount(entry_seg[nonpad & kept & (new_pos < seq_len_cell)],
                        minlength=n_seg)
    changed = np.bincount(entry_seg[dropped & in_read], minlength=n_seg) > 0
    row_seg_len = mis // np.maximum(n_seg_row, 1)
    full = seg_lens == np.repeat(row_seg_len, n_seg_row)
    short = full & (n_kept < seq_len_cell)
    read = (seg_index < n_read_segments if n_read_segments is not None
            else np.ones(n_seg, dtype=bool))
    totals.add_segments(read, changed, short, before, after)
    own = seg_index == 0
    totals.add_emptied(
        before[own], after[own],
        np.bincount(seg_row[read], weights=before[read], minlength=n_rows),
        np.bincount(seg_row[read], weights=after[read], minlength=n_rows))
    return n_rows


def _scan_padded_window(arr, drop, read_len):
    """Per-row counts of one window (rows x window) of padded rows."""
    dropped = drop[arr]
    nonpad = arr != 0
    kept = ~dropped
    new_pos = np.cumsum(kept, axis=1) - kept
    in_read = np.arange(arr.shape[1])[None, :] < read_len
    before = np.count_nonzero(nonpad & in_read, axis=1)
    after = np.count_nonzero(nonpad & kept & (new_pos < read_len), axis=1)
    changed = (dropped & in_read).any(axis=1)
    full = nonpad[:, -1] if arr.shape[1] else np.zeros(len(arr), dtype=bool)
    short = full & (kept.sum(axis=1) < read_len)
    return dropped, changed, short, before, after


def _scan_padded(table, drop, totals, window, seq_len_cell,
                 n_read_segments, read_lengths):
    tokens, n_tok_row = _flat(table.column('gene_tokens'))
    _check_range(tokens, drop)
    n_rows = len(n_tok_row)
    starts = np.cumsum(n_tok_row) - n_tok_row
    for length in np.unique(n_tok_row):
        rows = np.flatnonzero(n_tok_row == length)
        if len(rows) == n_rows:
            # Every row of the batch has this length (padded datasets)
            arr = tokens.reshape(n_rows, int(length))
        else:
            arr = tokens[starts[rows][:, None]
                         + np.arange(length)[None, :]]
        windows = _windows(int(length), window) if length else []
        if read_lengths is None:
            reads = [seq_len_cell] * len(windows)
        else:
            reads = list(read_lengths)[:len(windows)]
        row_before = np.zeros(len(rows), dtype=np.int64)
        row_after = np.zeros(len(rows), dtype=np.int64)
        cell_before = cell_after = row_before
        for s, ((a, b), read_len) in enumerate(zip(windows, reads)):
            dropped, changed, short, before, after = _scan_padded_window(
                arr[:, a:b], drop, read_len)
            if s == 0:
                totals.add_segment0(
                    np.repeat(rows, b - a), arr[:, a:b].ravel(),
                    dropped.ravel(), drop.size)
                cell_before, cell_after = before, after
            is_read = n_read_segments is None or s < n_read_segments
            read = np.full(len(rows), is_read)
            totals.add_segments(read, changed, short, before, after)
            if is_read:
                row_before = row_before + before
                row_after = row_after + after
        totals.add_emptied(cell_before, cell_after, row_before, row_after)
    return n_rows


def scan_dataset(dataset,
                 drop: np.ndarray,
                 *,
                 seq_len_cell: int,
                 window=None,
                 n_read_segments: int | None = None,
                 read_lengths=None,
                 batch_rows: int = 1024) -> dict:
    """
    One pass over the gene tokens of the rows `dataset` selects (e.g. the
    held-out batches of a corpus): which genes of the dataset `drop` drops,
    and how the drop changes the segments a model reads.

    Parameters
    ----------
    dataset:
        Tokenized Hugging Face dataset (compact or padded; any format and
        selection).
    drop:
        Lookup table over the token ids.
    seq_len_cell:
        Entries the model reads per segment.
    window:
        Padded rows: the stored segment length they are read with (the
        stride), or the segment bounds (cell-neighborhood rows, see
        `drop_tokens_padded`). Compact rows: only recorded (their segment
        lengths are stored).
    n_read_segments:
        Segments the model reads per row (with `truncate_neighbors`); `None`
        for all.
    read_lengths:
        Entries read per segment when they differ (cell-neighborhood rows:
        ``[seq_len_cell, seq_len_neighborhood]``); default `seq_len_cell`.
    batch_rows:
        Rows read at a time.

    Returns
    ----------
    scan:
        'n_rows'; 'dataset_tokens' (the distinct genes stored for the index
        cells, i.e. in the first segment of each row); 'excluded_tokens' and
        'excluded_n_cells' (the dropped ones among them, and the number of
        rows whose first segment holds each); per read segment totals:
        'n_read_segments', 'n_read_segments_changed' (a dropped entry among
        the entries read), 'n_read_segments_short' (a full stored segment
        that keeps fewer entries than the model reads: the only segments
        whose input can hold fewer genes than a tokenization without the
        dropped genes; an upper bound, as a segment holding exactly as many
        genes as the cell expresses counts as full), and the mean genes per
        read segment before and after the drop; 'n_rows_cell_emptied' (rows
        whose own segment held genes the model reads and keeps none: their
        cell embedding is empty) and 'n_rows_all_emptied' (rows that keep no
        gene in any segment read: all their embeddings are zero); 'window',
        'seq_len_cell'.
    """
    from .compact import is_compact
    drop = np.asarray(drop, dtype=bool)
    totals = _Totals(drop.size)
    compact = is_compact(dataset)
    columns = (['gene_tokens', 'segment_lengths', 'model_input_size']
               if compact else ['gene_tokens'])
    if not compact and window is None:
        raise ValueError('scan_dataset needs the window of padded rows.')
    if len(dataset):
        for table in _iter_tables(dataset, columns, batch_rows):
            if compact:
                totals.n_rows += _scan_compact(table, drop, totals,
                                               seq_len_cell, n_read_segments)
            else:
                totals.n_rows += _scan_padded(table, drop, totals, window,
                                              seq_len_cell, n_read_segments,
                                              read_lengths)
    excluded_tokens = np.flatnonzero(totals.excluded)
    n_read = max(totals.n_read, 1)
    return {
        'n_rows': int(totals.n_rows),
        'dataset_tokens': np.flatnonzero(totals.seen),
        'excluded_tokens': excluded_tokens,
        'excluded_n_cells': totals.excluded[excluded_tokens],
        'n_read_segments': int(totals.n_read),
        'n_read_segments_changed': int(totals.n_changed),
        'n_read_segments_short': int(totals.n_short),
        'mean_genes_per_read_window_before': float(totals.genes_before
                                                   / n_read),
        'mean_genes_per_read_window_after': float(totals.genes_after
                                                  / n_read),
        'n_rows_cell_emptied': int(totals.n_cell_emptied),
        'n_rows_all_emptied': int(totals.n_all_emptied),
        'window': (int(window) if isinstance(window, (int, np.integer))
                   else 0),
        'seq_len_cell': int(seq_len_cell),
    }
