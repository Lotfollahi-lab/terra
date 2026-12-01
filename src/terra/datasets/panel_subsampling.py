"""
Gene-panel subsampling in pretraining (opt-in: ``data.panel_subsample``).

Each training row (an index cell and its stored neighbours) is, with
probability ``prob``, read with a random subset of its genes, so that the
model sees the same cells with different gene panels during training:

- a keep ratio r ~ U(``min_ratio``, ``max_ratio``) is drawn for the row, and
  each gene (token id) is kept iff its hash value is below r. The decision
  depends on the row and the gene only, so it is the same in every stored
  segment: the cell and its neighbours share one sub-panel, as the cells of a
  section share its panel. Genes no cell of the row expresses produce no
  token either way, so no panel list is needed;
- each stored segment loses the dropped genes and is refilled from its
  stored genes before the layout cut (`terra.datasets.gene_filter`). For the
  corpus settings this is the model input of a tokenization of the row with
  the kept genes only, except in read segments whose stored segment was full
  and keeps fewer genes than the model reads (cells with more genes than a
  stored segment holds): their input is a strict prefix of it (the same
  genes, order and values), counted per item as short segments;
- floor: if the index cell would keep fewer than min(``min_index_genes``, its
  genes), the row's threshold is raised just enough to keep that many. The
  row stays a sub-panel (one threshold for all genes), and no index cell is
  emptied: with trimmed masks, an index cell without genes in a batch reduced
  to the index cells (`mask.sample_segments`) empties the targets of the
  batch and stops training on a NaN loss.

Premise: a kept gene keeps its stored value and its place among the kept
genes. That is the input of the sub-panel only if a gene's value and the
order of a cell's genes do not depend on the cell's other genes, as with the
corpus settings (shifted_log values, per-gene rank keys). Normalizations by
sums over a cell's genes would leave the size of the full panel in every kept
value or position, so they are refused (`panel_dependent_normalizations`).

Randomness: every draw is a SplitMix64 hash of (seed, epoch, row[, token id])
compared with a 53-bit integer threshold (`RNG_VERSION`). The draws depend on
the run seed, the epoch, the row's position in the training split and the
token id only: not on the DataLoader workers, ranks, start method or the
sampler's order; they are the same on every platform and numpy version,
differ from epoch to epoch and are repeated by a resumed run (which restarts
an epoch at iteration 0). No global random number generator is used.

Scope: training rows only. ``train()`` builds the subsampler from the model
config (`panel_subsampler_from_config`) and gives it to the training cell
datasets only; inference, embedding, fine-tuning and the benchmarks never
subsample. If an in-training validation pass is ever added, it runs on full
panels and never receives the training subsampler; a robustness monitor would
be a separate dataset with a fixed seed and a constant pseudo-epoch, so that
its panels are the same at every evaluation.

The length-grouped sampler sorts each epoch's rows by their expected
subsampled lengths, round(r * L) (`PanelSubsampler.sampler_lengths`), which
keeps the rows of a batch of similar length after subsampling (trimmed masks
cut every cell to the shortest of the batch).
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from .gene_filter import drop_entries_compact, drop_entries_padded

# Version of the draws; a config naming another version is refused, so a rerun
# or a resumed run never silently changes its draws
RNG_VERSION = 'splitmix64-v1'
# Keys of the model config's data section
CONFIG_KEYS = ('panel_subsample', 'panel_subsample_prob',
               'panel_subsample_min_ratio', 'panel_subsample_max_ratio',
               'panel_subsample_min_index_genes', 'panel_subsample_rng')
# Keys of the data section that start with this and are not CONFIG_KEYS are
# refused as misspelt (e.g. panel_subsampling, panel_subsample_probability),
# and so are keys that start with it outside the data section
_KEY_PREFIX = 'panel_subsampl'
# Normalizations (data keys and values) under which a cell's stored values
# (read by models with a gt_type other than 'rank') or the order of its genes
# depend on its other genes: `panel_dependent_normalizations`
PANEL_DEPENDENT_VALUE_NORMS = {
    'count_cell_norm_method': ('read_depth', 'gene_corrected_read_depth'),
    'count_count_norm_method': ('pflog1ppf', 'analytic_pearson_residuals'),
}
PANEL_DEPENDENT_ORDER_NORMS = {
    'rank_count_norm_method': ('analytic_pearson_residuals',),
}
DEFAULTS = {'panel_subsample_prob': 0.5,
            'panel_subsample_min_ratio': 0.25,
            'panel_subsample_max_ratio': 1.0,
            'panel_subsample_min_index_genes': 10}
# Per-item statistics (`PanelSubsampler.apply`), in this order
STATS = ('applied', 'floor_raised', 'keep_fraction', 'read_genes_before',
         'read_genes_after', 'emptied_neighbours', 'short_segments', 'epoch')
(APPLIED, FLOOR_RAISED, KEEP_FRACTION, READ_GENES_BEFORE, READ_GENES_AFTER,
 EMPTIED_NEIGHBOURS, SHORT_SEGMENTS, EPOCH) = range(len(STATS))

MASK64 = (1 << 64) - 1
TWO53 = 1 << 53
GOLDEN = 0x9E3779B97F4A7C15
MIX1 = 0xBF58476D1CE4E5B9
MIX2 = 0x94D049BB133111EB
DOMAIN = 0x70616E656C737562            # 'panelsub'
# Streams of a row key
STREAM_APPLY = 0xA0761D6478BD642F      # is the row subsampled?
STREAM_RATIO = 0x8EBC6AF09C88C6E3      # the row's threshold
STREAM_GENE = 0x1D8E4E27C47D124F       # the per-gene key
# Reserved for a later real-panel mode, never used here: adding that mode
# cannot change the draws of this version
STREAM_MODE = 0xE7037ED1A0B428DB
STREAM_TARGET = 0x589965CC75374CC3
# The row's threshold comes from a table of 2**TABLE_BITS ratios
TABLE_BITS = 12

# numpy constants of the array path: uint64 array operations wrap modulo
# 2**64 silently, numpy scalar operations would warn, so only arrays (at
# least 1-d) and these constants are used
_U = np.uint64
_SHIFT11, _SHIFT27, _SHIFT30, _SHIFT31 = _U(11), _U(27), _U(30), _U(31)
_RATIO_SHIFT = _U(53 - TABLE_BITS)
_MIX1, _MIX2, _GOLDEN = _U(MIX1), _U(MIX2), _U(GOLDEN)


# --------------------------------------------------------------------------
# Hash
# --------------------------------------------------------------------------

def mix64_int(z: int) -> int:
    """SplitMix64 finalizer of a Python int (modulo 2**64)."""
    z = int(z) & MASK64
    z = ((z ^ (z >> 30)) * MIX1) & MASK64
    z = ((z ^ (z >> 27)) * MIX2) & MASK64
    return z ^ (z >> 31)


def _uint64_array(z) -> np.ndarray:
    """`z` as a uint64 array of at least one dimension."""
    z = np.asarray(z, dtype=np.uint64)
    return z.reshape(1) if z.ndim == 0 else z


def mix64(z) -> np.ndarray:
    """`mix64_int` of each entry of a uint64 array (at least 1-d)."""
    z = _uint64_array(z)
    z = z ^ (z >> _SHIFT30)
    z = z * _MIX1
    z = z ^ (z >> _SHIFT27)
    z = z * _MIX2
    return z ^ (z >> _SHIFT31)


def epoch_key(seed: int, epoch: int) -> int:
    """Key of an epoch of a run seed."""
    return mix64_int(mix64_int(mix64_int(DOMAIN ^ (int(seed) & MASK64)))
                     + GOLDEN * (int(epoch) + 1))


def row_key(epoch_key_: int, row: int) -> int:
    """Key of a row (its position in the training split) in an epoch."""
    return mix64_int(int(row) * GOLDEN + int(epoch_key_))


def row_keys(epoch_key_: int, rows) -> np.ndarray:
    """`row_key` of each of `rows` (uint64 array)."""
    rows = np.array(rows, ndmin=1).astype(np.uint64)
    return mix64(rows * _GOLDEN + _U(epoch_key_))


def stream_bits(key: int, stream: int) -> int:
    """53 bits of a row key for one stream (a Python int < 2**53)."""
    return mix64_int(int(key) ^ stream) >> 11


def stream_bits_array(keys, stream: int) -> np.ndarray:
    """`stream_bits` of each of `keys` (uint64 array)."""
    return mix64(_uint64_array(keys) ^ _U(stream)) >> _SHIFT11


def gene_bits(key: int, tokens) -> np.ndarray:
    """
    53 bits per token id for a row key (uint64 array): the same token id gets
    the same value wherever it occurs in the row.
    """
    gene_key = _U(mix64_int(int(key) ^ STREAM_GENE))
    tokens = np.array(tokens, ndmin=1).astype(np.uint64)
    return mix64(tokens * _GOLDEN + gene_key) >> _SHIFT11


def scaled(x: float) -> int:
    """
    floor(x * 2**53) for x in [0, 1], exactly (scaling by a power of two is
    exact).
    """
    return int(float(x) * TWO53)


def expected_lengths(lengths, thresholds) -> np.ndarray:
    """
    round(L * T / 2**53) of lengths L (below 2**31) and thresholds T (at most
    2**53), as (L * (T >> 21) + 2**31) >> 32 in int64: the sampler key of a
    row of length L subsampled with T (L for T = 2**53).
    """
    lengths = np.asarray(lengths).astype(np.int64, copy=False)
    thresholds = np.asarray(thresholds).astype(np.int64, copy=False)
    return (lengths * (thresholds >> 21) + (1 << 31)) >> 32


def ratio_table(min_ratio: float, max_ratio: float) -> np.ndarray:
    """
    The thresholds a row draws from (int64): the midpoints of 2**TABLE_BITS
    equal bins of [scaled(min_ratio), scaled(max_ratio)], computed with
    Python ints, so they are the same on every platform.
    """
    a, b = scaled(min_ratio), scaled(max_ratio)
    n = 1 << TABLE_BITS
    return np.array([a + ((b - a) * (2 * j + 1)) // (2 * n)
                     for j in range(n)], dtype=np.int64)


# --------------------------------------------------------------------------
# The subsampler
# --------------------------------------------------------------------------

def _check_settings(prob, min_ratio, max_ratio, min_index_genes) -> None:
    if not 0 < prob <= 1:
        raise ValueError(f'prob must be in (0, 1], got {prob}.')
    if not 0 < min_ratio <= 1:
        raise ValueError(f'min_ratio must be in (0, 1], got {min_ratio}.')
    if not min_ratio <= max_ratio <= 1:
        raise ValueError(f'max_ratio must be in [min_ratio, 1] = '
                         f'[{min_ratio}, 1], got {max_ratio}.')
    if min_index_genes < 0:
        raise ValueError(
            f'min_index_genes must be at least 0, got {min_index_genes}.')


class PanelSubsampler:
    """
    Per-row gene-panel subsampling of training rows (see the module
    docstring). Picklable (a few numbers and a table of 4,096 thresholds), so
    DataLoader workers get it with the cell dataset.

    Parameters
    ----------
    seed:
        The run seed (`train.resolve_seed`).
    prob:
        Probability that a row is subsampled in an epoch, in (0, 1].
    min_ratio, max_ratio:
        Range of the keep ratio r of a subsampled row, 0 < min_ratio <=
        max_ratio <= 1.
    min_index_genes:
        Floor m: a subsampled row keeps at least min(m, its genes) genes of
        the index cell (0: no floor; the config requires at least 1).
    """

    def __init__(self,
                 seed: int = 0,
                 prob: float = 0.5,
                 min_ratio: float = 0.25,
                 max_ratio: float = 1.0,
                 min_index_genes: int = 10):
        _check_settings(float(prob), float(min_ratio), float(max_ratio),
                        int(min_index_genes))
        self.seed = int(seed)
        self.prob = float(prob)
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.min_index_genes = int(min_index_genes)
        # A row is subsampled iff its APPLY bits are below this
        self.apply_threshold = scaled(self.prob)
        self.table = ratio_table(self.min_ratio, self.max_ratio)
        self._thresholds = [int(t) for t in self.table]
        self._epoch_keys = {}

    def __repr__(self) -> str:
        return (f'PanelSubsampler(seed={self.seed}, prob={self.prob}, '
                f'min_ratio={self.min_ratio}, max_ratio={self.max_ratio}, '
                f'min_index_genes={self.min_index_genes}, '
                f"rng='{RNG_VERSION}')")

    def as_data_keys(self) -> dict:
        """The normalized config keys (for `params.yaml`)."""
        return {'panel_subsample': True,
                'panel_subsample_prob': self.prob,
                'panel_subsample_min_ratio': self.min_ratio,
                'panel_subsample_max_ratio': self.max_ratio,
                'panel_subsample_min_index_genes': self.min_index_genes,
                'panel_subsample_rng': RNG_VERSION}

    # ---- row draws ----------------------------------------------------------

    def epoch_key(self, epoch: int) -> int:
        epoch = int(epoch)
        key = self._epoch_keys.get(epoch)
        if key is None:
            key = self._epoch_keys[epoch] = epoch_key(self.seed, epoch)
        return key

    def draw(self, row: int, epoch: int) -> tuple[int, int | None]:
        """
        The row's key and its threshold T (an int below or at 2**53; the
        expected keep fraction is T / 2**53), or `None` if the row is not
        subsampled in this epoch.
        """
        key = row_key(self.epoch_key(epoch), row)
        if stream_bits(key, STREAM_APPLY) >= self.apply_threshold:
            return key, None
        return key, self._thresholds[stream_bits(key, STREAM_RATIO)
                                     >> (53 - TABLE_BITS)]

    def epoch_draws(self, rows, epoch: int) -> tuple[np.ndarray, np.ndarray]:
        """
        `draw` of each of `rows`, vectorized: whether each row is subsampled
        (bool) and its threshold (int64; 2**53, i.e. keep all, for rows that
        are not subsampled).
        """
        keys = row_keys(self.epoch_key(epoch), rows)
        applied = (stream_bits_array(keys, STREAM_APPLY)
                   < _U(self.apply_threshold))
        index = (stream_bits_array(keys, STREAM_RATIO)
                 >> _RATIO_SHIFT).astype(np.intp)
        thresholds = np.where(applied, self.table[index],
                              np.int64(TWO53)).astype(np.int64, copy=False)
        return applied, thresholds

    def sampler_lengths(self, lengths, epoch: int,
                        chunk_rows: int = 1 << 22) -> np.ndarray:
        """
        The keys the length-grouped sampler sorts the rows of an epoch by
        (int32): round(L * T / 2**53) for the rows subsampled in the epoch, L
        for the others, where L are the rows' lengths (`lengths`, one per row
        of the split, e.g. the cell dataset's `n_nz_tokens`). The floor is not
        known here (it needs the row), so a raised row is a little longer
        than its key.
        """
        lengths = np.asarray(lengths)
        if lengths.ndim != 1 or lengths.dtype.kind not in 'iu':
            raise ValueError(
                'Gene-panel subsampling needs integer lengths (one per row) '
                f'for the sampler, got an array of dtype {lengths.dtype} and '
                f'shape {lengths.shape}.')
        if lengths.size and (int(lengths.min()) < 0
                             or int(lengths.max()) >= 1 << 31):
            raise ValueError('Gene-panel subsampling needs lengths in '
                             f'[0, 2**31) for the sampler, got '
                             f'[{int(lengths.min())}, {int(lengths.max())}].')
        out = np.empty(len(lengths), dtype=np.int32)
        for start in range(0, len(lengths), int(chunk_rows)):
            stop = min(start + int(chunk_rows), len(lengths))
            _, thresholds = self.epoch_draws(
                np.arange(start, stop, dtype=np.uint64), epoch)
            out[start:stop] = expected_lengths(lengths[start:stop],
                                               thresholds)
        return out

    def threshold(self, row: int, epoch: int, index_tokens
                  ) -> tuple[int, int | None, int | None]:
        """
        The row's key, its drawn threshold T and the threshold after the
        floor, T_eff (both `None` if the row is not subsampled), given the
        stored tokens of its index cell (padding is not counted).
        """
        key, drawn = self.draw(row, epoch)
        if drawn is None:
            return key, None, None
        index_tokens = np.asarray(index_tokens)
        return key, drawn, self._floored(
            drawn, gene_bits(key, index_tokens[index_tokens != 0]))

    def _floored(self, drawn: int, index_bits: np.ndarray) -> int:
        """
        The threshold raised just enough to keep min(m, n) of the n index
        genes whose bits are `index_bits`.
        """
        m = min(self.min_index_genes, int(index_bits.size))
        if m <= 0:
            return drawn
        kth = int(np.partition(index_bits, m - 1)[m - 1])
        return max(drawn, kth + 1)

    # ---- items --------------------------------------------------------------

    def apply(self,
              item: dict,
              row: int,
              epoch: int,
              *,
              compact: bool,
              stride: int,
              seq_len_cell: int,
              n_read: int | None = None,
              ) -> tuple[dict, np.ndarray]:
        """
        Subsample a stored row as the cell dataset reads it (in place), before
        compact rows are expanded and before the layout cut.

        Parameters
        ----------
        item:
            The stored row (compact or padded), as the dataset's format
            returns it.
        row:
            The row's index in the cell dataset (its position in the training
            split, as the sampler hands it out).
        epoch:
            The epoch (the cell dataset's `epoch`).
        compact:
            Whether the row is compact (`terra.datasets.compact`).
        stride:
            The stored segment length (`tokenized_seq_len_cell`, else
            `seq_len_cell`).
        seq_len_cell:
            Genes the model reads per segment.
        n_read:
            Stored segments the model reads (`truncate_neighbors`), `None` for
            all.

        Returns
        ----------
        item:
            The row: the same object, unchanged if no gene was dropped.
        stats:
            float32 vector in the order of `STATS`: whether the row was
            subsampled, whether the floor raised its threshold, the keep
            fraction T_eff / 2**53 (1 for rows not subsampled), the genes read
            (the non-zero tokens among the first `seq_len_cell` entries of
            each read stored segment) before and after the drop, the read
            neighbour segments the drop leaves without genes, the read
            segments whose stored segment was full and keeps fewer than
            `seq_len_cell` genes (strict-prefix candidates, an upper bound as
            in `scan_dataset`), and the epoch.
        """
        stats = np.zeros(len(STATS), dtype=np.float32)
        stats[KEEP_FRACTION] = 1.0
        stats[EPOCH] = epoch
        tokens = np.asarray(item['gene_tokens'])
        if compact:
            seg_lens = np.asarray(item['segment_lengths'], dtype=np.int64)
        else:
            if stride <= 0 or len(tokens) % stride != 0:
                raise ValueError(
                    f'stored gene_tokens length {len(tokens)} is not a '
                    f'multiple of tokenized_seq_len_cell {stride}; set '
                    "tokenized_seq_len_cell to the dataset's per-segment "
                    'token count.')
            seg_lens = np.full(len(tokens) // stride, stride, dtype=np.int64)
        n_seg = len(seg_lens)
        if n_read is not None:
            n_seg = min(int(n_read), n_seg)
        seg_lens = seg_lens[:n_seg]
        # The entries of the read segments: a prefix of the stored entries
        # (the segments the layout cut leaves out are not needed)
        n_head = int(seg_lens.sum())
        head = tokens[:n_head]
        if head.size != n_head:
            raise ValueError(
                f'Row with {tokens.size} gene_tokens entries, but its segment '
                f'lengths {seg_lens.tolist()} give at least {n_head}.')
        seg_of = np.repeat(np.arange(n_seg), seg_lens)
        starts = np.cumsum(seg_lens) - seg_lens
        position = np.arange(n_head) - np.repeat(starts, seg_lens)
        genes = head != 0
        before = np.bincount(seg_of[genes & (position < seq_len_cell)],
                             minlength=n_seg)
        stats[READ_GENES_BEFORE] = stats[READ_GENES_AFTER] = before.sum()

        key, drawn = self.draw(row, epoch)
        if drawn is None:
            return item, stats
        stats[APPLIED] = 1.0
        bits = gene_bits(key, head)
        seg0 = int(seg_lens[0]) if n_seg else 0
        kept_threshold = self._floored(drawn, bits[:seg0][genes[:seg0]])
        stats[FLOOR_RAISED] = float(kept_threshold > drawn)
        stats[KEEP_FRACTION] = kept_threshold / TWO53
        dropped = genes & (bits >= _U(kept_threshold))
        if not dropped.any():
            return item, stats

        mask = np.zeros(len(tokens), dtype=bool)
        mask[:n_head] = dropped
        if compact:
            item = drop_entries_compact(item, mask)
        else:
            item = drop_entries_padded(item, mask, window=stride)

        # Positions of the kept entries in their segment after the drop
        kept = ~dropped
        n_kept = np.bincount(seg_of[kept], minlength=n_seg)
        new_position = ((np.cumsum(kept) - kept)
                        - np.repeat(np.cumsum(n_kept) - n_kept, seg_lens))
        after = np.bincount(
            seg_of[genes & kept & (new_position < seq_len_cell)],
            minlength=n_seg)
        stats[READ_GENES_AFTER] = after.sum()
        stats[EMPTIED_NEIGHBOURS] = int(((before[1:] > 0)
                                         & (after[1:] == 0)).sum())
        kept_genes = np.bincount(seg_of[genes & kept], minlength=n_seg)
        if compact:
            full = seg_lens == stride
        else:
            # A window whose last entry is a gene (as `scan_dataset`)
            full = head[starts + stride - 1] != 0
        stats[SHORT_SEGMENTS] = int((full & (kept_genes < seq_len_cell)).sum())
        return item, stats


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

def _is_bool(value) -> bool:
    return isinstance(value, (bool, np.bool_))


def _real(data: dict, key: str) -> float:
    value = data.get(key)
    if value is None:
        value = DEFAULTS[key]
    if _is_bool(value) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f'data.{key} must be a number, got {value!r}.')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'data.{key} must be finite, got {value}.')
    return value


def panel_subsampler_from_config(data: dict | None,
                                 seed: int = 0,
                                 seq_len_cell: int | None = None,
                                 ) -> PanelSubsampler | None:
    """
    The gene-panel subsampler of a model config's data section, or `None`
    when it is off.

    Keys (all optional): ``panel_subsample`` (bool, the switch; absent, null
    or false is off), ``panel_subsample_prob`` (0.5),
    ``panel_subsample_min_ratio`` (0.25), ``panel_subsample_max_ratio``
    (1.0), ``panel_subsample_min_index_genes`` (10, at most `seq_len_cell`)
    and ``panel_subsample_rng`` (`RNG_VERSION`; written by `train()`). Null
    values take the defaults.

    Raises
    ----------
    ValueError:
        Naming the key: for a key that starts with ``panel_subsampl`` but is
        not one of `CONFIG_KEYS` (also when off; only key names are read),
        a switch that is not a bool, and, when on, a value of the wrong type
        or outside its range, or another `panel_subsample_rng`.

    Warns
    ----------
    UserWarning:
        When off, if other keys are set (they are ignored, so that the arms
        of a comparison can differ in the switch only).
    """
    data = data or {}
    unknown = sorted(str(key) for key in data
                     if isinstance(key, str)
                     and key.startswith(_KEY_PREFIX)
                     and key not in CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown data key{'s' if len(unknown) > 1 else ''} "
            f"{', '.join(unknown)}: the gene-panel subsampling keys are "
            f"{', '.join(CONFIG_KEYS)}.")
    switch = data.get('panel_subsample')
    if switch is None or (_is_bool(switch) and not switch):
        ignored = [key for key in CONFIG_KEYS[1:]
                   if data.get(key) is not None]
        if ignored:
            warnings.warn(
                'data.panel_subsample is off, so '
                f"{', '.join('data.' + key for key in ignored)} "
                f"{'is' if len(ignored) == 1 else 'are'} ignored.",
                UserWarning, stacklevel=2)
        return None
    if not _is_bool(switch):
        raise ValueError(
            f'data.panel_subsample must be true or false, got {switch!r}.')
    prob = _real(data, 'panel_subsample_prob')
    if not 0 < prob <= 1:
        raise ValueError(
            f'data.panel_subsample_prob must be in (0, 1], got {prob}.')
    min_ratio = _real(data, 'panel_subsample_min_ratio')
    if not 0 < min_ratio <= 1:
        raise ValueError(f'data.panel_subsample_min_ratio must be in (0, 1], '
                         f'got {min_ratio}.')
    max_ratio = _real(data, 'panel_subsample_max_ratio')
    if not min_ratio <= max_ratio <= 1:
        raise ValueError(
            'data.panel_subsample_max_ratio must be in [panel_subsample_'
            f'min_ratio, 1] = [{min_ratio}, 1], got {max_ratio}.')
    min_index_genes = data.get('panel_subsample_min_index_genes')
    if min_index_genes is None:
        min_index_genes = DEFAULTS['panel_subsample_min_index_genes']
    if _is_bool(min_index_genes) or not isinstance(
            min_index_genes, (int, np.integer)):
        raise ValueError('data.panel_subsample_min_index_genes must be an '
                         f'integer, got {min_index_genes!r}.')
    min_index_genes = int(min_index_genes)
    upper = int(seq_len_cell) if seq_len_cell is not None else None
    if min_index_genes < 1 or (upper is not None and min_index_genes > upper):
        raise ValueError(
            'data.panel_subsample_min_index_genes must be in [1, '
            f"{'seq_len_cell' if upper is None else upper}], got "
            f'{min_index_genes}.')
    rng = data.get('panel_subsample_rng')
    if rng is not None and rng != RNG_VERSION:
        raise ValueError(
            f'data.panel_subsample_rng is {rng!r}, but this version of TERRA '
            f"draws with '{RNG_VERSION}': the run would get other sub-panels. "
            "Remove the key, or use the TERRA version that wrote it.")
    return PanelSubsampler(seed=seed, prob=prob, min_ratio=min_ratio,
                           max_ratio=max_ratio,
                           min_index_genes=min_index_genes)


def misplaced_keys(config: dict | None) -> list[str]:
    """
    Keys of a model config named like the gene-panel subsampling keys (they
    start with ``panel_subsampl``) outside its data section, as dotted paths
    (e.g. 'mask.panel_subsample'): `train()` reads the keys from the data
    section only and would ignore them there.
    """
    found = []

    def visit(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                name = f'{path}.{key}' if path else str(key)
                if (isinstance(key, str) and key.startswith(_KEY_PREFIX)
                        and path != 'data'):
                    found.append(name)
                visit(value, name)
        elif isinstance(node, (list, tuple)):
            for value in node:
                visit(value, path)

    visit(config if isinstance(config, dict) else {}, '')
    return found


def check_key_placement(config: dict | None) -> None:
    """
    Raise a ValueError naming the gene-panel subsampling keys of a model
    config that are outside its data section (`misplaced_keys`). Only key
    names are read.
    """
    misplaced = misplaced_keys(config)
    if misplaced:
        raise ValueError(
            f"{', '.join(misplaced)}: the gene-panel subsampling keys "
            f"({', '.join(CONFIG_KEYS)}) are read from the data section "
            'only, so train() would ignore '
            f"{'this key' if len(misplaced) == 1 else 'these keys'}. Set "
            'them under data:.')


def panel_dependent_normalizations(data: dict | None,
                                   gt_type: str | None) -> list[str]:
    """
    The tokenizer settings of a model config's data section ('data.<key>
    <value>' items) under which a subsampled row is not the input of its
    sub-panel; empty if there are none.

    A kept gene keeps its stored value and its place among the kept genes.
    A tokenization with the sub-panel gives the same only if a gene's value
    and the order of a cell's genes do not depend on the cell's other genes.
    Normalizations by sums over the cell's genes break that, and every kept
    value or position would carry the size of the full panel:
    count_cell_norm_method read_depth or gene_corrected_read_depth and
    count_count_norm_method pflog1ppf or analytic_pearson_residuals (the
    values, read unless `gt_type` is 'rank'), and rank_count_norm_method
    analytic_pearson_residuals (the order: which genes are read and their
    positions). Per-cell factors of the rank values (read_depth,
    gene_corrected_read_depth, cell_area, pflog1ppf) keep a cell's order;
    cell_area does not depend on genes; per-gene factors (mean,
    nonzero_mean, seurat_v3) are the same for every cell; shifted_log works
    value by value.
    """
    data = data if isinstance(data, dict) else {}
    norms = dict(PANEL_DEPENDENT_ORDER_NORMS)
    if gt_type != 'rank':
        norms = {**PANEL_DEPENDENT_VALUE_NORMS, **norms}
    return [f"data.{key} '{data.get(key)}'"
            for key, methods in sorted(norms.items())
            if data.get(key) in methods]


def recorded_without_subsampling(data: dict | None) -> bool:
    """
    Whether a run's data section (e.g. of its `params.yaml`) sets
    ``panel_subsample`` true but has no ``panel_subsample_rng``. `train()`
    records the rng whenever it subsamples, so a TERRA without gene-panel
    subsampling wrote it: that TERRA ignored the keys and trained without
    subsampling.
    """
    data = data if isinstance(data, dict) else {}
    switch = data.get('panel_subsample')
    return bool(_is_bool(switch) and switch
                and data.get('panel_subsample_rng') is None)


def recorded_data_keys(data: dict | None) -> dict:
    """
    The gene-panel subsampling a run's data section (e.g. of its
    `params.yaml`) records: its `CONFIG_KEYS` if ``panel_subsample`` is true
    there, else {} (off, also for runs started before the option existed and
    for records that a TERRA without the option wrote from a config with the
    keys: `recorded_without_subsampling`). Equals
    `PanelSubsampler.as_data_keys()` of the run's subsampler.
    """
    data = data if isinstance(data, dict) else {}
    switch = data.get('panel_subsample')
    if not (_is_bool(switch) and switch) or recorded_without_subsampling(data):
        return {}
    return {key: data[key] for key in CONFIG_KEYS if key in data}


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

class PanelStatsTotals:
    """
    Sums of the per-item statistics (`STATS`) of the rows seen (e.g. since
    the last log, or in an epoch) and their means as logged.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.n_rows = 0
        self.sums = np.zeros(len(STATS), dtype=np.float64)
        # Sum of the keep fractions of the subsampled rows
        self.applied_keep_fraction = 0.0

    def add(self, stats) -> None:
        """Add the statistics of a batch ([B, len(STATS)])."""
        stats = np.asarray(stats, dtype=np.float64).reshape(-1, len(STATS))
        self.n_rows += len(stats)
        self.sums += stats.sum(axis=0)
        self.applied_keep_fraction += float(
            (stats[:, KEEP_FRACTION] * stats[:, APPLIED]).sum())

    def means(self) -> dict:
        """
        'applied' (share of the rows), 'floor_raised' (share of the
        subsampled rows), 'keep_fraction' (mean over the subsampled rows),
        'read_genes_kept' (genes read after / before the drop, all rows),
        'emptied_neighbours' and 'short_segments' (per subsampled row).
        """
        sums = [float(value) for value in self.sums]
        applied = sums[APPLIED]

        def per_applied(total, default=0.0):
            return total / applied if applied > 0 else default

        return {
            'applied': applied / self.n_rows if self.n_rows else 0.0,
            'floor_raised': per_applied(sums[FLOOR_RAISED]),
            'keep_fraction': per_applied(self.applied_keep_fraction, 1.0),
            'read_genes_kept': (sums[READ_GENES_AFTER]
                                / sums[READ_GENES_BEFORE]
                                if sums[READ_GENES_BEFORE] > 0 else 1.0),
            'emptied_neighbours': per_applied(sums[EMPTIED_NEIGHBOURS]),
            'short_segments': per_applied(sums[SHORT_SEGMENTS]),
        }
