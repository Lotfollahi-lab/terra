"""
Gene-panel subsampling of training rows (``terra.datasets.panel_subsampling``,
``CellBaseDataset(panel_subsampler=...)`` and the length-grouped sampler's
keys).

* The draws are counter-based hashes: golden values pin them (the same on
  every numpy version and platform), the scalar and vectorized paths agree,
  and their statistics are those of the law (share of rows, uniform keep
  ratios, independent epochs and genes).
* A row keeps one sub-panel in all its segments; each stored segment is
  refilled from its stored genes, which on the corpus layout (16 x 512,
  read as 10 x 256 and 16 x 256) equals a tokenization of the row with its
  kept genes only, except in read segments of cells with more than 512 genes
  that keep fewer genes than are read (strict prefixes, counted as short
  segments).
* The floor keeps min(m, genes) genes of the index cell by raising the row's
  threshold; rows not subsampled, and the option off, give the items of
  today; the global random number generators are not used.
* The items do not depend on DataLoader workers, the start method or the
  order, and a new dataset at the same epoch (a resumed run) repeats them.
* The sampler sorts by the expected subsampled lengths with the same
  permutation; config keys are validated.
"""

import math
import pickle
import random
import sys
import types
import warnings

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader

datasets = pytest.importorskip('datasets')

from terra.datasets import dataloaders
from terra.datasets import panel_subsampling as P
from terra.datasets.cell_datasets import (CellGraphDataset,
                                          CellNeighborhoodDataset)
from terra.datasets.dataloaders import CustomDistributedLengthGroupedSampler
from terra.datasets.gene_filter import scan_dataset, token_lut
from terra.tokenizers import CellGraphTokenizer

# Integer arithmetic must never overflow silently into a warning
pytestmark = pytest.mark.filterwarnings('error::RuntimeWarning')


def _bits(t):
    t = torch.as_tensor(t)
    return t.view(torch.int32) if t.dtype == torch.float32 else t


def _assert_same(a, b):
    assert list(a) == list(b)
    for k in a:
        if isinstance(a[k], torch.Tensor):
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, k
            assert torch.equal(_bits(a[k]), _bits(b[k])), k
        else:
            assert a[k] == b[k], k


# --------------------------------------------------------------------------
# The draws
# --------------------------------------------------------------------------

def test_golden_values():
    # DESIGN.md §3.4 (judge reference check_ref.out)
    assert P.mix64_int(0) == 0
    assert P.mix64_int(1) == 0x5692161d100b05e5
    assert P.mix64(np.array([0, 1], dtype=np.uint64)).tolist() == [
        0, 0x5692161d100b05e5]
    ek = P.epoch_key(0, 0)
    assert ek == 0x65aadb1d9fb96739
    row_keys = [0x4a9d050fa2082420, 0x6644b4690c869aba, 0x5730dceb638f67ed,
                0x140f2cc5b3d789fa]
    assert [P.row_key(ek, r) for r in range(4)] == row_keys
    assert P.row_keys(ek, np.arange(4)).tolist() == row_keys
    assert P.row_key(P.epoch_key(0, 2), 7) == 0x5aeb184b0b123124
    sub = P.PanelSubsampler(seed=0, prob=0.5, min_ratio=0.25, max_ratio=1.0)
    assert sub.apply_threshold == 4503599627370496 == 2 ** 52
    assert [int(sub.table[j]) for j in (0, 1, 2047, 4095)] == [
        2252624447406080, 2254273714847744, 5628674900492288,
        9006374621020160]
    assert [P.stream_bits(key, P.STREAM_APPLY) for key in row_keys] == [
        1156707259532821, 1846175991215201, 66323545219875, 8479208273527149]
    assert [sub.draw(r, 0)[1] for r in range(4)] == [
        8666625528037376, 5651764644675584, 2307050272980992, None]
    applied, thresholds = sub.epoch_draws(np.arange(4), 0)
    assert applied.tolist() == [True, True, True, False]
    assert thresholds.tolist() == [8666625528037376, 5651764644675584,
                                   2307050272980992, 2 ** 53]
    assert P.gene_bits(row_keys[0], np.array([107, 108, 109, 110])).tolist() == [
        8491227573496754, 5081401587823764, 727622490328632, 6406285546381330]
    assert P.expected_lengths([200], [int(sub.table[2047])]).tolist() == [125]
    assert P.expected_lengths([200, 0, 2816], [2 ** 53] * 3).tolist() == [
        200, 0, 2816]
    # Extreme seeds, epochs and rows: no warning, both paths agree
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        extreme = P.PanelSubsampler(seed=-1, prob=1.0)
        for row, epoch in ((96_031_936, 10 ** 6), (0, 0), (2 ** 40, 3)):
            key, drawn = extreme.draw(row, epoch)
            applied, thresholds = extreme.epoch_draws([row], epoch)
            assert bool(applied[0]) and int(thresholds[0]) == drawn
            assert P.row_keys(extreme.epoch_key(epoch), [row])[0] == key
            P.gene_bits(key, np.array([0, 107, 23406], dtype=np.int16))
        extreme.sampler_lengths(np.array([5, 2816], dtype=np.int32), 10 ** 6)


def test_scalar_and_vectorized_draws_agree():
    sub = P.PanelSubsampler(seed=11, prob=0.4, min_ratio=0.3, max_ratio=0.95)
    n = 100_000
    lengths = np.random.default_rng(0).integers(0, 2817, n).astype(np.int32)
    for epoch in (0, 1, 7):
        applied, thresholds = sub.epoch_draws(np.arange(n), epoch)
        keys = sub.sampler_lengths(lengths, epoch, chunk_rows=30_001)
        assert keys.dtype == np.int32 and keys.shape == (n,)
        drawn = [sub.draw(row, epoch)[1] for row in range(n)]
        assert [t is not None for t in drawn] == applied.tolist()
        assert [2 ** 53 if t is None else t for t in drawn] == \
            thresholds.tolist()
        expected = [length if t is None
                    else (length * (t >> 21) + 2 ** 31) >> 32
                    for length, t in zip(lengths.tolist(), drawn)]
        assert keys.tolist() == expected
        # The key is L * T / 2**53 rounded (T's low 21 bits aside)
        exact = lengths * (thresholds / 2 ** 53)
        assert np.abs(keys - exact).max() <= 0.5 + 1e-6
    # Chunks and dtypes do not matter
    assert np.array_equal(sub.sampler_lengths(lengths, 7),
                          sub.sampler_lengths(lengths.astype(np.uint16), 7))


def test_draw_statistics():
    n = 200_000
    sub = P.PanelSubsampler(seed=0, prob=0.5, min_ratio=0.25, max_ratio=1.0)
    applied, thresholds = sub.epoch_draws(np.arange(n), 0)
    applied_1, _ = sub.epoch_draws(np.arange(n), 1)
    # Share of subsampled rows
    assert abs(applied.mean() - 0.5) < 4 * math.sqrt(0.25 / n)
    # Keep fractions of the subsampled rows: uniform on [0.25, 1] (chi-square
    # over 20 bins against the table's own share of each bin, p > 1e-3)
    fractions = thresholds[applied] / 2 ** 53
    bins = np.linspace(0.25, 1.0, 21)
    observed = np.histogram(fractions, bins)[0]
    expected = (np.histogram(sub.table / 2 ** 53, bins)[0]
                / len(sub.table) * len(fractions))
    assert ((observed - expected) ** 2 / expected).sum() < 43.82
    assert np.all(fractions >= 0.25) and np.all(fractions < 1.0)
    # The decisions of two epochs are independent
    assert abs(np.corrcoef(applied, applied_1)[0, 1]) < 0.01
    # A gene is kept with probability T / 2**53
    t = int(sub.table[2047])
    q = t / 2 ** 53
    genes = np.arange(107, 107 + 21_952)
    kept = P.gene_bits(P.row_key(P.epoch_key(0, 0), 12345), genes) < np.uint64(t)
    assert abs(kept.mean() - q) < 4 * math.sqrt(q * (1 - q) / len(genes))
    # Genes are decided independently
    decisions = np.array([
        P.gene_bits(sub.draw(row, 0)[0], np.arange(107, 157)) < np.uint64(t)
        for row in range(5000)])
    correlation = np.corrcoef(decisions.T)
    np.fill_diagonal(correlation, 0)
    assert np.abs(correlation).max() < 0.08


@pytest.mark.parametrize('lo, hi', [(0.25, 1.0), (0.5, 1.0), (0.1, 0.3),
                                    (0.3, 0.3), (1.0, 1.0)])
def test_ratio_table(lo, hi):
    table = P.ratio_table(lo, hi)
    a, b = P.scaled(lo), P.scaled(hi)
    assert table.dtype == np.int64 and len(table) == 2 ** P.TABLE_BITS
    assert np.all(np.diff(table) >= 0)
    assert table[0] >= a
    if a < b:
        assert np.all(np.diff(table) > 0) and table[-1] < b
    else:
        assert np.all(table == a)
    assert P.scaled(1.0) == 2 ** 53 and P.scaled(0.5) == 2 ** 52
    if hi == 1.0 and lo < 1.0:
        # A subsampled row can always lose genes
        assert table[-1] < 2 ** 53


# --------------------------------------------------------------------------
# One row
# --------------------------------------------------------------------------

def _compact_item(segments, stride):
    tokens = np.concatenate([np.asarray(s, dtype=np.int16) for s in segments])
    return {'gene_tokens': tokens,
            'gene_expr': np.arange(1, len(tokens) + 1, dtype=np.float32),
            'segment_lengths': np.array([len(s) for s in segments],
                                        dtype=np.int16),
            'model_input_size': np.int32(stride * len(segments))}


def _segments_of(item):
    lengths = np.asarray(item['segment_lengths'])
    return np.split(np.asarray(item['gene_tokens']), np.cumsum(lengths)[:-1])


def test_same_gene_same_decision_in_every_segment():
    segments = [[7, 3, 4], [5, 7], [7], [9, 10, 7, 11], [12, 7]]
    sub = P.PanelSubsampler(prob=1.0, min_ratio=0.2, max_ratio=0.8,
                            min_index_genes=1)
    outcomes = set()
    for row in range(200):
        item, stats = sub.apply(_compact_item(segments, 8), row, row % 3,
                                compact=True, stride=8, seq_len_cell=8)
        has_seven = [7 in segment for segment in _segments_of(item)]
        assert all(has_seven) or not any(has_seven)
        outcomes.add(all(has_seven))
        # The values move with their genes
        tokens = np.concatenate(segments)
        expected = np.flatnonzero(np.isin(tokens, item['gene_tokens'])) + 1
        assert np.asarray(item['gene_expr']).tolist() == expected.tolist()
    assert outcomes == {True, False}


def test_padding_between_genes_is_kept():
    # Compact rows of the dense ranking path store padding between genes:
    # it is never dropped, and the floor counts genes only
    segments = [[5, 0, 6, 7, 0, 8], [9, 0, 10], [0, 0, 11]]
    sub = P.PanelSubsampler(prob=1.0, min_ratio=0.05, max_ratio=0.06,
                            min_index_genes=4)
    n_zeros = sum(s.count(0) for s in segments)
    n_changed = 0
    for row in range(50):
        item, stats = sub.apply(_compact_item(segments, 8), row, 0,
                                compact=True, stride=8, seq_len_cell=8)
        tokens = np.asarray(item['gene_tokens'])
        assert (tokens == 0).sum() == n_zeros
        # All 4 genes of the index cell are kept (m = 4 of 4 genes)
        assert _segments_of(item)[0].tolist() == segments[0]
        assert stats[P.FLOOR_RAISED] == 1.0
        n_changed += len(tokens) < sum(map(len, segments))
    assert n_changed > 0


def test_identity_of_the_returned_row():
    segments = [[5, 6, 7], [8, 9]]
    item = _compact_item(segments, 4)
    copy = {k: np.copy(v) for k, v in item.items()}
    # Not subsampled (prob tiny): the same object, unchanged
    sub = P.PanelSubsampler(prob=1e-12)
    out, stats = sub.apply(item, 3, 0, compact=True, stride=4, seq_len_cell=4)
    assert out is item and stats[P.APPLIED] == 0
    assert all(np.array_equal(item[k], copy[k]) for k in item)
    assert stats.tolist() == [0, 0, 1, 5, 5, 0, 0, 0]
    # Subsampled at ratio 1: nothing is dropped
    sub = P.PanelSubsampler(prob=1.0, min_ratio=1.0, max_ratio=1.0)
    out, stats = sub.apply(item, 3, 2, compact=True, stride=4, seq_len_cell=4)
    assert out is item and stats.tolist() == [1, 0, 1, 5, 5, 0, 0, 2]


def test_stats_totals():
    totals = P.PanelStatsTotals()
    assert totals.means() == {
        'applied': 0.0, 'floor_raised': 0.0, 'keep_fraction': 1.0,
        'read_genes_kept': 1.0, 'emptied_neighbours': 0.0,
        'short_segments': 0.0}
    rows = np.array([[1, 1, 0.5, 100, 40, 1, 2, 0],
                     [0, 0, 1.0, 50, 50, 0, 0, 0],
                     [1, 0, 0.25, 10, 5, 0, 0, 0]], dtype=np.float32)
    totals.add(rows[:2])
    totals.add(rows[2:])
    assert totals.n_rows == 3
    assert totals.means() == pytest.approx({
        'applied': 2 / 3, 'floor_raised': 0.5, 'keep_fraction': 0.375,
        'read_genes_kept': 95 / 160, 'emptied_neighbours': 0.5,
        'short_segments': 1.0})
    totals.reset()
    assert totals.n_rows == 0 and totals.means()['applied'] == 0.0


# --------------------------------------------------------------------------
# The corpus layout
# --------------------------------------------------------------------------

PROD_NEIGHS, PROD_SEQ = 16, 512
N_CELLS, N_GENES = 48, 700
VOCAB = 2 + N_GENES + 4
BIG = (0, 1, 2, 3, 4)            # more than 512 genes: full stored segments
TIED = (5, 6, 7, 8, 9)           # ~385 genes, all tied
SMALL = {10: 12, 11: 13, 13: 14, 14: 15, 15: 16, 16: 18}   # the floor
EMPTY = (20, 30)


@pytest.fixture(scope='module')
def corpus(tmp_path_factory):
    """
    The corpus settings at 16 x 512 for 48 cells of 700 genes (padded and
    compact), with cells of more than 512 genes, tied cells, small cells (12
    to 18 genes), sparse and empty cells; `tokenize` tokenizes the cells
    again (e.g. restricted to a row's kept genes).
    """
    import pandas as pd
    tmp_path = tmp_path_factory.mktemp('panel_subsampling')
    rng = np.random.default_rng(23)
    genes = [f'ENSG{i:011d}' for i in range(N_GENES)]
    token_dict = {'<pad>': 0, '<mask>': 1}
    token_dict.update({g: 2 + i for i, g in enumerate(genes)})
    for name in ('spv_0_b0', 'spv_xenium', 'spv_homo_sapiens', 'spv_lung'):
        token_dict[name] = len(token_dict)
    assert len(token_dict) == VOCAB
    with open(tmp_path / 'td.pkl', 'wb') as f:
        pickle.dump(token_dict, f)
    pd.DataFrame({'gene_id': genes,
                  'tie_break_mean': rng.uniform(0.1, 2, N_GENES)}).to_csv(
        tmp_path / 'nf.csv', index=False)
    counts = rng.poisson(0.05, (N_CELLS, N_GENES))
    counts[list(BIG)] = rng.poisson(2.0, (len(BIG), N_GENES))
    counts[list(TIED)] = rng.random((len(TIED), N_GENES)) < 0.55
    for cell, n in SMALL.items():
        counts[cell] = 0
        counts[cell, rng.choice(N_GENES, n, replace=False)] = rng.integers(
            1, 6, n)
    counts[list(EMPTY)] = 0
    adata = ad.AnnData(X=sp.csr_matrix(counts.astype(np.int64)))
    adata.var['ensembl_id'] = genes
    adata.obs['cell_id'] = [f'0_b0_{i}' for i in range(N_CELLS)]
    adata.obsm['spatial'] = rng.uniform(0, 300, (N_CELLS, 2))
    adata.uns.update(dataset_id='0', batch='b0', assay='xenium',
                     species='homo_sapiens', tissue='lung')
    (tmp_path / 'in').mkdir()
    adata.write_h5ad(tmp_path / 'in' / 'b0.h5ad')
    settings = dict(
        model_input_size=PROD_SEQ * (PROD_NEIGHS + 1), n_neighs=PROD_NEIGHS,
        token_dictionary_file_path=tmp_path / 'td.pkl',
        norm_factor_file_path=str(tmp_path / 'nf.csv'),
        rank_cell_norm_method=None, rank_gene_norm_method=None,
        rank_count_norm_method=None, count_cell_norm_method=None,
        count_gene_norm_method=None, count_count_norm_method='shifted_log',
        include_zero_expr_genes=False, stable_rank_ties=True,
        rank_tie_break_norm_factor='tie_break_mean', pad_empty_neighbors=True,
        eliminate_stored_zeros=True)

    def tokenize(name, **kwargs):
        with warnings.catch_warnings():
            # Cells without genes (the empty cells, and cells left without a
            # gene of a restriction)
            warnings.filterwarnings('ignore', message='.*no expressed gene')
            tokenizer = CellGraphTokenizer(**settings, **kwargs)
            tokenizer.tokenize_data(
                tmp_path / 'in', tmp_path, name, use_generator=False,
                cache_directory_path=str(tmp_path / 'cache' / name))
        return datasets.load_from_disk(str(tmp_path / f'{name}.dataset'))

    out = types.SimpleNamespace(
        compact=tokenize('compact', storage_format='compact'),
        padded=tokenize('padded'), tokenize=tokenize, genes=genes,
        n_genes=(counts > 0).sum(axis=1))
    lengths = np.stack(out.compact.with_format('numpy')['segment_lengths'])
    assert (lengths[list(BIG), 0] == PROD_SEQ).all()
    assert all(lengths[cell, 0] == n for cell, n in SMALL.items())
    return out


def _cell_dataset(dataset, seq_len_cell, n_neighs, **kwargs):
    return CellGraphDataset(
        dataset=dataset.with_format('torch'), gt_type='combined',
        cell_pos_enc='coord', vocab_size=VOCAB, seq_len_cell=seq_len_cell,
        seq_len_neighborhood=seq_len_cell * n_neighs, special_tokens=[],
        include_cell_id=True, truncate_neighbors=n_neighs != PROD_NEIGHS,
        tokenized_seq_len_cell=PROD_SEQ, **kwargs)


def _read_segments(subsampler, stored_row, row, epoch, seq_len_cell, n_read):
    """
    The stored segments the cell dataset reads after the drop, in the order
    of the item's blocks (empty neighbour segments are skipped), and their
    stored lengths before the drop.
    """
    item = {key: np.copy(value) for key, value in stored_row.items()}
    lengths = np.asarray(stored_row['segment_lengths'], dtype=np.int64)
    item, _ = subsampler.apply(item, row, epoch, compact=True,
                               stride=PROD_SEQ, seq_len_cell=seq_len_cell,
                               n_read=n_read)
    n_read = len(lengths) if n_read is None else n_read
    blocks = []
    for s, segment in enumerate(_segments_of(item)[:n_read]):
        if s == 0 or (segment[:seq_len_cell] != 0).any():
            blocks.append(s)
    return blocks, lengths


# (row, epoch) of the rows compared with a new tokenization
EQUIVALENCE_ROWS = [(0, 0), (1, 1), (2, 0), (3, 2), (4, 0), (5, 0), (7, 1),
                    (10, 0), (13, 3), (16, 1), (20, 0), (25, 0), (33, 1),
                    (40, 0), (47, 2)]


def test_subsampled_rows_equal_restricted_tokenization(corpus):
    sub = P.PanelSubsampler(seed=5, prob=1.0, min_ratio=0.25, max_ratio=1.0,
                            min_index_genes=10)
    stored = corpus.compact.with_format('numpy')
    gene_ids = np.arange(2, 2 + N_GENES)
    layouts = [(256, 10), (256, 16)]
    on = {(layout, fmt): _cell_dataset(getattr(corpus, fmt), *layout,
                                       panel_subsampler=sub)
          for layout in layouts for fmt in ('compact', 'padded')}
    n_prefix = n_same = n_short = 0
    for row, epoch in EQUIVALENCE_ROWS:
        segment_lengths = stored[row]['segment_lengths']
        key, drawn, kept_threshold = sub.threshold(
            row, epoch, stored[row]['gene_tokens'][:segment_lengths[0]])
        assert drawn is not None
        kept = gene_ids[P.gene_bits(key, gene_ids) < np.uint64(kept_threshold)]
        restricted = corpus.tokenize(
            f'restricted_{row}_{epoch}', storage_format='compact',
            restrict_to_genes=[corpus.genes[t - 2] for t in kept])
        for layout in layouts:
            seq_len_cell, n_neighs = layout
            n_read = n_neighs + 1 if n_neighs != PROD_NEIGHS else None
            for fmt in ('compact', 'padded'):
                on[layout, fmt].set_epoch(epoch)
            a = on[layout, 'compact'][row]
            # Compact and padded rows give the same items and statistics
            _assert_same(a, on[layout, 'padded'][row])
            stats = a.pop('panel_subsample_stats').numpy()
            b = _cell_dataset(restricted, seq_len_cell, n_neighs)[row]
            blocks, lengths = _read_segments(
                sub, stored[row], row, epoch, seq_len_cell, n_read)
            # The scan of the row's dropped genes counts the same short
            # segments and read genes
            scan = scan_dataset(
                corpus.compact.select([row]),
                token_lut(gene_ids[~np.isin(gene_ids, kept)], VOCAB),
                seq_len_cell=seq_len_cell, window=PROD_SEQ,
                n_read_segments=n_read)
            assert stats[P.SHORT_SEGMENTS] == scan['n_read_segments_short']
            assert stats[P.READ_GENES_AFTER] == round(
                scan['mean_genes_per_read_window_after']
                * scan['n_read_segments'])
            n_short += int(stats[P.SHORT_SEGMENTS])
            assert stats[P.READ_GENES_AFTER] == int((a['tokens'] != 0).sum())
            prefix_blocks = []
            for block in range(len(a['tokens']) // seq_len_cell):
                cols = slice(block * seq_len_cell, (block + 1) * seq_len_cell)
                ta, tb = a['tokens'][cols], b['tokens'][cols]
                va, vb = a['values'][cols], b['values'][cols]
                if torch.equal(ta, tb) and torch.equal(_bits(va), _bits(vb)):
                    continue
                # A strict prefix: the same genes, order and values, fewer
                # of them, in a segment of a cell with more than 512 genes
                n = int((ta != 0).sum())
                assert 0 < n < int((tb != 0).sum())
                assert torch.equal(ta[:n], tb[:n])
                assert torch.equal(_bits(va[:n]), _bits(vb[:n]))
                assert not ta[n:].any()
                assert lengths[blocks[block]] == PROD_SEQ
                prefix_blocks.append(block)
            if not prefix_blocks:
                _assert_same(a, b)
                n_same += 1
            else:
                assert len(prefix_blocks) <= stats[P.SHORT_SEGMENTS]
                n_prefix += len(prefix_blocks)
                for name in ('rel_x_coords', 'rel_y_coords', 'segments',
                             'positions'):
                    same = ((a[name] == b[name]) | (a['tokens'] == 0)
                            | (b['tokens'] == 0))
                    assert bool(same.all()), name
                assert a['cell_id'] == b['cell_id']
    # Both outcomes occur (cells of more than 512 genes kept below 256)
    assert n_same > 0 and n_prefix > 0 and n_short >= n_prefix


@pytest.mark.parametrize('seq_len_cell,n_neighs', [(256, 10), (256, 16),
                                                   (512, 16)])
def test_statistics_count_the_items(corpus, seq_len_cell, n_neighs):
    sub = P.PanelSubsampler(seed=8, prob=0.7, min_ratio=0.02, max_ratio=1.0)
    plain = _cell_dataset(corpus.compact, seq_len_cell, n_neighs)
    on = _cell_dataset(corpus.padded, seq_len_cell, n_neighs,
                       panel_subsampler=sub)

    def neighbours(item):
        return len(set(item['segments'][item['segments'] > 1].tolist()))

    n_applied = n_emptied = 0
    for epoch in (0, 1):
        on.set_epoch(epoch)
        for row in range(N_CELLS):
            base, item = plain[row], on[row]
            stats = item['panel_subsample_stats'].numpy()
            assert stats[P.EPOCH] == epoch
            assert stats[P.READ_GENES_BEFORE] == int((base['tokens'] != 0).sum())
            assert stats[P.READ_GENES_AFTER] == int((item['tokens'] != 0).sum())
            assert stats[P.EMPTIED_NEIGHBOURS] == (neighbours(base)
                                                   - neighbours(item))
            n_applied += int(stats[P.APPLIED])
            n_emptied += int(stats[P.EMPTIED_NEIGHBOURS])
    assert 0 < n_applied < 2 * N_CELLS
    # Neighbours left without genes (small cells at low ratios)
    assert n_emptied > 0


def test_floor(corpus):
    m = 10
    sub = P.PanelSubsampler(seed=1, prob=1.0, min_ratio=0.05, max_ratio=1.0,
                            min_index_genes=m)
    stored = corpus.compact.with_format('numpy')
    on = _cell_dataset(corpus.compact, 256, 10, panel_subsampler=sub)
    raised = {True: 0, False: 0}
    for epoch in range(12):
        on.set_epoch(epoch)
        for row in list(SMALL) + [0, 5, 25, 33] + list(EMPTY):
            lengths = stored[row]['segment_lengths']
            index_tokens = stored[row]['gene_tokens'][:lengths[0]]
            index_genes = index_tokens[index_tokens != 0]
            key, drawn, kept_threshold = sub.threshold(row, epoch,
                                                       index_tokens)
            bits = P.gene_bits(key, index_genes)
            m_f = min(m, len(index_genes))
            if (bits < np.uint64(drawn)).sum() >= m_f:
                assert kept_threshold == drawn
            else:
                assert kept_threshold == int(np.sort(bits)[m_f - 1]) + 1
            item = on[row]
            stats = item['panel_subsample_stats'].numpy()
            assert bool(stats[P.FLOOR_RAISED]) == (kept_threshold > drawn)
            assert stats[P.KEEP_FRACTION] == np.float32(
                kept_threshold / 2 ** 53)
            raised[kept_threshold > drawn] += 1
            # The index cell keeps its genes below the threshold, in order,
            # at least min(m, its genes) of them
            index = item['tokens'][:256].numpy()
            index = index[index != 0]
            assert len(index) >= m_f
            assert index.tolist() == index_genes[
                bits < np.uint64(kept_threshold)][:256].tolist()
            # Every gene read is below the row's threshold
            tokens = item['tokens'].numpy()
            tokens = tokens[tokens != 0]
            assert (P.gene_bits(key, tokens)
                    < np.uint64(kept_threshold)).all()
    assert raised[True] > 0 and raised[False] > 0


@pytest.mark.parametrize('fmt', ['compact', 'padded'])
def test_identity_cases(corpus, fmt):
    data = getattr(corpus, fmt)
    plain = _cell_dataset(data, 256, 10)
    none = _cell_dataset(data, 256, 10, panel_subsampler=None)
    full = _cell_dataset(data, 256, 10, panel_subsampler=P.PanelSubsampler(
        prob=1.0, min_ratio=1.0, max_ratio=1.0))
    half = _cell_dataset(data, 256, 10, panel_subsampler=P.PanelSubsampler(
        seed=3, prob=0.5))
    n_kept = 0
    for row in range(N_CELLS):
        base = plain[row]
        assert 'panel_subsample_stats' not in base
        _assert_same(base, none[row])
        item = full[row]
        stats = item.pop('panel_subsample_stats').numpy()
        _assert_same(base, item)
        assert stats[P.APPLIED] == 1 and stats[P.KEEP_FRACTION] == 1
        assert stats[P.READ_GENES_BEFORE] == stats[P.READ_GENES_AFTER]
        item = half[row]
        stats = item.pop('panel_subsample_stats').numpy()
        if not stats[P.APPLIED]:
            _assert_same(base, item)
            n_kept += 1
    assert 0 < n_kept < N_CELLS


def test_global_rng_untouched(corpus):
    sub = P.PanelSubsampler(prob=1.0)
    on = _cell_dataset(corpus.compact, 256, 10, panel_subsampler=sub)
    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    states = (random.getstate(), np.random.get_state(),
              torch.get_rng_state())
    for i in range(200):
        on.set_epoch(i // N_CELLS)
        on[i % N_CELLS]
    on.sampler_lengths(2)
    sub.epoch_draws(np.arange(1000), 5)
    assert random.getstate() == states[0]
    numpy_state = np.random.get_state()
    assert numpy_state[0] == states[1][0]
    assert np.array_equal(numpy_state[1], states[1][1])
    assert numpy_state[2:] == states[1][2:]
    assert torch.equal(torch.get_rng_state(), states[2])


def _loader_items(cell_dataset, num_workers, order, epoch):
    cell_dataset.set_epoch(epoch)
    context = None
    if num_workers:
        context = 'fork' if sys.platform.startswith('linux') else 'spawn'
    loader = DataLoader(cell_dataset, batch_size=None, sampler=order,
                        num_workers=num_workers,
                        multiprocessing_context=context)
    return dict(zip(order, loader))


def test_workers_order_and_epochs(corpus):
    sub = P.PanelSubsampler(seed=2, prob=0.8)
    data = corpus.compact.select(range(24))

    def make():
        return _cell_dataset(data, 256, 10, panel_subsampler=sub)

    forward = list(range(24))
    backward = forward[::-1]
    cell_dataset = make()
    reference = _loader_items(cell_dataset, 0, forward, 0)
    for num_workers, order in ((2, backward), (0, backward)):
        items = _loader_items(cell_dataset, num_workers, order, 0)
        for i in forward:
            _assert_same(reference[i], items[i])
    # set_epoch before the iterator reaches the workers; a new dataset at the
    # same epoch (a resumed run) gives the same items
    epoch_1 = _loader_items(cell_dataset, 2, forward, 1)
    resumed = _loader_items(make(), 0, backward, 1)
    for i in forward:
        _assert_same(epoch_1[i], resumed[i])
        assert epoch_1[i]['panel_subsample_stats'][P.EPOCH] == 1
        assert reference[i]['panel_subsample_stats'][P.EPOCH] == 0
    assert any(not torch.equal(reference[i]['tokens'], epoch_1[i]['tokens'])
               for i in forward)


def _python_sort_order(lengths, batch_size, seed, epoch, mult_max):
    """The sampler's order with the Python sort (TERRA 7abf568), 1 rank."""
    g = torch.Generator()
    g.manual_seed(seed + epoch)
    mult = min(len(lengths) // (batch_size * 4), mult_max) or 1
    indices = torch.randperm(len(lengths), generator=g)
    size = mult * batch_size
    megabatches = [sorted(indices[i:i + size].tolist(),
                          key=lambda i: lengths[i], reverse=True)
                   for i in range(0, len(lengths), size)]
    maximums = [lengths[megabatch[0]] for megabatch in megabatches]
    first = int(torch.argmax(torch.tensor(maximums)).item())
    megabatches[0][0], megabatches[first][0] = (megabatches[first][0],
                                                megabatches[0][0])
    return [i for megabatch in megabatches for i in megabatch]


def test_sampler_keys(corpus, monkeypatch):
    sub = P.PanelSubsampler(seed=4, prob=0.5)
    on = _cell_dataset(corpus.compact, 256, 10, panel_subsampler=sub)
    off = _cell_dataset(corpus.compact, 256, 10)
    lengths = np.asarray(off.n_nz_tokens)
    assert off.sampler_lengths(0) is None

    def sampler(cell_dataset, rank=0, world=1):
        return CustomDistributedLengthGroupedSampler(
            cell_dataset, batch_size=4, num_replicas=world, rank=rank,
            seed=9, mega_batch_mult_max=3)

    sorted_megabatches = dataloaders._sorted_megabatches
    permutations = []

    def recording(perm, keys, size):
        permutations.append(np.copy(perm))
        return sorted_megabatches(perm, keys, size)
    monkeypatch.setattr(dataloaders, '_sorted_megabatches', recording)

    for epoch in range(3):
        # Off: the order of the current code (the Python sort)
        s = sampler(off)
        s.set_epoch(epoch)
        assert list(s) == _python_sort_order(lengths.tolist(), 4, 9, epoch, 3)
        # On: the expected subsampled lengths, with the same permutation
        on.set_epoch(epoch)
        keys = on.sampler_lengths(epoch)
        assert keys.dtype == np.int32
        assert np.array_equal(keys, sub.sampler_lengths(lengths, epoch))
        assert np.array_equal(keys, P.expected_lengths(
            lengths, sub.epoch_draws(np.arange(len(lengths)), epoch)[1]))
        s = sampler(on)
        s.set_epoch(epoch)
        order = list(s)
        assert np.array_equal(permutations[-1], permutations[-2])
        g = torch.Generator()
        g.manual_seed(9 + epoch)
        assert order == sorted_megabatches(
            torch.randperm(len(lengths), generator=g).numpy(), keys,
            12).tolist()
        assert all(type(i) is int for i in order)
        # Two ranks: disjoint shares that cover the epoch
        shares = []
        for rank in (0, 1):
            s = sampler(on, rank, 2)
            s.set_epoch(epoch)
            shares.append(list(s))
        assert set(shares[0]).isdisjoint(shares[1])
        assert sorted(shares[0] + shares[1]) == list(range(N_CELLS))
    # The sampler's lengths are never changed
    assert np.array_equal(np.asarray(on.n_nz_tokens), lengths)
    # A cell dataset at another epoch than the sampler
    s = sampler(on)
    s.set_epoch(5)
    with pytest.raises(RuntimeError, match='set_epoch'):
        list(s)


# --------------------------------------------------------------------------
# Config and refusals
# --------------------------------------------------------------------------

ON = {'panel_subsample': True}


@pytest.mark.parametrize('key, value', [
    ('panel_subsample', 'yes'), ('panel_subsample', 1),
    ('panel_subsample_prob', 0), ('panel_subsample_prob', 1.5),
    ('panel_subsample_prob', -0.1), ('panel_subsample_prob', True),
    ('panel_subsample_prob', '0.5'), ('panel_subsample_prob', float('nan')),
    ('panel_subsample_min_ratio', 0.0), ('panel_subsample_min_ratio', 1.2),
    ('panel_subsample_min_ratio', False),
    ('panel_subsample_max_ratio', 0.2), ('panel_subsample_max_ratio', 1.01),
    ('panel_subsample_min_index_genes', 0),
    ('panel_subsample_min_index_genes', 257),
    ('panel_subsample_min_index_genes', 2.5),
    ('panel_subsample_min_index_genes', True),
    ('panel_subsample_rng', 'pcg64-v1'),
])
def test_invalid_values_name_the_key(key, value):
    data = {**ON, key: value}
    with pytest.raises(ValueError, match=f'data.{key}'):
        P.panel_subsampler_from_config(data, seed=0, seq_len_cell=256)


def test_config_validation():
    # Defaults, the seed, normalized values and the version
    sub = P.panel_subsampler_from_config(dict(ON), seed=5, seq_len_cell=256)
    assert sub.seed == 5
    assert sub.as_data_keys() == {
        'panel_subsample': True, 'panel_subsample_prob': 0.5,
        'panel_subsample_min_ratio': 0.25, 'panel_subsample_max_ratio': 1.0,
        'panel_subsample_min_index_genes': 10,
        'panel_subsample_rng': 'splitmix64-v1'}
    data = {**ON, 'panel_subsample_prob': 1, 'panel_subsample_min_ratio': 0.5,
            'panel_subsample_max_ratio': np.float64(0.75),
            'panel_subsample_min_index_genes': np.int64(4),
            'panel_subsample_rng': 'splitmix64-v1'}
    keys = P.panel_subsampler_from_config(data, seq_len_cell=8).as_data_keys()
    assert keys['panel_subsample_prob'] == 1.0
    assert all(type(keys[k]) is float for k in (
        'panel_subsample_prob', 'panel_subsample_min_ratio',
        'panel_subsample_max_ratio'))
    assert type(keys['panel_subsample_min_index_genes']) is int
    assert P.recorded_data_keys({**data, 'other': 1}) == {
        k: data[k] for k in P.CONFIG_KEYS}
    assert P.recorded_data_keys(keys) == keys
    # Null values take the defaults
    assert P.panel_subsampler_from_config(
        {**ON, 'panel_subsample_prob': None}).prob == 0.5
    # Off (absent, null, false): None, the data untouched, no warning
    for data in ({}, {'panel_subsample': None}, {'panel_subsample': False},
                 None):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert P.panel_subsampler_from_config(data) is None
        assert P.recorded_data_keys(data) == {}
    # Off with other keys: they are ignored with a warning
    data = {'panel_subsample': False, 'panel_subsample_prob': 0.3,
            'panel_subsample_min_index_genes': 12, 'seq_len_cell': 256}
    copy = dict(data)
    with pytest.warns(UserWarning, match='panel_subsample_prob, '
                      'data.panel_subsample_min_index_genes are ignored'):
        assert P.panel_subsampler_from_config(data) is None
    assert data == copy
    # Misspelt keys raise, also when off
    for data in ({**ON, 'panel_subsampling': True},
                 {'panel_subsample_probability': 0.3},
                 {'panel_subsample': False, 'panel_subsample_min_genes': 3}):
        with pytest.raises(ValueError, match='Unknown data key'):
            P.panel_subsampler_from_config(data)
    # min_index_genes up to seq_len_cell
    assert P.panel_subsampler_from_config(
        {**ON, 'panel_subsample_min_index_genes': 8},
        seq_len_cell=8).min_index_genes == 8
    with pytest.raises(ValueError, match=r'\[1, 8\]'):
        P.panel_subsampler_from_config(
            {**ON, 'panel_subsample_min_index_genes': 9}, seq_len_cell=8)


def test_keys_outside_the_data_section_are_refused():
    config = {'panel_subsample_prob': 0.5, 'seed': 0,
              'data': {**ON, 'panel_subsample_prob': 0.5,
                       'nested': {'panel_subsample': True}},
              'mask': {'panel_subsample': True, 'n_targets': 1},
              'meta': {'special_tokens': ['panel_subsample'],
                       'items': [{'panel_subsampling': 1}]}}
    assert P.misplaced_keys(config) == [
        'panel_subsample_prob', 'data.nested.panel_subsample',
        'mask.panel_subsample', 'meta.items.panel_subsampling']
    with pytest.raises(ValueError, match=r'^panel_subsample_prob, '
                       r'data.nested.panel_subsample, mask.panel_subsample, '
                       r'meta.items.panel_subsampling: the gene-panel '
                       r'subsampling keys .* are read from the data section '
                       r'only'):
        P.check_key_placement(config)
    # The data section's own keys, and configs without such keys, pass
    for config in ({'data': {**ON, 'panel_subsample_typo': 1}}, {}, None,
                   {'data': None, 'mask': {}}):
        assert P.misplaced_keys(config) == []
        P.check_key_placement(config)


def test_records_of_a_terra_without_the_option():
    # A TERRA without gene-panel subsampling ignores the keys and dumps them
    # as given, without panel_subsample_rng: that run was not subsampled
    keys = P.PanelSubsampler().as_data_keys()
    old = {key: value for key, value in keys.items()
           if key != 'panel_subsample_rng'}
    for data in (old, {**old, 'panel_subsample_rng': None}):
        assert P.recorded_without_subsampling(data)
        assert P.recorded_data_keys(data) == {}
    for data in (keys, {'panel_subsample': False}, {}, None,
                 {'panel_subsample_prob': 0.5}):
        assert not P.recorded_without_subsampling(data)
    assert P.recorded_data_keys(keys) == keys


@pytest.mark.parametrize('gt_type', ['combined', 'counts', 'rank'])
def test_panel_dependent_normalizations(gt_type):
    values = gt_type != 'rank'
    corpus = {'count_count_norm_method': 'shifted_log',
              'rank_count_norm_method': None, 'count_cell_norm_method': None}
    assert P.panel_dependent_normalizations(corpus, gt_type) == []
    assert P.panel_dependent_normalizations(None, gt_type) == []
    for key, method, refused in (
            ('count_cell_norm_method', 'read_depth', values),
            ('count_cell_norm_method', 'gene_corrected_read_depth', values),
            ('count_cell_norm_method', 'cell_area', False),
            ('count_gene_norm_method', 'nonzero_mean', False),
            ('count_gene_norm_method', 'seurat_v3', False),
            ('count_count_norm_method', 'pflog1ppf', values),
            ('count_count_norm_method', 'analytic_pearson_residuals', values),
            ('rank_cell_norm_method', 'read_depth', False),
            ('rank_cell_norm_method', 'gene_corrected_read_depth', False),
            ('rank_gene_norm_method', 'nonzero_mean', False),
            ('rank_count_norm_method', 'pflog1ppf', False),
            ('rank_count_norm_method', 'shifted_log', False),
            ('rank_count_norm_method', 'analytic_pearson_residuals', True)):
        found = P.panel_dependent_normalizations({**corpus, key: method},
                                                 gt_type)
        assert found == ([f"data.{key} '{method}'"] if refused else []), (
            key, method)


def test_refused_normalizations_are_the_panel_dependent_ones():
    """
    The normalizations refused with gene-panel subsampling are exactly those
    of TERRA's normalizers under which a gene's value (count_*) or the order
    of a cell's genes (rank_*) differs between a full panel restricted to a
    sub-panel (what subsampling reads) and the sub-panel normalized alone (a
    tokenization of a smaller panel).
    """
    from terra.preprocessors import normalizers as N
    rng = np.random.default_rng(5)
    n_cells, n_genes = 40, 120
    counts = rng.poisson(1.0, (n_cells, n_genes)).astype(np.float32)
    counts[:, :10] += rng.poisson(6.0, (n_cells, 10)).astype(np.float32)
    kept = np.sort(rng.choice(n_genes, 50, replace=False))
    areas = rng.uniform(20, 80, n_cells)
    expressed = counts[:, kept] > 0
    methods = {
        'read_depth': N.normalize_by_read_depth,
        'gene_corrected_read_depth': N.normalize_by_gene_corrected_read_depth,
        'cell_area': lambda x: N.normalize_by_cell_area(x, cell_areas=areas),
        'shifted_log': N.normalize_by_shifted_log,
        # frozen corpus targets, as the tokenizer reads them
        'pflog1ppf': lambda x: N.normalize_by_pflog1ppf(
            x, target_size=300.0, logsum_target=150.0),
        'analytic_pearson_residuals': (
            N.normalize_by_analytic_pearson_residuals),
    }
    cell_level = ('read_depth', 'gene_corrected_read_depth', 'cell_area')

    def dense(y):
        return np.asarray(y.todense() if sp.issparse(y) else y,
                          dtype=np.float64)

    def order(values, cell):
        genes = np.flatnonzero(expressed[cell])
        return genes[np.lexsort((genes, -values[cell, genes]))]

    checked = 0
    for method, normalize in methods.items():
        restricted = dense(normalize(sp.csr_matrix(counts)))[:, kept]
        alone = dense(normalize(sp.csr_matrix(counts[:, kept])))
        level = 'cell' if method in cell_level else 'count'
        # Values
        differ = not np.allclose(restricted[expressed], alone[expressed],
                                 rtol=1e-6, atol=0)
        refused = P.panel_dependent_normalizations(
            {f'count_{level}_norm_method': method}, 'combined')
        assert bool(refused) == differ, (method, 'values')
        # Order (any gt_type)
        differ = any(not np.array_equal(order(restricted, cell),
                                        order(alone, cell))
                     for cell in range(n_cells))
        refused = P.panel_dependent_normalizations(
            {f'rank_{level}_norm_method': method}, 'rank')
        assert bool(refused) == differ, (method, 'order')
        checked += 1
    assert checked == len(methods)


def test_subsampler_settings_are_checked():
    for kwargs in ({'prob': 0}, {'min_ratio': 0}, {'max_ratio': 0.1},
                   {'max_ratio': 1.5}, {'min_index_genes': -1}):
        with pytest.raises(ValueError):
            P.PanelSubsampler(**kwargs)
    # No floor (0) is allowed for the subsampler itself
    assert P.PanelSubsampler(min_index_genes=0).min_index_genes == 0
    # Picklable, with the same draws
    sub = P.PanelSubsampler(seed=7, prob=0.3)
    sub.draw(3, 1)
    clone = pickle.loads(pickle.dumps(sub))
    assert [clone.draw(r, 1) for r in range(50)] == [
        sub.draw(r, 1) for r in range(50)]
    with pytest.raises(ValueError, match='integer lengths'):
        sub.sampler_lengths(np.array([1.5, 2.0]), 0)
    with pytest.raises(ValueError, match=r'\[0, 2\*\*31\)'):
        sub.sampler_lengths(np.array([-1, 2]), 0)


def test_dataset_refusals(corpus):
    sub = P.PanelSubsampler()
    with pytest.raises(ValueError, match='drop_gene_tokens'):
        _cell_dataset(corpus.compact, 256, 10, panel_subsampler=sub,
                      drop_gene_tokens=np.zeros(VOCAB, dtype=bool))
    with pytest.raises(ValueError, match='sampling strategy'):
        _cell_dataset(corpus.compact, 256, 10, panel_subsampler=sub,
                      sampling_strategy='rand_sampling')
    rows = {'gene_tokens': [[2, 3, 0, 0, 4, 5, 6, 0, 0, 0, 0, 0]],
            'gene_expr': [[1.0] * 12], 'n_nonzero_tokens': [5]}
    dataset = datasets.Dataset.from_dict(rows).with_format('torch')
    with pytest.raises(ValueError, match='cell-graph'):
        CellNeighborhoodDataset(
            dataset=dataset, gt_type='combined', cell_pos_enc='segment',
            vocab_size=10, seq_len_cell=4, seq_len_neighborhood=8,
            special_tokens=[], panel_subsampler=sub)
