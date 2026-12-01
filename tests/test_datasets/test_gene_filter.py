"""
Genes left out of tokenized rows (``drop_gene_tokens``,
``terra.datasets.gene_filter``): each stored segment loses the genes and its
other entries move up. On the corpus layout (16 x 512, compact, read as
fewer genes and neighbours) this must give the model input of a tokenization
with the kept genes only, except in the read segments that the scan flags as
short, whose input is a strict prefix of it. The decision which genes to
leave out can differ per row (a function of the row) or be given per stored
entry; it gives the same items as the same decision given as one table.
"""

import pickle

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import torch

datasets = pytest.importorskip('datasets')

from terra.datasets.cell_datasets import (CellGraphDataset,
                                          CellNeighborhoodDataset)
from terra.datasets.compact import compact_row, expand_compact_item
from terra.datasets.gene_filter import (drop_entries_compact,
                                        drop_entries_padded,
                                        drop_tokens_compact,
                                        drop_tokens_padded, scan_dataset,
                                        token_lut)
from terra.tokenizers import CellGraphTokenizer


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
# The two filters
# --------------------------------------------------------------------------

def _random_row(rng, n_segments, seg_len):
    tokens = np.zeros(n_segments * seg_len, dtype=np.int64)
    values = np.zeros(n_segments * seg_len)
    for s in range(n_segments):
        n = int(rng.choice([0, seg_len, rng.integers(1, seg_len)]))
        tokens[s * seg_len:s * seg_len + n] = rng.choice(
            np.arange(2, 60), n, replace=False)
        values[s * seg_len:s * seg_len + n] = np.float32(rng.random(n))
        if n > 2:
            tokens[s * seg_len + 1] = 0   # padding between genes
    return tokens, values


@pytest.mark.parametrize('seed', range(20))
def test_compact_and_padded_filters_agree(seed):
    rng = np.random.default_rng(seed)
    n_segments, seg_len = 5, 8
    mis = n_segments * seg_len
    tokens, values = _random_row(rng, n_segments, seg_len)
    drop = np.zeros(70, dtype=bool)
    drop[rng.choice(np.arange(2, 60), 25, replace=False)] = True
    t, v, lengths = compact_row(tokens, values, n_segments, mis, np.int16)
    compact = {'gene_tokens': t, 'gene_expr': v, 'segment_lengths': lengths,
               'model_input_size': np.int32(mis)}
    expand_compact_item(drop_tokens_compact(compact, drop))
    padded = {'gene_tokens': torch.as_tensor(tokens),
              'gene_expr': torch.as_tensor(values, dtype=torch.float32)}
    drop_tokens_padded(padded, drop, window=seg_len)
    assert torch.equal(compact['gene_tokens'], padded['gene_tokens'])
    assert torch.equal(_bits(compact['gene_expr']),
                       _bits(padded['gene_expr']))
    # No dropped gene is left, the kept entries keep their order per segment
    out = padded['gene_tokens'].numpy().reshape(n_segments, seg_len)
    assert not drop[out].any()
    for s in range(n_segments):
        segment = tokens[s * seg_len:(s + 1) * seg_len]
        kept = segment[~drop[segment]]
        last = np.flatnonzero(kept)
        kept = kept[:last[-1] + 1] if len(last) else kept[:0]
        assert out[s, :len(kept)].tolist() == kept.tolist()
        assert not out[s, len(kept):].any()


@pytest.mark.parametrize('seed', range(10))
def test_entry_masks_equal_lookup_tables(seed):
    # The decision per stored entry (e.g. made for one row) gives the row of
    # the same decision as a table; a mask that marks padding keeps it
    rng = np.random.default_rng(100 + seed)
    n_segments, seg_len = 4, 8
    mis = n_segments * seg_len
    tokens, values = _random_row(rng, n_segments, seg_len)
    drop = token_lut(rng.choice(np.arange(2, 60), 20, replace=False), 70)
    t, v, lengths = compact_row(tokens, values, n_segments, mis, np.int16)

    def compact():
        return {'gene_tokens': t.copy(), 'gene_expr': v.copy(),
                'segment_lengths': lengths.copy(),
                'model_input_size': np.int32(mis)}

    def padded():
        return {'gene_tokens': torch.as_tensor(tokens),
                'gene_expr': torch.as_tensor(values, dtype=torch.float32)}

    by_table = expand_compact_item(drop_tokens_compact(compact(), drop))
    by_mask = expand_compact_item(drop_entries_compact(
        compact(), drop[t] | (t == 0)))
    _assert_same(by_table, by_mask)
    by_table = drop_tokens_padded(padded(), drop, window=seg_len)
    by_mask = drop_entries_padded(padded(), drop[tokens] | (tokens == 0),
                                  window=seg_len)
    _assert_same(by_table, by_mask)
    with pytest.raises(ValueError, match='shape'):
        drop_entries_padded(padded(), np.zeros(3, dtype=bool), seg_len)


def test_token_lut():
    lut = token_lut([5, 0, 3, 5], 8)
    assert lut.tolist() == [False, False, False, True, False, True, False,
                            False]
    assert not token_lut(np.array([], dtype=np.int64), 4).any()
    with pytest.raises(ValueError, match='outside'):
        token_lut([8], 8)


def test_padded_filter_with_segment_bounds():
    # Cell-neighborhood rows: nothing moves between the two segments
    tokens = torch.tensor([5, 6, 7, 0, 8, 9, 10, 11, 12, 0, 0, 0])
    values = torch.arange(12, dtype=torch.float32)
    drop = np.zeros(20, dtype=bool)
    drop[[5, 9]] = True
    item = drop_tokens_padded({'gene_tokens': tokens.clone(),
                               'gene_expr': values.clone()}, drop,
                              window=[0, 4, 10])
    assert item['gene_tokens'].tolist() == [6, 7, 0, 0, 8, 10, 11, 12, 0, 0,
                                            0, 0]
    assert item['gene_expr'].tolist() == [1, 2, 3, 0, 4, 6, 7, 8, 9, 0,
                                          10, 11]


def test_filters_refuse_tokens_outside_the_table():
    drop = np.zeros(10, dtype=bool)
    with pytest.raises(ValueError, match='another token dictionary'):
        drop_tokens_padded({'gene_tokens': torch.tensor([3, 12])}, drop, 2)
    with pytest.raises(ValueError, match='multiple'):
        drop_tokens_padded({'gene_tokens': torch.tensor([3, 2, 1])},
                           np.ones(10, dtype=bool), 2)


# --------------------------------------------------------------------------
# The corpus layout: drop + refill equals a tokenization with the kept genes
# --------------------------------------------------------------------------

PROD_NEIGHS, PROD_SEQ = 16, 512
N_CELLS, N_GENES = 48, 700
# (seq_len_cell, n_neighs) read from the stored 512 x 16 layout
LAYOUTS = [(256, 10), (256, 6), (256, 16), (512, 16)]
RICH, POOR = (0, 1, 2), (3, 4)


def _trained_mask(rng):
    trained = np.zeros(N_GENES, dtype=bool)
    trained[rng.choice(N_GENES, 420, replace=False)] = True
    return trained


@pytest.fixture(scope='module')
def corpus(tmp_path_factory):
    """
    The corpus settings at 16 x 512 for 48 cells of 700 genes, 420 of them
    trained: cells whose 512 stored genes hold more than 256 trained genes
    (refilled when read as 256), cells whose stored genes hold fewer (short
    segments), sparse, tied and empty cells. Tokenized without (padded and
    compact) and with the restriction to the trained genes.
    """
    import pandas as pd
    tmp_path = tmp_path_factory.mktemp('gene_filter')
    rng = np.random.default_rng(11)
    genes = [f'ENSG{i:011d}' for i in range(N_GENES)]
    trained = _trained_mask(rng)
    token_dict = {'<pad>': 0, '<mask>': 1}
    token_dict.update({g: 2 + i for i, g in enumerate(genes)})
    for name in ('spv_0_b0', 'spv_xenium', 'spv_homo_sapiens', 'spv_lung'):
        token_dict[name] = len(token_dict)
    with open(tmp_path / 'td.pkl', 'wb') as f:
        pickle.dump(token_dict, f)
    pd.DataFrame({'gene_id': genes,
                  'tie_break_mean': rng.uniform(0.1, 2, N_GENES)}).to_csv(
        tmp_path / 'nf.csv', index=False)
    counts = rng.poisson(0.05, (N_CELLS, N_GENES))
    for c in RICH:      # ~300 trained genes among the top 512
        counts[c] = rng.poisson(4, N_GENES) + 1
    for c in POOR:      # the trained genes rank last: ~230 in the top 512
        counts[c] = np.where(trained, 1, rng.poisson(4, N_GENES) + 2)
    counts[5:10] = rng.random((5, N_GENES)) < 0.55   # ~385 genes, all tied
    counts[[12, 30]] = 0                             # empty cells
    counts[13] = np.where(trained, 0, counts[13] + 1)   # untrained genes only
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
    trained_genes = [g for g, t in zip(genes, trained) if t]

    def tokenize(name, **kwargs):
        tk = CellGraphTokenizer(**settings, **kwargs)
        tk.tokenize_data(tmp_path / 'in', tmp_path, name,
                         use_generator=False,
                         cache_directory_path=str(tmp_path / 'cache' / name))
        return datasets.load_from_disk(str(tmp_path / f'{name}.dataset'))

    out = {'padded': tokenize('padded'),
           'compact': tokenize('compact', storage_format='compact'),
           'restricted': tokenize('restricted', storage_format='compact',
                                  restrict_to_genes=trained_genes),
           'restricted_padded': tokenize('restricted_padded',
                                         restrict_to_genes=trained_genes)}
    drop = np.zeros(len(token_dict), dtype=bool)
    drop[[token_dict[g] for g, t in zip(genes, trained) if not t]] = True
    out['drop'] = drop
    out['trained_genes'] = trained_genes
    return out


def _cell_dataset(dataset, seq_len_cell, n_neighs, **kwargs):
    return CellGraphDataset(
        dataset=dataset.with_format('torch'), gt_type='combined',
        cell_pos_enc='coord', vocab_size=706, seq_len_cell=seq_len_cell,
        seq_len_neighborhood=seq_len_cell * n_neighs, special_tokens=[],
        include_cell_id=True, truncate_neighbors=n_neighs != PROD_NEIGHS,
        tokenized_seq_len_cell=PROD_SEQ, **kwargs)


def _short_segments(compact, drop, seq_len_cell, n_neighs):
    """
    Per row, the read segments (in the order the cell dataset reads them:
    the cell, then the neighbours whose segment keeps a gene) whose stored
    segment was full and keeps fewer genes than are read.
    """
    rows = compact.with_format('numpy')
    out = []
    for tokens, lengths in zip(rows['gene_tokens'],
                               rows['segment_lengths']):
        starts = np.cumsum(lengths) - lengths
        short, block = set(), 0
        for s in range(n_neighs + 1):
            stored = tokens[starts[s]:starts[s] + lengths[s]]
            kept = stored[~drop[stored]]
            if s > 0 and not kept.any():
                continue   # an empty neighbour segment is skipped
            if lengths[s] == PROD_SEQ and len(kept) < seq_len_cell:
                short.add(block)
            block += 1
        out.append(short)
    return out


def test_fixture_exercises_refill_and_short_segments(corpus):
    rows = corpus['compact'].with_format('numpy')
    drop = corpus['drop']
    kept_in_full = []
    for tokens, lengths in zip(rows['gene_tokens'],
                               rows['segment_lengths']):
        if lengths[0] == PROD_SEQ:
            kept_in_full.append(int((~drop[tokens[:PROD_SEQ]]).sum()))
    # Refilled (more than 256 trained among the stored 512) and short ones
    assert any(n > 256 for n in kept_in_full)
    assert any(0 < n < 256 for n in kept_in_full)


@pytest.mark.parametrize('seq_len_cell,n_neighs', LAYOUTS)
def test_drop_and_refill_equals_restricted_tokenization(corpus, seq_len_cell,
                                                        n_neighs):
    drop = corpus['drop']
    filtered_compact = _cell_dataset(corpus['compact'], seq_len_cell,
                                     n_neighs, drop_gene_tokens=drop)
    filtered_padded = _cell_dataset(corpus['padded'], seq_len_cell,
                                    n_neighs, drop_gene_tokens=drop)
    restricted = _cell_dataset(corpus['restricted'], seq_len_cell, n_neighs)
    restricted_padded = _cell_dataset(corpus['restricted_padded'],
                                      seq_len_cell, n_neighs)
    shorts = _short_segments(corpus['compact'], drop, seq_len_cell, n_neighs)
    n_short = n_equal_rows = 0
    for i in range(len(restricted)):
        a, b = filtered_compact[i], restricted[i]
        # Compact and padded rows give the same inputs under the filter, as
        # without it
        _assert_same(a, filtered_padded[i])
        _assert_same(b, restricted_padded[i])
        assert not drop[a['tokens'].numpy()].any()
        if not shorts[i]:
            _assert_same(a, b)
            n_equal_rows += 1
            continue
        # Short segments: the same genes, order and values, but fewer
        n_blocks = len(a['tokens']) // seq_len_cell
        for block in range(n_blocks):
            cols = slice(block * seq_len_cell, (block + 1) * seq_len_cell)
            ta, tb = a['tokens'][cols], b['tokens'][cols]
            va, vb = a['values'][cols], b['values'][cols]
            if block in shorts[i]:
                n = int((ta != 0).sum())
                assert 0 < n < int((tb != 0).sum())
                assert torch.equal(ta[:n], tb[:n])
                assert torch.equal(_bits(va[:n]), _bits(vb[:n]))
                assert not ta[n:].any()
                n_short += 1
            else:
                assert torch.equal(ta, tb)
                assert torch.equal(_bits(va), _bits(vb))
        for key in ('rel_x_coords', 'rel_y_coords', 'segments', 'positions'):
            same = (a[key] == b[key]) | (a['tokens'] == 0) | (b['tokens'] == 0)
            assert bool(same.all()), key
    # Read as 512, every full segment that loses a gene is short (no refill)
    assert n_short > 0 and (n_equal_rows > 0 or seq_len_cell == PROD_SEQ)
    # The scan counts exactly the short read segments
    scan = scan_dataset(corpus['compact'], drop, seq_len_cell=seq_len_cell,
                        window=PROD_SEQ,
                        n_read_segments=(n_neighs + 1
                                         if n_neighs != PROD_NEIGHS else None))
    assert scan['n_read_segments_short'] == n_short
    padded_scan = scan_dataset(
        corpus['padded'], drop, seq_len_cell=seq_len_cell, window=PROD_SEQ,
        n_read_segments=(n_neighs + 1 if n_neighs != PROD_NEIGHS else None))
    for key in ('n_rows', 'n_read_segments', 'n_read_segments_changed',
                'n_read_segments_short', 'mean_genes_per_read_window_before',
                'mean_genes_per_read_window_after'):
        assert scan[key] == padded_scan[key], key
    assert np.array_equal(scan['dataset_tokens'],
                          padded_scan['dataset_tokens'])
    assert np.array_equal(scan['excluded_n_cells'],
                          padded_scan['excluded_n_cells'])


def test_scan_of_the_corpus(corpus):
    drop = corpus['drop']
    scan = scan_dataset(corpus['compact'], drop, seq_len_cell=256,
                        window=PROD_SEQ, n_read_segments=11)
    rows = corpus['compact'].with_format('numpy')
    first = [t[:l[0]] for t, l in zip(rows['gene_tokens'],
                                       rows['segment_lengths'])]
    stored = np.unique(np.concatenate(first))
    assert np.array_equal(scan['dataset_tokens'], stored[stored != 0])
    excluded = np.unique(np.concatenate([t[drop[t]] for t in first]))
    assert np.array_equal(scan['excluded_tokens'], excluded)
    n_cells = [sum(int(tok in t) for t in first) for tok in excluded]
    assert scan['excluded_n_cells'].tolist() == n_cells
    assert scan['n_rows'] == N_CELLS
    assert scan['n_read_segments'] == N_CELLS * 11
    assert 0 < scan['n_read_segments_short'] < scan['n_read_segments_changed']
    assert (scan['mean_genes_per_read_window_after']
            < scan['mean_genes_per_read_window_before'])
    # A selection with an indices mapping scans the selected rows only
    selected = corpus['compact'].select([40, 3, 17])
    part = scan_dataset(selected, drop, seq_len_cell=256, window=PROD_SEQ,
                        n_read_segments=11, batch_rows=2)
    assert part['n_rows'] == 3 and part['n_read_segments'] == 33
    sub = np.unique(np.concatenate([first[i] for i in (40, 3, 17)]))
    assert np.array_equal(part['dataset_tokens'], sub[sub != 0])
    empty = scan_dataset(corpus['compact'].select([]), drop,
                         seq_len_cell=256, window=PROD_SEQ)
    assert empty['n_rows'] == 0 and len(empty['dataset_tokens']) == 0


@pytest.mark.parametrize('fmt', ['compact', 'padded'])
def test_scan_counts_the_cells_the_drop_empties(corpus, fmt):
    # Cell 13 expresses untrained genes only; dropping every gene empties
    # all rows (cells 12 and 30 were empty before)
    everything = np.ones_like(corpus['drop'])
    everything[0] = False
    for drop in (corpus['drop'], everything):
        scan = scan_dataset(corpus[fmt], drop, seq_len_cell=256,
                            window=PROD_SEQ)
        plain = _cell_dataset(corpus[fmt], 256, PROD_NEIGHS)
        dropped = _cell_dataset(corpus[fmt], 256, PROD_NEIGHS,
                                drop_gene_tokens=drop)
        cell = every = 0
        for i in range(len(plain)):
            before, after = plain[i]['tokens'], dropped[i]['tokens']
            cell += bool(before[:256].any() and not after[:256].any())
            every += bool(before.any() and not after.any())
        assert scan['n_rows_cell_emptied'] == cell
        assert scan['n_rows_all_emptied'] == every
    assert cell == N_CELLS - 2 and every == N_CELLS
    scan = scan_dataset(corpus[fmt], corpus['drop'], seq_len_cell=256,
                        window=PROD_SEQ)
    assert scan['n_rows_cell_emptied'] == 1
    assert scan['n_rows_all_emptied'] == 0


def test_without_a_filter_items_are_unchanged(corpus):
    nothing = np.zeros_like(corpus['drop'])
    for name in ('compact', 'padded'):
        plain = _cell_dataset(corpus[name], 256, 10)
        none = _cell_dataset(corpus[name], 256, 10, drop_gene_tokens=None)
        empty = _cell_dataset(corpus[name], 256, 10, drop_gene_tokens=nothing)
        for i in range(len(plain)):
            _assert_same(plain[i], none[i])
            _assert_same(plain[i], empty[i])


def _half_of_the_genes(size, calls=None):
    """
    A decision per row: half of the genes the row stores (the cell and its
    neighbours), drawn with the row's index as the seed; every fourth row is
    read as stored (`None`).
    """
    def drop(index, row):
        tokens = np.asarray(row['gene_tokens'])
        if calls is not None:
            calls.append((index, tokens.copy()))
        if index % 4 == 3:
            return None
        genes = np.unique(tokens[tokens != 0])
        rng = np.random.default_rng(index)
        return token_lut(rng.choice(genes, len(genes) // 2, replace=False),
                         size)
    return drop


@pytest.mark.parametrize('seq_len_cell,n_neighs', [(256, 10), (512, 16)])
def test_a_decision_per_row(corpus, seq_len_cell, n_neighs):
    # A function of the row gives each row the items of its own table, for
    # compact and padded rows alike (e.g. a random gene subset per training
    # example; the corpus rows are refilled from their stored genes)
    size = len(corpus['drop'])
    stored = corpus['compact'].with_format('numpy')['gene_tokens']
    calls = []
    per_row = {name: _cell_dataset(corpus[name], seq_len_cell, n_neighs,
                                   drop_gene_tokens=_half_of_the_genes(
                                       size, calls if name == 'compact'
                                       else None))
               for name in ('compact', 'padded')}
    plain = _cell_dataset(corpus['compact'], seq_len_cell, n_neighs)
    decide = _half_of_the_genes(size)
    n_changed = 0
    for i in range(len(plain)):
        a = per_row['compact'][i]
        # The function got the row's index and its stored row
        index, tokens = calls[-1]
        assert index == i and np.array_equal(tokens, stored[i])
        _assert_same(a, per_row['padded'][i])
        lut = decide(i, {'gene_tokens': stored[i]})
        if lut is None:
            _assert_same(a, plain[i])
            continue
        # The same genes are left out of the cell and of every neighbour
        assert not lut[a['tokens'].numpy()].any()
        one_table = _cell_dataset(corpus['compact'], seq_len_cell, n_neighs,
                                  drop_gene_tokens=lut)
        _assert_same(a, one_table[i])
        n_changed += not torch.equal(a['tokens'], plain[i]['tokens'])
    assert n_changed > 0


def test_a_decision_per_row_of_a_cell_neighborhood_dataset():
    rows = [([2, 3, 4, 0, 5, 6, 3, 7, 0, 0, 0, 0],
             [4, 3, 2, 0, 9, 8, 7, 6, 0, 0, 0, 0])] * 2
    dataset = _hand_padded(rows)
    kwargs = dict(dataset=dataset, gt_type='combined',
                  cell_pos_enc='segment', vocab_size=10, seq_len_cell=4,
                  seq_len_neighborhood=8, special_tokens=[])
    tables = [token_lut([3, 6], 10), None]
    per_row = CellNeighborhoodDataset(
        **kwargs, drop_gene_tokens=lambda index, row: tables[index])
    _assert_same(per_row[0], CellNeighborhoodDataset(
        **kwargs, drop_gene_tokens=tables[0])[0])
    _assert_same(per_row[1], CellNeighborhoodDataset(**kwargs)[1])


# --------------------------------------------------------------------------
# Rows stored at the read length: drop without refill
# --------------------------------------------------------------------------

def _hand_padded(rows):
    tokens = [r[0] for r in rows]
    values = [[float(v) for v in r[1]] for r in rows]
    dataset = datasets.Dataset.from_dict({
        'gene_tokens': tokens, 'gene_expr': values,
        'n_nonzero_tokens': [sum(t != 0 for t in r) for r in tokens],
        'cell_id': [f'c{i}' for i in range(len(rows))]})
    return dataset.with_format('torch', columns=['gene_tokens', 'gene_expr',
                                                 'n_nonzero_tokens'],
                               output_all_columns=True)


def test_legacy_layout_drops_without_refill():
    # Three segments of 4, read as stored: a window that loses genes is not
    # refilled from outside it, its padding is at the end
    rows = [([2, 3, 4, 5, 6, 7, 0, 0, 8, 9, 10, 11],
             [9, 8, 7, 6, 5, 4, 0, 0, 3, 2, 1, 1]),
            ([3, 0, 0, 0, 4, 5, 6, 7, 2, 3, 0, 0],
             [1, 0, 0, 0, 4, 3, 2, 1, 5, 4, 0, 0])]
    drop = np.zeros(12, dtype=bool)
    drop[[3, 6]] = True
    dataset = _hand_padded(rows)
    cell = CellGraphDataset(dataset=dataset, gt_type='combined',
                            cell_pos_enc='segment', vocab_size=12,
                            seq_len_cell=4, seq_len_neighborhood=8,
                            special_tokens=[], drop_gene_tokens=drop)
    assert cell[0]['tokens'].tolist() == [2, 4, 5, 0, 7, 0, 0, 0,
                                          8, 9, 10, 11]
    assert cell[0]['values'].tolist() == [9, 7, 6, 0, 4, 0, 0, 0,
                                          3, 2, 1, 1]
    # The cell's own segment is empty; the neighbour keeps its place
    assert cell[1]['tokens'].tolist() == [0, 0, 0, 0, 4, 5, 7, 0,
                                          2, 0, 0, 0]
    assert cell[1]['segments'].tolist() == [0, 0, 0, 0, 2, 2, 2, 0,
                                            3, 0, 0, 0]
    scan = scan_dataset(dataset, drop, seq_len_cell=4, window=4)
    assert scan['n_read_segments'] == 6
    assert scan['n_read_segments_changed'] == 5
    # Full windows that lost genes: row 0 segment 0, row 1 segment 1
    assert scan['n_read_segments_short'] == 2
    # Row 1's own segment keeps no gene; its neighbours keep genes
    assert scan['n_rows_cell_emptied'] == 1
    assert scan['n_rows_all_emptied'] == 0
    assert scan['dataset_tokens'].tolist() == [2, 3, 4, 5]
    assert scan['excluded_tokens'].tolist() == [3]
    assert scan['excluded_n_cells'].tolist() == [2]


def test_cell_neighborhood_dataset_filter():
    rows = [([2, 3, 4, 0, 5, 6, 3, 7, 0, 0, 0, 0],
             [4, 3, 2, 0, 9, 8, 7, 6, 0, 0, 0, 0])]
    drop = np.zeros(10, dtype=bool)
    drop[[3, 6]] = True
    dataset = _hand_padded(rows)
    kwargs = dict(dataset=dataset, gt_type='combined',
                  cell_pos_enc='segment', vocab_size=10, seq_len_cell=4,
                  seq_len_neighborhood=8, special_tokens=[])
    item = CellNeighborhoodDataset(**kwargs, drop_gene_tokens=drop)[0]
    # Nothing crosses from the neighborhood into the cell segment
    assert item['tokens'].tolist() == [2, 4, 0, 0, 5, 7, 0, 0, 0, 0, 0, 0]
    assert item['values'].tolist() == [4, 2, 0, 0, 9, 6, 0, 0, 0, 0, 0, 0]
    assert item['segments'].tolist() == [1, 1, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0]
    plain = CellNeighborhoodDataset(**kwargs)[0]
    _assert_same(plain, CellNeighborhoodDataset(
        **kwargs, drop_gene_tokens=np.zeros(10, dtype=bool))[0])
    scan = scan_dataset(dataset, drop, seq_len_cell=4, window=[0, 4, 12],
                        read_lengths=[4, 8])
    assert scan['n_read_segments'] == 2
    assert scan['n_read_segments_changed'] == 2
    assert scan['n_read_segments_short'] == 0
