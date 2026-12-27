"""
Memory-related behaviour of the cell-graph tokenization that must not change
the tokenized rows: the dtypes of the neighborhood arrays of the per-file
dict, the release of each file's dict while `tokenize_data` streams, and the
lean defaults of `tokenize_data`.
"""

import gc
import inspect
import pickle
import weakref

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

datasets = pytest.importorskip('datasets')

from terra.tokenizers import CellGraphTokenizer  # noqa: E402
from terra.tokenizers import cell_tokenizers  # noqa: E402
from terra.tokenizers.cell_tokenizers import (  # noqa: E402
    CellBaseTokenizer, _segment_id_dtype)

N_CELLS = 40
N_GENES = 30
N_NEIGHS = 4
SEQ = 8
MIS = SEQ * (N_NEIGHS + 1)
NEIGH_KEYS = ('gene_tokens_neighborhood', 'gene_expr_neighborhood',
              'seg_tokens_neighborhood')
FORMAT_KEYS = ('gene_tokens_cell', 'gene_expr_cell') + NEIGH_KEYS
# Settings of the variants: the corpus settings (sparse ranking path,
# float32 values), the released-model settings without padding segments for
# empty neighbors, the dense ranking path (float64 values) and the sparse path
# with float64 Pearson-residual values
VARIANTS = {
    'corpus': dict(pad_empty_neighbors=True, stable_rank_ties=True,
                   rank_tie_break_norm_factor='tie_break_mean',
                   eliminate_stored_zeros=True),
    'released': dict(),
    'dense': dict(pad_empty_neighbors=True,
                  rank_count_norm_method='analytic_pearson_residuals',
                  zero_expr_from_raw_counts=True),
    'pearson_values': dict(
        rank_count_norm_method='analytic_pearson_residuals',
        count_count_norm_method='analytic_pearson_residuals'),
}
EXPR_DTYPES = {'corpus': np.float32, 'released': np.float32,
               'dense': np.float64, 'pearson_values': np.float64}


def _write_input(tmp_path, id_offset=20000, n_files=2, n_cells=N_CELLS):
    """
    `n_files` files of `n_cells` cells (long cells, cells without vocabulary genes,
    count-1 ties) in `tmp_path / 'in'`, and their token dictionary (gene ids
    from `id_offset`) and norm factors; returns the tokenizer settings for
    them. Every cell and gene has a count, so Pearson residuals are finite.
    """
    rng = np.random.default_rng(0)
    token_dict = {'<pad>': 0, '<mask>': 1}
    genes = [f'ENSG{i:011d}' for i in range(N_GENES)]
    token_dict.update({g: id_offset + i for i, g in enumerate(genes)})
    for i, key in enumerate(['spv_0_b0', 'spv_0_b1', 'spv_0_b2',
                             'spv_xenium', 'spv_homo_sapiens', 'spv_lung']):
        token_dict[key] = id_offset + N_GENES + i
    with open(tmp_path / 'td.pkl', 'wb') as f:
        pickle.dump(token_dict, f)
    pd.DataFrame({'gene_id': genes,
                  'tie_break_mean': rng.uniform(0.1, 2, N_GENES)}).to_csv(
        tmp_path / 'nf.csv', index=False)
    (tmp_path / 'in').mkdir()
    for k in range(n_files):
        counts = rng.poisson(0.6, (n_cells, N_GENES + 2))
        counts[:6, :N_GENES] = rng.poisson(5, (6, N_GENES))  # > SEQ genes
        counts[20:30, :N_GENES] = rng.random((10, N_GENES)) < 0.4  # ties
        # cells with counts of genes outside the vocabulary only
        counts[[3, 17, 18], :N_GENES] = 0
        counts[[3, 17, 18], N_GENES] = 1
        counts[np.arange(N_GENES + 2) % n_cells, np.arange(N_GENES + 2)] += 1
        counts[:, N_GENES:] = np.maximum(counts[:, N_GENES:], 1)
        adata = ad.AnnData(X=sp.csr_matrix(counts.astype(np.int64)))
        adata.var['ensembl_id'] = genes + ['ENSGNOTVOCAB0', 'ENSGNOTVOCAB1']
        adata.obs['cell_id'] = [f'0_b{k}_{c}' for c in range(n_cells)]
        adata.obsm['spatial'] = rng.uniform(0, 100, (n_cells, 2))
        adata.uns.update(dataset_id='0', batch=f'b{k}', assay='xenium',
                         species='homo_sapiens', tissue='lung')
        adata.write_h5ad(tmp_path / 'in' / f'b{k}.h5ad')
    return dict(rank_cell_norm_method=None, rank_gene_norm_method=None,
                rank_count_norm_method=None, count_cell_norm_method=None,
                count_gene_norm_method=None,
                count_count_norm_method='shifted_log',
                norm_factor_file_path=str(tmp_path / 'nf.csv'),
                model_input_size=MIS, n_neighs=N_NEIGHS,
                token_dictionary_file_path=tmp_path / 'td.pkl')


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    """Input folders and settings for gene ids that fit int16 and int32."""
    out = {}
    for id_offset in (20000, 40000):
        tmp_path = tmp_path_factory.mktemp(f'tokmem_{id_offset}')
        out[id_offset] = (tmp_path, _write_input(tmp_path, id_offset))
    return out


class _Float64Neighbors(CellGraphTokenizer):
    """
    Tokenizer whose per-file dicts hold float64 neighborhood arrays, as before
    they were typed (the parts were hstacked onto float64 `np.array([])`).
    Its values are the typed arrays' values, upcast; that the typed arrays
    hold the neighbors' values exactly is tested separately.
    """
    def _tokenize_adata(self, *args, **kwargs):
        adata_dict = super()._tokenize_adata(*args, **kwargs)
        for key in NEIGH_KEYS:
            adata_dict[key] = [np.asarray(a, dtype=np.float64)
                               for a in adata_dict[key]]
        return adata_dict


def _file_dict(inputs, variant, id_offset=20000, tokenizer=CellGraphTokenizer,
               **kwargs):
    tmp_path, base = inputs[id_offset]
    tk = tokenizer(**{**base, **VARIANTS[variant], **kwargs})
    return tk, tk._tokenize_adata(adata_file_path=tmp_path / 'in' / 'b0.h5ad')


@pytest.mark.parametrize('n_neighs,dtype', [
    (None, np.int32), (4, np.int8), (16, np.int8), (126, np.int8),
    (127, np.int16), (32766, np.int16), (32767, np.int32),
    (2 ** 31 - 2, np.int32), (2 ** 31 - 1, np.int64), (10.0, np.int8),
    (126.5, np.int16)])
def test_segment_id_dtype_holds_every_segment_id(n_neighs, dtype):
    assert _segment_id_dtype(n_neighs) == dtype


@pytest.mark.parametrize('id_offset,token_dtype', [(20000, np.int16),
                                                   (40000, np.int32)])
@pytest.mark.parametrize('variant', list(VARIANTS))
def test_neighborhood_arrays_are_typed(inputs, variant, id_offset,
                                       token_dtype):
    tk, adata_dict = _file_dict(inputs, variant, id_offset)
    assert tk.rank_differs_from_count == (variant == 'dense')
    assert tk.token_dtype == token_dtype
    expected = {'gene_tokens_neighborhood': token_dtype,
                'gene_expr_neighborhood': EXPR_DTYPES[variant],
                'seg_tokens_neighborhood': np.int8}
    for key, dtype in expected.items():
        assert {a.dtype for a in adata_dict[key]} == {np.dtype(dtype)}, key
    n_entries = sum(len(a) for a in adata_dict['gene_tokens_neighborhood'])
    assert n_entries > 0
    for key in NEIGH_KEYS:
        assert [len(a) for a in adata_dict[key]] == [
            len(a) for a in adata_dict['gene_tokens_neighborhood']]
    n_bytes = sum(a.nbytes for key in NEIGH_KEYS for a in adata_dict[key])
    # 24 bytes per entry as float64
    assert n_bytes == n_entries * (np.dtype(token_dtype).itemsize
                                   + np.dtype(EXPR_DTYPES[variant]).itemsize
                                   + 1)


@pytest.mark.parametrize('variant', list(VARIANTS))
def test_neighborhood_arrays_hold_the_neighbors_values_exactly(inputs,
                                                               variant):
    # Every neighborhood value is a value of a cell's own (unrounded) values,
    # every token a token of the cells or padding, and the segment ids of a
    # cell run from 2 without gaps above its number of neighbors
    tk, adata_dict = _file_dict(inputs, variant)
    own_expr = np.concatenate([np.asarray(v, dtype=np.float64)
                               for v in adata_dict['gene_expr_cell']])
    own_tokens = np.concatenate([np.asarray(t, dtype=np.int64)
                                 for t in adata_dict['gene_tokens_cell']])
    neigh_expr = np.concatenate(adata_dict['gene_expr_neighborhood'])
    neigh_tokens = np.concatenate(adata_dict['gene_tokens_neighborhood'])
    if variant == 'pearson_values':
        # the data have values that float32 would round
        assert (neigh_expr != neigh_expr.astype(np.float32)).any()
    # (0 for the padding segments of empty neighbors)
    assert np.isin(neigh_expr.astype(np.float64),
                   np.append(own_expr, 0.0)).all()
    assert np.isin(neigh_tokens.astype(np.int64),
                   np.append(own_tokens, 0)).all()
    for segs in adata_dict['seg_tokens_neighborhood']:
        assert (np.diff(segs.astype(np.int64)) >= 0).all()
        assert len(segs) == 0 or 2 <= segs.min() <= segs.max() <= N_NEIGHS + 1


@pytest.mark.parametrize('storage_format', ['padded', 'compact'])
@pytest.mark.parametrize('id_offset', [20000, 40000])
@pytest.mark.parametrize('variant', list(VARIANTS))
def test_formatted_rows_do_not_depend_on_neighborhood_dtypes(
        inputs, variant, id_offset, storage_format):
    tk, adata_dict = _file_dict(inputs, variant, id_offset,
                                storage_format=storage_format)
    tk64, adata_dict64 = _file_dict(inputs, variant, id_offset,
                                    _Float64Neighbors,
                                    storage_format=storage_format)
    assert {a.dtype for a in adata_dict64['seg_tokens_neighborhood']} == {
        np.dtype(np.float64)}
    for i in range(N_CELLS):
        example = tk._format_examples(
            {key: adata_dict[key][i] for key in adata_dict})
        example64 = tk64._format_examples(
            {key: adata_dict64[key][i] for key in adata_dict64})
        assert list(example) == list(example64)
        for key in example:
            a, b = np.asarray(example[key]), np.asarray(example64[key])
            assert a.dtype == b.dtype, key
            assert a.tobytes() == b.tobytes(), key


def _tokenize(tmp_path, name, settings, tokenizer=CellGraphTokenizer,
              use_generator=True, **kwargs):
    tk = tokenizer(**{**settings, **kwargs})
    tk.tokenize_data(tmp_path / 'in', tmp_path, name,
                     use_generator=use_generator, num_shards=2,
                     cache_directory_path=str(tmp_path / 'cache' / name))
    return datasets.load_from_disk(str(tmp_path / f'{name}.dataset'))


def _assert_same_dataset(a, b):
    assert list(a.features.items()) == list(b.features.items())
    ta, tb = a.data.table.combine_chunks(), b.data.table.combine_chunks()
    assert ta.schema.remove_metadata() == tb.schema.remove_metadata()
    assert ta.equals(tb)


@pytest.mark.parametrize('storage_format', ['padded', 'compact'])
@pytest.mark.parametrize('variant', ['corpus', 'dense'])
def test_tokenize_data_rows_are_unchanged(inputs, variant, storage_format):
    # Every combination of streaming and generator gives the rows that the
    # float64 neighborhood arrays gave with the previous default flags
    tmp_path, base = inputs[20000]
    settings = {**base, **VARIANTS[variant], 'storage_format': storage_format}
    name = f'{variant}_{storage_format}'
    reference = _tokenize(tmp_path, f'{name}_ref', settings,
                          _Float64Neighbors, use_generator=False,
                          stream_per_file=False)
    assert len(reference) == 2 * N_CELLS
    for stream in (False, True):
        for use_generator in (False, True):
            _assert_same_dataset(_tokenize(
                tmp_path, f'{name}_s{int(stream)}g{int(use_generator)}',
                settings, use_generator=use_generator,
                stream_per_file=stream), reference)
    if storage_format == 'compact':
        # Parallel processing with the new defaults (every flag default)
        tk = CellGraphTokenizer(**settings, nproc=2,
                                processing_mode='parallel')
        tk.tokenize_data(tmp_path / 'in', tmp_path, f'{name}_par',
                         cache_directory_path=str(tmp_path / 'cache' / name))
        _assert_same_dataset(datasets.load_from_disk(
            str(tmp_path / f'{name}_par.dataset')), reference)


# Per-file dicts that `_TrackingTokenizer` returned, and the indices of the
# earlier ones that were alive when each file's tokenization started. At
# module level: an attribute of the tokenizer would be hashed with it.
_DICT_REFS = []
_ALIVE_AT_START = []


class _TrackedDict(dict):
    """Dict that can be weakly referenced."""


class _TrackingTokenizer(CellGraphTokenizer):
    def _tokenize_adata(self, *args, **kwargs):
        gc.collect()
        _ALIVE_AT_START.append(
            [i for i, ref in enumerate(_DICT_REFS) if ref() is not None])
        adata_dict = _TrackedDict(super()._tokenize_adata(*args, **kwargs))
        _DICT_REFS.append(weakref.ref(adata_dict))
        return adata_dict


@pytest.mark.parametrize('use_generator', [False, True])
def test_streaming_frees_each_file_dict_before_the_next(tmp_path,
                                                        use_generator):
    settings = _write_input(tmp_path, n_files=3)
    _DICT_REFS.clear()
    _ALIVE_AT_START.clear()
    _tokenize(tmp_path, 'tracked', settings, _TrackingTokenizer,
              use_generator=use_generator, stream_per_file=True,
              **VARIANTS['corpus'], storage_format='compact')
    assert len(_DICT_REFS) == 3
    assert _ALIVE_AT_START == [[], [], []]


def test_tokenize_data_defaults_are_the_lean_settings(inputs):
    tmp_path, base = inputs[20000]
    assert CellGraphTokenizer(**base).stream_per_file is True
    assert inspect.signature(CellBaseTokenizer.tokenize_data).parameters[
        'use_generator'].default is True


@pytest.mark.parametrize('nproc,num_proc', [(1, None), (2, 2)])
def test_map_starts_no_worker_process_for_one_process(inputs, monkeypatch,
                                                      nproc, num_proc):
    tmp_path, base = inputs[20000]
    tk = CellGraphTokenizer(**base, nproc=nproc)
    adata_dict = tk._tokenize_adata(
        adata_file_path=tmp_path / 'in' / 'b0.h5ad')
    calls = []
    original_map = datasets.Dataset.map

    def recording_map(self, function, *args, **kwargs):
        calls.append(kwargs.get('num_proc'))
        # The rows are formatted the same way in either case
        kwargs['num_proc'] = None
        return original_map(self, function, *args, **kwargs)
    monkeypatch.setattr(datasets.Dataset, 'map', recording_map)
    dataset = tk._create_dataset(adata_dict, use_generator=False)
    assert calls == [num_proc]
    assert len(dataset) == N_CELLS


def test_more_neighbors_than_segment_ids_hold_raise(tmp_path, monkeypatch):
    # Not reached with the graphs of construct_neighbor_graph (a cell has at
    # most n_neighs neighbors): int8 stands in for a dtype chosen for fewer
    # neighbors than the graph gives a cell
    settings = _write_input(tmp_path, n_files=1, n_cells=140)
    settings.update(n_neighs=130, model_input_size=2 * 131)
    path = tmp_path / 'in' / 'b0.h5ad'
    adata_dict = CellGraphTokenizer(**settings)._tokenize_adata(
        adata_file_path=path)
    assert {a.dtype for a in adata_dict['seg_tokens_neighborhood']} == {
        np.dtype(np.int16)}
    assert max(a.max() for a in adata_dict['seg_tokens_neighborhood']) == 131
    monkeypatch.setattr(cell_tokenizers, '_segment_id_dtype',
                        lambda n_neighs: np.dtype(np.int8))
    with pytest.raises(ValueError, match='130 neighbors, more than int8'):
        CellGraphTokenizer(**settings)._tokenize_adata(adata_file_path=path)
