"""
Inference on a precomputed evaluation split with a precomputed lengths list:
``data.precomputed_test_split`` (``prepare_dataset``) and
``data.precomputed_test_n_nonzero_tokens`` (``infer``).

``infer`` must return the same AnnData (cells, metadata and every embedding,
bit for bit) as for the test set of ``data.test_batch_ids`` with the lengths
derived from the rows, for compact corpora (also for a model reading a
smaller layout of the rows) and padded ones. The list is checked, and with
it the lengths of the selection are not derived from the rows.
"""

import array
import copy
import importlib
import json
import pickle

import datasets
import numpy as np
import pandas as pd
import pytest

from terra import harmonize_adata, infer, tokenize_adata
from terra.datasets.compact import is_compact, layout_n_nonzero_tokens
from terra.datasets.utils import prepare_dataset, save_precomputed_split
from terra.tokenizers import cell_tokenizers
from terra.tokenizers.params import TOKENIZER_PARAMS_FILE

# The modules (terra.inference exports the function infer under its name)
infer_module = importlib.import_module('terra.inference.infer')
cell_datasets = importlib.import_module('terra.datasets.cell_datasets')

# The sections of the corpus in its row order (batch ids 'ds1_<batch>') and
# their numbers of cells; the evaluated batches
SECTIONS = {'b0': 30, 'b1': 24, 'b2': 18}
EVAL_BATCHES = ['ds1_b0', 'ds1_b2']
# A model reading 3 segments x 8 genes of the 4 x 16 rows of the corpus
SLICED = {'model_input_size': 24, 'n_neighs': 2, 'seq_len_cell': 8,
          'seq_len_neighborhood': 16, 'n_segments': 3,
          'truncate_neighbors': True, 'tokenized_seq_len_cell': 16}


class _CompactCellGraphTokenizer(cell_tokenizers.CellGraphTokenizer):
    def __init__(self, **kwargs):
        super().__init__(storage_format='compact', **kwargs)


@pytest.fixture(scope='module')
def corpora(tiny, tmp_path_factory):
    """
    Per (model, storage format): the sections tokenized for the model,
    concatenated and saved in 3 shards with a tokenizer record, and the
    folder of the harmonized sections that `infer` reads the metadata from.
    """
    root = tmp_path_factory.mktemp('eval_inputs')
    out = {}
    for name in ('112M', '96M'):
        bundle = tiny.bundle(name)
        config = tiny.configs[name]['data']
        raw = root / f'raw_{name}'
        raw.mkdir()
        harmonized = []
        for k, (batch, n_cells) in enumerate(SECTIONS.items()):
            adata = tiny.adata(n_cells=n_cells, seed=k,
                               uns=dict(tiny.uns, batch=batch))
            cell_ids = [f'ds1_{batch}_c{i}' for i in range(n_cells)]
            adata.obs_names = cell_ids
            adata.obs['cell_id'] = cell_ids
            harmonized.append(harmonize_adata(
                adata,
                gene_mapping_dict_file_path=str(
                    bundle / 'ensembl_dictionary.pkl'),
                min_genes_per_cell=0, min_cells_per_gene=0))
            harmonized[-1].write_h5ad(raw / f'{batch}.h5ad')
        for fmt in ('padded', 'compact'):
            parts = []
            for batch, adata in zip(SECTIONS, harmonized):
                with pytest.MonkeyPatch.context() as m:
                    if fmt == 'compact':
                        m.setattr(cell_tokenizers, 'CellGraphTokenizer',
                                  _CompactCellGraphTokenizer)
                    parts.append(tokenize_adata(
                        adata.copy(), model_folder_path=str(bundle),
                        cache_directory_path=str(
                            root / f'cache_{name}_{fmt}_{batch}'),
                        nproc=1, processing_mode='sequential').with_format(
                            None))
            path = root / f'corpus_{name}_{fmt}.dataset'
            datasets.concatenate_datasets(parts).save_to_disk(str(path),
                                                              num_shards=3)
            record = {'tokenizer': 'CellGraphTokenizer',
                      'model_input_size': config['model_input_size'],
                      'n_neighs': config['n_neighs']}
            if fmt == 'compact':
                record['storage_format'] = 'compact'
            (path / TOKENIZER_PARAMS_FILE).write_text(json.dumps(record))
            corpus = datasets.load_from_disk(str(path))
            assert is_compact(corpus) == (fmt == 'compact')
            assert len(corpus.cache_files) == 3
            out[(name, fmt)] = (path, raw)
    return out


def _model(tiny, name):
    """Bundle and config of the model `name` ('112M', '96M' or 'sliced')."""
    if name == 'sliced':
        config = copy.deepcopy(tiny.configs['112M'])
        config['data'].update(SLICED)
        return tiny.bundle('112M_sliced', config), config
    return tiny.bundle(name), tiny.configs[name]


def _layout(config):
    """The layout the cell dataset reads (CellBaseDataset)."""
    data = config['data']
    seq_len_cell = data['seq_len_cell']
    return dict(
        seq_len_cell=seq_len_cell,
        n_segments=int((seq_len_cell + data['seq_len_neighborhood'])
                       / seq_len_cell),
        tokenized_seq_len_cell=data.get('tokenized_seq_len_cell')
        or seq_len_cell,
        truncate_neighbors=data.get('truncate_neighbors', False))


def _args(config, bundle, corpus_path, raw, **data):
    args = copy.deepcopy(config)
    args['data'].update({
        'tokenized_data_folder_path': str(corpus_path),
        'token_dict_folder_path': str(bundle / 'token_dictionary.pkl'),
        'raw_data_folder_path': str(raw), 'batch_size': 8,
        'pin_memory': False, 'num_workers': 0, **data})
    args['state'] = {'read_checkpoint': 'model_checkpoint.pt',
                     'write_tag': 'terra'}
    return args


def _eval_inputs(corpus_path, folder, layout=None):
    """
    The evaluation split of `EVAL_BATCHES` and, with a layout, the lengths
    list of its rows, as terra-reproducibility's save_eval_splits.py writes
    them: the rows found per batch id, the lengths of each corpus row in the
    layout (they depend only on the row), taken at the split's rows.
    """
    corpus = datasets.load_from_disk(str(corpus_path))
    rows = [i for i, cell_id in enumerate(corpus['cell_id'])
            if '_'.join(cell_id.split('_')[:2]) in EVAL_BATCHES]
    split_path = folder / 'eval_split.pkl'
    save_precomputed_split(corpus, rows, split_path)
    if layout is None:
        return rows, split_path, None
    if is_compact(corpus):
        lengths = layout_n_nonzero_tokens(corpus, **layout)[rows]
        # The lengths the cell dataset derives for the selection
        assert lengths.tolist() == layout_n_nonzero_tokens(
            corpus.select(rows), **layout).tolist()
    else:
        lengths = np.asarray(corpus['n_nonzero_tokens'])[rows]
    lengths_path = folder / 'eval_lengths.pkl'
    with open(lengths_path, 'wb') as f:
        pickle.dump(array.array('i', lengths.tolist()), f)
    return rows, split_path, lengths_path


def _run(args, bundle):
    _, _, test = prepare_dataset(copy.deepcopy(args))
    return infer(args=copy.deepcopy(args), dataset=test,
                 load_folder_path=str(bundle), include_spatial_cell_emb=True)


def _assert_same_adata(a, b):
    assert list(a.obs_names) == list(b.obs_names)
    pd.testing.assert_frame_equal(a.obs, b.obs)
    assert list(a.obsm) == list(b.obsm)
    for key in a.obsm:
        x, y = np.asarray(a.obsm[key]), np.asarray(b.obsm[key])
        assert x.dtype == y.dtype and x.shape == y.shape, key
        assert np.array_equal(x, y), key
    assert list(a.uns) == list(b.uns)


class _Spy:
    """Records the keyword arguments of the calls of a function."""

    def __init__(self, function):
        self.function, self.calls = function, []

    def __call__(self, *args, **kwargs):
        self.calls.append(kwargs)
        return self.function(*args, **kwargs)


@pytest.mark.parametrize('model,corpus_model,fmt', [
    ('112M', '112M', 'compact'), ('96M', '96M', 'compact'),
    ('sliced', '112M', 'compact'), ('112M', '112M', 'padded')])
def test_infer_with_eval_inputs_equals_test_batch_ids(
        tiny, corpora, tmp_path, monkeypatch, model, corpus_model, fmt):
    bundle, config = _model(tiny, model)
    corpus_path, raw = corpora[(corpus_model, fmt)]
    rows, split_path, lengths_path = _eval_inputs(corpus_path, tmp_path,
                                                  _layout(config))
    spy = _Spy(infer_module.init_cell_dataset)
    monkeypatch.setattr(infer_module, 'init_cell_dataset', spy)
    # (a) today's path: the rows of the batches, the lengths from the rows
    expected = _run(_args(config, bundle, corpus_path, raw,
                          test_batch_ids=EVAL_BATCHES), bundle)
    # (b) the evaluation split, (c) and its lengths list (with the keys that
    # test_model_checkpoint.py sets)
    with_split = _args(config, bundle, corpus_path, raw,
                       test_batch_ids=EVAL_BATCHES,
                       precomputed_test_split=str(split_path))
    split_only = _run(with_split, bundle)
    with_lengths = copy.deepcopy(with_split)
    with_lengths['data']['precomputed_test_n_nonzero_tokens'] = str(
        lengths_path)
    if fmt == 'compact':
        # The lengths of the selection are not derived from its rows
        def derived(*args, **kwargs):
            raise AssertionError('the lengths were derived from the rows')
        monkeypatch.setattr(cell_datasets, 'layout_n_nonzero_tokens', derived)
    both = _run(with_lengths, bundle)

    corpus = datasets.load_from_disk(str(corpus_path))
    assert list(expected.obs_names) == [corpus['cell_id'][r] for r in rows]
    assert len(expected) == SECTIONS['b0'] + SECTIONS['b2']
    _assert_same_adata(split_only, expected)
    _assert_same_adata(both, expected)
    # Without the key the cell dataset gets no list, as before
    lists = [call['n_nonzero_tokens_list'] for call in spy.calls]
    assert lists[0] == [] and lists[1] == []
    with open(lengths_path, 'rb') as f:
        assert list(lists[2]) == list(pickle.load(f))


def test_derived_lengths_without_the_list(tiny, corpora, tmp_path,
                                          monkeypatch):
    # What the list replaces: without it, the cell dataset derives the
    # lengths of the selection from its rows (the call that the test above
    # makes fail when the list is given)
    bundle, config = _model(tiny, '112M')
    corpus_path, raw = corpora[('112M', 'compact')]
    rows, split_path, _ = _eval_inputs(corpus_path, tmp_path)
    spy = _Spy(cell_datasets.layout_n_nonzero_tokens)
    monkeypatch.setattr(cell_datasets, 'layout_n_nonzero_tokens', spy)
    adata = _run(_args(config, bundle, corpus_path, raw,
                       precomputed_test_split=str(split_path),
                       precomputed_test_n_nonzero_tokens=None), bundle)
    assert len(adata) == len(rows) and len(spy.calls) == 1


def test_lengths_list_is_checked(tiny, corpora, tmp_path):
    corpus_path, raw = corpora[('112M', 'compact')]
    bundle, config = _model(tiny, '112M')
    rows, split_path, lengths_path = _eval_inputs(corpus_path, tmp_path,
                                                  _layout(config))
    with open(lengths_path, 'rb') as f:
        lengths = pickle.load(f)
    # A list of another selection of cells
    short_path = tmp_path / 'short.pkl'
    with open(short_path, 'wb') as f:
        pickle.dump(lengths[:-1], f)
    args = _args(config, bundle, corpus_path, raw,
                 precomputed_test_split=str(split_path),
                 precomputed_test_n_nonzero_tokens=str(short_path))
    with pytest.raises(ValueError, match='47 entries, but the dataset has 48'):
        _run(args, bundle)
    # The list of the full rows, given for a model that reads fewer
    # neighbours and genes
    sliced_bundle, sliced_config = _model(tiny, 'sliced')
    corpus = datasets.load_from_disk(str(corpus_path))
    assert layout_n_nonzero_tokens(
        corpus, **_layout(sliced_config))[rows].tolist() != list(lengths)
    args = _args(sliced_config, sliced_bundle, corpus_path, raw,
                 precomputed_test_split=str(split_path),
                 precomputed_test_n_nonzero_tokens=str(lengths_path))
    with pytest.raises(ValueError, match='does not hold the lengths'):
        _run(args, sliced_bundle)


def test_padded_lengths_list_is_used_and_checked(tiny, corpora, tmp_path,
                                                 monkeypatch):
    corpus_path, raw = corpora[('112M', 'padded')]
    bundle, config = _model(tiny, '112M')
    _, split_path, lengths_path = _eval_inputs(corpus_path, tmp_path,
                                               _layout(config))
    with open(lengths_path, 'rb') as f:
        lengths = pickle.load(f)
    datasets_made = []
    init = infer_module.init_cell_dataset

    def init_cell_dataset(**kwargs):
        datasets_made.append(init(**kwargs))
        return datasets_made[-1]
    monkeypatch.setattr(infer_module, 'init_cell_dataset', init_cell_dataset)
    args = _args(config, bundle, corpus_path, raw,
                 precomputed_test_split=str(split_path),
                 precomputed_test_n_nonzero_tokens=str(lengths_path))
    _run(args, bundle)
    assert list(datasets_made[0].n_nz_tokens) == list(lengths)
    with open(tmp_path / 'long.pkl', 'wb') as f:
        pickle.dump(array.array('i', list(lengths) + [5]), f)
    args['data']['precomputed_test_n_nonzero_tokens'] = str(
        tmp_path / 'long.pkl')
    with pytest.raises(ValueError, match='49 entries, but the dataset has 48'):
        _run(args, bundle)


# --------------------------------------------------------------------------
# With a training-gene list: the split selects the rows, the list drops genes
# within them (terra.tokenizers.training_genes)
# --------------------------------------------------------------------------

@pytest.mark.parametrize('model,corpus_model,fmt', [
    ('112M', '112M', 'compact'), ('sliced', '112M', 'compact'),
    ('112M', '112M', 'padded')])
def test_training_genes_with_eval_inputs(tiny, corpora, tmp_path,
                                         monkeypatch, model, corpus_model,
                                         fmt):
    from terra.tokenizers.training_genes import UNS_KEY, write_training_genes
    bundle, config = _model(tiny, model)
    corpus_path, raw = corpora[(corpus_model, fmt)]
    layout = _layout(config)
    rows, split_path, lengths_path = _eval_inputs(corpus_path, tmp_path,
                                                  layout)
    # Two thirds of the toy vocabulary were trained
    genes = [f'ENSG{i + 1:011d}' for i in range(60) if i % 3 != 1]
    list_path = tmp_path / 'training_genes.json'
    write_training_genes(list_path, genes, source={'method': 'explicit'})
    made = []
    init = infer_module.init_cell_dataset

    def init_cell_dataset(**kwargs):
        made.append(init(**kwargs))
        return made[-1]
    monkeypatch.setattr(infer_module, 'init_cell_dataset', init_cell_dataset)

    def run(args, **kwargs):
        _, _, test = prepare_dataset(copy.deepcopy(args))
        return infer(args=copy.deepcopy(args), dataset=test,
                     load_folder_path=str(bundle),
                     include_spatial_cell_emb=True, **kwargs)

    # (a) the rows of the test batches, their lengths derived from the rows
    expected = run(_args(config, bundle, corpus_path, raw,
                         test_batch_ids=EVAL_BATCHES),
                   training_genes=str(list_path))
    # (b) the evaluation split and its lengths list
    with_inputs = _args(config, bundle, corpus_path, raw,
                        test_batch_ids=EVAL_BATCHES,
                        precomputed_test_split=str(split_path),
                        precomputed_test_n_nonzero_tokens=str(lengths_path))
    both = run(with_inputs, training_genes=str(list_path))
    _assert_same_adata(both, expected)
    a, b = both.uns[UNS_KEY], expected.uns[UNS_KEY]
    assert a['applied'] and a['n_excluded_genes'] > 0
    assert a['n_rows'] == len(rows)
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key
    # The list drops genes the rows hold: the embeddings are not those of
    # all genes
    every_gene = run(with_inputs)
    assert UNS_KEY not in every_gene.uns
    keys = [key for key in both.obsm if '_emb_layer_' in key]
    assert keys and not all(np.array_equal(both.obsm[key],
                                           every_gene.obsm[key])
                            for key in keys)
    # The lengths list counts the genes stored in the rows' layout, also the
    # ones the training-gene list leaves out when the rows are read: the cell
    # dataset is given it as it is (and checks it against the stored rows),
    # and inference does not group the cells by length
    with open(lengths_path, 'rb') as f:
        lengths = np.asarray(list(pickle.load(f)))
    assert list(made[1].n_nz_tokens) == lengths.tolist()
    read = np.array([int((made[1][i]['tokens'] != 0).sum())
                     for i in range(len(made[1]))])
    assert (read <= lengths).all() and (read < lengths).any()
