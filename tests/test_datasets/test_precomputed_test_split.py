"""
Evaluation on a precomputed evaluation split (``data.precomputed_test_split``).

``prepare_dataset`` returns the rows of a split written by
``save_precomputed_split`` as the test set, checked against the dataset like
every precomputed split, instead of finding the rows of
``data.test_batch_ids`` from the cell ids of every row of the dataset. The
test set must be the one ``data.test_batch_ids`` gives for the split's
batches, row for row and in the same format, for padded and compact corpora.
Training refuses the key, and evaluation cells (held out by design) are not
checked against the held-out batches.
"""

import logging
import pickle

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

datasets = pytest.importorskip('datasets')

import terra.datasets.utils as U
from terra.datasets.compact import is_compact
from terra.datasets.utils import prepare_dataset, save_precomputed_split
from terra.tokenizers import CellGraphTokenizer
from terra.tokenizers.params import TOKENIZER_PARAMS_FILE

N_NEIGHS, SEQ = 3, 8
# The sections of the corpus in its row order (one batch each) and their
# numbers of cells. '1002_batch1' is a prefix of '1002_batch15', whose cells
# ('1002_batch15_<c>') are not cells of '1002_batch1'.
BATCHES = {'1002_batch15': 24, '78_batch3': 18, '1002_batch1': 30}
# Evaluated batch sets: rows at the start of the corpus (a contiguous
# selection), at its end, and in two separate blocks (an indices mapping)
EVAL_SETS = [('1002_batch15', '78_batch3'), ('1002_batch1',),
             ('1002_batch1', '1002_batch15')]


def _batch_id(cell_id):
    return '_'.join(cell_id.split('_')[:2])


def _write_sections(tmp_path):
    """
    One h5ad per batch in `in_<batch>/`, the token dictionary and the norm
    factors; returns the tokenizer settings for them.
    """
    n_genes = 30
    genes = [f'ENSG{i:011d}' for i in range(n_genes)]
    token_dict = {'<pad>': 0, '<mask>': 1}
    token_dict.update({gene: 20000 + i for i, gene in enumerate(genes)})
    for name in [f'spv_{batch}' for batch in BATCHES] + [
            'spv_xenium', 'spv_homo_sapiens', 'spv_lung']:
        token_dict[name] = 30000 + len(token_dict)
    with open(tmp_path / 'td.pkl', 'wb') as f:
        pickle.dump(token_dict, f)
    rng = np.random.default_rng(0)
    pd.DataFrame({'gene_id': genes,
                  'tie_break_mean': rng.uniform(0.1, 2, n_genes)}).to_csv(
        tmp_path / 'nf.csv', index=False)
    for k, (batch, n_cells) in enumerate(BATCHES.items()):
        rng = np.random.default_rng(k)
        counts = rng.poisson(0.6, (n_cells, n_genes))
        counts[:4] = rng.poisson(5, (4, n_genes))   # more genes than SEQ
        counts[[2, 9]] = 0                          # empty cells
        adata = ad.AnnData(X=sp.csr_matrix(counts.astype(np.int64)))
        adata.var['ensembl_id'] = genes
        adata.obs['cell_id'] = [f'{batch}_{c}' for c in range(n_cells)]
        adata.obsm['spatial'] = rng.uniform(0, 100, (n_cells, 2))
        dataset_id, batch_name = batch.split('_')
        adata.uns.update(dataset_id=dataset_id, batch=batch_name,
                         assay='xenium', species='homo_sapiens',
                         tissue='lung')
        (tmp_path / f'in_{batch}').mkdir()
        adata.write_h5ad(tmp_path / f'in_{batch}' / f'{batch}.h5ad')
    return dict(rank_cell_norm_method=None, rank_gene_norm_method=None,
                rank_count_norm_method=None,
                count_count_norm_method='shifted_log',
                stable_rank_ties=True, eliminate_stored_zeros=True,
                rank_tie_break_norm_factor='tie_break_mean',
                pad_empty_neighbors=True, stream_per_file=True,
                norm_factor_file_path=str(tmp_path / 'nf.csv'),
                model_input_size=SEQ * (N_NEIGHS + 1), n_neighs=N_NEIGHS,
                token_dictionary_file_path=tmp_path / 'td.pkl')


@pytest.fixture(scope='module')
def corpora(tmp_path_factory):
    """
    Per storage format: the tokenized sections, and the corpus of them
    concatenated in the order of `BATCHES` and saved in 3 shards with the
    record of a section (as concatenate_datasets.py writes a corpus).
    """
    import shutil

    tmp_path = tmp_path_factory.mktemp('eval_split')
    settings = _write_sections(tmp_path)
    out = {}
    for fmt in ('padded', 'compact'):
        parts = []
        for batch in BATCHES:
            name = f'part_{fmt}_{batch}'
            CellGraphTokenizer(storage_format=fmt, **settings).tokenize_data(
                tmp_path / f'in_{batch}', tmp_path, name, use_generator=True,
                cache_directory_path=str(tmp_path / 'cache' / name))
            parts.append(datasets.load_from_disk(
                str(tmp_path / f'{name}.dataset')))
        corpus_path = tmp_path / f'corpus_{fmt}.dataset'
        datasets.concatenate_datasets(parts).save_to_disk(str(corpus_path),
                                                          num_shards=3)
        shutil.copy(tmp_path / f'part_{fmt}_1002_batch1.dataset'
                    / TOKENIZER_PARAMS_FILE, corpus_path / TOKENIZER_PARAMS_FILE)
        out[fmt] = (parts, corpus_path)
    assert is_compact(datasets.load_from_disk(str(out['compact'][1])))
    assert not is_compact(datasets.load_from_disk(str(out['padded'][1])))
    return out


def _args(dataset_path, **data):
    return {'data': {'tokenized_data_folder_path': str(dataset_path), **data},
            'meta': {'cell_pos_enc': 'coord'}}


def _eval_rows(dataset, batches):
    return [i for i, cell_id in enumerate(dataset['cell_id'])
            if _batch_id(cell_id) in batches]


def _assert_same_rows(a, b):
    """The same rows, columns and format, item by item."""
    assert len(a) == len(b)
    assert a.column_names == b.column_names
    assert a.format == b.format
    for i in range(len(a)):
        x, y = a[i], b[i]
        assert list(x) == list(y)
        for key in x:
            if isinstance(x[key], torch.Tensor):
                assert x[key].dtype == y[key].dtype, key
                assert torch.equal(x[key], y[key]), key
            else:
                assert x[key] == y[key], key


def _no_cell_id_scans(monkeypatch):
    """Make every scan of the cell ids of all rows fail."""
    def scan(*args, **kwargs):
        raise AssertionError('the cell ids of every row were scanned')
    monkeypatch.setattr(U, '_batch_ids_from_cell_ids', scan)
    monkeypatch.setattr(U, '_heldout_row_mask', scan)
    # The Arrow scan of later TERRA versions
    monkeypatch.setattr(U, '_batch_id_masks', scan, raising=False)


@pytest.mark.parametrize('batches', EVAL_SETS)
@pytest.mark.parametrize('fmt', ['padded', 'compact'])
def test_eval_split_is_the_test_set_of_its_batches(corpora, tmp_path,
                                                   monkeypatch, fmt, batches):
    corpus_path = corpora[fmt][1]
    corpus = datasets.load_from_disk(str(corpus_path))
    assert len(corpus.cache_files) == 3 and len(corpus) == 72
    rows = _eval_rows(corpus, batches)
    assert len(rows) == sum(BATCHES[b] for b in batches)
    split_path = tmp_path / 'split.pkl'
    save_precomputed_split(corpus, rows, split_path)
    # Today's path: the rows of the batches, from the cell ids of every row
    _, _, expected = prepare_dataset(_args(corpus_path,
                                           test_batch_ids=list(batches)))
    # As test_model_checkpoint.py sets both keys
    _no_cell_id_scans(monkeypatch)
    train, val, test = prepare_dataset(_args(
        corpus_path, test_batch_ids=list(batches),
        precomputed_test_split=str(split_path)))
    assert train is None and val is None
    assert [_batch_id(c) for c in test['cell_id']] == [
        _batch_id(c) for c in expected['cell_id']]
    assert set(map(_batch_id, test['cell_id'])) == set(batches)
    assert test.format['type'] == 'torch' and 'cell_id' in test.column_names
    _assert_same_rows(test, expected)


def test_eval_split_of_another_tokenization_is_refused(corpora, tmp_path):
    parts, corpus_path = corpora['compact']
    corpus = datasets.load_from_disk(str(corpus_path))
    split_path = tmp_path / 'split.pkl'
    save_precomputed_split(corpus, _eval_rows(corpus, ['78_batch3']),
                           split_path)
    # The same cells, the sections concatenated in another order
    reordered = tmp_path / 'reordered.dataset'
    datasets.concatenate_datasets(parts[::-1]).save_to_disk(str(reordered))
    with pytest.raises(ValueError, match='another tokenization'):
        prepare_dataset(_args(reordered,
                              precomputed_test_split=str(split_path)))
    # A corpus without the first section
    shorter = tmp_path / 'shorter.dataset'
    datasets.concatenate_datasets(parts[1:]).save_to_disk(str(shorter))
    with pytest.raises(ValueError, match='72 rows, but the dataset has 48'):
        prepare_dataset(_args(shorter,
                              precomputed_test_split=str(split_path)))


def test_legacy_eval_split_is_used_with_a_warning(corpora, tmp_path, caplog):
    corpus_path = corpora['compact'][1]
    corpus = datasets.load_from_disk(str(corpus_path))
    rows = _eval_rows(corpus, ['1002_batch15'])
    with open(tmp_path / 'split.pkl', 'wb') as f:
        pickle.dump(rows, f)
    with caplog.at_level(logging.WARNING):
        test = prepare_dataset(_args(
            corpus_path, precomputed_test_split=str(tmp_path / 'split.pkl')))[2]
    assert 'bare list of row numbers' in caplog.text
    assert list(test['cell_id']) == [corpus['cell_id'][r] for r in rows]


def test_training_refuses_an_eval_split(corpora, tmp_path):
    corpus_path = corpora['compact'][1]
    corpus = datasets.load_from_disk(str(corpus_path))
    save_precomputed_split(corpus, _eval_rows(corpus, ['78_batch3']),
                           tmp_path / 'eval.pkl')
    save_precomputed_split(corpus, _eval_rows(corpus, ['1002_batch1']),
                           tmp_path / 'train.pkl')
    args = _args(corpus_path, precomputed_test_split=str(tmp_path / 'eval.pkl'))
    with pytest.raises(ValueError, match='precomputed_test_split'):
        prepare_dataset(args, train_mode=True)
    # Also next to a training split, which training does not read instead
    args['data']['precomputed_split'] = str(tmp_path / 'train.pkl')
    with pytest.raises(ValueError, match='precomputed_test_split'):
        prepare_dataset(args, train_mode=True)


def test_eval_split_is_not_checked_against_the_heldout_batches(
        corpora, tmp_path, monkeypatch):
    # The evaluated batches are the test (and validation) batches, and
    # allow_heldout_in_split is not set: nothing is refused or scanned
    corpus_path = corpora['compact'][1]
    corpus = datasets.load_from_disk(str(corpus_path))
    batches = ['1002_batch1', '78_batch3']
    rows = _eval_rows(corpus, batches)
    save_precomputed_split(corpus, rows, tmp_path / 'split.pkl')

    def refuse(*args, **kwargs):
        raise AssertionError('checked against the held-out batches')
    monkeypatch.setattr(U, '_check_split_excludes_heldout', refuse)
    _no_cell_id_scans(monkeypatch)
    train, val, test = prepare_dataset(_args(
        corpus_path, precomputed_test_split=str(tmp_path / 'split.pkl'),
        test_batch_ids=batches, val_batch_ids=batches))
    assert train is None and val is None
    assert list(test['cell_id']) == [corpus['cell_id'][r] for r in rows]


def test_eval_split_takes_precedence_over_training_splits(corpora, tmp_path):
    corpus_path = corpora['compact'][1]
    corpus = datasets.load_from_disk(str(corpus_path))
    rows = _eval_rows(corpus, ['1002_batch15'])
    save_precomputed_split(corpus, rows, tmp_path / 'eval.pkl')
    save_precomputed_split(corpus, list(range(30, 72)), tmp_path / 'train.pkl')
    save_precomputed_split(corpus, [[0, 1], [5, 6]], tmp_path / 'epochs.pkl')
    for key, path in (('precomputed_split', 'train.pkl'),
                      ('precomputed_epoch_splits', 'epochs.pkl')):
        train, val, test = prepare_dataset(_args(
            corpus_path, precomputed_test_split=str(tmp_path / 'eval.pkl'),
            **{key: str(tmp_path / path)}))
        assert train is None and val is None, key
        assert list(test['cell_id']) == [corpus['cell_id'][r] for r in rows]


def test_epoch_splits_are_refused_as_eval_split(corpora, tmp_path):
    corpus_path = corpora['compact'][1]
    corpus = datasets.load_from_disk(str(corpus_path))
    save_precomputed_split(corpus, [[0, 1], [5, 6]], tmp_path / 'epochs.pkl')
    with pytest.raises(ValueError, match='one list of rows per epoch'):
        prepare_dataset(_args(
            corpus_path, precomputed_test_split=str(tmp_path / 'epochs.pkl')))


@pytest.mark.parametrize('unset', [None, ''])
def test_unset_eval_split_changes_nothing(corpora, unset):
    corpus_path = corpora['compact'][1]
    kwargs = dict(test_batch_ids=['78_batch3'], val_batch_ids=['1002_batch1'])
    expected = prepare_dataset(_args(corpus_path, **kwargs))
    got = prepare_dataset(_args(corpus_path, precomputed_test_split=unset,
                                **kwargs))
    assert [len(x) for x in got] == [24, 30, 18]
    for a, b in zip(got, expected):
        _assert_same_rows(a, b)
