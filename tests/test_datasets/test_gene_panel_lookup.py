"""
The cell datasets read the gene_panel metatoken of a corpus tokenized with
the legacy size rule with the values of a gene panel registry
(``GenePanelLookup``): each row gets the panel value of its batch when it is
read, so the corpus need not be tokenized again. Rows read with the lookup
equal the rows of the files tokenized with the registry, and a dataset read
without a lookup is read as before.
"""

import pickle
import warnings

import numpy as np
import pytest
import torch
from datasets import load_from_disk

from terra.datasets.cell_datasets import (CellGraphDataset,
                                          CellNeighborhoodDataset)
from terra.datasets.utils import prepare_dataset

SPECIAL = ['assay', 'gene_panel', 'batch']
# _add_special_seq prepends the metatokens in reverse config order
GENE_PANEL_POSITION = len(SPECIAL) - 1 - SPECIAL.index('gene_panel')


def _load(path):
    args = {'data': {'tokenized_data_folder_path': str(path)},
            'meta': {'cell_pos_enc': 'coord'}}
    return prepare_dataset(args)[0]


def _cell_dataset(panel_corpus, dataset, lookup=None, seq_len_cell=None,
                  n_neighs=None, cls=CellGraphDataset, **kwargs):
    seq = panel_corpus.seq
    seq_len_cell = seq_len_cell or seq
    n_neighs = panel_corpus.n_neighs if n_neighs is None else n_neighs
    base = dict(gt_type='combined', cell_pos_enc='coord',
                vocab_size=len(panel_corpus.token_dict),
                seq_len_cell=seq_len_cell,
                seq_len_neighborhood=seq_len_cell * n_neighs,
                special_tokens=SPECIAL, include_cell_id=True, nz_spc=True,
                truncate_neighbors=n_neighs != panel_corpus.n_neighs,
                tokenized_seq_len_cell=seq if seq_len_cell != seq else None,
                gene_panel_lookup=lookup)
    base.update(kwargs)
    return cls(dataset=dataset, **base)


def _batch_key(cell_id):
    return '_'.join(cell_id.split('_')[:2])


def _assert_same(a, b):
    assert list(a) == list(b)
    for key in a:
        if isinstance(a[key], torch.Tensor):
            assert a[key].dtype == b[key].dtype, key
            assert a[key].shape == b[key].shape, key
            assert torch.equal(a[key], b[key]), key
        else:
            assert a[key] == b[key], key


def _items(cell_dataset):
    return [cell_dataset[i] for i in range(len(cell_dataset))]


def _padded_items(panel_corpus, dataset, **kwargs):
    """
    Items of `dataset` with all metatokens padded as training pads them: the
    items of pad_special_tokens (no lookup) with the segments and positions of
    the metatoken slots 0, as the mask collator sets them.
    """
    items = _items(_cell_dataset(panel_corpus, dataset, None,
                                 pad_special_tokens=True, **kwargs))
    n = len(kwargs.get('special_tokens', SPECIAL))
    for item in items:
        for key in ('segments', 'positions'):
            if key in item:
                item[key][:n] = 0
    return items


def _panel_value(registry, batch_key):
    for panel in registry.panels:
        if batch_key in panel['batches']:
            return panel['value']
    raise KeyError(batch_key)


@pytest.mark.parametrize('seq_len_cell, n_neighs', [(None, None), (2, 1)])
def test_legacy_corpus_is_read_with_the_panel_values(panel_corpus,
                                                     seq_len_cell, n_neighs):
    registry = panel_corpus.registry()
    items = {}
    for fmt in ('padded', 'compact'):
        dataset = _load(panel_corpus.legacy_corpus(fmt))
        plain = _cell_dataset(panel_corpus, dataset, None, seq_len_cell,
                              n_neighs)
        cell = _cell_dataset(panel_corpus, dataset,
                             registry.lookup(panel_corpus.token_dict),
                             seq_len_cell, n_neighs)
        assert cell.gene_panel_summary['rows'] == len(dataset)
        assert cell.gene_panel_summary['unknown_rows'] == 0
        items[fmt] = _items(cell)
        for item, before in zip(items[fmt], _items(plain)):
            expected = _panel_value(registry, _batch_key(item['cell_id']))
            assert int(item['gene_panel_value']) == expected
            assert int(item['values'][GENE_PANEL_POSITION]) == expected
            assert int(item['tokens'][GENE_PANEL_POSITION]) == 105
            # nothing else changes
            assert int(before['gene_panel_value']) != expected
            for key in before:
                if key in ('gene_panel_value', 'values'):
                    continue
                if isinstance(before[key], torch.Tensor):
                    assert torch.equal(before[key], item[key]), key
                else:
                    assert before[key] == item[key], key
            mask = torch.ones_like(item['values'], dtype=torch.bool)
            mask[GENE_PANEL_POSITION] = False
            assert torch.equal(item['values'][mask], before['values'][mask])
    for a, b in zip(items['padded'], items['compact']):
        _assert_same(a, b)


@pytest.mark.parametrize('fmt', ['padded', 'compact'])
def test_without_lookup_the_items_are_unchanged(panel_corpus, fmt):
    dataset = _load(panel_corpus.legacy_corpus(fmt))
    default = CellGraphDataset(
        dataset=dataset, gt_type='combined', cell_pos_enc='coord',
        vocab_size=len(panel_corpus.token_dict), seq_len_cell=panel_corpus.seq,
        seq_len_neighborhood=panel_corpus.seq * panel_corpus.n_neighs,
        special_tokens=SPECIAL, include_cell_id=True, nz_spc=True)
    explicit = _cell_dataset(panel_corpus, dataset, None)
    assert explicit.gene_panel_summary is None
    for a, b in zip(_items(default), _items(explicit)):
        _assert_same(a, b)


@pytest.mark.parametrize('fmt', ['padded', 'compact'])
def test_lookup_gives_the_values_of_the_registry_tokenization(panel_corpus,
                                                              fmt):
    registry = panel_corpus.registry()
    lookup = registry.lookup(panel_corpus.token_dict)
    legacy = _cell_dataset(panel_corpus,
                           _load(panel_corpus.legacy_corpus(fmt)), lookup)
    tokenized = _load(panel_corpus.registry_corpus(fmt))
    with_lookup = _cell_dataset(panel_corpus, tokenized, lookup)
    without = _cell_dataset(panel_corpus, tokenized, None)
    assert with_lookup.gene_panel_summary['remapped_rows'] == 0
    assert (with_lookup.gene_panel_summary['rows_in_registry_range']
            == len(tokenized))
    for a, b, c in zip(_items(legacy), _items(with_lookup), _items(without)):
        _assert_same(a, b)
        _assert_same(a, c)


def test_batches_without_a_panel(panel_corpus):
    without_14 = panel_corpus.registry(exclude=('14_b0', '14_b1'))
    dataset = _load(panel_corpus.legacy_corpus('compact'))
    n_rows = {key: sum(_batch_key(c) == key for c in dataset['cell_id'])
              for key in ('14_b0', '14_b1')}
    with pytest.raises(ValueError, match=(
            rf"{sum(n_rows.values())} rows of 2 batches have no panel")) as error:
        _cell_dataset(panel_corpus, dataset,
                      without_14.lookup(panel_corpus.token_dict))
    for key, n in n_rows.items():
        assert f'{key} (batch value' in str(error.value)
        assert f'not in the registry): {n} rows' in str(error.value)
    # at inference, all metatokens of these rows are padded
    with pytest.warns(UserWarning, match=(
            rf"{sum(n_rows.values())} rows of 2 batches get all their "
            r"metatokens \(assay, gene_panel, batch\) padded \(set to 0\): "
            rf"{sum(n_rows.values())} have no panel in the gene panel "
            r"registry \(14_b")):
        cell = _cell_dataset(panel_corpus, dataset, without_14.lookup(
            panel_corpus.token_dict, on_unknown='pad'))
    padded = _padded_items(panel_corpus, dataset)
    for item, reference in zip(_items(cell), padded):
        if _batch_key(item['cell_id']).startswith('14_'):
            _assert_same(item, reference)
            for key in ('values', 'tokens', 'segments', 'positions'):
                assert not item[key][:len(SPECIAL)].any(), key
            for key in ('assay_value', 'gene_panel_value', 'batch_value'):
                assert int(item[key]) == 0
        else:
            assert int(item['gene_panel_value']) == _panel_value(
                without_14, _batch_key(item['cell_id']))
            assert item['tokens'][:len(SPECIAL)].all()
    # a dataset without the gene_panel metatoken keeps its metatokens: only
    # the gene_panel value (metadata) is 0
    with pytest.warns(UserWarning, match='outside the gene panel registry get '
                                         'gene_panel 0'):
        cell = _cell_dataset(panel_corpus, dataset, without_14.lookup(
            panel_corpus.token_dict, on_unknown='pad'),
            special_tokens=['assay', 'batch'])
    for item in _items(cell):
        assert item['tokens'][:2].all()
        if _batch_key(item['cell_id']).startswith('14_'):
            assert int(item['gene_panel_value']) == 0


def test_rows_without_batch_values_have_no_panel(panel_corpus):
    path = panel_corpus._tokenize(
        panel_corpus.silver / 'part1', 'assay_gene_panel_only',
        storage_format='compact', special_tokens=['assay', 'gene_panel'])
    dataset = _load(path)
    lookup = panel_corpus.registry().lookup(panel_corpus.token_dict)
    with pytest.raises(ValueError, match=r'batch value 0 \(tokenized without '
                                         r'batch values\)'):
        _cell_dataset(panel_corpus, dataset, lookup,
                      special_tokens=['assay', 'gene_panel'])


def test_padded_metatokens_stay_zero(panel_corpus):
    dataset = _load(panel_corpus.legacy_corpus('compact'))
    lookup = panel_corpus.registry().lookup(panel_corpus.token_dict)
    padded = _cell_dataset(panel_corpus, dataset, lookup,
                           pad_special_tokens=True)
    reference = _cell_dataset(panel_corpus, dataset, None,
                              pad_special_tokens=True)
    for a, b in zip(_items(padded), _items(reference)):
        assert int(a['gene_panel_value']) == 0
        assert int(a['values'][GENE_PANEL_POSITION]) == 0
        _assert_same(a, b)


def test_cell_neighborhood_dataset(panel_corpus):
    from terra.tokenizers import CellNeighborhoodTokenizer
    settings = panel_corpus.tokenizer_kwargs()
    settings.pop('pad_empty_neighbors')
    root = panel_corpus.root
    if not (root / 'neigh_legacy.dataset').exists():
        CellNeighborhoodTokenizer(**settings).tokenize_data(
            panel_corpus.silver / 'part1', root, 'neigh_legacy',
            cache_directory_path=str(root / 'cache' / 'neigh'))
    dataset = _load(root / 'neigh_legacy.dataset')
    registry = panel_corpus.registry()
    half = panel_corpus.model_input_size // 2
    cell = _cell_dataset(
        panel_corpus, dataset, registry.lookup(panel_corpus.token_dict),
        seq_len_cell=half, n_neighs=1, cls=CellNeighborhoodDataset,
        truncate_neighbors=False, tokenized_seq_len_cell=None,
        cell_pos_enc='segment')
    for item in _items(cell):
        expected = _panel_value(registry, _batch_key(item['cell_id']))
        assert int(item['gene_panel_value']) == expected
        assert int(item['values'][GENE_PANEL_POSITION]) == expected
    # rows of a panel the model was not trained on: all metatokens padded
    panel_b = next(p['id'] for p in registry.panels
                   if '8_b0' in p['batches'])
    with pytest.warns(UserWarning, match='get all their metatokens'):
        untrained = _cell_dataset(
            panel_corpus, dataset, registry.lookup(
                panel_corpus.token_dict, on_unknown='pad',
                trained_panel_ids=[p for p in registry.panel_ids
                                   if p != panel_b]),
            seq_len_cell=half, n_neighs=1, cls=CellNeighborhoodDataset,
            truncate_neighbors=False, tokenized_seq_len_cell=None,
            cell_pos_enc='segment')
    n = len(SPECIAL)
    for item, kept in zip(_items(untrained), _items(cell)):
        if _batch_key(item['cell_id']) == '8_b0':
            for key in ('values', 'tokens', 'segments', 'positions'):
                assert not item[key][:n].any(), key
            assert torch.equal(item['tokens'][n:], kept['tokens'][n:])
        else:
            _assert_same(item, kept)


def test_dataset_tokenized_with_another_registry_is_refused(panel_corpus):
    other = panel_corpus.registry(jaccard_threshold='0.98')
    dataset = _load(panel_corpus.registry_corpus('compact'))
    with pytest.raises(ValueError, match='tokenized with gene panel registry'):
        _cell_dataset(panel_corpus, dataset,
                      other.lookup(panel_corpus.token_dict))


def test_lookup_survives_pickling(panel_corpus):
    dataset = _load(panel_corpus.legacy_corpus('compact'))
    cell = _cell_dataset(panel_corpus, dataset, panel_corpus.registry().lookup(
        panel_corpus.token_dict))
    copied = pickle.loads(pickle.dumps(cell))
    for a, b in zip(_items(cell), _items(copied)):
        _assert_same(a, b)
    # as in DataLoader workers
    loader = torch.utils.data.DataLoader(cell, batch_size=None,
                                         num_workers=2)
    for a, b in zip(_items(cell), loader):
        _assert_same(a, b)


@pytest.mark.parametrize('fmt', ['legacy', 'registry'])
def test_panels_the_model_was_not_trained_on_are_padded(panel_corpus, fmt):
    registry = panel_corpus.registry()
    panel_b = next(p['id'] for p in registry.panels
                   if '8_b0' in p['batches'])
    trained = [panel_id for panel_id in registry.panel_ids
               if panel_id != panel_b]
    path = (panel_corpus.legacy_corpus('compact') if fmt == 'legacy'
            else panel_corpus.registry_corpus('compact'))
    dataset = _load(path)
    n_b = sum(_batch_key(c) == '8_b0' for c in dataset['cell_id'])
    with pytest.warns(UserWarning, match=(
            rf'{n_b} rows of 1 batches get all their metatokens \(assay, '
            rf'gene_panel, batch\) padded \(set to 0\): {n_b} have gene '
            rf'panels the model did not see in training \({panel_b}; 8_b0: '
            rf'{n_b} rows\)')) as record:
        cell = _cell_dataset(panel_corpus, dataset, registry.lookup(
            panel_corpus.token_dict, on_unknown='pad',
            trained_panel_ids=trained))
    assert len([w for w in record if 'did not see' in str(w.message)]) == 1
    assert cell.gene_panel_summary['untrained_rows'] == n_b
    assert panel_b in cell.gene_panel_summary['panel_ids_used']
    padded = _padded_items(panel_corpus, dataset)
    for item, reference in zip(_items(cell), padded):
        key = _batch_key(item['cell_id'])
        if key == '8_b0':
            # all metatokens padded, as with pad_special_tokens
            _assert_same(item, reference)
            assert not item['values'][:len(SPECIAL)].any()
        else:
            expected = _panel_value(registry, key)
            assert int(item['gene_panel_value']) == expected
            assert int(item['values'][GENE_PANEL_POSITION]) == expected
            assert item['tokens'][:len(SPECIAL)].all()
    # a dataset that pads its metatokens anyway is read as without a lookup
    padded_cell = _cell_dataset(
        panel_corpus, dataset, registry.lookup(
            panel_corpus.token_dict, on_unknown='pad',
            trained_panel_ids=trained), pad_special_tokens=True)
    reference = _cell_dataset(panel_corpus, dataset, None,
                              pad_special_tokens=True)
    for a, b in zip(_items(padded_cell), _items(reference)):
        _assert_same(a, b)
    # all panels trained: nothing is padded
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        cell = _cell_dataset(panel_corpus, dataset, registry.lookup(
            panel_corpus.token_dict, on_unknown='pad',
            trained_panel_ids=registry.panel_ids))
    assert cell.gene_panel_summary['untrained_rows'] == 0
    with pytest.raises(ValueError, match='not panels of the gene panel'):
        registry.lookup(panel_corpus.token_dict, trained_panel_ids=['gp-x'])


def test_labels_cannot_be_padded(panel_corpus):
    registry = panel_corpus.registry()
    panel_b = next(p['id'] for p in registry.panels
                   if '8_b0' in p['batches'])
    dataset = _load(panel_corpus.legacy_corpus('compact'))
    lookup = registry.lookup(
        panel_corpus.token_dict, on_unknown='pad',
        trained_panel_ids=[p for p in registry.panel_ids if p != panel_b],
        labels_read_by=['adaln'])
    with pytest.raises(ValueError, match=r'adaln read gene_panel_value as a '
                                         r'class label.*8_b0'):
        _cell_dataset(panel_corpus, dataset, lookup)
    without_14 = panel_corpus.registry(exclude=('14_b0', '14_b1'))
    with pytest.raises(ValueError, match=r'adaln.*14_b'):
        _cell_dataset(panel_corpus, dataset, without_14.lookup(
            panel_corpus.token_dict, on_unknown='pad',
            labels_read_by=['adaln']))


def test_datasets_without_gene_panel_values(panel_corpus):
    dataset = _load(panel_corpus.legacy_corpus('compact')).remove_columns(
        ['gene_panel_value'])
    lookup = panel_corpus.registry().lookup
    with pytest.raises(ValueError, match='no gene_panel_value column'):
        _cell_dataset(panel_corpus, dataset, lookup(panel_corpus.token_dict),
                      special_tokens=['batch'])
    cell = _cell_dataset(panel_corpus, dataset, lookup(
        panel_corpus.token_dict, on_unknown='pad'), special_tokens=['batch'])
    reference = _cell_dataset(panel_corpus, dataset, None,
                              special_tokens=['batch'])
    for a, b in zip(_items(cell), _items(reference)):
        _assert_same(a, b)


def test_check_scans_only_the_rows_read(panel_corpus):
    without_14 = panel_corpus.registry(exclude=('14_b0', '14_b1'))
    dataset = _load(panel_corpus.legacy_corpus('compact'))
    keys = [_batch_key(c) for c in dataset['cell_id']]
    rows = [i for i, key in enumerate(keys) if not key.startswith('14_')]
    rows = list(reversed(rows))[::2]
    split = dataset.select(rows)
    cell = _cell_dataset(panel_corpus, split, without_14.lookup(
        panel_corpus.token_dict))
    assert cell.gene_panel_summary['rows'] == len(rows)
    assert set(cell.gene_panel_summary['panel_ids_used']) <= set(
        without_14.panel_ids)
    with pytest.raises(ValueError, match='14_b'):
        _cell_dataset(panel_corpus, dataset.select(rows + [len(keys) - 1]),
                      without_14.lookup(panel_corpus.token_dict))
    # a lookup in a small group of rows at a time gives the same summary
    lookup = without_14.lookup(panel_corpus.token_dict)
    assert lookup.check(split, group_rows=7) == lookup.check(split)


def _in_memory(panel_corpus, batch_key, adata=None, **kwargs):
    """A file tokenized in memory, as ``tokenize_adata`` tokenizes data."""
    from terra.tokenizers import CellGraphTokenizer
    tokenizer = CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
        storage_format='compact', **kwargs))
    dataset = tokenizer._create_dataset(tokenizer._tokenize_adata(
        adata=panel_corpus.adata(batch_key) if adata is None else adata))
    columns = [c for c in dataset.features if c not in ('cell_id',
                                                        'cell_ids')]
    dataset.set_format(type='torch', columns=columns,
                       output_all_columns=True)
    return dataset


def test_datasets_record_the_registry_of_their_values(panel_corpus,
                                                      tmp_path):
    from datasets import concatenate_datasets, load_from_disk

    from terra.datasets.special_values import dataset_gene_panel_registry
    registry = panel_corpus.registry()
    # files tokenized with the registry: their folder record and their info
    files = _load(panel_corpus.registry_corpus('compact'))
    assert dataset_gene_panel_registry(files) == ('registry',
                                                  registry.sha256)
    # a corpus tokenized without one: its folder record names none
    assert dataset_gene_panel_registry(
        _load(panel_corpus.legacy_corpus('compact'))) == ('legacy', None)
    # in memory: nothing without a registry, the dataset info with one
    assert dataset_gene_panel_registry(
        _in_memory(panel_corpus, '10_b0')) == (None, None)
    tokenized = _in_memory(panel_corpus, '10_b0',
                           gene_panel_registry_path=panel_corpus
                           .registry_path())
    assert dataset_gene_panel_registry(tokenized) == ('registry',
                                                      registry.sha256)
    # the record travels with the dataset
    tokenized.save_to_disk(str(tmp_path / 'saved'))
    for copied in (tokenized.select([0, 2]),
                   concatenate_datasets([tokenized, tokenized]),
                   load_from_disk(str(tmp_path / 'saved'))):
        assert dataset_gene_panel_registry(copied) == ('registry',
                                                       registry.sha256)
    # datasets of two registries cannot be read as one
    other = _in_memory(panel_corpus, '10_b0',
                       gene_panel_registry_path=panel_corpus.registry_path(
                           exclude=('8_b0',)))
    with pytest.raises(ValueError, match='several gene panel registries'):
        dataset_gene_panel_registry(concatenate_datasets([tokenized, other]))
    # data tokenized without the gene_panel metatoken hold no panel values
    no_panel = _in_memory(panel_corpus, '10_b0',
                          gene_panel_registry_path=panel_corpus
                          .registry_path(),
                          special_tokens=['assay', 'batch'])
    assert dataset_gene_panel_registry(no_panel) == (None, None)


def test_data_tokenized_in_memory_with_another_registry_are_refused(
        panel_corpus):
    registry = panel_corpus.registry()
    other = panel_corpus.registry(exclude=('8_b0',))
    value = _panel_value(registry, '10_b0')
    # the panel values of the registry without 8_b0 are shifted: its value
    # `value` is another panel
    assert _panel_value(other, '10_b0') != value
    dataset = _in_memory(panel_corpus, '10_b0',
                         gene_panel_registry_path=panel_corpus
                         .registry_path())
    with pytest.raises(ValueError, match='tokenized with gene panel '
                                         'registry'):
        _cell_dataset(panel_corpus, dataset, other.lookup(
            panel_corpus.token_dict, on_unknown='pad'))
    cell = _cell_dataset(panel_corpus, dataset, registry.lookup(
        panel_corpus.token_dict, on_unknown='pad'))
    assert cell.gene_panel_lookup.stored_with == 'registry'
    for item in _items(cell):
        assert int(item['gene_panel_value']) == value
        assert int(item['values'][GENE_PANEL_POSITION]) == value
    # without its record the stored values are read as this registry's,
    # with a warning
    dataset.info.description = ''
    with pytest.warns(UserWarning, match='has no record of the registry it '
                                         'was tokenized with'):
        cell = _cell_dataset(panel_corpus, dataset, other.lookup(
            panel_corpus.token_dict, on_unknown='pad'))
    assert cell.gene_panel_lookup.stored_with is None


def test_rows_whose_genes_matched_no_panel_have_no_panel(panel_corpus):
    from terra.tokenizers.gene_panels import UnknownGenePanelWarning
    registry = panel_corpus.registry()
    adata = panel_corpus.adata('10_b0')
    adata = adata[:, :adata.n_vars // 2].copy()
    with pytest.warns(UnknownGenePanelWarning, match='closest panel'):
        dataset = _in_memory(panel_corpus, '10_b0', adata=adata,
                             gene_panel_registry_path=panel_corpus
                             .registry_path())
    assert set(np.asarray(dataset['gene_panel_value']).ravel()) == {0}
    # the batch 10_b0 has a panel, which rows of a legacy corpus get; these
    # rows were tokenized with the registry and have none: at inference all
    # their metatokens are padded
    with pytest.warns(UserWarning, match=(
            rf'{len(dataset)} rows of 1 batches get all their metatokens '
            r'\(assay, gene_panel, batch\) padded \(set to 0\): '
            rf'{len(dataset)} were tokenized with the registry, and their '
            r'genes matched none of its panels \(10_b0')):
        cell = _cell_dataset(panel_corpus, dataset, registry.lookup(
            panel_corpus.token_dict, on_unknown='pad'))
    assert cell.gene_panel_summary['unmatched_rows'] == len(dataset)
    assert cell.gene_panel_summary['unknown_rows'] == len(dataset)
    for item, reference in zip(_items(cell),
                               _padded_items(panel_corpus, dataset)):
        _assert_same(item, reference)
    # training refuses them
    with pytest.raises(ValueError, match='their genes matched no panel'):
        _cell_dataset(panel_corpus, dataset,
                      registry.lookup(panel_corpus.token_dict))
    # read as legacy values (no record), the value 0 is the batch's panel
    dataset.info.description = ''
    cell = _cell_dataset(panel_corpus, dataset, registry.lookup(
        panel_corpus.token_dict, on_unknown='pad'))
    for item in _items(cell):
        assert int(item['gene_panel_value']) == _panel_value(registry,
                                                             '10_b0')


def test_registry_records_must_fit_the_stored_values(panel_corpus):
    from datasets import Dataset
    registry = panel_corpus.registry()
    lookup = registry.lookup(panel_corpus.token_dict, on_unknown='pad')
    batch = panel_corpus.batch_value('10_b0')
    panel = next(p['id'] for p in registry.panels
                 if '10_b0' in p['batches'])
    rows = Dataset.from_dict({'gene_panel_value': [[registry.base - 1], [0]],
                              'batch_value': [[batch], [batch]]})
    with pytest.raises(ValueError, match='neither its panel values'):
        lookup.with_stored('registry').check(rows)
    # read as legacy rows, both get their batch's panel
    for stored_with in ('legacy', None):
        summary = lookup.with_stored(stored_with).check(rows)
        assert summary['rows_per_panel'] == {panel: 2}
    with pytest.raises(ValueError, match="stored_with must be"):
        lookup.with_stored('other')
