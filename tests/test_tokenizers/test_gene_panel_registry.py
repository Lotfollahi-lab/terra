"""
Gene panel registry (``terra.tokenizers.gene_panels``) and the gene_panel
metatoken of the tokenizers.

Without a registry the tokenizers key the gene panel by the number of var
rows (``spv_gene_panel<N>``): different panels of equal size share a value
and sizes missing from the token dictionary become 0 (round-4 A-1). This
legacy rule is kept bit for bit; with a registry the value is that of the
data's panel (fixture ``panel_corpus``, see ``tests/conftest.py``).
"""

import copy
import json
import pickle
import random
import warnings

import numpy as np
import pytest
from datasets import load_from_disk

from terra.datasets.special_values import spv_layout
from terra.tokenizers import CellGraphTokenizer, CellNeighborhoodTokenizer
from terra.tokenizers.gene_panels import (BatchGenes, GenePanelRegistry,
                                          LegacyGenePanelWarning,
                                          UnknownGenePanelWarning,
                                          batch_key_conflicts, build_registry,
                                          gene_list_sha256,
                                          legacy_gene_panel_value,
                                          token_dictionary_content_sha256,
                                          tokenizable_gene_ids,
                                          vocabulary_gene_ids, write_registry)
from terra.tokenizers.params import TOKENIZER_PARAMS_FILE

# Values of the legacy size rule in the fixture dictionary: spv_gene_panel50,
# 55, 99, 100 and 102 have the values 105 to 109; 101 is missing (0)
LEGACY_VALUES = {
    '7_b0': 108, '7_b1': 108, '8_b0': 108, '9_b0': 0, '10_b0': 107,
    '11_b0': 107, '12_b0': 107, '12_b1': 108, '13_b0': 108, '13_b1': 0,
    '13_b2': 109, '14_b0': 105, '14_b1': 106}


def gene(i):
    return f'ENSG{i:011d}'


def _panels_by_batches(registry):
    return sorted(sorted(panel['batches']) for panel in registry['panels'])


def _panel_of(registry, batch_key):
    for panel in registry['panels']:
        if batch_key in panel['batches']:
            return panel
    raise KeyError(batch_key)


def _without_time(registry):
    registry = copy.deepcopy(registry)
    registry['provenance'].pop('created_utc')
    return registry


def _assert_same_dicts(a, b, skip=()):
    """Equal tokenizer output dicts (lists of values or arrays)."""
    assert list(a) == list(b)
    for key in a:
        if key in skip:
            continue
        assert len(a[key]) == len(b[key]), key
        for x, y in zip(a[key], b[key]):
            assert np.array_equal(np.asarray(x), np.asarray(y)), key


def _batch_values(dataset):
    """Stored gene_panel value per batch key of a tokenized dataset."""
    rows = dataset.with_format(None)
    out = {}
    for cell_id, value in zip(rows['cell_id'], rows['gene_panel_value']):
        key = '_'.join(cell_id.split('_')[:2])
        out.setdefault(key, set()).add(value[0])
    assert all(len(values) == 1 for values in out.values())
    return {key: values.pop() for key, values in out.items()}


# -- registry ---------------------------------------------------------------

def test_panels_are_grouped_as_expected(panel_corpus):
    registry = panel_corpus.build().registry
    assert _panels_by_batches(registry) == sorted(
        sorted(panel) for panel in panel_corpus.expected_panels)
    # ids, values and gene lists follow the canonical member sets
    layout = spv_layout(panel_corpus.token_dict)
    assert [panel['value'] for panel in registry['panels']] == list(
        range(layout.value_max + 1, layout.value_max + 9))
    for panel in registry['panels']:
        assert panel['id'] == 'gp-' + panel['sha256'][:12]
        assert panel['sha256'] == gene_list_sha256(panel['genes'])
        assert panel['member_sets'][0]['sha256'] == panel['sha256']
    # A (two batches) is the canonical member set of {A, A+}
    panel_a = _panel_of(registry, '9_b0')
    assert panel_a['genes'] == [gene(i) for i in range(100)]
    assert panel_a['member_sets'][1]['added'] == [gene(950)]
    assert panel_a['member_sets'][1]['batches'] == ['9_b0']
    # panels in descending size
    sizes = [panel['n_genes'] for panel in registry['panels']]
    assert sizes == sorted(sizes, reverse=True)


def test_registry_does_not_depend_on_the_input_order(panel_corpus):
    batches = panel_corpus.batch_genes()
    expected = panel_corpus.build().registry
    for seed in range(3):
        random.Random(seed).shuffle(batches)
        shuffled = build_registry(
            batches, panel_corpus.token_dict, cohort='panels',
            token_dictionary_file_path=panel_corpus.token_dictionary_path)
        assert json.dumps(_without_time(shuffled.registry)) == json.dumps(
            _without_time(expected))


@pytest.mark.parametrize('threshold, c_and_c_prime_merged', [
    ('0.99', False), ('0.98', True)])
def test_threshold_is_compared_exactly(panel_corpus, threshold,
                                       c_and_c_prime_merged):
    registry = panel_corpus.build(jaccard_threshold=threshold).registry
    # J(E1, E2) = 99/100 reaches 0.99 exactly; J(C, C') = 98/100 does not
    assert _panel_of(registry, '12_b0') is _panel_of(registry, '12_b1')
    assert (_panel_of(registry, '10_b0') is _panel_of(registry, '11_b0')) == (
        c_and_c_prime_merged)
    assert registry['merge']['jaccard_threshold'] == threshold


def test_complete_linkage_does_not_chain(panel_corpus):
    complete = panel_corpus.build()
    single = panel_corpus.build(linkage='single')
    # J(X, Y) = 100/101 and J(Y, Z) = 101/102 reach 0.99, J(X, Z) = 100/102
    # does not: complete linkage keeps X out of {Y, Z}
    assert sorted(_panel_of(complete.registry, '13_b1')['batches']) == [
        '13_b1', '13_b2']
    assert _panel_of(complete.registry, '13_b0')['batches'] == ['13_b0']
    assert sorted(_panel_of(single.registry, '13_b0')['batches']) == [
        '13_b0', '13_b1', '13_b2']
    # the merges, the near misses and the blocked pair are reported
    merged = {tuple(sorted(m['pair'].values())) for m in complete.merges}
    assert merged == {(100, 101), (101, 102), (99, 100)}
    near = {(m['intersection'], m['union']) for m in complete.near_misses}
    assert near == {(98, 100), (100, 102)}
    assert [(b['intersection'], b['union'], b['blocking_pair']['intersection'],
             b['blocking_pair']['union']) for b in complete.blocked] == [
        (100, 101, 100, 102)]
    # every pair of member sets inside a panel reaches the threshold
    for panel in complete.registry['panels']:
        genes = frozenset(panel['genes'])
        sets = [(genes | frozenset(m['added'])) - frozenset(m['removed'])
                for m in panel['member_sets']]
        for i, a in enumerate(sets):
            for b in sets[i + 1:]:
                assert 100 * len(a & b) >= 99 * len(a | b)


@pytest.mark.parametrize('repeated_batch_key', [False, True])
def test_value_scheme_follows_the_spv_block(panel_corpus,
                                            repeated_batch_key):
    token_dict = panel_corpus.make_token_dict(repeated_batch_key)
    build = build_registry(panel_corpus.batch_genes(), token_dict,
                           cohort='panels')
    scheme = build.registry['value_scheme']
    spv_ids = [v for k, v in token_dict.items() if k.startswith('spv_')]
    subtract = min(spv_ids) - 2 - 100
    assert scheme['spv_idx_subtract'] == subtract
    assert scheme['spv_value_max'] == max(spv_ids) - subtract
    assert scheme['base'] == scheme['spv_value_max'] + 1
    assert scheme['max_value'] == scheme['base'] + 7
    assert scheme['min_special_value_table_rows'] == scheme['max_value'] + 1
    assert scheme['min_n_special_values'] == scheme['max_value'] - 1
    # every stored value of the other metatokens is below the panel values
    stored = [v - subtract for k, v in token_dict.items()
              if k.startswith('spv_')]
    assert max(stored) < scheme['base']
    if repeated_batch_key:
        # build_token_dictionary.py: the dummy_ block starts at
        # len(token_dict), inside the batch ids
        assert token_dict['dummy_0'] == max(spv_ids)


def _corrupt(registry, path_obj, edit):
    data = copy.deepcopy(registry)
    edit(data)
    path = path_obj / 'corrupt.json'
    write_registry(data, path, overwrite=True)
    return path


@pytest.mark.parametrize('edit, field', [
    (lambda d: d.update(format='other'), 'format'),
    (lambda d: d['panels'][1].update(value=d['panels'][0]['value']),
     'panel values'),
    (lambda d: d['panels'][2].update(id=d['panels'][0]['id']),
     'panel ids'),
    (lambda d: d['panels'][3]['member_sets'][1]['added'].append(
        'ENSG00000000999'), 'member set'),
    (lambda d: d['panels'][3].update(genes=d['panels'][3]['genes'][1:]),
     'genes do not have'),
    (lambda d: d['panels'][4]['member_sets'][0]['batches'].append('7_b0'),
     'batch 7_b0 is in two member sets'),
    (lambda d: d['value_scheme'].update(spv_value_max=1), 'spv_value_max'),
])
def test_load_rejects_an_invalid_registry(panel_corpus, tmp_path, edit, field):
    registry = panel_corpus.build().registry
    path = _corrupt(registry, tmp_path, edit)
    with pytest.raises(ValueError, match=field):
        GenePanelRegistry.load(path, panel_corpus.token_dict)


@pytest.mark.parametrize('extra_key', ['spv_99_b0', 'ENSG00000999999'])
def test_load_rejects_another_token_dictionary(panel_corpus, extra_key):
    token_dict = dict(panel_corpus.token_dict)
    token_dict[extra_key] = len(token_dict)
    with pytest.raises(ValueError, match='token_dictionary.content_sha256'):
        GenePanelRegistry.load(panel_corpus.registry_path(), token_dict)
    # the same content pickled again is accepted
    same = pickle.loads(pickle.dumps(dict(reversed(
        list(panel_corpus.token_dict.items())))))
    assert (token_dictionary_content_sha256(same)
            == token_dictionary_content_sha256(panel_corpus.token_dict))
    GenePanelRegistry.load(panel_corpus.registry_path(), same)


def test_a_batch_key_needs_one_gene_set(panel_corpus):
    batches = panel_corpus.batch_genes()
    first = batches[0]
    same = BatchGenes(batch_key=first.batch_key, gene_ids=first.gene_ids,
                      n_var_rows=first.n_var_rows, file='copy.h5ad')
    build = build_registry(batches + [same], panel_corpus.token_dict,
                           cohort='panels')
    assert build.repeated_batch_keys == {
        first.batch_key: [first.file, 'copy.h5ad']}
    assert json.dumps(_without_time(build.registry)['panels']) == json.dumps(
        _without_time(panel_corpus.build().registry)['panels'])
    other = BatchGenes(batch_key=first.batch_key,
                       gene_ids=first.gene_ids[1:],
                       n_var_rows=first.n_var_rows - 1, file='other.h5ad')
    assert list(batch_key_conflicts(batches + [other])) == [first.batch_key]
    with pytest.raises(ValueError, match='different gene sets'):
        build_registry(batches + [other], panel_corpus.token_dict,
                       cohort='panels')


def test_batches_without_vocabulary_genes_are_refused(panel_corpus):
    empty = BatchGenes(batch_key='99_b0', gene_ids=(), n_var_rows=3)
    with pytest.raises(ValueError, match='no gene of the'):
        build_registry([empty], panel_corpus.token_dict, cohort='panels')


@pytest.mark.parametrize('fmt', ['padded', 'compact'])
def test_legacy_audit_gives_the_stored_legacy_values(panel_corpus, fmt):
    build = panel_corpus.build()
    audit = build.legacy_audit
    stored = _batch_values(load_from_disk(str(
        panel_corpus.legacy_corpus(fmt))))
    assert stored == LEGACY_VALUES
    assert {key: files[0]['legacy_value']
            for key, files in audit['batches'].items()} == stored
    for key, files in audit['batches'].items():
        assert files[0]['legacy_value'] == legacy_gene_panel_value(
            files[0]['n_var_rows'], panel_corpus.token_dict)
    registry = build.registry
    ids = {key: _panel_of(registry, key)['id'] for key in LEGACY_VALUES}
    # size 100: A, B, E and X share a value; size 99: C, C' and E
    assert audit['collisions'] == {
        107: sorted({ids['10_b0'], ids['11_b0'], ids['12_b0']}),
        108: sorted({ids['7_b0'], ids['8_b0'], ids['12_b1'], ids['13_b0']})}
    assert audit['padded'] == ['13_b1', '9_b0']
    assert audit['splits'][ids['14_b0']] == [105, 106]
    assert audit['batches']['14_b1'][0]['status'] == 'split'
    assert audit['batches']['9_b0'][0]['status'] == 'padding+split'
    assert audit['batches']['8_b0'][0]['status'] == 'collision'


def test_tokenizable_genes_are_the_genes_the_tokenizer_selects(
        panel_corpus):
    vocabulary = vocabulary_gene_ids(panel_corpus.token_dict)
    ids = [gene(3), gene(5), gene(3), 'ENSG99999999999', np.nan,
           'spv_xenium', gene(7), '<cls_0>', gene(1)]
    expected = tokenizable_gene_ids(ids, vocabulary)
    assert expected == (gene(1), gene(3), gene(5), gene(7))
    # Every cell expresses every column: the tokens of the index cells are
    # the selected columns
    adata = panel_corpus.adata('7_b0')
    import anndata as ad
    import scipy.sparse as sp
    adata = ad.AnnData(
        X=sp.csr_matrix(np.ones((adata.n_obs, len(ids)), dtype=np.float32)),
        obs=adata.obs, obsm=dict(adata.obsm), uns=dict(adata.uns))
    adata.var['ensembl_id'] = ids
    tokenizer = CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
        model_input_size=3 * 16, rank_tie_break_norm_factor=None,
        include_special_tokens=False))
    tokens = tokenizer._tokenize_adata(adata=adata)['gene_tokens_cell']
    id_of = {v: k for k, v in panel_corpus.token_dict.items()}
    selected = {id_of[int(t)] for row in tokens for t in row if t}
    assert tuple(sorted(selected)) == expected


# -- tokenizers ---------------------------------------------------------------

@pytest.mark.parametrize('fmt', ['padded', 'compact'])
def test_without_registry_the_legacy_rule_is_kept(panel_corpus, fmt):
    dataset = load_from_disk(str(panel_corpus.legacy_corpus(fmt)))
    assert _batch_values(dataset) == LEGACY_VALUES
    with open(panel_corpus.legacy_corpus(fmt) / TOKENIZER_PARAMS_FILE) as f:
        assert 'gene_panel_registry_sha256' not in json.load(f)
    # passing no registry explicitly changes nothing
    adata = panel_corpus.adata('9_b0')
    default = CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
        storage_format=fmt))._tokenize_adata(adata=adata)
    explicit = CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
        storage_format=fmt, gene_panel_registry_path=None))._tokenize_adata(
            adata=adata)
    _assert_same_dicts(default, explicit)


def test_with_registry_each_batch_stores_its_panel(panel_corpus):
    registry = panel_corpus.build().registry
    values = {fmt: _batch_values(load_from_disk(str(
        panel_corpus.registry_corpus(fmt)))) for fmt in ('padded', 'compact')}
    assert values['padded'] == values['compact']
    stored = values['compact']
    assert stored == {key: _panel_of(registry, key)['value']
                      for key in LEGACY_VALUES}
    assert stored['9_b0'] == stored['7_b0']          # A+ merged into A
    assert stored['10_b0'] != stored['11_b0']        # C, C'
    assert stored['7_b0'] != stored['8_b0']          # A, B: equal size
    assert stored['14_b0'] == stored['14_b1']        # D, rows outside vocab
    expected_sha = GenePanelRegistry.load(
        panel_corpus.registry_path(), panel_corpus.token_dict).sha256
    for fmt in ('padded', 'compact'):
        with open(panel_corpus.registry_corpus(fmt)
                  / TOKENIZER_PARAMS_FILE) as f:
            assert json.load(f)['gene_panel_registry_sha256'] == expected_sha
    # the other metatokens are unchanged
    legacy = load_from_disk(str(panel_corpus.legacy_corpus('compact')))
    with_registry = load_from_disk(str(panel_corpus.registry_corpus(
        'compact')))
    for name in ('batch', 'assay', 'species', 'tissue'):
        assert legacy[f'{name}_value'] == with_registry[f'{name}_value']
    assert legacy['gene_tokens'] == with_registry['gene_tokens']


def _tokenize_new(panel_corpus, adata, **kwargs):
    tokenizer = CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
        gene_panel_registry_path=panel_corpus.registry_path(), **kwargs))
    values = tokenizer._tokenize_adata(adata=adata)['gene_panel_value']
    assert len(set(values)) == 1
    return values[0], tokenizer.last_gene_panel_match


def test_new_data_is_matched_to_a_panel(panel_corpus):
    registry = panel_corpus.registry()
    value_b = registry.panel_value(_panel_of(registry.data, '8_b0')['id'])
    # exact
    value, match = _tokenize_new(panel_corpus, panel_corpus.adata('8_b0'))
    assert (value, match.exact, match.jaccard) == (value_b, True, 1.0)
    # B + one gene: J = 100/101 reaches 0.99
    value, match = _tokenize_new(panel_corpus, panel_corpus.adata(
        '8_b0', genes=list(range(200, 300)) + [951]))
    assert (value, match.exact) == (value_b, False)
    assert match.jaccard == pytest.approx(100 / 101)
    # g0..g95 + g700..g703: J = 96/104 to A, below 0.99
    panel_a = _panel_of(registry.data, '7_b0')
    with pytest.warns(UnknownGenePanelWarning,
                      match=rf"closest panel is {panel_a['id']} \(100 genes, "
                            r"Jaccard 0\.923 < 0\.99\)"):
        value, match = _tokenize_new(panel_corpus, panel_corpus.adata(
            '7_b0', genes=list(range(96)) + list(range(700, 704))))
    assert value == 0 and match.panel_id is None
    assert match.closest_panel_id == panel_a['id']
    # a lower threshold matches it
    value, match = _tokenize_new(panel_corpus, panel_corpus.adata(
        '7_b0', genes=list(range(96)) + list(range(700, 704))),
        gene_panel_min_jaccard=0.9)
    assert value == panel_a['value']


def test_equal_jaccard_matches_the_lower_value(panel_corpus):
    registry = panel_corpus.registry()
    genes = [gene(i) for i in list(range(50)) + list(range(200, 250))]
    match = registry.match(genes, min_jaccard='0.3')
    value_a = _panel_of(registry.data, '7_b0')['value']
    value_b = _panel_of(registry.data, '8_b0')['value']
    assert match.jaccard == pytest.approx(1 / 3)
    assert match.value == min(value_a, value_b)


def test_gene_panel_gene_ids_replace_the_var_genes(panel_corpus):
    registry = panel_corpus.registry()
    adata = panel_corpus.adata('8_b0', genes=list(range(200, 250)))
    tokenizer = CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
        gene_panel_registry_path=panel_corpus.registry_path()))
    with pytest.warns(UnknownGenePanelWarning):
        unmatched = tokenizer._tokenize_adata(adata=adata.copy())
    assert set(unmatched['gene_panel_value']) == {0}
    # genes outside the vocabulary are ignored
    ids = [gene(i) for i in range(200, 300)] + ['ENSG99999999999', 'x']
    matched = tokenizer._tokenize_adata(adata=adata.copy(),
                                        gene_panel_gene_ids=ids)
    assert set(matched['gene_panel_value']) == {
        _panel_of(registry.data, '8_b0')['value']}
    # only the gene panel changes
    _assert_same_dicts(matched, unmatched, skip=('gene_panel_value',))


def test_legacy_warning_when_the_gene_panel_is_read_without_registry(
        panel_corpus):
    with pytest.warns(LegacyGenePanelWarning, match='legacy size rule'):
        CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
            special_tokens=['gene_panel']))
    with warnings.catch_warnings():
        warnings.simplefilter('error', LegacyGenePanelWarning)
        CellGraphTokenizer(**panel_corpus.tokenizer_kwargs())
        CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
            special_tokens=['gene_panel'],
            gene_panel_registry_path=panel_corpus.registry_path()))
    with pytest.raises(ValueError, match='gene_panel_min_jaccard'):
        CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
            gene_panel_min_jaccard=0.9))


def test_cell_neighborhood_tokenizer_stores_the_same_values(panel_corpus):
    settings = panel_corpus.tokenizer_kwargs(
        gene_panel_registry_path=panel_corpus.registry_path())
    for key in ('pad_empty_neighbors',):
        settings.pop(key)
    for batch_key in ('9_b0', '11_b0', '14_b1'):
        graph = CellGraphTokenizer(**panel_corpus.tokenizer_kwargs(
            gene_panel_registry_path=panel_corpus.registry_path()))
        neigh = CellNeighborhoodTokenizer(**settings)
        adata = panel_corpus.adata(batch_key)
        expected = graph._tokenize_adata(adata=adata.copy())
        result = neigh._tokenize_adata(adata=adata.copy())
        for name in ('gene_panel', 'batch', 'assay'):
            assert result[f'{name}_value'] == expected[f'{name}_value']
