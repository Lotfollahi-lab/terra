"""
Training-gene lists (``terra.tokenizers.training_genes``) and the tokenizers'
``restrict_to_genes``: the list derived from the train-only norm factors, its
file format, how a model's list is resolved, and the restricted tokenization,
which must equal the tokenization of the same data whose left-out genes are
renamed to ids outside the vocabulary.
"""

import json
import pickle

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

datasets = pytest.importorskip('datasets')

from terra.tokenizers import CellGraphTokenizer, CellNeighborhoodTokenizer
from terra.tokenizers.params import TOKENIZER_PARAMS_FILE, tokenizer_params
from terra.tokenizers.training_genes import (
    NORM_FACTOR_FIX_COMMIT, TRAINING_GENES_FILE, TRAINING_GENES_FORMAT,
    GeneExclusionReport, TrainingGenes, TrainingGenesUnavailable,
    derive_training_genes, genes_sha256, read_training_genes,
    resolve_training_genes, write_training_genes)


def gene(i):
    return f'ENSG{i:011d}'


VOCABULARY = frozenset(gene(i) for i in range(20))


def _norm_factors(tmp_path, record=True, **record_overrides):
    """
    Norm factors of 24 genes: 0-9 expressed, 10-14 probed but never
    expressed, 15-19 vocabulary genes no file probes, 20-23 expressed genes
    outside the vocabulary.
    """
    rows = []
    for i in range(24):
        expressed = i < 10 or i >= 20
        probed = i < 15 or i >= 20
        rows.append({'gene_id': gene(i),
                     'n_cells': 50 if expressed else 0,
                     'n_nonzero_cells': 7 if expressed else 0,
                     'n_probing_cells': 50 if probed else 0,
                     'tie_break_mean': 0.5 + i / 100 if expressed else 9.0})
    path = tmp_path / 'cohort_train_norm_factors.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    if record:
        content = {'n_cells': 100, 'excluded_batch_ids': ['1_batch0',
                                                          '2_batch0'],
                   'tie_break_mean_fill': 9.0,
                   'n_genes': 24, 'n_genes_not_detected_in_training': 10}
        content.update(record_overrides)
        path.with_suffix('.json').write_text(json.dumps(content))
    return path


EXPRESSED_VOCABULARY = [gene(i) for i in range(10)]
# The batches the record of _norm_factors leaves out
HELDOUT = ['1_batch0', '2_batch0']


# --------------------------------------------------------------------------
# Derivation
# --------------------------------------------------------------------------

def test_derive_expressed_vocabulary_genes(tmp_path):
    genes, source = derive_training_genes(
        _norm_factors(tmp_path), VOCABULARY,
        heldout_batch_ids=HELDOUT, n_training_rows=100)
    # Probed-but-unexpressed and non-vocabulary genes are left out
    assert genes == EXPRESSED_VOCABULARY
    assert source['method'] == 'norm_factors'
    assert source['column'] == 'n_nonzero_cells'
    assert source['n_training_cells'] == 100
    assert source['n_training_rows'] == 100
    assert source['n_vocabulary_genes'] == 20
    assert source['n_vocabulary_genes_probed'] == 15
    assert source['excluded_batch_ids'] == ['1_batch0', '2_batch0']
    assert source['notes'] == []
    assert len(source['norm_factor_sha256']) == 64
    assert len(source['norm_factor_record_sha256']) == 64


def test_derive_without_record_is_unavailable(tmp_path):
    with pytest.raises(TrainingGenesUnavailable,
                       match=NORM_FACTOR_FIX_COMMIT):
        derive_training_genes(_norm_factors(tmp_path, record=False),
                              VOCABULARY)


def test_derive_needs_every_heldout_batch_excluded(tmp_path):
    with pytest.raises(TrainingGenesUnavailable, match='did not train on'):
        derive_training_genes(_norm_factors(tmp_path), VOCABULARY,
                              heldout_batch_ids=['1_batch0', '3_batch0'])


def test_derive_needs_the_heldout_batches_of_the_record(tmp_path):
    # The record leaves out batches the model trains on (e.g. a run on all
    # cells with train-only norm factors): their genes would be missing
    path = _norm_factors(tmp_path)
    for heldout in (['1_batch0'], []):
        with pytest.raises(TrainingGenesUnavailable, match=(
                r"leave out 1 batches that the model does not hold out .*"
                r"'2_batch0'" if heldout else
                r'leave out 2 batches that the model does not hold out')):
            derive_training_genes(path, VOCABULARY,
                                  heldout_batch_ids=heldout,
                                  n_training_rows=50)
    # A record without excluded batches fits a model trained on all cells
    genes, _ = derive_training_genes(
        _norm_factors(tmp_path, excluded_batch_ids=[]), VOCABULARY,
        n_training_rows=100)
    assert genes == EXPRESSED_VOCABULARY


def test_derive_compares_the_training_rows(tmp_path):
    path = _norm_factors(tmp_path)
    with pytest.raises(TrainingGenesUnavailable, match='more than'):
        derive_training_genes(path, VOCABULARY, heldout_batch_ids=HELDOUT,
                              n_training_rows=101)
    genes, source = derive_training_genes(path, VOCABULARY,
                                          heldout_batch_ids=HELDOUT,
                                          n_training_rows=60)
    assert genes == EXPRESSED_VOCABULARY
    assert len(source['notes']) == 1 and 'never saw' in source['notes'][0]
    _, source = derive_training_genes(path, VOCABULARY,
                                      heldout_batch_ids=HELDOUT,
                                      n_training_rows=None)
    assert source['notes'] == [
        'The number of training rows was not compared with the 100 cells of '
        'the norm factors (it was not given, e.g. epoch splits); the list '
        'covers the cells of the norm factors.']


def test_derive_needs_the_columns(tmp_path):
    path = _norm_factors(tmp_path)
    frame = pd.read_csv(path).drop(columns='n_nonzero_cells')
    frame.to_csv(path, index=False)
    with pytest.raises(TrainingGenesUnavailable, match='n_nonzero_cells'):
        derive_training_genes(path, VOCABULARY, heldout_batch_ids=HELDOUT)


def test_derive_refuses_an_inconsistent_file(tmp_path):
    path = _norm_factors(tmp_path)
    frame = pd.read_csv(path)
    # An expressed gene with the fill of genes never detected
    frame.loc[0, 'tie_break_mean'] = 9.0
    frame.to_csv(path, index=False)
    with pytest.raises(TrainingGenesUnavailable, match='inconsistent'):
        derive_training_genes(path, VOCABULARY, heldout_batch_ids=HELDOUT)
    frame = pd.read_csv(_norm_factors(tmp_path))
    frame.loc[0, 'n_probing_cells'] = 0
    frame.to_csv(path, index=False)
    with pytest.raises(TrainingGenesUnavailable, match='inconsistent'):
        derive_training_genes(path, VOCABULARY, heldout_batch_ids=HELDOUT)


def test_derive_legacy_all_cell_file(tmp_path):
    # Files without a record: n_cells > 0 marks the detected genes
    path = _norm_factors(tmp_path, record=False)
    frame = pd.read_csv(path)
    frame.loc[12, 'n_nonzero_cells'] = 3   # the bug of the old column
    frame.to_csv(path, index=False)
    genes, source = derive_training_genes(path, VOCABULARY, column='n_cells',
                                          require_record=False)
    assert genes == EXPRESSED_VOCABULARY
    assert source['column'] == 'n_cells'
    assert any('No record' in note for note in source['notes'])
    with pytest.raises(TrainingGenesUnavailable, match='no record'):
        derive_training_genes(path, VOCABULARY, column='n_cells',
                              require_record=False,
                              heldout_batch_ids=['1_batch0'])


def test_derive_uses_the_first_row_of_a_gene(tmp_path):
    path = _norm_factors(tmp_path)
    frame = pd.read_csv(path)
    duplicate = frame.iloc[[12]].copy()
    duplicate['n_nonzero_cells'] = 5
    duplicate['n_cells'] = 5
    duplicate['tie_break_mean'] = 0.7
    pd.concat([frame, duplicate]).to_csv(path, index=False)
    genes, _ = derive_training_genes(path, VOCABULARY,
                                     heldout_batch_ids=HELDOUT)
    assert genes == EXPRESSED_VOCABULARY


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

def test_list_round_trip(tmp_path):
    assert genes_sha256(['b', 'a', 'a']) == genes_sha256(['a', 'b'])
    content = write_training_genes(tmp_path / 'list.json', [gene(3), gene(1),
                                                            gene(1)],
                                   source={'method': 'explicit'})
    assert content['format'] == TRAINING_GENES_FORMAT
    assert content['genes'] == [gene(1), gene(3)]
    listed = read_training_genes(tmp_path / 'list.json')
    assert listed.genes == {gene(1), gene(3)}
    assert listed.sha256 == content['genes_sha256']
    assert listed.record['source'] == {'method': 'explicit'}
    with pytest.raises(FileExistsError):
        write_training_genes(tmp_path / 'list.json', [gene(1)],
                             source={'method': 'explicit'})


def test_text_list(tmp_path):
    (tmp_path / 'genes.txt').write_text(
        f'# training genes\n{gene(2)}\n\n{gene(1)}  # a comment\n{gene(2)}\n')
    listed = read_training_genes(tmp_path / 'genes.txt')
    assert listed.genes == {gene(1), gene(2)}
    assert listed.sha256 == genes_sha256([gene(1), gene(2)])
    (tmp_path / 'empty.txt').write_text('# nothing\n')
    with pytest.raises(ValueError, match='empty'):
        read_training_genes(tmp_path / 'empty.txt')


def test_edited_or_foreign_files_are_refused(tmp_path):
    write_training_genes(tmp_path / 'list.json', [gene(1), gene(2)],
                         source={'method': 'explicit'})
    content = json.loads((tmp_path / 'list.json').read_text())
    content['genes'].append(gene(5))
    (tmp_path / 'list.json').write_text(json.dumps(content))
    with pytest.raises(ValueError, match='edited'):
        read_training_genes(tmp_path / 'list.json')
    (tmp_path / 'other.json').write_text(json.dumps({'format': 'other'}))
    with pytest.raises(ValueError, match='format'):
        read_training_genes(tmp_path / 'other.json')


def test_untrained_token_lut():
    token_dict = {'<pad>': 0, 'cls_0': 1, gene(0): 2, gene(1): 3,
                  'spv_x': 4, gene(2): 6}
    listed = TrainingGenes(genes=frozenset({gene(1)}),
                           sha256=genes_sha256([gene(1)]))
    lut = listed.untrained_token_lut(token_dict)
    assert lut.tolist() == [False, False, True, False, False, False, True]


# --------------------------------------------------------------------------
# Resolution for a model
# --------------------------------------------------------------------------

def _model_folder(tmp_path, genes=None, record='written'):
    folder = tmp_path / 'model'
    folder.mkdir(parents=True)
    config = {'data': {}}
    if genes is not None:
        content = write_training_genes(folder / TRAINING_GENES_FILE, genes,
                                       source={'method': 'explicit'})
        if record == 'written':
            config['data']['training_genes'] = {
                'status': 'written', 'file': TRAINING_GENES_FILE,
                'path': str(tmp_path / 'run' / TRAINING_GENES_FILE),
                'sha256': content['genes_sha256'],
                'n_genes': content['n_genes']}
    elif record == 'unavailable':
        config['data']['training_genes'] = {'status': 'unavailable',
                                            'reason': 'no record'}
    return folder, config


def test_resolve_auto(tmp_path):
    folder, config = _model_folder(tmp_path, [gene(1), gene(2)])
    listed, reason = resolve_training_genes('auto', folder, config)
    assert listed.genes == {gene(1), gene(2)} and reason == ''
    assert listed.source == 'model_folder'
    # No record to check against (e.g. a list added to an older run)
    del config['data']['training_genes']
    listed, _ = resolve_training_genes('auto', folder, config)
    assert listed.genes == {gene(1), gene(2)}


def test_resolve_auto_without_a_list(tmp_path):
    folder, config = _model_folder(tmp_path)
    listed, reason = resolve_training_genes('auto', folder, config)
    assert listed is None and TRAINING_GENES_FILE in reason
    folder2, config2 = _model_folder(tmp_path / 'b', record='unavailable')
    listed, reason = resolve_training_genes('auto', folder2, config2)
    assert listed is None and 'no record' in reason


def test_resolve_recorded_list_missing_from_the_folder(tmp_path):
    folder, config = _model_folder(tmp_path, [gene(1), gene(2)])
    (folder / TRAINING_GENES_FILE).unlink()
    with pytest.raises(ValueError, match='Copy training_genes.json'):
        resolve_training_genes('auto', folder, config)
    # The recorded path (e.g. the run folder on the training cluster)
    run = tmp_path / 'run'
    run.mkdir()
    write_training_genes(run / TRAINING_GENES_FILE, [gene(2), gene(1)],
                         source={'method': 'explicit'})
    listed, _ = resolve_training_genes('auto', folder, config)
    assert listed.genes == {gene(1), gene(2)}
    assert listed.source == 'model_config_path'


def test_resolve_refuses_another_list_than_recorded(tmp_path):
    folder, config = _model_folder(tmp_path, [gene(1), gene(2)])
    (folder / TRAINING_GENES_FILE).unlink()
    write_training_genes(folder / TRAINING_GENES_FILE, [gene(1)],
                         source={'method': 'explicit'})
    with pytest.raises(ValueError, match='not the training-gene list'):
        resolve_training_genes('auto', folder, config)


def test_resolve_explicit_and_none(tmp_path):
    folder, config = _model_folder(tmp_path, [gene(1), gene(2)])
    (tmp_path / 'mine.txt').write_text(f'{gene(7)}\n')
    listed, _ = resolve_training_genes(tmp_path / 'mine.txt', folder, config)
    assert listed.genes == {gene(7)} and listed.source == 'explicit'
    listed, _ = resolve_training_genes(str(tmp_path / 'mine.txt'), None,
                                       None)
    assert listed.genes == {gene(7)}
    assert resolve_training_genes(None, folder, config)[0] is None
    same = TrainingGenes(genes=frozenset({gene(3)}),
                         sha256=genes_sha256([gene(3)]))
    assert resolve_training_genes(same, folder, config)[0] is same
    with pytest.raises(TypeError):
        resolve_training_genes(3, folder, config)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def test_report_of_an_anndata():
    X = np.zeros((6, 5), dtype=np.float32)
    X[:4, 0] = 1     # trained
    X[:3, 1] = 2     # left out, 3 cells
    X[:1, 2] = 1     # left out, 1 cell; duplicated id in column 3
    X[4:, 3] = 1     # 2 more cells of the duplicated id
    adata = ad.AnnData(X=sp.csr_matrix(X))
    adata.var_names = ['A', 'B', 'C', 'C2', 'OUT']
    adata.var['ensembl_id'] = [gene(0), gene(1), gene(2), gene(2), 'other']
    listed = TrainingGenes(genes=frozenset({gene(0)}),
                           sha256=genes_sha256([gene(0)]))
    report = GeneExclusionReport.from_adata(adata, listed, VOCABULARY)
    assert report.n_dataset_genes == 3
    assert report.excluded_genes == (gene(1), gene(2))
    assert report.excluded_genes_n_cells == (3, 3)
    assert report.excluded_gene_names == ('B', 'C')
    message = report.warning_message('x')
    assert message.startswith(
        "2 of 3 genes in this dataset were not present in the model's "
        'training data and are excluded: ')
    assert f'{gene(1)} (B, 3 cells)' in message and '(full list: x)' in message
    uns = report.to_uns()
    assert uns['applied'] is True and uns['n_excluded_genes'] == 2
    assert list(uns['excluded_genes']) == [gene(1), gene(2)]
    dense = adata.copy()
    dense.X = X
    assert GeneExclusionReport.from_adata(
        dense, listed, VOCABULARY).excluded_genes_n_cells == (3, 3)


def test_report_shows_ten_genes():
    report = GeneExclusionReport(
        applied=True, n_dataset_genes=30,
        excluded_genes=tuple(gene(i) for i in range(12)),
        excluded_genes_n_cells=tuple(range(12, 0, -1)),
        excluded_gene_names=('',) * 12)
    message = report.warning_message('somewhere')
    assert message.count('cells)') == 10 and 'and 2 more' in message


# --------------------------------------------------------------------------
# Tokenizers
# --------------------------------------------------------------------------

N_GENES = 40
TRAINED = [gene(i) for i in range(N_GENES) if i % 3 != 1]


def _write(tmp_path):
    rng = np.random.default_rng(3)
    token_dict = {'<pad>': 0, '<mask>': 1}
    token_dict.update({gene(i): 2 + i for i in range(N_GENES)})
    for name in ('spv_0_b0', 'spv_xenium', 'spv_homo_sapiens', 'spv_lung'):
        token_dict[name] = len(token_dict)
    with open(tmp_path / 'td.pkl', 'wb') as f:
        pickle.dump(token_dict, f)
    pd.DataFrame({'gene_id': [gene(i) for i in range(N_GENES)],
                  'tie_break_mean': rng.uniform(0.1, 2, N_GENES)}).to_csv(
        tmp_path / 'nf.csv', index=False)
    n_cells = 30
    counts = rng.poisson(0.8, (n_cells, N_GENES + 3))
    counts[:4] = rng.poisson(4, (4, N_GENES + 3))    # more genes than SEQ
    counts[5] = 0                                    # empty cell
    # A cell expressing only genes that are left out
    counts[6, [i for i in range(N_GENES) if i % 3 != 1] + [N_GENES + 2]] = 0
    adata = ad.AnnData(X=sp.csr_matrix(counts.astype(np.float32)))
    # Two columns outside the vocabulary, one duplicated (trained) id
    adata.var['ensembl_id'] = ([gene(i) for i in range(N_GENES)]
                               + ['ENSG99999999999', 'other', gene(3)])
    adata.var_names = [f'g{i}' for i in range(N_GENES + 3)]
    adata.obs['cell_id'] = [f'0_b0_{i}' for i in range(n_cells)]
    adata.obsm['spatial'] = rng.uniform(0, 100, (n_cells, 2))
    adata.uns.update(dataset_id='0', batch='b0', assay='xenium',
                     species='homo_sapiens', tissue='lung')
    (tmp_path / 'in').mkdir()
    adata.write_h5ad(tmp_path / 'in' / 'b0.h5ad')
    renamed = adata.copy()
    renamed.var['ensembl_id'] = [
        f'NOTINVOCAB{j}' if (isinstance(g, str) and g.startswith('ENSG')
                             and g not in TRAINED and g != 'ENSG99999999999')
        else g for j, g in enumerate(adata.var['ensembl_id'])]
    (tmp_path / 'renamed').mkdir()
    renamed.write_h5ad(tmp_path / 'renamed' / 'b0.h5ad')
    return dict(token_dictionary_file_path=tmp_path / 'td.pkl',
                norm_factor_file_path=str(tmp_path / 'nf.csv'),
                n_neighs=4, model_input_size=8 * 5)


CORPUS = dict(rank_cell_norm_method=None, rank_gene_norm_method=None,
              rank_count_norm_method=None, count_cell_norm_method=None,
              count_gene_norm_method=None,
              count_count_norm_method='shifted_log', stable_rank_ties=True,
              rank_tie_break_norm_factor='tie_break_mean',
              eliminate_stored_zeros=True)
TOKENIZER_CASES = {
    'corpus_padded': (CellGraphTokenizer, dict(
        CORPUS, pad_empty_neighbors=True)),
    'corpus_compact': (CellGraphTokenizer, dict(
        CORPUS, pad_empty_neighbors=True, storage_format='compact')),
    'no_pad_empty': (CellGraphTokenizer, dict(CORPUS)),
    'read_depth': (CellGraphTokenizer, dict(
        CORPUS, rank_cell_norm_method='read_depth',
        count_cell_norm_method='read_depth', pad_empty_neighbors=True)),
    'pflog1ppf': (CellGraphTokenizer, dict(
        CORPUS, count_count_norm_method='pflog1ppf',
        pad_empty_neighbors=True)),
    'dense': (CellGraphTokenizer, dict(
        CORPUS, rank_count_norm_method='analytic_pearson_residuals',
        zero_expr_from_raw_counts=True, pad_empty_neighbors=True)),
    'neighborhood': (CellNeighborhoodTokenizer, dict(CORPUS)),
    'neighborhood_dense': (CellNeighborhoodTokenizer, dict(
        CORPUS, rank_count_norm_method='analytic_pearson_residuals',
        zero_expr_from_raw_counts=True)),
}


def _tokenize(tmp_path, Tokenizer, folder, name, **kwargs):
    tokenizer = Tokenizer(**kwargs)
    tokenizer.tokenize_data(tmp_path / folder, tmp_path, name,
                            use_generator=False,
                            cache_directory_path=str(tmp_path / 'cache'
                                                     / name))
    return datasets.load_from_disk(str(tmp_path / f'{name}.dataset'))


@pytest.fixture(scope='module')
def tokenizer_input(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('restrict')
    return tmp_path, _write(tmp_path)


def _table(dataset):
    return dataset.with_format(None).data.table


@pytest.mark.parametrize('case', list(TOKENIZER_CASES))
def test_restricted_tokenization_equals_renamed_genes(tokenizer_input, case):
    # Left-out genes behave like genes outside the vocabulary: they count in
    # the normalizations but are never ranked or tokenized
    tmp_path, base = tokenizer_input
    Tokenizer, settings = TOKENIZER_CASES[case]
    restricted = _tokenize(tmp_path, Tokenizer, 'in', f'{case}_restricted',
                           **base, **settings, restrict_to_genes=TRAINED)
    renamed = _tokenize(tmp_path, Tokenizer, 'renamed', f'{case}_renamed',
                        **base, **settings)
    unrestricted = _tokenize(tmp_path, Tokenizer, 'in', f'{case}_all',
                             **base, **settings)
    assert _table(restricted).equals(_table(renamed))
    assert not _table(restricted).equals(_table(unrestricted))
    folder = tmp_path / f'{case}_restricted.dataset'
    record = json.loads((folder / TOKENIZER_PARAMS_FILE).read_text())
    assert record['restrict_to_genes_sha256'] == genes_sha256(TRAINED)
    assert record['restrict_to_genes_n'] == len(TRAINED)
    other = json.loads((tmp_path / f'{case}_all.dataset'
                        / TOKENIZER_PARAMS_FILE).read_text())
    assert 'restrict_to_genes_sha256' not in other
    assert {k: v for k, v in record.items()
            if not k.startswith('restrict_to_genes')} == other


@pytest.mark.parametrize('case', ['corpus_padded', 'corpus_compact'])
def test_no_restriction_is_unchanged(tokenizer_input, case):
    tmp_path, base = tokenizer_input
    Tokenizer, settings = TOKENIZER_CASES[case]
    default = _tokenize(tmp_path, Tokenizer, 'in', f'{case}_default',
                        **base, **settings)
    none = _tokenize(tmp_path, Tokenizer, 'in', f'{case}_none',
                     **base, **settings, restrict_to_genes=None)
    assert _table(default).equals(_table(none))
    assert default.features == none.features
    assert (json.loads((tmp_path / f'{case}_default.dataset'
                        / TOKENIZER_PARAMS_FILE).read_text())
            == json.loads((tmp_path / f'{case}_none.dataset'
                           / TOKENIZER_PARAMS_FILE).read_text()))


def test_gene_columns(tokenizer_input):
    tmp_path, base = tokenizer_input
    ids = [gene(0), gene(1), 'other', gene(1), float('nan'), gene(2)]
    tokenizer = CellGraphTokenizer(**base, **CORPUS)
    assert tokenizer._gene_columns(ids).tolist() == [0, 1, 3, 5]
    restricted = CellGraphTokenizer(**base, **CORPUS,
                                    restrict_to_genes=[gene(1), gene(2)])
    # Duplicated ids keep all their columns
    assert restricted._gene_columns(ids).tolist() == [1, 3, 5]
    assert tokenizer_params(tokenizer).get('restrict_to_genes_n') is None
    assert tokenizer_params(restricted)['restrict_to_genes_n'] == 2


def test_empty_cell_warning_names_the_training_genes(tokenizer_input):
    tmp_path, base = tokenizer_input
    adata = ad.read_h5ad(tmp_path / 'in' / 'b0.h5ad')
    tokenizer = CellGraphTokenizer(**base, **CORPUS,
                                   restrict_to_genes=TRAINED)
    with pytest.warns(UserWarning, match="the model's training genes"):
        tokenizer._tokenize_adata(adata=adata)
