"""
Seurat v3 / analytic Pearson residual statistics of whole files
(`terra.tokenizers.file_statistics`) and the cell graph tokenizer's
`file_statistics_folder_path`:

* a file with some cells of a section (index cells and their nearest
  neighbours, as a mini-corpus file) tokenized with the statistics of the
  whole section gives these cells the rows a tokenization of the section gives
  them (tokens and values), for the six Seurat / Pearson tokenizations of the
  ablation plan; it also tokenizes files whose own LOESS fit fails;
* the statistics are those the tokenizer computes from the file (filter,
  canonical counts; stored zeros do not change them), are written
  deterministically and listed in the folder's record;
* the tokenizer refuses files without statistics, statistics that changed
  after the record, of other genes, count dtypes or LOESS spans, and settings
  whose Pearson residuals do not read raw counts;
* without the option the tokens, values and the tokenizer record are as
  before, and with it the record only gains its two keys, so that
  `reconcile_tokenizer_params` accepts the model configs as before.
"""

import hashlib
import json
import os
import pickle
import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from datasets import load_from_disk
from scipy.spatial import cKDTree
from skmisc.loess import loess

from terra.preprocessors import (pearson_residual_statistics,
                                 seurat_v3_statistics)
from terra.tokenizers import CellGraphTokenizer, CellNeighborhoodTokenizer
from terra.tokenizers import cell_tokenizers
from terra.tokenizers.file_statistics import (FILE_STATISTICS_RECORD_FILE,
                                              compute_file_statistics,
                                              read_file_statistics,
                                              read_file_statistics_record,
                                              write_file_statistics,
                                              write_file_statistics_record)
from terra.tokenizers.params import (TOKENIZER_PARAMS_FILE,
                                     reconcile_tokenizer_params,
                                     tokenizer_params)

N_VOCABULARY_GENES = 70
# The files also hold genes outside the vocabulary (e.g. control probes),
# which the Seurat v3 statistics include but the tokens do not
GENE_IDS = ([f'ENSG{i:011d}' for i in range(N_VOCABULARY_GENES)]
            + [f'CONTROL{i}' for i in range(10)])
N_NEIGHS = 4
MODEL_INPUT_SIZE = 8 * (N_NEIGHS + 1)
UNS = dict(dataset_id='1', assay='xenium', species='homo_sapiens',
           tissue='skin')
SPAN = 0.3

# The Seurat v3 and Pearson residual tokenizations of the ablation plan, with
# its tokenizer options
NO_NORM = dict(rank_cell_norm_method=None, rank_gene_norm_method=None,
               rank_count_norm_method=None, count_cell_norm_method=None,
               count_gene_norm_method=None, count_count_norm_method=None)
TOKENIZATIONS = {
    'seurat_no_norm_rank': dict(count_gene_norm_method='seurat_v3'),
    'seurat': dict(rank_gene_norm_method='seurat_v3',
                   count_gene_norm_method='seurat_v3'),
    'no_norm_seurat_rank': dict(rank_gene_norm_method='seurat_v3'),
    'pearson_residuals_no_norm_rank': dict(
        count_count_norm_method='analytic_pearson_residuals'),
    'pearson_residuals': dict(
        rank_count_norm_method='analytic_pearson_residuals',
        count_count_norm_method='analytic_pearson_residuals'),
    'no_norm_pearson_residuals_rank': dict(
        rank_count_norm_method='analytic_pearson_residuals'),
}
PLAN_OPTIONS = dict(stable_rank_ties=True, rank_tie_break_norm_factor='mean',
                    zero_expr_from_raw_counts=True, seurat_loess_span=SPAN)
# The keys of the tokenizer record of a padded cell-graph dataset without the
# option (TERRA 3a620d7)
RECORD_KEYS = {
    'tokenizer', 'terra_version', 'model_input_size', 'n_neighs',
    'include_zero_expr_genes', 'include_special_tokens', 'special_tokens',
    'rank_cell_norm_method', 'rank_gene_norm_method',
    'rank_count_norm_method', 'count_cell_norm_method',
    'count_gene_norm_method', 'count_count_norm_method', 'stable_rank_ties',
    'rank_tie_break_norm_factor', 'zero_expr_from_raw_counts',
    'gcrd_basis_target_read_depth', 'gcrd_target_read_depth_per_gene',
    'seurat_loess_span', 'eliminate_stored_zeros', 'pad_empty_neighbors',
    'pf_targets_file_path', 'pf_targets_sha256', 'uses_pf_targets',
    'norm_factor_file_path', 'norm_factor_sha256', 'uses_norm_factors',
    'token_dictionary_sha256'}


@pytest.fixture
def token_dictionary_file_path(tmp_path):
    token_dict = {'<pad>': 0, '<mask>': 1}
    token_dict.update({gene_id: i + 2 for i, gene_id in
                       enumerate(GENE_IDS[:N_VOCABULARY_GENES])})
    for key in ('spv_homo_sapiens', 'spv_skin', 'spv_xenium', 'spv_1_batch0',
                'spv_1_batch1'):
        token_dict[key] = len(token_dict)
    path = tmp_path / 'token_dictionary.pkl'
    with open(path, 'wb') as f:
        pickle.dump(token_dict, f)
    return path


@pytest.fixture
def norm_factor_file_path(tmp_path):
    # 10 distinct values: genes tied in rank fall back to the token id
    values = np.random.default_rng(5).integers(1, 11, N_VOCABULARY_GENES) / 4
    path = tmp_path / 'norm_factors.csv'
    pd.DataFrame({'gene_id': GENE_IDS[:N_VOCABULARY_GENES],
                  'mean': values}).to_csv(path, index=False)
    return path


def _section(n_cells=500, seed=0, batch='batch0', prefix='cell'):
    """A section: counts with a range of gene means, a few filtered cells."""
    rng = np.random.default_rng(seed)
    means = np.exp(rng.uniform(-3, 1.5, len(GENE_IDS)))
    counts = rng.negative_binomial(
        5, 5 / (5 + means), (n_cells, len(GENE_IDS))).astype(np.float32)
    counts[:, 0] += 1  # every cell expresses a vocabulary gene
    adata = ad.AnnData(X=sp.csr_matrix(counts))
    adata.var['ensembl_id'] = GENE_IDS
    adata.obs['cell_id'] = [f'{prefix}_{i}' for i in range(n_cells)]
    adata.obs['filter_pass'] = (rng.uniform(size=n_cells) > 0.05).astype(int)
    adata.obsm['spatial'] = rng.uniform(0, 1000, (n_cells, 2))
    adata.uns.update(UNS, batch=batch)
    return adata


def _mini(section, n_index=12, seed=1):
    """
    The mini-corpus file of a section (as build_minicorpus.py writes it): its
    index cells and their nearest neighbours among the passing cells, in file
    order; and the cell ids of the index cells.
    """
    passing = np.flatnonzero(section.obs['filter_pass'].to_numpy() == 1)
    coords = section.obsm['spatial'][passing]
    index_positions = np.sort(np.random.default_rng(seed).choice(
        len(passing), n_index, replace=False))
    _, neighbors = cKDTree(coords).query(coords[index_positions],
                                         k=N_NEIGHS + 1)
    mini_positions = np.unique(np.concatenate(
        [index_positions, neighbors.ravel()]))
    mini = section[passing[mini_positions]].copy()
    mini.obs['minicorpus_index'] = np.isin(mini_positions, index_positions)
    index_cell_ids = section.obs['cell_id'].to_numpy()[
        passing[index_positions]]
    return mini, index_cell_ids


def _statistics_folder(folder_path, sources, span=SPAN):
    """Statistics of each source file under its name, and the record."""
    for name, source_file_path in sources.items():
        write_file_statistics(compute_file_statistics(source_file_path, span),
                              folder_path, name)
    write_file_statistics_record(folder_path)
    return folder_path


def _tokenizer(token_dictionary_file_path, norm_factor_file_path,
               tokenization, **kwargs):
    return CellGraphTokenizer(
        model_input_size=MODEL_INPUT_SIZE, n_neighs=N_NEIGHS,
        token_dictionary_file_path=token_dictionary_file_path,
        norm_factor_file_path=norm_factor_file_path,
        **{'include_special_tokens': False, **NO_NORM,
           **TOKENIZATIONS[tokenization], **PLAN_OPTIONS, **kwargs})


def _examples(tk, file_path):
    """Formatted example of each cell of a file, by cell id."""
    adata_dict = tk._tokenize_adata(adata_file_path=file_path)
    return {cell_id: tk._format_examples(
                {key: adata_dict[key][i] for key in adata_dict})
            for i, cell_id in enumerate(adata_dict['cell_id'])}


def _assert_examples_equal(example, expected):
    assert example.keys() == expected.keys()
    for key in expected:
        # Exactly (NaN in the same positions)
        np.testing.assert_array_equal(np.asarray(example[key]),
                                      np.asarray(expected[key]),
                                      err_msg=key)


@pytest.fixture
def section_files(tmp_path):
    """A section file, its mini-corpus file (named otherwise) and the
    statistics folder with the section's statistics under the mini file's
    name."""
    section = _section()
    section_path = tmp_path / 'full' / 'section.h5ad'
    section_path.parent.mkdir()
    section.write_h5ad(section_path)
    mini, index_cell_ids = _mini(section)
    mini_path = tmp_path / 'mini' / 'minisection.h5ad'
    mini_path.parent.mkdir()
    mini.write_h5ad(mini_path)
    folder_path = _statistics_folder(tmp_path / 'statistics',
                                     {'minisection': section_path})
    return section_path, mini_path, folder_path, index_cell_ids


@pytest.mark.parametrize('tokenization', TOKENIZATIONS)
def test_mini_file_with_section_statistics_gets_the_section_rows(
        token_dictionary_file_path, norm_factor_file_path, section_files,
        tokenization):
    section_path, mini_path, folder_path, index_cell_ids = section_files
    # The section's rows, as a tokenization of the whole section gives them
    section_examples = _examples(
        _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                   tokenization), section_path)
    mini_examples = _examples(
        _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                   tokenization, file_statistics_folder_path=folder_path),
        mini_path)
    for cell_id in index_cell_ids:
        _assert_examples_equal(mini_examples[cell_id],
                               section_examples[cell_id])
    # With the statistics of its own cells, the mini file gives other rows
    own_examples = _examples(
        _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                   tokenization), mini_path)
    assert any(
        not np.array_equal(own_examples[cell_id]['gene_expr'],
                           section_examples[cell_id]['gene_expr'],
                           equal_nan=True)
        for cell_id in index_cell_ids)


def test_tokenize_data_with_file_statistics(
        tmp_path, token_dictionary_file_path, norm_factor_file_path):
    # Two sections; the mini-corpus files are named as the sections here.
    # Special tokens are read as by the ablation pipeline.
    silver, mini_silver = tmp_path / 'silver', tmp_path / 'mini_silver'
    silver.mkdir()
    mini_silver.mkdir()
    index_cell_ids = []
    for seed, name in enumerate(['b', 'a']):
        section = _section(seed=seed, batch=f'batch{seed}', prefix=name)
        section.write_h5ad(silver / f'{name}.h5ad')
        mini, ids = _mini(section, seed=seed + 7)
        mini.write_h5ad(mini_silver / f'{name}.h5ad')
        index_cell_ids += ids.tolist()
    folder_path = _statistics_folder(
        tmp_path / 'statistics',
        {name: silver / f'{name}.h5ad' for name in ('a', 'b')})
    kwargs = dict(include_special_tokens=True)
    datasets = {}
    for label, input_directory, extra in (
            ('section', silver, {}),
            ('mini', mini_silver,
             {'file_statistics_folder_path': folder_path})):
        tk = _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                        'pearson_residuals', **kwargs, **extra)
        tk.tokenize_data(input_directory=input_directory,
                         output_directory=tmp_path,
                         output_file_prefix=label)
        datasets[label] = tmp_path / f'{label}.dataset'
    rows = {}
    for label, dataset_path in datasets.items():
        dataset = load_from_disk(str(dataset_path))
        rows[label] = {row['cell_id']: row for row in dataset}
    for cell_id in index_cell_ids:
        np.testing.assert_equal(rows['mini'][cell_id],
                                rows['section'][cell_id])

    # The record of the mini dataset names the statistics and the sha256 of
    # their record; that of the section dataset is unchanged
    with open(datasets['section'] / TOKENIZER_PARAMS_FILE) as f:
        section_record = json.load(f)
    with open(datasets['mini'] / TOKENIZER_PARAMS_FILE) as f:
        mini_record = json.load(f)
    assert set(section_record) == RECORD_KEYS
    assert set(mini_record) == RECORD_KEYS | {
        'file_statistics_folder_path', 'file_statistics_record_sha256'}
    assert mini_record['file_statistics_folder_path'] == str(folder_path)
    assert mini_record['file_statistics_record_sha256'] == hashlib.sha256(
        (folder_path / FILE_STATISTICS_RECORD_FILE).read_bytes()).hexdigest()
    assert {key: value for key, value in mini_record.items()
            if not key.startswith('file_statistics')} == section_record

    # A model config of the run (which knows nothing of the statistics) is
    # accepted for the mini dataset, as for the section dataset
    for dataset_path in datasets.values():
        data_config = {'tokenized_data_folder_path': str(dataset_path),
                       'tokenizer_type': 'cell_graph',
                       'norm_factor_file_path': str(norm_factor_file_path),
                       'pf_targets_file_path': None,
                       **NO_NORM, **TOKENIZATIONS['pearson_residuals'],
                       **PLAN_OPTIONS}
        reconcile_tokenizer_params(data_config)
        assert not any(key.startswith('file_statistics')
                       for key in data_config)


def _previous_seurat(x, loess_span=0.75):
    """normalize_by_seurat before the statistics option (TERRA 3a620d7)."""
    if (type(x) == sp._csr.csr_matrix or
    type(x) == sp._csc.csc_matrix):
        x = x.toarray()
    elif type(x) == np.matrix:
        x = np.array(x)
    gene_means = np.mean(x, axis=0)
    gene_vars = np.var(x, axis=0)
    not_const = gene_vars > 0
    model = loess(np.log10(gene_means[not_const]),
                  np.log10(gene_vars[not_const]), span=loess_span, degree=2)
    model.fit()
    expected_log_variances = np.zeros(x.shape[1], dtype=np.float64)
    expected_log_variances[not_const] = model.outputs.fitted_values
    return (x - gene_means) / np.sqrt(10 ** expected_log_variances)


def _previous_pearson(x, theta=100):
    """normalize_by_analytic_pearson_residuals before the statistics option
    (TERRA 3a620d7)."""
    cell_sums = np.sum(x, axis=1).reshape(-1, 1)
    gene_sums = np.sum(x, axis=0).reshape(1, -1)
    sum_total = np.sum(gene_sums)
    mu = np.array(cell_sums @ gene_sums / sum_total)
    diff = np.array(x - mu)
    residuals = diff / np.sqrt(mu + mu ** 2 / theta)
    clip = np.sqrt(x.shape[0])
    return np.clip(residuals, a_min=-clip, a_max=clip)


@pytest.mark.parametrize('tokenization', TOKENIZATIONS)
def test_tokens_without_file_statistics_are_unchanged(
        token_dictionary_file_path, norm_factor_file_path, section_files,
        tokenization, monkeypatch):
    section_path = section_files[0]
    tk = _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                    tokenization)
    examples = _examples(tk, section_path)
    def previous_seurat(x, loess_span, statistics):
        assert statistics is None
        return _previous_seurat(x, loess_span)

    def previous_pearson(x, statistics):
        assert statistics is None
        return _previous_pearson(x)
    monkeypatch.setattr(cell_tokenizers, 'normalize_by_seurat',
                        previous_seurat)
    monkeypatch.setattr(cell_tokenizers,
                        'normalize_by_analytic_pearson_residuals',
                        previous_pearson)
    previous = _examples(tk, section_path)
    assert examples.keys() == previous.keys()
    for cell_id, example in examples.items():
        _assert_examples_equal(example, previous[cell_id])
    assert set(tokenizer_params(tk)) == RECORD_KEYS


def test_file_whose_own_loess_fit_fails_is_tokenized_with_section_statistics(
        tmp_path, token_dictionary_file_path, norm_factor_file_path):
    # A few sparse cells (as in a small mini-corpus file), whose own Seurat v3
    # LOESS fit fails, in a section with enough cells for the fit
    # (11 cells: 'There are other near singularities as well. 0.031008', the
    # error of the mini-corpus files on the farm)
    rng = np.random.default_rng(5)
    n_cells = int(rng.integers(5, 15))
    sparse_counts = rng.poisson(rng.uniform(0.01, 0.2),
                                (n_cells, len(GENE_IDS))).astype(np.float32)
    sparse_counts[:, 0] = 1  # every cell expresses a vocabulary gene
    section = _section()
    counts = section.X.toarray()
    counts[:n_cells] = sparse_counts
    section.X = sp.csr_matrix(counts)
    section.obs['filter_pass'] = 1
    section.write_h5ad(tmp_path / 'section.h5ad')
    (tmp_path / 'mini').mkdir()
    mini_path = tmp_path / 'mini' / 'few_cells.h5ad'
    section[:n_cells].copy().write_h5ad(mini_path)
    try:
        _previous_seurat(sp.csr_matrix(sparse_counts), SPAN)
    except ValueError:
        pass
    else:
        pytest.skip('The LOESS fit of these cells succeeds with this skmisc.')
    with pytest.raises(ValueError):
        _examples(_tokenizer(token_dictionary_file_path,
                             norm_factor_file_path, 'seurat'), mini_path)
    folder_path = _statistics_folder(
        tmp_path / 'statistics', {'few_cells': tmp_path / 'section.h5ad'})
    examples = _examples(
        _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                   'seurat', file_statistics_folder_path=folder_path),
        mini_path)
    assert len(examples) == n_cells


def _write(adata, file_path):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(file_path)
    return file_path


def _non_canonical(x):
    """`x` with unsorted indices, counts >= 2 split into two duplicate
    entries and a stored zero in every row."""
    rng = np.random.default_rng(0)
    data, indices, indptr = [], [], [0]
    for row in range(x.shape[0]):
        start, end = x.indptr[row], x.indptr[row + 1]
        row_data = list(x.data[start:end])
        row_indices = list(x.indices[start:end])
        for k in range(end - start):
            if row_data[k] >= 2:
                row_data[k] -= 1
                row_data.append(np.float32(1))
                row_indices.append(row_indices[k])
        absent = np.setdiff1d(np.arange(x.shape[1]), row_indices)
        row_data.append(np.float32(0))
        row_indices.append(absent[0])
        order = rng.permutation(len(row_data))
        data += [row_data[k] for k in order]
        indices += [row_indices[k] for k in order]
        indptr.append(len(data))
    return sp.csr_matrix((np.asarray(data, dtype=np.float32),
                          np.asarray(indices, dtype=np.int32),
                          np.asarray(indptr, dtype=np.int32)), shape=x.shape)


def test_statistics_are_those_of_the_tokenizer(tmp_path):
    section = _section()
    path = _write(section, tmp_path / 'section.h5ad')
    statistics = compute_file_statistics(path, SPAN)
    # The cells passing the filter, all genes of the file
    passing = section.obs['filter_pass'].to_numpy() == 1
    x = section.X[np.flatnonzero(passing)]
    assert statistics['n_obs'] == passing.sum() < section.n_obs
    assert statistics['n_vars'] == len(GENE_IDS)
    assert statistics['ensembl_id'].tolist() == GENE_IDS
    assert statistics['x_dtype'] == 'float32'
    assert statistics['source_file'] == os.path.abspath(path)
    expected_seurat = seurat_v3_statistics(x, loess_span=SPAN)
    expected_pearson = pearson_residual_statistics(x)
    for key in ('gene_means', 'expected_std'):
        np.testing.assert_array_equal(statistics['seurat'][key],
                                      expected_seurat[key])
    np.testing.assert_array_equal(statistics['pearson']['gene_sums'],
                                  expected_pearson['gene_sums'])
    assert statistics['pearson']['sum_total'] == expected_pearson['sum_total']
    assert statistics['seurat']['n_obs'] == statistics['pearson']['n_obs'] \
        == passing.sum()

    # Stored zeros and a non-canonical matrix (unsorted indices, counts split
    # into duplicate entries) give the same statistics
    other = section.copy()
    other.X = _non_canonical(other.X)
    assert not other.X.has_canonical_format
    assert (other.X.data == 0).any()
    other_statistics = compute_file_statistics(
        _write(other, tmp_path / 'other.h5ad'), SPAN)
    for part, keys in (('seurat', ('gene_means', 'expected_std')),
                       ('pearson', ('gene_sums', 'sum_total'))):
        for key in keys:
            np.testing.assert_array_equal(other_statistics[part][key],
                                          statistics[part][key])

    # Without a span: Pearson residual statistics only
    assert compute_file_statistics(path, None)['seurat'] is None


def test_loess_failure_names_the_file(tmp_path, monkeypatch):
    path = _write(_section(), tmp_path / 'section.h5ad')

    def failing_loess(*args, **kwargs):
        raise ValueError(
            b'There are other near singularities as well. 0.031008')
    monkeypatch.setattr('terra.preprocessors.normalizers.loess',
                        failing_loess)
    with pytest.raises(ValueError, match=r"LOESS fit \(span 0.3\) failed on "
                       + re.escape(f"'{os.path.abspath(path)}'")
                       + r" \(\d+ cells, 80 genes\).*near singularities"):
        compute_file_statistics(path, SPAN)
    # Pearson residual statistics alone need no fit
    assert compute_file_statistics(path, None)['pearson'] is not None


def test_statistics_files_and_record(tmp_path):
    path = _write(_section(), tmp_path / 'section.h5ad')
    statistics = compute_file_statistics(path, SPAN)
    folder_path = tmp_path / 'statistics'
    file_path = write_file_statistics(statistics, folder_path, 'mini_a')
    assert file_path == folder_path / 'mini_a.npz'
    read = read_file_statistics(file_path)
    # Values and dtypes as computed (float32 means and sums of float32
    # counts), the total as a numpy scalar
    for part, keys in (('seurat', ('gene_means', 'expected_std')),
                       ('pearson', ('gene_sums',))):
        for key in keys:
            assert read[part][key].dtype == statistics[part][key].dtype
            np.testing.assert_array_equal(read[part][key],
                                          statistics[part][key])
    assert read['seurat']['gene_means'].dtype == np.float32
    assert type(read['pearson']['sum_total']) is np.float32
    assert read['pearson']['sum_total'] == statistics['pearson']['sum_total']
    for key in ('source_file', 'n_obs', 'n_vars', 'x_dtype', 'terra_version',
                'format_version'):
        assert read[key] == statistics[key]
    assert read['seurat']['loess_span'] == SPAN
    np.testing.assert_array_equal(read['ensembl_id'], GENE_IDS)
    # Equal statistics give byte-identical files
    second = write_file_statistics(statistics, folder_path, 'mini_b')
    assert file_path.read_bytes() == second.read_bytes()
    for name in ('', 'a/b', 'a.npz', '.hidden'):
        with pytest.raises(ValueError, match='Invalid statistics name'):
            write_file_statistics(statistics, folder_path, name)

    record_path = write_file_statistics_record(
        folder_path, names=['mini_a', 'mini_b'],
        metadata={'code_version': 'terra test'})
    assert record_path == folder_path / FILE_STATISTICS_RECORD_FILE
    record = read_file_statistics_record(folder_path)
    assert record['seurat_loess_span'] == SPAN
    assert record['n_files'] == 2
    assert record['metadata'] == {'code_version': 'terra test'}
    assert record['files']['mini_a.npz'] == {
        'sha256': hashlib.sha256(file_path.read_bytes()).hexdigest(),
        'source_file': os.path.abspath(path), 'n_obs': statistics['n_obs'],
        'n_vars': len(GENE_IDS), 'x_dtype': 'float32',
        'seurat_loess_span': SPAN,
        'terra_version': statistics['terra_version']}
    # Exactly the given names; one LOESS span
    with pytest.raises(ValueError, match='1 missing'):
        write_file_statistics_record(folder_path,
                                     names=['mini_a', 'mini_b', 'mini_c'])
    with pytest.raises(ValueError, match='1 others'):
        write_file_statistics_record(folder_path, names=['mini_a'])
    write_file_statistics(compute_file_statistics(path, 0.5), folder_path,
                          'mini_c')
    with pytest.raises(ValueError, match='several LOESS spans'):
        write_file_statistics_record(folder_path)
    # Statistics without Seurat v3 statistics do not count
    write_file_statistics(compute_file_statistics(path, None), folder_path,
                          'mini_c')
    write_file_statistics_record(folder_path)
    record = read_file_statistics_record(folder_path)
    assert record['seurat_loess_span'] == SPAN
    assert record['files']['mini_c.npz']['seurat_loess_span'] is None
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(ValueError, match='holds no statistics'):
        write_file_statistics_record(empty)


def test_settings_that_cannot_use_file_statistics_are_refused(
        tmp_path, token_dictionary_file_path, norm_factor_file_path,
        section_files):
    folder_path = section_files[2]
    common = dict(model_input_size=MODEL_INPUT_SIZE, n_neighs=N_NEIGHS,
                  token_dictionary_file_path=token_dictionary_file_path,
                  norm_factor_file_path=norm_factor_file_path,
                  include_special_tokens=False,
                  file_statistics_folder_path=folder_path)
    with pytest.raises(ValueError, match='only implemented for the '
                       'CellGraphTokenizer'):
        CellNeighborhoodTokenizer(**common, **{**NO_NORM,
                                               **TOKENIZATIONS['seurat']})
    with pytest.raises(ValueError, match='no normalization reads file '
                       'statistics'):
        CellGraphTokenizer(**common, **{**NO_NORM,
                                        'count_count_norm_method':
                                            'shifted_log'})
    for before in (dict(count_cell_norm_method='read_depth'),
                   dict(count_gene_norm_method='mean')):
        with pytest.raises(ValueError, match='raw counts'):
            CellGraphTokenizer(**common, **{
                **NO_NORM, **TOKENIZATIONS['pearson_residuals_no_norm_rank'],
                **before})
    # Seurat v3 statistics of another LOESS span, or none
    with pytest.raises(ValueError, match=r'span 0.3, but .* span 0.75'):
        CellGraphTokenizer(**common, **{**NO_NORM, **TOKENIZATIONS['seurat']})
    pearson_only = tmp_path / 'pearson_only'
    write_file_statistics(compute_file_statistics(section_files[0], None),
                          pearson_only, 'minisection')
    write_file_statistics_record(pearson_only)
    with pytest.raises(ValueError, match='no Seurat v3 statistics'):
        _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                   'seurat', file_statistics_folder_path=pearson_only)
    # ... which Pearson residuals do not need
    _tokenizer(token_dictionary_file_path, norm_factor_file_path,
               'pearson_residuals', file_statistics_folder_path=pearson_only)
    # A folder without record
    with pytest.raises(FileNotFoundError, match=FILE_STATISTICS_RECORD_FILE):
        _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                   'seurat', file_statistics_folder_path=tmp_path)


def test_files_without_fitting_statistics_are_refused(
        tmp_path, token_dictionary_file_path, norm_factor_file_path,
        section_files):
    section_path, mini_path, folder_path, _ = section_files

    def tokenizer(**kwargs):
        return _tokenizer(token_dictionary_file_path, norm_factor_file_path,
                          'seurat', file_statistics_folder_path=folder_path,
                          **kwargs)

    # A file without statistics: tokenize_data stops before the first file
    extra = _write(ad.read_h5ad(mini_path), tmp_path / 'mini' / 'other.h5ad')
    with pytest.raises(ValueError, match=r"lacks statistics of 1 input files "
                       + re.escape(f"(e.g. ['{extra}'])")):
        tokenizer().tokenize_data(input_directory=mini_path.parent,
                                  output_directory=tmp_path,
                                  output_file_prefix='refused')
    assert not (tmp_path / 'refused.dataset').exists()
    with pytest.raises(ValueError, match="no statistics 'other.npz'"):
        tokenizer()._tokenize_adata(adata_file_path=extra)
    extra.unlink()
    # Two input files with the stem of the statistics
    _write(ad.read_h5ad(mini_path), tmp_path / 'mini' / 'sub' /
           'minisection.h5ad')
    with pytest.raises(ValueError, match=r"stems \['minisection'\]"):
        tokenizer().tokenize_data(input_directory=mini_path.parent,
                                  output_directory=tmp_path,
                                  output_file_prefix='refused')
    # An AnnData object has no file name
    with pytest.raises(ValueError, match='not an AnnData object'):
        tokenizer()._tokenize_adata(adata=ad.read_h5ad(mini_path))

    # Another gene order, another count dtype
    mini = ad.read_h5ad(mini_path)
    permuted = mini[:, np.r_[1, 0, 2:mini.n_vars]].copy()
    other_dir = tmp_path / 'other'
    with pytest.raises(ValueError, match=r"gene order .*\(2 positions "
                       r"differ, e.g. 0: 'ENSG00000000000' in the "
                       r"statistics, 'ENSG00000000001' in the file"):
        tokenizer()._tokenize_adata(adata_file_path=_write(
            permuted, other_dir / 'genes' / 'minisection.h5ad'))
    as_float64 = mini.copy()
    as_float64.X = as_float64.X.astype(np.float64)
    with pytest.raises(ValueError, match='float32 counts, but its counts are '
                       'float64'):
        tokenizer()._tokenize_adata(adata_file_path=_write(
            as_float64, other_dir / 'dtype' / 'minisection.h5ad'))

    # Statistics recomputed after the record was written are the same file;
    # statistics that changed are refused
    tk = tokenizer()
    write_file_statistics(compute_file_statistics(section_path, SPAN),
                          folder_path, 'minisection')
    tk._tokenize_adata(adata_file_path=mini_path)
    (folder_path / 'minisection.npz').write_bytes(
        (folder_path / 'minisection.npz').read_bytes() + b'\0')
    with pytest.raises(ValueError, match='changed after the record'):
        tk._tokenize_adata(adata_file_path=mini_path)
