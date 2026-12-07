"""
Statistics of the Seurat v3 and analytic Pearson residual normalizations, split
from the transforms so that cells can be normalized with the statistics of
other cells (e.g. of the whole section they were taken from):

* without statistics both normalizations return what they returned before
  (bit-identical to the previous implementation, copied below);
* `seurat_v3_statistics` / `pearson_residual_statistics` are bit-identical to
  the statistics the normalizations compute from the same matrix, for every
  layout, dtype and block size, and the Seurat v3 statistics are computed
  without densifying the whole matrix;
* cells normalized with the statistics of all cells get exactly the values
  (and gene ranks) they get in the normalization of all cells;
* statistics of another gene panel or LOESS span are refused.
"""

import numpy as np
import pytest
import scipy.sparse as sp
from skmisc.loess import loess

from terra.preprocessors import (normalize_by_analytic_pearson_residuals,
                                 normalize_by_seurat,
                                 pearson_residual_statistics,
                                 seurat_v3_statistics)

N_OBS = 700
N_VARS = 91  # an odd number: the last block of 2 or 5 columns has 1 left over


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

    gene_log_means = np.log10(gene_means[not_const])
    gene_log_variances = np.log10(gene_vars[not_const])

    model = loess(gene_log_means,
                  gene_log_variances,
                  span=loess_span,
                  degree=2)
    model.fit()

    expected_log_variances = np.zeros(x.shape[1], dtype=np.float64)
    expected_log_variances[not_const] = model.outputs.fitted_values
    expected_variances = 10 ** expected_log_variances
    expected_standard_deviation = np.sqrt(expected_variances)

    y = (x - gene_means) / expected_standard_deviation

    return y


def _previous_pearson(x, theta=100):
    """normalize_by_analytic_pearson_residuals before the statistics option
    (TERRA 3a620d7)."""
    if theta <= 0:
        raise ValueError('Pearson residuals require theta > 0')

    cell_sums = np.sum(x, axis=1).reshape(-1, 1)
    gene_sums = np.sum(x, axis=0).reshape(1, -1)
    sum_total = np.sum(gene_sums)

    mu = np.array(cell_sums @ gene_sums / sum_total)
    diff = np.array(x - mu)
    residuals = diff / np.sqrt(mu + mu ** 2 / theta)

    clip = np.sqrt(x.shape[0])
    y = np.clip(residuals, a_min=-clip, a_max=clip)

    return y


def _counts(n_obs=N_OBS, n_vars=N_VARS, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    means = np.exp(rng.uniform(-3, 3, n_vars))
    x = rng.negative_binomial(5, 5 / (5 + means), (n_obs, n_vars))
    if np.issubdtype(dtype, np.floating):
        x = x.astype(dtype)
        # Non-integer values, whose float sums depend on the summation order,
        # so that only the same order gives bit-identical statistics
        x[:, 1] = rng.uniform(0, 1000, n_obs)
    else:
        x = x.astype(dtype)
    x[:, 2] = 0  # a constant gene (expected standard deviation 1)
    return x


LAYOUTS = {
    'csr': sp.csr_matrix,
    'csc': sp.csc_matrix,
    'dense': np.ascontiguousarray,
    'dense_fortran': np.asfortranarray,
    'matrix': np.matrix,
}
DTYPES = [np.float32, np.float64, np.int64]


def _block_bytes(n_columns, dtype):
    """block_bytes giving blocks of n_columns columns."""
    return N_OBS * np.dtype(dtype).itemsize * n_columns


@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('dtype', DTYPES)
def test_normalizations_without_statistics_are_unchanged(layout, dtype):
    x = LAYOUTS[layout](_counts(dtype=dtype))
    for span in (0.75, 0.3):
        expected = _previous_seurat(x, loess_span=span)
        y = normalize_by_seurat(x, loess_span=span)
        assert y.dtype == expected.dtype
        np.testing.assert_array_equal(y, expected)
    expected = _previous_pearson(x)
    y = normalize_by_analytic_pearson_residuals(x)
    assert type(y) is type(expected) and y.dtype == expected.dtype
    np.testing.assert_array_equal(y, expected)


@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('block_columns', [1, 5, None])
def test_seurat_statistics_equal_those_of_the_normalization(layout, dtype,
                                                            block_columns):
    # block_columns 1 gives blocks of 2 columns (the minimum), 5 a last block
    # of 1 column that joins the previous one, None the default (1 block)
    counts = _counts(dtype=dtype)
    x = LAYOUTS[layout](counts)
    kwargs = ({} if block_columns is None
              else {'block_bytes': _block_bytes(block_columns, dtype)})
    statistics = seurat_v3_statistics(x, loess_span=0.3, **kwargs)
    assert statistics['n_obs'] == N_OBS
    assert statistics['loess_span'] == 0.3
    # The gene means of the dense path (normalize_by_seurat), bit for bit
    dense = x.toarray() if sp.issparse(x) else np.array(x)
    expected_means = np.mean(dense, axis=0)
    assert statistics['gene_means'].dtype == expected_means.dtype
    np.testing.assert_array_equal(statistics['gene_means'], expected_means)
    assert statistics['expected_std'].dtype == np.float64
    assert statistics['expected_std'][2] == 1.0  # constant gene
    # ... and the normalized values
    np.testing.assert_array_equal(
        normalize_by_seurat(x, loess_span=0.3, statistics=statistics),
        normalize_by_seurat(x, loess_span=0.3))


@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('dtype', DTYPES)
def test_pearson_statistics_equal_those_of_the_normalization(layout, dtype):
    x = LAYOUTS[layout](_counts(dtype=dtype))
    statistics = pearson_residual_statistics(x)
    expected_sums = np.asarray(np.sum(x, axis=0)).reshape(-1)
    assert statistics['gene_sums'].dtype == expected_sums.dtype
    np.testing.assert_array_equal(statistics['gene_sums'], expected_sums)
    assert statistics['sum_total'] == np.sum(np.sum(x, axis=0).reshape(1, -1))
    assert statistics['n_obs'] == N_OBS
    np.testing.assert_array_equal(
        normalize_by_analytic_pearson_residuals(x, statistics=statistics),
        normalize_by_analytic_pearson_residuals(x))


def _rank_order(values):
    """Genes of each cell by descending value (ties by gene position)."""
    return np.argsort(-np.asarray(values), axis=1, kind='stable')


@pytest.mark.parametrize('norm', ['seurat_v3', 'pearson'])
def test_cells_with_statistics_of_all_cells_get_their_values(norm):
    # E.g. a mini-corpus file (some cells of a section) normalized with the
    # statistics of the section: each cell gets its values in the section
    x = sp.csr_matrix(_counts(n_obs=3000, seed=4))
    cells = np.sort(np.random.default_rng(1).choice(3000, 40, replace=False))
    if norm == 'seurat_v3':
        statistics = seurat_v3_statistics(
            x, loess_span=0.3, block_bytes=3000 * 4 * 8)
        expected = normalize_by_seurat(x, loess_span=0.3)[cells]
        y = normalize_by_seurat(x[cells], loess_span=0.3,
                                statistics=statistics)
        own = normalize_by_seurat(x[cells], loess_span=0.3)
    else:
        statistics = pearson_residual_statistics(x)
        expected = normalize_by_analytic_pearson_residuals(x)[cells]
        y = normalize_by_analytic_pearson_residuals(x[cells],
                                                    statistics=statistics)
        own = normalize_by_analytic_pearson_residuals(x[cells])
    assert y.dtype == expected.dtype
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(_rank_order(y), _rank_order(expected))
    # The statistics of the cells themselves give other values
    assert not np.allclose(own, expected)


def test_seurat_statistics_do_not_densify_the_whole_matrix(monkeypatch):
    rng = np.random.default_rng(2)
    n_obs, n_vars = 4000, 300
    x = sp.random(n_obs, n_vars, density=0.05, format='csr', random_state=3,
                  data_rvs=lambda n: rng.integers(1, 20, n)).astype(np.float32)
    expected = normalize_by_seurat(x, loess_span=0.3)
    densified = []
    for cls in (sp.csr_matrix, sp.csc_matrix):
        for method in ('toarray', 'todense'):
            original = getattr(cls, method)

            def recording(self, *args, _original=original, **kwargs):
                densified.append(self.shape)
                return _original(self, *args, **kwargs)
            monkeypatch.setattr(cls, method, recording)
    block_columns = 16
    statistics = seurat_v3_statistics(
        x, loess_span=0.3, block_bytes=n_obs * 4 * block_columns)
    assert densified, 'the blocks are densified with toarray'
    assert all(rows == n_obs and columns <= block_columns
               for rows, columns in densified)
    densified.clear()
    pearson = pearson_residual_statistics(x)
    assert densified == []
    monkeypatch.undo()
    np.testing.assert_array_equal(
        normalize_by_seurat(x, loess_span=0.3, statistics=statistics),
        expected)
    np.testing.assert_array_equal(
        normalize_by_analytic_pearson_residuals(x, statistics=pearson),
        normalize_by_analytic_pearson_residuals(x))


def test_statistics_of_another_panel_or_span_are_refused():
    x = sp.csr_matrix(_counts())
    seurat = seurat_v3_statistics(x, loess_span=0.3)
    pearson = pearson_residual_statistics(x)
    with pytest.raises(ValueError, match='90 genes'):
        normalize_by_seurat(x[:, 1:], loess_span=0.3, statistics=seurat)
    with pytest.raises(ValueError, match='LOESS span 0.3, not 0.75'):
        normalize_by_seurat(x, statistics=seurat)
    with pytest.raises(ValueError, match='90 genes'):
        normalize_by_analytic_pearson_residuals(x[:, 1:], statistics=pearson)
    with pytest.raises(TypeError, match='coo_matrix'):
        seurat_v3_statistics(x.tocoo(), loess_span=0.3)


def test_seurat_statistics_raise_the_loess_error():
    # A few sparse cells (as in a small mini-corpus file): the LOESS fit fails
    rng = np.random.default_rng(2)
    n_obs, n_vars = int(rng.integers(5, 15)), int(rng.integers(40, 300))
    x = rng.poisson(rng.uniform(0.01, 0.2), (n_obs, n_vars)).astype(np.float32)
    try:
        _previous_seurat(sp.csr_matrix(x), loess_span=0.3)
    except ValueError as error:
        expected = str(error)
    else:
        pytest.skip('The LOESS fit of these cells succeeds with this skmisc.')
    with pytest.raises(ValueError) as error:
        seurat_v3_statistics(sp.csr_matrix(x), loess_span=0.3)
    assert str(error.value) == expected
