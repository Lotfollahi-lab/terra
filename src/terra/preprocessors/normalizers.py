import pickle
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from skmisc.loess import loess


def _sparse_as_csr(y):
    """
    Return a sparse result as CSR. Dividing a sparse matrix by a dense
    array returns a COO matrix with recent scipy (e.g. 1.17), which AnnData
    does not accept as a layer.
    """
    return y.tocsr() if sp.issparse(y) else y


# Largest dense block (in bytes) of the gene statistics of the Seurat v3
# normalization (`seurat_v3_statistics`)
SEURAT_V3_STATISTICS_BLOCK_BYTES = 2 ** 28


def _check_statistics_genes(name: str,
                            values: np.ndarray,
                            n_vars: int):
    """Raise unless `values` holds one value per gene (column) of `x`."""
    if values.shape != (n_vars,):
        raise ValueError(
            f"The {name} of the given statistics have shape {values.shape}, "
            f"but `x` has {n_vars} genes: the statistics belong to another "
            "gene panel.")


def pearson_residual_statistics(x: sp.csr_matrix | np.ndarray) -> dict:
    """
    Statistics of the analytic Pearson residuals of `x`
    (`normalize_by_analytic_pearson_residuals`), computed as the
    normalization computes them: with the same numpy / scipy calls (column
    sums of a sparse `x` are computed sparse), so they are bit-identical to
    those the normalization computes from `x` itself.

    Parameters
    ----------
    x:
        Raw counts (cells x genes), sparse or dense.

    Returns
    ----------
    statistics:
        Dict with 'gene_sums' (1D, one value per gene, in the dtype of the
        column sums of `x`, e.g. float32 for float32 counts), 'sum_total'
        (numpy scalar of that dtype) and 'n_obs' (number of cells, which
        sets the clip at sqrt(n_obs)).
    """
    gene_sums = np.sum(x, axis=0).reshape(1, -1)
    sum_total = np.sum(gene_sums)
    return {'gene_sums': np.asarray(gene_sums).reshape(-1),
            'sum_total': sum_total,
            'n_obs': int(x.shape[0])}


def _pearson_residual_given(statistics: dict,
                            n_vars: int) -> tuple:
    """Gene sums (1 x genes), total and number of cells of `statistics`."""
    gene_sums = np.asarray(statistics['gene_sums'])
    _check_statistics_genes('gene sums', gene_sums, n_vars)
    # A numpy scalar of the dtype of the gene sums (e.g. float32), as
    # `np.sum` returns it, also when read back from a file as a 0-d array
    sum_total = np.asarray(statistics['sum_total'])[()]
    n_obs = int(statistics['n_obs'])
    if n_obs < 1:
        raise ValueError(f"The given statistics are of {n_obs} cells.")
    return gene_sums.reshape(1, -1), sum_total, n_obs


def normalize_by_analytic_pearson_residuals(x: sp.csr_matrix,
                                            theta: float = 100,
                                            statistics: dict | None = None,
                                            ) -> sp.csr_matrix:
    """
    Normalize gene expression counts per gene (within the batch) and
    cell using analytic pearson residuals.

    Implements normalization as described in "Lause, J., Berens, P. & 
    Kobak, D. Analytic Pearson residuals for normalization of
    single-cell RNA-seq UMI data. Genome Biol. 22, 258 (2021)".
    Residuals are based on a negative binomial offset model with
    overdispersion shared across genes. Residuals are clipped to
    'sqrt(n_obs)'. Negative residuals for a cell and gene indicate that
    fewer counts are observed than expected, compared to the gene’s
    average expression and cell read depth. Positive residuals indicate
    more counts than expected. By default, overdispersion `theta=100` is
    used.

    The implementation is based on
    https://github.com/scverse/scanpy/blob/4642cf8e2e51b257371792cb4fcb9611c0a81123/scanpy/experimental/pp/_normalization.py#L36.

    Parameters
    ----------
    x:
        A sparse matrix where each row represents an observation and
        each column represents a feature, containing raw counts as
        features (i.e. not scaled or normalized).
    theta:
        The overdispersion parameter, defaults to `100`.
    statistics:
        Gene sums, total count and number of cells of other cells, e.g. of
        the whole section the cells of `x` were taken from
        (`pearson_residual_statistics`). The expected counts are then
        `cell_sums * gene_sums / sum_total` with these gene sums and total,
        and the residuals are clipped at `sqrt(n_obs)` of these cells, so
        each cell gets the residuals it gets in a normalization of those
        cells. Default `None` computes them from `x` (unchanged).

    Returns
    ----------
    y:
        A sparse matrix containing the normalized features.
    """
    if theta <= 0:
        raise ValueError('Pearson residuals require theta > 0')

    cell_sums = np.sum(x, axis=1).reshape(-1, 1)
    if statistics is None:
        gene_sums = np.sum(x, axis=0).reshape(1, -1)
        sum_total = np.sum(gene_sums)
        n_obs = x.shape[0]
    else:
        gene_sums, sum_total, n_obs = _pearson_residual_given(statistics,
                                                              x.shape[1])

    mu = np.array(cell_sums @ gene_sums / sum_total)
    diff = np.array(x - mu)
    residuals = diff / np.sqrt(mu + mu ** 2 / theta)

    clip = np.sqrt(n_obs)
    y = np.clip(residuals, a_min=-clip, a_max=clip)

    return y


def normalize_by_cell_area(x: sp.csr_matrix,
                           cell_areas: np.ndarray,
                           ) -> sp.csr_matrix:
    """
    Normalize gene expression counts per cell by cell area.

    Parameters
    ----------
    x:
        A sparse matrix where each row represents an observation and
        each column represents a feature.
    cell_areas:
        Numpy array with the cell areas.

    Returns
    ----------
    y:
        A sparse matrix containing the normalized features.
    """
    if x.shape[0] != len(cell_areas):
        raise ValueError('Length of `cell_areas` does not match the number of'
                         'observations in `x`.')

    y = _sparse_as_csr(x / cell_areas.reshape(-1, 1))

    return y


def normalize_by_gene_corrected_read_depth(
    x: sp.csr_matrix,
    basis_target_read_depth: float = 153.4768,
    target_read_depth_per_gene: float = 0.0487,
    ) -> sp.csr_matrix:
    """
    Normalize gene expression counts per cell by read depth adjusted for
    number of probed genes. Default values are linear regression fit on
    corpus.

    Parameters
    ----------
    x:
        A sparse matrix where each row represents an observation and
        each column represents a feature.
    basis_target_read_depth:
        Read depth independent of number of probed genes.
    target_read_depth_per_gene:
        Additional read depth increment per probed gene.

    Returns
    ----------
    y:
        A sparse matrix containing the normalized features.
    """
    y = x / x.sum(axis=1).reshape(-1, 1) * (basis_target_read_depth +
        x.shape[1] * target_read_depth_per_gene)

    return _sparse_as_csr(y)


def normalize_by_factor(x: sp.csr_matrix,
                        norm_factor_file_path: Path | str,
                        probed_genes: np.ndarray,
                        norm_factor: Literal=[
                            'mean',
                            'nonzero_mean',
                            'read_depth_mean',
                            'read_depth_nonzero_mean',
                            'gene_corrected_read_depth_mean',
                            'gene_corrected_read_depth_nonzero_mean'],
                      ) -> sp.csr_matrix:
    """
    Normalize gene expression counts per gene (across batches in the
    corpus) by a normalization factor.

    Parameters
    ----------
    x:
        A sparse matrix where each row represents an observation and
        each column represents a feature.
    norm_factor:
        Factor which is used for normalization.
    norm_factor_file_path:
        Path to csv file containing normalization factors per gene.
    probed_genes:
        Array with ensembl ids of probed genes.

    Returns
    ----------
    y:
        A sparse matrix containing the normalized features.
    """
    # Load norm factors per gene
    norm_factor_df = pd.read_csv(norm_factor_file_path)

    # Retrieve norm factors for probed genes
    norm_factors = np.array(
        [norm_factor_df[
            norm_factor_df['gene_id'] == gene_id][norm_factor].values[0]
         for gene_id in probed_genes])

    y = sp.csr_matrix(x / norm_factors)

    return y


def normalize_by_read_depth(x: sp.csr_matrix,
                            target_size: int = 10_000,
                            ) -> sp.csr_matrix:
    """
    Normalize gene expression counts per cell by read depth.

    Parameters
    ----------
    x:
        A sparse matrix where each row represents an observation and
        each column represents a feature.
    target_size:
        The target read depth per observation (i.e. the sum of features
        across an observation).

    Returns
    ----------
    y:
        A sparse matrix containing the normalized features.
    """
    y = _sparse_as_csr(x / x.sum(axis=1).reshape(-1, 1) * target_size)

    return y


def _seurat_v3_expected_std(gene_means: np.ndarray,
                            gene_vars: np.ndarray,
                            n_vars: int,
                            loess_span: float) -> np.ndarray:
    """
    Expected standard deviation of each gene: from the LOESS fit of log10
    variance on log10 mean over the non-constant genes (constant genes get
    expected log10 variance 0, i.e. standard deviation 1).
    """
    not_const = gene_vars > 0

    gene_log_means = np.log10(gene_means[not_const])
    gene_log_variances = np.log10(gene_vars[not_const])

    model = loess(gene_log_means,
                  gene_log_variances,
                  span=loess_span,
                  degree=2)
    model.fit()

    expected_log_variances = np.zeros(n_vars, dtype=np.float64)
    expected_log_variances[not_const] = model.outputs.fitted_values
    expected_variances = 10 ** expected_log_variances
    return np.sqrt(expected_variances)


def _column_blocks(n_obs: int,
                   n_vars: int,
                   itemsize: int,
                   block_bytes: int) -> list[tuple[int, int]]:
    """
    Column ranges of at most `block_bytes` of a dense (n_obs x n_vars)
    array, each of at least 2 columns (unless there is only one): numpy sums
    a single column of a C-ordered array pairwise, other columns row by row.
    """
    width = max(2, block_bytes // max(1, n_obs * itemsize))
    bounds = list(range(0, n_vars, width)) + [n_vars]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < 2:
        # A last block of one column joins the previous one
        del bounds[-2]
    return list(zip(bounds[:-1], bounds[1:]))


def _gene_means_and_variances(x: sp.csr_matrix | sp.csc_matrix | np.ndarray,
                              block_bytes: int) -> tuple:
    """
    `np.mean(x, axis=0)` and `np.var(x, axis=0)` of the dense array that
    `normalize_by_seurat` computes them on, one block of columns at a time.

    The blocks have the dtype and the memory order of that array (a CSR
    matrix densifies C-ordered, a CSC matrix F-ordered, a dense array keeps
    its layout), and numpy reduces each column of such a block as it reduces
    the column in the whole array (C order: row by row; F order: pairwise
    over the contiguous column); C-ordered blocks have at least 2 columns,
    as a single column would be summed pairwise. The results are therefore
    the same as those of the whole array (tests check it); should a numpy
    version reduce differently, they can differ in the last bits.
    """
    n_obs, n_vars = x.shape
    if type(x) == sp._csr.csr_matrix:
        # Column blocks of the CSC copy, densified C-ordered as x.toarray()
        columns, order = x.tocsc(), 'C'
    elif type(x) == sp._csc.csc_matrix:
        columns, order = x, 'F'
    elif sp.issparse(x):
        raise TypeError(
            f"Seurat v3 statistics of a {type(x).__name__} are not "
            "implemented (normalize_by_seurat densifies csr_matrix and "
            "csc_matrix): convert it to a scipy.sparse.csr_matrix.")
    else:
        # A dense array (np.matrix as its ndarray view): views of its columns
        # keep its strides, so numpy reduces them as the whole array
        columns, order = np.asarray(x), None
    means, variances = [], []
    for start, end in _column_blocks(n_obs, n_vars, columns.dtype.itemsize,
                                     block_bytes):
        if order is None:
            block = columns[:, start:end]
        else:
            block = columns[:, start:end].toarray(order=order)
        means.append(np.mean(block, axis=0))
        variances.append(np.var(block, axis=0))
        del block
    return np.concatenate(means), np.concatenate(variances)


def seurat_v3_statistics(x: sp.csr_matrix | sp.csc_matrix | np.ndarray,
                         loess_span: float = 0.75,
                         block_bytes: int = SEURAT_V3_STATISTICS_BLOCK_BYTES,
                         ) -> dict:
    """
    Statistics of the Seurat v3 normalization of `x` (`normalize_by_seurat`):
    the gene means and the expected standard deviation of each gene from the
    LOESS fit of log10 variance on log10 mean.

    They are computed as `normalize_by_seurat` computes them, but without
    densifying the whole matrix: the gene means and variances are computed
    one dense block of columns (at most `block_bytes`) at a time, with the
    dtype and memory order of the dense array of `normalize_by_seurat`, and
    are bit-identical to its statistics (see `_gene_means_and_variances`;
    with numpy's current reductions, checked by the tests; another numpy
    could give differences in the last bits). Section-sized matrices (e.g.
    1M cells x 5,000 genes) thus need little memory beyond a CSC copy of a
    sparse `x`.

    Parameters
    ----------
    x:
        Raw counts (cells x genes): a scipy CSR or CSC matrix, or a dense
        array.
    loess_span:
        Span of the LOESS fit (see `normalize_by_seurat`).
    block_bytes:
        Largest dense block of columns, in bytes (default 256 MiB; at least
        2 columns per block).

    Returns
    ----------
    statistics:
        Dict with 'gene_means' (1D, in the dtype numpy computes the means in,
        e.g. float32 for float32 counts), 'expected_std' (1D float64),
        'n_obs' (number of cells) and 'loess_span'.

    Raises
    ----------
    ValueError:
        If the LOESS fit fails (`skmisc` raises e.g. for near singularities).
    """
    gene_means, gene_vars = _gene_means_and_variances(x, block_bytes)
    expected_std = _seurat_v3_expected_std(gene_means, gene_vars, x.shape[1],
                                           loess_span)
    return {'gene_means': gene_means,
            'expected_std': expected_std,
            'n_obs': int(x.shape[0]),
            'loess_span': float(loess_span)}


def _seurat_v3_given(statistics: dict,
                     n_vars: int,
                     loess_span: float) -> tuple:
    """Gene means and expected standard deviations of `statistics`."""
    gene_means = np.asarray(statistics['gene_means'])
    expected_std = np.asarray(statistics['expected_std'])
    _check_statistics_genes('gene means', gene_means, n_vars)
    _check_statistics_genes('expected standard deviations', expected_std,
                            n_vars)
    span = statistics.get('loess_span')
    if span is not None and float(span) != float(loess_span):
        raise ValueError(
            f"The given Seurat v3 statistics were fitted with LOESS span "
            f"{float(span)}, not {float(loess_span)} (`loess_span`).")
    return gene_means, expected_std


def normalize_by_seurat(x: sp.csr_matrix,
                        loess_span: float = 0.75,
                        statistics: dict | None = None,
                        ) -> sp.csr_matrix:
    """
    Normalize gene expression counts per gene (within the batch) using
    seurat v3 `FindVariableFeatures`.

    Implements normalization as described in "Stuart, T. et al.
    Comprehensive Integration of Single-Cell Data. Cell 177,
    1888–1902.e21 (2019)". Counts are normalized by centering around the
    expected mean and scaling by the expected standard deviation, as
    learned from the global mean-variance relationships. This
    normalization should be applied independently for each batch in the
    training corpus. Note, we do not implement clipping as described in
    the seurat publication.

    The implementation is based on
    https://github.com/scverse/scanpy/blob/4642cf8e2e51b257371792cb4fcb9611c0a81123/scanpy/preprocessing/_highly_variable_genes.py#L26.

    Parameters
    ----------
    x:
        A sparse matrix where each row represents an observation and
        each column represents a feature, containing raw counts as
        features (i.e. not scaled or normalized).
    loess_span:
        Span of the LOESS fit of log variance on log mean. Seurat v3 and
        scanpy use 0.3. The default 0.75 reproduces earlier versions of this
        function, which meant to use 0.3 but passed it as
        `options={'span': 0.3, ...}`, which `skmisc.loess.loess` ignores
        (it takes the options as keyword arguments), so its default span of
        0.75 was used.
    statistics:
        Gene means and expected standard deviations of other cells, e.g. of
        the whole section the cells of `x` were taken from
        (`seurat_v3_statistics`, fitted with `loess_span`). `x` is then
        normalized with them instead of statistics of its own cells (and no
        LOESS is fitted), so each cell gets the values it gets in a
        normalization of those cells. Default `None` computes them from `x`
        (unchanged).

    Returns
    ----------
    y:
        A sparse matrix containing the normalized features.
    """
    if (type(x) == sp._csr.csr_matrix or 
    type(x) == sp._csc.csc_matrix):
        x = x.toarray()
    elif type(x) == np.matrix:
        x = np.array(x)
    if statistics is None:
        gene_means = np.mean(x, axis=0)
        gene_vars = np.var(x, axis=0)
        expected_standard_deviation = _seurat_v3_expected_std(
            gene_means, gene_vars, x.shape[1], loess_span)
    else:
        gene_means, expected_standard_deviation = _seurat_v3_given(
            statistics, x.shape[1], loess_span)

    y = (x - gene_means) / expected_standard_deviation

    return y


def normalize_by_shifted_log(x: sp.csr_matrix) -> sp.csr_matrix:
    """
    Implements normalization using `sc.pp.log1p`.

    Parameters
    ----------
    x:
        A sparse matrix where each row represents an observation and
        each column represents a feature.

    Returns
    ----------
    y:
        A sparse matrix containing the normalized features.
    """
    if sp.issparse(x):
        x = x.tocsr()
        x = x.astype(np.float32)
    else:
        # A copy: `sc.pp.log1p` transforms an array in place, so a float32
        # input (e.g. a dense adata.X) was log-transformed itself
        x = np.array(x, dtype=np.float32)

    y = sc.pp.log1p(x)

    return y


def normalize_by_pflog1ppf(x: sp.csr_matrix,
                           target_size: float | None = None,
                           logsum_target: float | None = None,
                           pseudocount: float = 1.0,
                           ) -> sp.csr_matrix:
    """
    Normalize gene expression counts per cell using PFlog1pPF
    (proportional fitting -> log1p -> proportional fitting).

    Implements the depth-normalization transform of "Booeshaghi, A. S.,
    Hallgrímsdóttir, I. B., Gálvez-Merchán, Á. & Pachter, L. Depth
    normalization for single-cell genomics count data. bioRxiv
    2022.05.06.490859". The authors show this is the only feature-
    relabeling-equivariant transform that jointly satisfies variance
    stabilization, depth normalization, and monotonicity, and that it
    is equivalent to a shifted centered-log-ratio transform.

    Three steps, all monotonic within a cell (so within-cell gene
    rankings are preserved) and all sparsity-preserving:
      1. PF: scale each cell's counts to a common depth (the mean total
         count across cells, or ``target_size`` if given). This is the
         first proportional fitting -- the depth-equalization step that
         ``log1pPF`` also has.
      2. log1p: ``log(u + pseudocount)`` applied to nonzero entries
         (``log1p(0) = 0`` keeps zeros zero).
      3. PF again: scale each cell's log-values to a common total (the
         mean of the per-cell log-sums). This second proportional
         fitting removes the residual depth structure that the
         logarithm reintroduces -- the key addition over ``log1pPF``.

    Because every step is a per-cell scalar rescale or a monotone
    elementwise map, the within-cell gene ordering is identical to the
    raw counts, so this is safe to use as either a ``rank`` or
    ``count`` count-norm method. It does its OWN depth normalization
    (steps 1 and 3), so it must NOT be combined with a separate
    cell-/gene-level norm method (that would double-normalize depth) --
    same constraint as ``analytic_pearson_residuals``.

    Parameters
    ----------
    x:
        A sparse matrix where each row represents an observation and
        each column represents a feature, containing raw counts as
        features (i.e. not scaled or normalized).
    target_size:
        Common depth for the FIRST proportional fitting. ``None``
        (default) uses the mean total count across the cells in ``x``
        (per-call), matching the paper's PF convention; pass e.g.
        ``1e4`` for a CP10k-style fixed size factor, or the corpus-wide
        mean depth (``pf_depth_target`` from
        ``compute_cohort_norm_factors.py``) to freeze the first-PF scale
        across files / between train and inference. NB: because step 2
        is ``log1p`` (not ``log``), this target is NOT geometry-neutral
        -- it sets where counts sit relative to the pseudocount.
    logsum_target:
        Common total for the SECOND proportional fitting. ``None``
        (default) uses the mean per-cell log-sum across the cells in
        ``x`` (per-call); pass the corpus-wide value
        (``pf_logsum_target`` from ``compute_cohort_norm_factors.py``)
        to freeze the second-PF scale. This target is a pure global
        linear rescale of the output (does not change within-cell
        geometry).
    pseudocount:
        Pseudocount ``c`` added inside the log, i.e. ``log(u + c)``.
        Defaults to ``1.0`` (``log1p``), matching the paper's ``c = 1``.

    Returns
    ----------
    y:
        A sparse CSR matrix containing the PFlog1pPF-normalized
        features (non-negative, same sparsity pattern as ``x``).
    """
    if pseudocount <= 0:
        raise ValueError('PFlog1pPF requires pseudocount > 0.')

    if sp.issparse(x):
        x = x.tocsr().astype(np.float32)
    else:
        x = sp.csr_matrix(np.asarray(x, dtype=np.float32))

    # Work ENTIRELY on the .data array so the output keeps x's EXACT CSR
    # structure (.indices / .indptr unchanged) if x is canonical (sorted
    # indices, no duplicate entries, as the tokenizers ensure; scipy's
    # astype sorts the indices of any other x). This is essential: the
    # sparse tokenization path aligns X_rank and X_count element-wise by
    # storage order, so X_count (this output) must share X_rank's (= x's)
    # per-row index order. Building new matrices via x.multiply(...).tocsr()
    # does NOT guarantee that order is preserved, which would attach
    # PFlog1pPF values to the wrong gene tokens.
    y = x.copy()
    n_obs = x.shape[0]
    # Row index of each stored (nonzero) entry, so per-cell scalars can be
    # broadcast onto .data without changing the sparsity structure.
    row_of = np.repeat(np.arange(n_obs), np.diff(x.indptr))

    # --- Step 1: proportional fitting (depth equalization) ---------
    cell_sums = np.bincount(row_of, weights=x.data, minlength=n_obs)
    # Cells with zero total counts stay all-zero; avoid div-by-zero.
    safe_cell_sums = np.where(cell_sums > 0, cell_sums, 1.0)
    s1 = (float(target_size) if target_size is not None
          else float(cell_sums.mean()))
    y.data = x.data * (s1 / safe_cell_sums)[row_of]

    # --- Step 2: log1p (or log(u + c)) on the stored (nonzero) entries -
    # log(0 + c) handling: for c == 1, log1p(0) = 0 keeps zeros zero
    # (sparsity preserved). The paper uses c = 1.
    if pseudocount == 1.0:
        y.data = np.log1p(y.data)
    else:
        y.data = np.log(y.data + pseudocount)

    # --- Step 3: second proportional fitting on the log-values -----
    log_sums = np.bincount(row_of, weights=y.data, minlength=n_obs)
    safe_log_sums = np.where(log_sums > 0, log_sums, 1.0)
    s2 = (float(logsum_target) if logsum_target is not None
          else float(log_sums.mean()))
    y.data = y.data * (s2 / safe_log_sums)[row_of]

    return y.astype(np.float32)