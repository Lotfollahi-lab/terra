"""
Adapted from Theodoris, C. V. et al. Transfer learning enables
predictions in network biology. Nature 618, 616–624 (2023);
https://huggingface.co/ctheodoris/Geneformer/blob/main/geneformer/tokenizer.py
(12.04.2024).

Input Data
----------
Required format:
    Raw counts spatial transcriptomics (ST) data with all genes (no
    feature selection) as '.h5ad' (AnnData) files. Spatial coordinates
    are stored in adata.obsm['spatial'].
Required gene attributes:
    Ensembl ID for each gene (adata.var['ensembl_id']).
Required cell attributes:
    Cell ID in index. Metadata is retrieved at inference time via this
    cell ID.
Optional cell attributes:
    Binary indicator of whether cell should be included in tokenization
    based on user-defined filtering criteria (adata.obs['filter_pass']).

Usage
----------
.. code-block :: python
    >>> from terra import CellGraphTokenizer
    >>> tk = CellGraphTokenizer(nproc=4)
    >>> tk.tokenize_data(
    >>>     'input_directory', 'output_directory', 'output_file_prefix')

or

.. code-block :: python
    >>> from terra import CellNeighborhoodTokenizer
    >>> tk = CellNeighborhoodTokenizer(nproc=4)
    >>> tk.tokenize_data(
    >>>     'input_directory', 'output_directory', 'output_file_prefix')

Description
----------
Input data is a directory with '.h5ad' files containing raw counts from
ST data, including all genes detected without feature selection. The
input file type is specified by the argument `file_format` in the
`tokenize_data()` function. Genes should be labeled with Ensembl IDs
(adata.var['ensembl_id']), which provide a unique identifer for
conversion to tokens. Gene names can be converted to Ensembl IDs via the
helper function `terra.datasets.utils.get_ensembl_ids()` or via the
pyensembl Python package. No cell metadata is required, but the cell ID
needs to be stored in the index. Additionally, if the original '.h5ad'
file contains a cell attribute called adata.obs['filter_pass'], this can
be used as a binary indicator of whether to include these cells in the
tokenization. All cells with '1' in this attribute will be tokenized,
whereas the others will be excluded. One may use this column to indicate
QC filtering or other criteria for selection for inclusion in the final
tokenized dataset. If one's data is in other formats besides '.h5ad',
one should the relevant tools (such as AnnData tools) to convert the
file to '.h5ad' format prior to initializing the cell tokenizer.
"""

from __future__ import annotations

import collections
import concurrent
import logging
import pickle
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

try:
    import squidpy as sq
except:
    logger.warning("Could not import squidpy...")
from datasets import Dataset, concatenate_datasets

from ..datasets.compact import (STORAGE_FORMATS, compact_features,
                                compact_row, token_dtype)
from ..preprocessors.filters import filter_cells
from ..preprocessors.graph import construct_neighbor_graph
from ..preprocessors.normalizers import normalize_by_analytic_pearson_residuals
from ..preprocessors.normalizers import normalize_by_cell_area
from ..preprocessors.normalizers import normalize_by_gene_corrected_read_depth
from ..preprocessors.normalizers import normalize_by_factor
from ..preprocessors.normalizers import normalize_by_read_depth
from ..preprocessors.normalizers import normalize_by_seurat
from ..preprocessors.normalizers import normalize_by_shifted_log
from ..preprocessors.normalizers import normalize_by_pflog1ppf
from ..datasets.special_values import record_dataset_registry
from .gene_panels import GenePanelRegistry, LegacyGenePanelWarning
from .params import write_tokenizer_params
from .tokenize import (process_gene_expr, process_gene_tokens,
                       rank_gene_order, rank_gene_tokens)


warnings.filterwarnings('ignore', message=".*The 'nopython' keyword.*") # noqa


base_path = Path(__file__).parent.parent.parent.parent
norm_factor_file_path = base_path / 'norm_factors.csv'
token_dictionary_file_path = base_path / 'token_dictionary.pkl'

# Special tokens whose values the tokenizers store, in column order
SPECIAL_TOKEN_NAMES = ('batch', 'gene_panel', 'assay', 'species', 'tissue')


def _working_copy(adata: ad.AnnData) -> ad.AnnData:
    """
    AnnData for a tokenizer to annotate instead of the caller's `adata`.

    Tokenizing adds the neighbor graph (`obsp`, `uns`) and normalized layers
    to the AnnData it processes. The copy has its own annotations, graphs and
    layer mapping, but shares the matrices (`X`, layers, `obsm`), which the
    tokenizers read without modifying them, so the caller's AnnData is not
    modified and its data is not copied.

    Parameters
    ----------
    adata:
        AnnData object of the caller.

    Returns
    ----------
    adata:
        AnnData object with the data of `adata`.
    """
    if adata.isbacked:
        return adata.to_memory()
    return ad.AnnData(
        X=adata.X,
        obs=adata.obs.copy(),
        var=adata.var.copy(),
        uns=dict(adata.uns),
        obsm=dict(adata.obsm),
        varm=dict(adata.varm),
        layers=dict(adata.layers),
        obsp=dict(adata.obsp),
        varp=dict(adata.varp))


def _canonical_X(X: sp.csr_matrix | sp.csc_matrix | np.ndarray,
                 ) -> sp.csr_matrix | sp.csc_matrix | np.ndarray:
    """
    Count matrix with sorted indices and no duplicate entries.

    The sparse ranking paths read the rank and count values of a cell by
    storage position, but normalizers that cast the counts to another dtype
    (PFlog1pPF, shifted-log of counts that are not float32) return them with
    sorted indices (scipy's `astype` sums duplicate entries, which sorts the
    indices). Unsorted indices would thus attach values to the wrong genes,
    and duplicate entries would make the rank row of a cell longer than its
    count row (an `IndexError`), or be tokenized as separate genes if the
    normalization keeps them.
    A sparse matrix that is not in this canonical format is canonicalized in
    a copy, so the caller's matrix is not modified. A canonical sparse matrix
    and a dense array are returned as they are.

    Parameters
    ----------
    X:
        Count matrix (CSR, CSC or dense) to be tokenized.

    Returns
    ----------
    X:
        `X`, or a canonical copy of it.
    """
    if not sp.issparse(X) or X.has_canonical_format:
        return X
    logger.info('Sorting the indices and summing the duplicate entries of '
                'the sparse adata.X.')
    X = X.copy()
    X.sum_duplicates()
    return X


class CellBaseTokenizer(ABC):
    """
    CellBaseTokenizer class.

    Parameters
    ----------
    n_proc:
        Number of processes.
    processing_mode:
        Processing mode.
    chunk_size:
        Chunk size used for splitting adata objects during tokenization.
    model_input_size:
        Sequence length of the cell sequence.
    include_zero_expr_genes:
        If `True`, include non-expressed genes in the tokenization.
    n_neighs:
        If specified, use `n_neighs` to compute the neighborhood graph.
        If `radius` or `delaunay` are also specified, a union
        neighborhood graph will be computed.
    radius:
        If specified, use `radius` to compute the neighborhood graph. If
        `n_neighs` or `delaunay` are also specified, a union
        neighborhood graph will be computed.
    delaunay:
        If `True`, compute the neighborhood graph by delaunay
        triangulation. If 'n_neighs' or 'radius' are also specified, a
        union neighborhooh graph will be computed.
    rank_cell_norm_method:
        Normalization method on cell level for ranking genes.
    rank_gene_norm_method:
        Normalization method on gene level for ranking genes.
    rank_count_norm_method:
        Normalization method on count level for ranking genes.
    count_cell_norm_method:
        Normalization method on cell level for gene expression.
    count_gene_norm_method:
        Normalization method on gene level for gene expression.
    count_count_norm_method:
        Normalization method on count level for gene expression.
    norm_factor_file_path:
        File path to '.csv' file containing norm factors per gene.
    pf_targets_file_path:
        Optional file path to the '{cohort}_pf_targets.csv' produced by
        `compute_cohort_norm_factors.py`, holding the corpus-wide
        PFlog1pPF targets ('pf_depth_target', 'pf_logsum_target'). When
        set, the 'pflog1ppf' count-norm method uses these FROZEN corpus
        scales (s1, s2) instead of recomputing them per file -- keeping
        the value scale consistent across shards and between train and
        inference. When `None` (default), per-file PF targets are used.
    token_dictionary_file_path:
        File path to the '.pkl' file containing the token dictionary.
    add_neigh_cell_ids:
        If `True`, add neighbor cell IDs.
    include_special_tokens:
        If `True`, include special tokens.
    special_tokens:
        With `include_special_tokens`, the special tokens whose values are
        read ('batch', 'gene_panel', 'assay', 'species', 'tissue'); the others
        get 0, the padding value, and need no `adata.uns` entry. `None`
        (default) reads all five, which needs `adata.uns['dataset_id']`,
        `['batch']`, `['assay']`, `['species']` and `['tissue']`, all with
        tokens in the token dictionary. Inference passes the model's
        `meta.special_tokens`, so that e.g. an assay-only model can keep its
        assay token on a batch it was not trained on. Without
        `gene_panel_registry_path`, the gene_panel value is that of
        `spv_gene_panel<N>` with N the number of var rows of the AnnData (the
        legacy size rule: panels with the same number of genes share a value,
        and sizes missing from the token dictionary give 0), and listing
        'gene_panel' here issues a `LegacyGenePanelWarning`.
    stable_rank_ties:
        If `True`, genes with tied ranking values (and, on the dense path
        without `rank_tie_break_norm_factor`, tied counts) are ordered by
        ascending token id (after `rank_tie_break_norm_factor`, if set) on
        both ranking paths. The tokenization then does not depend on the order of the
        genes (columns) of the input or on the numpy build, and both paths
        select the same genes when a cell has more expressed genes than fit
        into its segment. Equidistant neighbors of the cell graph tokenizer
        keep the order of the distance matrix row. Default `False` keeps the
        previous tie order (numpy's default sort over the stored genes on the
        sparse path, the gene order on the dense path, and numpy's default
        sort over the neighbor distances); this reproduces how existing data
        and models were tokenized.
    rank_tie_break_norm_factor:
        Column of `norm_factor_file_path` that orders tied genes before the
        token id with `stable_rank_ties`, in ascending order. With 'mean' (the
        mean count of a gene over the corpus cells that probe it), genes that
        are rarer or lower expressed in the corpus come first. The dense path
        (ranking and count values normalized differently) then no longer
        orders tied genes by their count value, so both paths order tied genes
        the same way, and a ranking of raw counts keeps the same genes
        whatever the count normalization. Every vocabulary gene of the input
        needs a finite value in the column. Default `None` orders tied genes
        by token id only.
    zero_expr_from_raw_counts:
        If `True` (and `include_zero_expr_genes` is `False`), the dense ranking
        path identifies non-expressed genes by their raw count of 0, ranks
        them after all expressed genes and pads them. Default `False` keeps
        the previous behaviour, which only drops genes whose normalized rank
        value is exactly 0: with Seurat v3 or Pearson-residual ranks, zero-count
        genes get non-zero values and are ranked among the expressed genes.
    gcrd_basis_target_read_depth:
        Read depth independent of the number of probed genes used by the
        'gene_corrected_read_depth' cell normalization. Must equal the value
        used to compute the 'gene_corrected_read_depth_*' factors in
        `norm_factor_file_path` (e.g. by `compute_cohort_norm_factors.py`);
        otherwise the gene-normalized values are off by a dataset-dependent
        factor. Default 153.4768 (unchanged).
    gcrd_target_read_depth_per_gene:
        Read depth increment per probed gene of the
        'gene_corrected_read_depth' cell normalization; see
        `gcrd_basis_target_read_depth`. Default 0.0487 (unchanged).
    seurat_loess_span:
        LOESS span of the 'seurat_v3' gene normalization. Seurat v3 and scanpy
        use 0.3; the default 0.75 reproduces how existing data were tokenized
        (the intended 0.3 was not applied, see `normalize_by_seurat`).
    eliminate_stored_zeros:
        If `True`, zeros stored explicitly in a sparse count matrix are
        removed before tokenization (from a copy of the AnnData). On the
        sparse ranking path they otherwise become gene tokens with value 0,
        so the same counts stored with and without them tokenize differently.
        Default `False` keeps them, as existing data were tokenized, and logs
        a warning when they are present.
    stream_per_file:
        If `True`, assemble the output dataset by building and formatting
        one HF dataset PER input file and concatenating them, instead of
        accumulating every file's cells into a single in-memory dict
        first. This bounds the per-file Python dict to one file at a time
        and uses Arrow-backed storage for the rest, substantially lowering
        peak memory for multi-file corpora. Row order is preserved
        (identical to the default for `processing_mode='sequential'`).
        Default `False` (legacy behaviour). NOTE: verify output
        equivalence on a 2-file sample before corpus-scale use.
    storage_format:
        'padded' (default) stores every row at `model_input_size` gene tokens
        (int64) and values (float64), as existing datasets. 'compact' (cell
        graph tokenizer only) stores only the tokens of each segment up to its
        last non-padding entry, plus the number of stored entries per segment
        and the padded row length, in the dtypes the model reads (int16 tokens
        when every id of the token dictionary fits, else int32 or int64;
        float32 values and relative coordinates; int32 counts), and records
        `"storage_format": "compact"` in `terra_tokenizer_params.json`.
        `CellGraphDataset` pads the rows back when it reads them, so the
        model inputs are the same, and derives the lengths the sampler needs
        for any layout read from them. Datasets of one corpus must all be
        written with the same format to be concatenated. See
        `terra.datasets.compact`.
    gene_panel_registry_path:
        Gene panel registry (`terra.tokenizers.gene_panels`, built for the
        token dictionary). With it, the gene_panel value is that of the
        registry panel whose member set the tokenizable genes of the AnnData
        (vocabulary genes of `adata.var['ensembl_id']`) equal, else of the
        member set with the best Jaccard index reaching the registry's
        threshold; data matching no panel get 0 (padding) with an
        `UnknownGenePanelWarning`. Its sha256 is recorded in
        `terra_tokenizer_params.json`. Default `None` keeps the legacy size
        rule (see `special_tokens`).
    gene_panel_min_jaccard:
        Jaccard threshold of the panel match instead of the registry's (with
        `gene_panel_registry_path` only).
    restrict_to_genes:
        Ensembl IDs the tokenizer may tokenize (e.g. the model's training
        genes, `terra.tokenizers.training_genes`). Other vocabulary genes are
        left out after normalization, like genes outside the vocabulary: they
        count in the normalizations (e.g. cell totals) but are not ranked or
        tokenized. The gene panel is matched on the unrestricted genes. Its
        sha256 and size are recorded in `terra_tokenizer_params.json`.
        `None` (default) tokenizes every vocabulary gene.
    """
    def __init__(
            self,
            nproc: int = 1,
            processing_mode: Literal['parallel', 'sequential'] = 'sequential',
            chunk_size: int = 512,
            model_input_size: int = 2048,
            include_zero_expr_genes: bool = False,
            n_neighs: float | None = 10,
            radius: float | None = None,
            delaunay: bool = False,
            rank_cell_norm_method: Literal[
                'read_depth',
                'gene_corrected_read_depth',
                'cell_area',
                ] | None = 'gene_corrected_read_depth',
            rank_gene_norm_method: Literal[
                'mean',
                'nonzero_mean',
                'seurat_v3',
                ] | None = 'nonzero_mean',
            rank_count_norm_method: Literal[
                'analytic_pearson_residuals',
                'shifted_log',
                'pflog1ppf',
                ] | None = None,
            count_cell_norm_method: Literal[
                'read_depth',
                'gene_corrected_read_depth',
                'cell_area',
                ] | None = None,
            count_gene_norm_method: Literal[
                'mean',
                'nonzero_mean',
                'seurat_v3',
                ] | None = None,
            count_count_norm_method: Literal[
                'analytic_pearson_residuals',
                'shifted_log',
                'pflog1ppf',
                ] | None = 'shifted_log',
            norm_factor_file_path: Path | str = norm_factor_file_path,
            pf_targets_file_path: Path | str | None = None,
            token_dictionary_file_path: Path | str = token_dictionary_file_path,
            add_neigh_cell_ids: bool = False,
            include_special_tokens: bool = True,
            special_tokens: list[str] | None = None,
            stream_per_file: bool = False,
            stable_rank_ties: bool = False,
            rank_tie_break_norm_factor: str | None = None,
            zero_expr_from_raw_counts: bool = False,
            gcrd_basis_target_read_depth: float = 153.4768,
            gcrd_target_read_depth_per_gene: float = 0.0487,
            seurat_loess_span: float = 0.75,
            eliminate_stored_zeros: bool = False,
            storage_format: Literal['padded', 'compact'] = 'padded',
            gene_panel_registry_path: Path | str | None = None,
            gene_panel_min_jaccard: float | str | None = None,
            restrict_to_genes=None,
            ):
        self.nproc = nproc
        self.processing_mode = processing_mode
        self.chunk_size = chunk_size
        self.model_input_size = model_input_size
        self.include_zero_expr_genes = include_zero_expr_genes
        self.n_neighs = n_neighs
        self.radius = radius
        self.delaunay = delaunay
        self.rank_cell_norm_method = rank_cell_norm_method
        self.rank_gene_norm_method = rank_gene_norm_method
        self.rank_count_norm_method = rank_count_norm_method
        self.count_cell_norm_method = count_cell_norm_method
        self.count_gene_norm_method = count_gene_norm_method
        self.count_count_norm_method = count_count_norm_method
        self.norm_factor_file_path = norm_factor_file_path
        self.pf_targets_file_path = pf_targets_file_path
        self.token_dictionary_file_path = token_dictionary_file_path
        self.add_neigh_cell_ids = add_neigh_cell_ids
        self.include_special_tokens = include_special_tokens
        if special_tokens is not None:
            unknown = set(special_tokens) - set(SPECIAL_TOKEN_NAMES)
            if unknown:
                raise ValueError(
                    f"Unknown special tokens {sorted(unknown)}; known: "
                    f"{list(SPECIAL_TOKEN_NAMES)}.")
        self.special_tokens = special_tokens
        self.stream_per_file = stream_per_file
        self.stable_rank_ties = stable_rank_ties
        self.rank_tie_break_norm_factor = rank_tie_break_norm_factor
        self.zero_expr_from_raw_counts = zero_expr_from_raw_counts
        self.gcrd_kwargs = dict(
            basis_target_read_depth=gcrd_basis_target_read_depth,
            target_read_depth_per_gene=gcrd_target_read_depth_per_gene)
        self.seurat_loess_span = seurat_loess_span
        self.eliminate_stored_zeros = eliminate_stored_zeros
        if storage_format not in STORAGE_FORMATS:
            raise ValueError(f"Invalid 'storage_format' {storage_format!r}; "
                             f"expected one of {list(STORAGE_FORMATS)}.")
        self.storage_format = storage_format

        # Make the PFlog1pPF target source explicit (frozen-corpus vs per-file)
        # so a missing path can never silently mismatch a frozen-trained model.
        if 'pflog1ppf' in (self.rank_count_norm_method,
                           self.count_count_norm_method):
            if self.pf_targets_file_path is not None:
                logger.info(
                    "PFlog1pPF: using FROZEN corpus targets from "
                    f"'{self.pf_targets_file_path}'.")
            else:
                logger.warning(
                    "PFlog1pPF: no 'pf_targets_file_path' provided -> using "
                    "PER-FILE targets. This is correct only if the model was "
                    "trained with per-file targets; a frozen-trained model "
                    "will be mismatched.")

        # Per-gene values that order tied genes before the token id
        self.rank_tie_break_values = None
        if self.rank_tie_break_norm_factor is not None:
            if not self.stable_rank_ties:
                raise ValueError("'rank_tie_break_norm_factor' requires "
                                 "'stable_rank_ties=True'.")
            norm_factor_df = pd.read_csv(self.norm_factor_file_path)
            missing_columns = ({'gene_id', self.rank_tie_break_norm_factor}
                               - set(norm_factor_df.columns))
            if missing_columns:
                raise ValueError(
                    f"'{self.norm_factor_file_path}' has no column(s) "
                    f"{sorted(missing_columns)} for "
                    "'rank_tie_break_norm_factor'.")
            # First row of a gene, as normalize_by_factor reads it
            self.rank_tie_break_values = norm_factor_df.drop_duplicates(
                'gene_id').set_index('gene_id')[
                    self.rank_tie_break_norm_factor].astype(np.float64)
            logger.info(
                "Rank ties: ordered by ascending "
                f"'{self.rank_tie_break_norm_factor}' of "
                f"'{self.norm_factor_file_path}', then by token id.")

        # Define whether ranking differs from count-based ranking
        self.rank_differs_from_count = True
        if (
            self.rank_cell_norm_method == self.count_cell_norm_method
            and self.rank_gene_norm_method == self.count_gene_norm_method
            and self.rank_count_norm_method == self.count_count_norm_method
        ):
            self.rank_differs_from_count = False
        if (
            self.rank_cell_norm_method == self.count_cell_norm_method
            and self.rank_gene_norm_method == self.count_gene_norm_method
            and self.rank_count_norm_method in (
                None, 'shifted_log', 'pflog1ppf')
            and self.count_count_norm_method in ('shifted_log', 'pflog1ppf')
        ):
            # shifted_log and pflog1ppf are both monotonic within a cell
            # (they preserve the raw-count ranking) and sparsity-preserving,
            # so ranking by X_rank == ranking by X_count. Use the sparse path:
            # it stores only the nonzero genes per cell -- which keeps
            # n_nonzero_tokens correct (the dense path stores the full panel
            # with non-expressed genes masked to token 0, inflating the count)
            # and is more memory-efficient. This requires the rank to be
            # sparsity-preserving as well: a Pearson-residual rank has a
            # different sparsity pattern than the counts, which misaligned
            # tokens and values in the sparse path (IndexError).
            self.rank_differs_from_count = False
        if (
            zero_expr_from_raw_counts
            and not include_zero_expr_genes
            and any(method in ('seurat_v3', 'analytic_pearson_residuals')
                    for method in (self.rank_gene_norm_method,
                                   self.rank_count_norm_method,
                                   self.count_gene_norm_method,
                                   self.count_count_norm_method))
        ):
            # Seurat/Pearson values of zero-count genes are non-zero, so the
            # sparse path would keep them; only the dense path identifies
            # non-expressed genes by their raw counts.
            self.rank_differs_from_count = True

        # Load token dictionary
        logger.info('Loading token dictionary from '
                    f'{self.token_dictionary_file_path}.')
        with open(token_dictionary_file_path, 'rb') as f:
            self.token_dict = pickle.load(f)

        # Get maximum number of cls and special tokens based on token
        # dict
        self.max_cls_tokens = sum(1 for key in self.token_dict if "cls" in key)
            
        # Get vocabulary and gene Ensembl IDs (protein-coding and miRNA genes)
        self.vocab = list(self.token_dict.keys())
        self.coding_miRNA_ids = [
            key for key in list(self.vocab) if 'ENS' in key]
        self.coding_miRNA_dict = dict(
            zip(self.coding_miRNA_ids, [True] * len(self.vocab)))
        # Dtype of the stored gene tokens of the compact storage format
        self.token_dtype = token_dtype(self.token_dict)
        # Genes the tokenizer may tokenize (None: every vocabulary gene)
        self.restrict_to_genes = (
            None if restrict_to_genes is None
            else frozenset(str(gene) for gene in restrict_to_genes))
        if self.restrict_to_genes is not None:
            logger.info(
                f'Tokenizing at most {len(self.restrict_to_genes):,} genes '
                '(restrict_to_genes); other vocabulary genes are left out '
                'after normalization.')

        # Gene panel registry (opt-in): the gene_panel value is that of the
        # data's panel; without it, the legacy size rule
        self.gene_panel_registry_path = gene_panel_registry_path
        self.gene_panel_min_jaccard = gene_panel_min_jaccard
        self.gene_panel_registry = None
        # The panel match of the last tokenized AnnData (registry only)
        self.last_gene_panel_match = None
        if gene_panel_registry_path is not None:
            self.gene_panel_registry = GenePanelRegistry.load(
                gene_panel_registry_path, self.token_dict)
            logger.info(
                f"Gene panel registry '{gene_panel_registry_path}' "
                f"({self.gene_panel_registry.n_panels} panels, sha256 "
                f"{self.gene_panel_registry.sha256[:12]}).")
        elif gene_panel_min_jaccard is not None:
            raise ValueError("'gene_panel_min_jaccard' requires "
                             "'gene_panel_registry_path'.")
        elif (include_special_tokens and special_tokens is not None
              and 'gene_panel' in special_tokens):
            warnings.warn(LegacyGenePanelWarning(
                "special_tokens includes 'gene_panel' without a gene panel "
                "registry, so its values follow the legacy size rule: panels "
                "with the same number of genes share a value, and sizes "
                "missing from the token dictionary become 0 (padding) "
                "(round-4 A-1). Pass gene_panel_registry_path to key it by "
                "panel."), stacklevel=2)

    def _get_rank_tie_break_values(self,
                                   gene_ids: pd.Series | np.ndarray,
                                   ) -> np.ndarray | None:
        """
        Retrieve the `rank_tie_break_norm_factor` values of genes.

        Parameters
        ----------
        gene_ids:
            Ensembl IDs of the genes.

        Returns
        ----------
        tie_break_values:
            1D vector containing the value of each gene, or `None` without
            `rank_tie_break_norm_factor`.
        """
        if self.rank_tie_break_values is None:
            return None
        gene_ids = np.asarray(gene_ids)
        positions = self.rank_tie_break_values.index.get_indexer(gene_ids)
        tie_break_values = self.rank_tie_break_values.to_numpy()[positions]
        invalid = (positions < 0) | ~np.isfinite(tie_break_values)
        if invalid.any():
            raise ValueError(
                f"{invalid.sum()} vocabulary genes have no finite "
                f"'{self.rank_tie_break_norm_factor}' in "
                f"'{self.norm_factor_file_path}' (e.g. "
                f"{gene_ids[invalid][:5].tolist()}).")
        return tie_break_values

    def _gene_columns(self, gene_ids) -> np.ndarray:
        """
        Column indices of the genes the tokenizer tokenizes: vocabulary genes
        (`coding_miRNA_dict`) and, with `restrict_to_genes`, genes in it.

        Parameters
        ----------
        gene_ids:
            Ensembl IDs of the columns (`adata.var['ensembl_id']`).

        Returns
        ----------
        columns:
            Indices of the columns, in column order (duplicated IDs keep all
            their columns).
        """
        in_vocabulary = [self.coding_miRNA_dict.get(gene_id, False)
                         for gene_id in gene_ids]
        if self.restrict_to_genes is None:
            return np.where(in_vocabulary)[0]
        allowed = [vocab and gene_id in self.restrict_to_genes
                   for vocab, gene_id in zip(in_vocabulary, gene_ids)]
        n_vocabulary = len(set(
            gene_id for vocab, gene_id in zip(in_vocabulary, gene_ids)
            if vocab))
        n_allowed = len(set(
            gene_id for ok, gene_id in zip(allowed, gene_ids) if ok))
        logger.info(
            f'restrict_to_genes leaves out {n_vocabulary - n_allowed:,} of '
            f'{n_vocabulary:,} vocabulary genes of this AnnData.')
        return np.where(allowed)[0]

    def _handle_stored_zeros(self,
                             adata: ad.AnnData,
                             ) -> ad.AnnData:
        """
        Remove (with `eliminate_stored_zeros`) or report the zeros stored
        explicitly in a sparse `adata.X`. The input AnnData is not modified.
        """
        if not sp.issparse(adata.X):
            return adata
        n_stored_zeros = int(np.count_nonzero(adata.X.data == 0))
        if n_stored_zeros == 0:
            return adata
        if self.eliminate_stored_zeros:
            logger.info(
                f'Removing {n_stored_zeros} zeros stored explicitly in adata.X.')
            adata = adata.copy()
            adata.X.eliminate_zeros()
        elif not self.rank_differs_from_count:
            logger.warning(
                f'adata.X stores {n_stored_zeros} explicit zeros. The sparse '
                'ranking path tokenizes them as genes with value 0, so the same '
                'counts stored without them tokenize differently. Remove them '
                'with adata.X.eliminate_zeros() or set '
                '`eliminate_stored_zeros=True` (model config key '
                '`data.eliminate_stored_zeros`).')
        return adata

    def _load_pf_targets(self) -> tuple[float | None, float | None]:
        """Load the frozen corpus-wide PFlog1pPF targets (s1, s2).

        Reads `pf_targets_file_path` (produced by
        `compute_cohort_norm_factors.py`) once and caches the result.
        Returns ``(target_size, logsum_target)`` to pass to
        `normalize_by_pflog1ppf`, or ``(None, None)`` when no path is
        configured -- in which case the normalizer falls back to its
        per-file (per-call) PF targets.

        Raises
        ------
        ValueError
            If `pf_targets_file_path` is set but the file is missing the
            required 'pf_depth_target' / 'pf_logsum_target' columns.
        """
        if self.pf_targets_file_path is None:
            return None, None
        if not hasattr(self, '_pf_targets_cache'):
            pf_df = pd.read_csv(self.pf_targets_file_path)
            missing = {'pf_depth_target', 'pf_logsum_target'} - set(
                pf_df.columns)
            if missing:
                raise ValueError(
                    f"PF targets file '{self.pf_targets_file_path}' is "
                    f"missing required column(s) {sorted(missing)}; it must "
                    "be produced by compute_cohort_norm_factors.py.")
            self._pf_targets_cache = (
                float(pf_df['pf_depth_target'].iloc[0]),
                float(pf_df['pf_logsum_target'].iloc[0]))
            logger.info(
                'Loaded frozen PFlog1pPF corpus targets from '
                f'{self.pf_targets_file_path}: '
                f's1(depth)={self._pf_targets_cache[0]:.6f}, '
                f's2(logsum)={self._pf_targets_cache[1]:.6f}.')
        return self._pf_targets_cache

    def _special_token_values(self,
                              adata: ad.AnnData,
                              n_cells: int,
                              gene_panel_gene_ids=None) -> dict:
        """
        Per-cell special token values of `adata` (special value embedding
        indices, leaving space for <pad>, the zero count embedding and the
        <cls> tokens). Special tokens not in `self.special_tokens` get 0, the
        padding value, and are not looked up. With a gene panel registry, the
        gene panel is matched on `gene_panel_gene_ids` (Ensembl ids) if
        given, else on `adata.var['ensembl_id']`.
        """
        spv_dict = {
            k: v for k, v in self.token_dict.items() if k.startswith('spv_')}
        spv_start_idx = min(spv_dict.values())
        spv_idx_subtract = spv_start_idx - 2 - self.max_cls_tokens
        read = (SPECIAL_TOKEN_NAMES if self.special_tokens is None
                else self.special_tokens)
        values = {}
        for name in SPECIAL_TOKEN_NAMES:
            if name not in read:
                value = 0
            elif name == 'batch':
                batch_id_key = (
                    f"{adata.uns['dataset_id']}_{adata.uns['batch']}")
                value = (self.token_dict[f'spv_{batch_id_key}']
                         - spv_idx_subtract)
            elif name == 'gene_panel' and self.gene_panel_registry is not None:
                match = self.gene_panel_registry.match(
                    adata.var['ensembl_id'] if gene_panel_gene_ids is None
                    else gene_panel_gene_ids,
                    min_jaccard=self.gene_panel_min_jaccard)
                self.last_gene_panel_match = match
                value = match.value
                logger.info(
                    f'Gene panel: {match.n_genes} vocabulary genes, panel '
                    f'{match.panel_id} (value {value}, exact {match.exact}).')
            elif name == 'gene_panel':
                # The legacy size rule (no registry)
                value = self.token_dict.get(
                    f'spv_gene_panel{len(adata.var_names)}',
                    spv_idx_subtract) - spv_idx_subtract
                if f'spv_gene_panel{len(adata.var_names)}' not in (
                        self.token_dict):
                    logger.warning(
                        "gene_panel: the token dictionary has no "
                        f"'spv_gene_panel{len(adata.var_names)}' for the "
                        f"{len(adata.var_names)} columns of this AnnData, so "
                        "its gene_panel value is 0 (padding). Use a gene "
                        "panel registry (gene_panel_registry_path).")
            else:
                value = (self.token_dict[f'spv_{adata.uns[name]}']
                         - spv_idx_subtract)
            values[f'{name}_value'] = [value] * n_cells
        return values

    def tokenize_data(self,
                      input_directory: Path | str,
                      output_directory: Path | str,
                      output_file_prefix: str,
                      file_format: Literal['h5ad'] = 'h5ad',
                      use_generator: bool = False,
                      cache_directory_path: Path | str | None = None,
                      num_shards: int | None = None,
                      keep_in_memory: bool = False,
                      ):
        """
        Tokenize files in `input_directory` and save as tokenized
        `.dataset` file in `output_directory`.

        Parameters
        ----------
        input_directory:
            Path to directory containing `.h5ad` (AnnData) files.
        output_directory:
            Path to directory where tokenized data will be saved as `.dataset`
            file.
        output_file_prefix:
            Prefix for output file.
        file_format:
            Format of input files. Must be `.h5ad` currently.
        use_generator:
            If `True`, use generator for tokenization, else dict.
        cache_directory_path:
            If specified, cache directory path for dataset creation.
        num_shards:
            Number of shards to save dataset to.
        keep_in_memory:
            If `True`, keep dataset in memory when using generator.
        """
        if self.stream_per_file:
            # Memory-bounded assembly: build + format ONE HF dataset per
            # input file and concatenate them, so only a single file's
            # Python dict is held at a time (the rest is Arrow-backed).
            # Row order matches the default for sequential processing.
            logger.info('Assembling dataset with per-file streaming...')
            per_file_datasets = [
                self._create_dataset(
                    dataset_dict=file_dataset_dict,
                    use_generator=use_generator,
                    cache_directory_path=cache_directory_path,
                    keep_in_memory=keep_in_memory)
                for file_dataset_dict in self._iter_file_dicts(
                    Path(input_directory), file_format)]
            tokenized_dataset = concatenate_datasets(per_file_datasets)
        else:
            dataset_dict = self._tokenize_files(
                Path(input_directory), file_format)
            tokenized_dataset = self._create_dataset(
                dataset_dict=dataset_dict,
                use_generator=use_generator,
                cache_directory_path=cache_directory_path,
                keep_in_memory=keep_in_memory)

        output_path = str(
            (Path(output_directory) / output_file_prefix).with_suffix(
                '.dataset'))
        tokenized_dataset.save_to_disk(output_path, num_shards=num_shards)
        # Record the settings that determine the tokens with the dataset;
        # train() checks them against the model config
        write_tokenizer_params(self, output_path)
        logger.info(f"Tokenized dataset saved to '{output_path}'.")

    def _create_dataset(self,
                        dataset_dict: dict,
                        use_generator: bool = False,
                        cache_directory_path: Path | str | None = None,
                        keep_in_memory: bool = False,
                        ) -> Dataset:
        """
        Create a Hugging Face dataset based on tokenized cells.

        Parameters
        ----------
        dataset_dict:
            Dictionary based on which the Hugging Face dataset will be
            created.
        use_generator:
            If 'True', use generator for tokenization, else dict.
        cache_directory_path:
            If specified, cache directory path for dataset creation.
        keep_in_memory:
            If 'True', keep dataset in memory when using generator.

        Returns
        ----------
        dataset:
            Hugging Face dataset containing the tokenized cells.
        """
        dataset = self._create_hf_dataset(
            dataset_dict, use_generator=use_generator,
            cache_directory_path=cache_directory_path,
            keep_in_memory=keep_in_memory)
        # The gene panel registry that set the stored gene_panel values
        # travels with the dataset (its info), also when it is not saved
        # with a tokenizer record (e.g. tokenize_adata), so that a model
        # reads them as this registry's panels
        registry_sha256 = self._stored_gene_panel_registry_sha256()
        if registry_sha256 is not None:
            record_dataset_registry(dataset, registry_sha256)
        return dataset

    def _stored_gene_panel_registry_sha256(self) -> str | None:
        """
        sha256 of the gene panel registry that sets the stored gene_panel
        values (as `terra_tokenizer_params.json` records it); `None` for the
        legacy size rule or without gene_panel values.
        """
        registry = getattr(self, 'gene_panel_registry', None)
        if (registry is None or not self.include_special_tokens
                or (self.special_tokens is not None
                    and 'gene_panel' not in self.special_tokens)):
            return None
        return registry.sha256

    def _create_hf_dataset(self,
                           dataset_dict: dict,
                           use_generator: bool = False,
                           cache_directory_path: Path | str | None = None,
                           keep_in_memory: bool = False,
                           ) -> Dataset:
        """The Hugging Face dataset of `_create_dataset`."""
        # Create Hugging Face dataset
        logger.info('Creating Hugging Face dataset...')
        # The compact format sets its dtypes explicitly (inferred, the columns
        # of the unformatted dataset would keep int64 / float64)
        features = self._output_features()
        if use_generator:
            # Each example is formatted as it is generated, so the dataset is
            # written once. (Formatting the generated dataset with `map`
            # read and wrote all of it a second time; the result is the
            # same: `map` also keeps the columns that `_format_examples`
            # keeps, in the same order.)
            format_example = self._format_examples

            def dict_generator():
                for i in range(len(dataset_dict['cell_id'])):
                    yield format_example(
                        {k: dataset_dict[k][i] for k in dataset_dict.keys()})
            logger.info('Using generator for dataset creation.')
            return Dataset.from_generator(dict_generator,
                                          features=features,
                                          num_proc=self.nproc,
                                          keep_in_memory=keep_in_memory,
                                          cache_dir=cache_directory_path)

        logger.info('Using dictionary for dataset creation.')
        dataset = Dataset.from_dict(dataset_dict)

        logger.info('Formatting gene tokens...')

        formatted_dataset = dataset.map(
            self._format_examples,
            num_proc=self.nproc,
            keep_in_memory=keep_in_memory,
            features=features)
                
        return formatted_dataset

    def _tokenize_files(self,
                        data_directory: Path | str,
                        file_format: Literal['h5ad'] = 'h5ad',
                        ) -> dict:
        """
        Tokenize multiple files in a directory.

        Parameters
        ----------
        data_directory:
            Path to the directory containing the files to be tokenized.
        file_format:
            Format of the files to be tokenized.

        Returns
        ----------
        dataset_dict:
            Dictionary containing the cell IDs and tokens for the
            tokenized files.
        """
        # Initialize dict to add results from individual files
        dataset_dict = {}

        # Accumulate every file's per-cell lists into a single dict (legacy
        # behaviour). Order matches _iter_file_dicts (sorted file paths in
        # both processing modes).
        for file_dataset_dict in self._iter_file_dicts(
                data_directory, file_format):
            for k in file_dataset_dict.keys():
                if k not in dataset_dict:
                    dataset_dict[k] = []
                dataset_dict[k] += file_dataset_dict[k]

        return dataset_dict

    def _iter_file_dicts(self,
                         data_directory: Path | str,
                         file_format: Literal['h5ad'] = 'h5ad',
                         ):
        """
        Yield the tokenized dict for each `.h5ad` file in `data_directory`,
        honouring `processing_mode`. Shared by the default accumulating
        assembly (`_tokenize_files`) and the per-file streaming assembly
        (`tokenize_data` when `stream_per_file=True`).
        """
        data_directory = Path(data_directory)
        # Sorted, so that the row order of the tokenized dataset does not
        # depend on the file system's listing order: precomputed splits and
        # n_nonzero_tokens lists refer to row numbers
        file_paths = sorted(data_directory.glob(f'**/*.{file_format}'))
        tokenize_file_fn = self._tokenize_adata

        # Loop through data directory to tokenize `.h5ad` files
        if self.processing_mode == 'sequential':
            logger.info('Tokenizing files sequentially...')
            for file_path in file_paths:
                logger.info(f"Tokenizing '{file_path}'...")
                yield tokenize_file_fn(file_path)
        elif self.processing_mode == 'parallel':
            logger.info('Tokenizing files in parallel...')
            # Results are yielded in file order, not in completion order, so
            # every run gives the same row order; at most 2 * nproc files are
            # in flight, which bounds the memory held by finished files
            with concurrent.futures.ProcessPoolExecutor(
            max_workers=self.nproc) as executor:
                pending = collections.deque()
                for file_path in file_paths:
                    logger.info(f"Tokenizing '{file_path}'...")
                    pending.append(
                        executor.submit(tokenize_file_fn, file_path))
                    if len(pending) >= 2 * self.nproc:
                        yield pending.popleft().result()
                while pending:
                    yield pending.popleft().result()

        if not file_paths:
            logger.error(
                f"No '.{file_format}' files found in directory "
                f"'{data_directory}'.")
            raise FileNotFoundError(
                f"No '.{file_format}' files found in directory "
                f"'{data_directory}'.")

    def _output_features(self):
        """
        Features of the formatted dataset, or `None` to infer them (padded
        storage format).
        """
        if self.storage_format == 'padded':
            return None
        return compact_features(
            self.token_dtype, self.model_input_size,
            include_special_tokens=self.include_special_tokens,
            add_neigh_cell_ids=self.add_neigh_cell_ids)

    @abstractmethod
    def _tokenize_adata(self):
        """
        Tokenizer-specific logic to tokenize one adata file.
        """
        pass

    @abstractmethod
    def _format_examples(self):
        """
        Tokenizer-specific logic to format examples.
        """
        pass


class CellGraphTokenizer(CellBaseTokenizer):
    def __init__(self,
                 pad_empty_neighbors: bool = False,
                 **base_tokenizer_kwargs,
                 ):
        """
        CellGraphTokenizer class.

        Parameters
        -----------
        pad_empty_neighbors:
            If `True`, a neighbor without any expressed vocabulary gene keeps
            its segment as an all-padding segment, so every cell gets
            `n_neighs` neighbor segments of `model_input_size /
            (n_neighs + 1)` tokens, as on the dense ranking path. Default
            `False` keeps the previous sparse-path layout: with k such
            neighbors, a cell gets `n_neighs - k` neighbor segments of
            `model_input_size / (n_neighs + 1 - k)` tokens (its k farthest
            neighbors are dropped), so its segments no longer start where
            the cell datasets read them. A `UserWarning` reports such cells
            in the data either way.
        **base_tokenizer_kwargs:
            Keyword arguments for the initialization of the
            CellBaseTokenizer.
        """
        super().__init__(**base_tokenizer_kwargs)

        self.seq_len_cell = int(self.model_input_size / (self.n_neighs + 1))
        self.pad_empty_neighbors = pad_empty_neighbors

    def _tokenize_adata(self,
                        adata_file_path: Path | str | None = None,
                        adata: ad.AnnData | None = None,
                        gene_panel_gene_ids=None,
                        ) -> dict:
        """
        Tokenize cells from an `.h5ad` (AnnData) file, equivalent to one
        batch.

        Parameters
        ----------
        adata_file_path:
            Path to AnnData file containing cells to be tokenized.
        adata:
            AnnData object to be tokenized.
        gene_panel_gene_ids:
            With a gene panel registry, the Ensembl ids the gene panel is
            matched on instead of `adata.var['ensembl_id']` (e.g. the genes
            of the data before inference drops genes in harmonization).

        Returns
        ----------
        adata_dict:
            Dictionary with tokenized data stored in keys:
            - gene_tokens_cell:
                Cell-wise vector of ranked cell gene tokens.
            - gene_expr_cell:
                Cell-wise vector of ranked cell gene expression.
            - gene_tokens_neighborhood:
                Cell-wise vector of ranked neighborhood gene tokens.
            - gene_expr_neighborhood:
                Cell-wise vector of ranked neighborhood gene expression.
            - seg_tokens_neighborhood:
                Segment tokens for the neighborhood (each neighbor cell
                is a different segment).
            - assay_token:
                List containing assay token.
            - species_tokens:
                List containing species token.
            - tissue_token:
                List containing tissue token.
            - gene_panel_token:
                List containing gene panel token.
            - batch_token:
                List containing batch token.
            - cell_ids:
                List of cell IDs.
            - cell_total_counts:
                Cell and neighbor cell read depth.
            - cell_n_probed_genes:
                Number of genes probed.
        """
        # Initialize dict to collect tokens, cell ids, and metadata
        adata_dict = {}

        # Read batch
        if adata is None:
            if adata_file_path is not None:
                adata = ad.read_h5ad(adata_file_path)
            else:
                raise ValueError(
                    'Specify either `adata` or `adata_file_path`.')
        else:
            if adata_file_path is not None:
                raise ValueError(
                    'Specify either `adata` or `adata_file_path`, not both.')
            # The caller's AnnData is not modified
            adata = _working_copy(adata)

        # Sorted indices and no duplicate entries in a sparse adata.X (the
        # ranking paths read the values by storage position). adata is not
        # the caller's AnnData here, and its matrix is copied if changed.
        adata.X = _canonical_X(adata.X)

        logger.info('Filtering cells...')
        # Filter cells based on adata.obs['filter_pass']
        adata = filter_cells(adata)
        adata = self._handle_stored_zeros(adata)

        adata_neigh = adata

        logger.info('Computing spatial neighborhood...')
        # Construct neighbor graph
        adata_neigh = construct_neighbor_graph(
            adata_neigh,
            n_neighs=self.n_neighs,
            radius=self.radius,
            delaunay=self.delaunay,
            include_self_loop=False,
            compute_neighbor_counts=False)

        logger.info('Normalizing gene expression counts...')
        # Perform normalization of counts per cell for rank and count
        # tokenization
        if self.rank_cell_norm_method == 'read_depth':
            adata.layers['X_rank'] = normalize_by_read_depth(adata.X)

        elif self.rank_cell_norm_method == 'gene_corrected_read_depth':
            adata.layers['X_rank'] = \
                normalize_by_gene_corrected_read_depth(adata.X, **self.gcrd_kwargs)

        elif self.rank_cell_norm_method == 'cell_area':
            adata.layers['X_rank'] = normalize_by_cell_area(
                adata.X,
                cell_areas=adata.obs['cell_area'].values)
        else:
            if self.rank_cell_norm_method is None:
                adata.layers['X_rank'] = adata.X
            else:
                raise ValueError(
                    f"Invalid 'cell_norm_method' {self.rank_cell_norm_method}.")

        if self.count_cell_norm_method == 'read_depth':
            adata.layers['X_count'] = normalize_by_read_depth(adata.X)                

        elif self.count_cell_norm_method == 'gene_corrected_read_depth':
            adata.layers['X_count'] = \
                normalize_by_gene_corrected_read_depth(adata.X, **self.gcrd_kwargs)                   

        elif self.count_cell_norm_method == 'cell_area':
            adata.layers['X_count'] = normalize_by_cell_area(
                adata.X,
                cell_areas=adata.obs['cell_area'].values)
        else:
            if self.count_cell_norm_method is None:
                adata.layers['X_count'] = adata.X
            else:
                raise ValueError(
                    f"Invalid 'cell_norm_method' \
                    {self.count_cell_norm_method}.")

        # Perform normalization of counts per gene for rank and count
        # tokenization
        if self.rank_gene_norm_method == 'mean':
            if self.rank_cell_norm_method is None:
                norm_factor = 'mean'
            elif self.rank_cell_norm_method == 'read_depth':
                norm_factor = 'read_depth_mean'
            elif self.rank_cell_norm_method == 'gene_corrected_read_depth':
                norm_factor = 'gene_corrected_read_depth_mean'
            elif self.rank_cell_norm_method == 'cell_area':
                norm_factor = 'cell_area_mean'
            adata.layers['X_rank'] = normalize_by_factor(
                adata.layers['X_rank'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=norm_factor)
        elif self.rank_gene_norm_method == 'nonzero_mean':
            if self.rank_cell_norm_method is None:
                norm_factor = 'nonzero_mean'
            elif self.rank_cell_norm_method == 'read_depth':
                norm_factor = 'read_depth_nonzero_mean'
            elif self.rank_cell_norm_method == 'gene_corrected_read_depth':
                norm_factor = 'gene_corrected_read_depth_nonzero_mean'
            elif self.rank_cell_norm_method == 'cell_area':
                norm_factor = 'cell_area_nonzero_mean'
            adata.layers['X_rank'] = normalize_by_factor(
                adata.layers['X_rank'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=norm_factor)              
        elif self.rank_gene_norm_method == 'seurat_v3':
            adata.layers['X_rank'] = normalize_by_seurat(adata.X, loess_span=self.seurat_loess_span)
        else:
            if self.rank_gene_norm_method is None:
                pass
            else:
                raise ValueError(
                    f"Invalid 'gene_norm_method' {self.rank_gene_norm_method}.")

        if self.count_gene_norm_method == 'mean':
            if self.count_cell_norm_method is None:
                norm_factor = 'mean'
            elif self.count_cell_norm_method == 'read_depth':
                norm_factor = 'read_depth_mean'
            elif self.count_cell_norm_method == 'gene_corrected_read_depth':
                norm_factor = 'gene_corrected_read_depth_mean'
            elif self.count_cell_norm_method == 'cell_area':
                norm_factor = 'cell_area_mean'
            adata.layers['X_count'] = normalize_by_factor(
                adata.layers['X_count'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=norm_factor)              
        elif self.count_gene_norm_method == 'nonzero_mean':
            if self.count_cell_norm_method is None:
                norm_factor = 'nonzero_mean'
            elif self.count_cell_norm_method == 'read_depth':
                norm_factor = 'read_depth_nonzero_mean'
            elif self.count_cell_norm_method == 'gene_corrected_read_depth':
                norm_factor = 'gene_corrected_read_depth_nonzero_mean'
            elif self.count_cell_norm_method == 'cell_area':
                norm_factor = 'cell_area_nonzero_mean'
            adata.layers['X_count'] = normalize_by_factor(
                adata.layers['X_count'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=norm_factor)            
        elif self.count_gene_norm_method == 'seurat_v3':
            adata.layers['X_count'] = normalize_by_seurat(adata.X, loess_span=self.seurat_loess_span)
        else:
            if self.count_gene_norm_method is None:
                pass
            else:
                raise ValueError(
                    f"Invalid 'gene_norm_method' \
                    {self.count_gene_norm_method}.")

        # Perform normalization of counts for rank and count tokenization
        if self.rank_count_norm_method == 'analytic_pearson_residuals':
            if (self.rank_cell_norm_method is not None) or (
                self.rank_gene_norm_method is not None):
                raise ValueError('Invalid combination of norm methods.')
            adata.layers['X_rank'] = \
                normalize_by_analytic_pearson_residuals(adata.layers['X_rank'])           
        elif self.rank_count_norm_method == 'shifted_log':
            adata.layers['X_rank'] = normalize_by_shifted_log(
                adata.layers['X_rank'])
        elif self.rank_count_norm_method == 'pflog1ppf':
            # PFlog1pPF does its own depth normalization (two internal
            # PF steps), so it must not be stacked on a separate cell-/
            # gene-level norm -- same constraint as
            # analytic_pearson_residuals.
            if (self.rank_cell_norm_method is not None) or (
                self.rank_gene_norm_method is not None):
                raise ValueError('Invalid combination of norm methods.')
            pf_target_size, pf_logsum_target = self._load_pf_targets()
            adata.layers['X_rank'] = normalize_by_pflog1ppf(
                adata.layers['X_rank'],
                target_size=pf_target_size,
                logsum_target=pf_logsum_target)
        else:
            if self.rank_count_norm_method is None:
                pass
            else:
                raise ValueError(
                    f"Invalid 'counts_norm_method': \
                    {self.rank_count_norm_method}.")

        if self.count_count_norm_method == 'analytic_pearson_residuals':
            if (self.count_cell_norm_method is not None) or (
                self.count_gene_norm_method is not None):
                raise ValueError('Invalid combination of norm methods.')
            adata.layers['X_count'] = \
                normalize_by_analytic_pearson_residuals(adata.layers['X_count'])            
        elif self.count_count_norm_method == 'shifted_log':
            adata.layers['X_count'] = normalize_by_shifted_log(
                adata.layers['X_count'])
        elif self.count_count_norm_method == 'pflog1ppf':
            # PFlog1pPF does its own depth normalization (two internal
            # PF steps), so it must not be stacked on a separate cell-/
            # gene-level norm -- same constraint as
            # analytic_pearson_residuals.
            if (self.count_cell_norm_method is not None) or (
                self.count_gene_norm_method is not None):
                raise ValueError('Invalid combination of norm methods.')
            pf_target_size, pf_logsum_target = self._load_pf_targets()
            adata.layers['X_count'] = normalize_by_pflog1ppf(
                adata.layers['X_count'],
                target_size=pf_target_size,
                logsum_target=pf_logsum_target)
        else:
            if self.count_count_norm_method is None:
                pass
            else:
                raise ValueError(
                    f"Invalid 'counts_norm_method': \
                    {self.count_count_norm_method}.")

        # Initialize dict to collect tokens and cell IDs
        adata_dict = {}

        # Retrieve gene tokens for genes contained in batch and vocab, i.e.
        # protein-coding and miRNA genes
        logger.info('Retrieving gene tokens.')
        coding_miRNA_idx = self._gene_columns(adata.var['ensembl_id'])
        coding_miRNA_ids = adata.var['ensembl_id'].iloc[coding_miRNA_idx]

        coding_miRNA_tokens_cell = np.array(
            [self.token_dict[gene_id] for gene_id in coding_miRNA_ids])
        # Values that order tied genes before the token id (`None` without
        # rank_tie_break_norm_factor)
        coding_miRNA_tie_values = self._get_rank_tie_break_values(
            coding_miRNA_ids)

        # Add coordinate tokens of index cells. Use a float (0.0), not int:
        # relative coordinates are float position encodings and the dataset
        # fills padded positions with -inf, which cannot be cast to an int
        # tensor (e.g. when a platform stores integer pixel coordinates).
        adata_dict['rel_x_coord'] = [
            [0.0] for coord in adata.obsm['spatial'][:, 0].tolist()]
        adata_dict['rel_y_coord'] = [
            [0.0] for coord in adata.obsm['spatial'][:, 1].tolist()]

        # Prepare gene tokens for cell and neighborhood for this batch
        adata_dict['gene_tokens_cell'] = []
        adata_dict['gene_expr_cell'] = []
        adata_dict['gene_tokens_neighborhood'] = []
        adata_dict['gene_expr_neighborhood'] = []

        # Subset to the coding/miRNA gene columns ONCE. Previously every chunk
        # re-sliced the AnnData with a fancy column index
        # (adata[rows, coding_miRNA_idx]), rebuilding an AnnData view and
        # re-indexing the sparse layer twice per chunk. Row-slicing these
        # precomputed matrices per chunk is cheap.
        X_rank_coding = adata.layers['X_rank'][:, coding_miRNA_idx]
        X_count_coding = adata.layers['X_count'][:, coding_miRNA_idx]
        # Free the full-width normalized layers: only the coding/miRNA column
        # subsets are needed from here on, and the layers are not referenced
        # again in this method. (X_rank/X_count may alias adata.X when no
        # cell-norm is applied; deleting the layer key leaves adata.X intact.)
        del adata.layers['X_rank']
        del adata.layers['X_count']

        if not self.rank_differs_from_count: # save memory by working with sparse arrays
            logger.info('Ranking gene tokens based on normalized counts (sparse version).')
            for i in range(0, len(adata), self.chunk_size):
                if self.include_zero_expr_genes:
                    norm_counts_cell_rank = X_rank_coding[
                        i : i + self.chunk_size].toarray()
                    norm_counts_cell_count = X_count_coding[
                        i : i + self.chunk_size].toarray()

                    # Rank gene tokens and append across chunks (capped at
                    # model_input_size -- the most any segment can consume).
                    adata_dict['gene_tokens_cell'] += [
                        rank_gene_tokens(norm_counts_cell_rank[j],
                        coding_miRNA_tokens_cell,
                        n_tokens=self.model_input_size,
                        stable=self.stable_rank_ties,
                        tie_break_values=coding_miRNA_tie_values)
                        for j in range(norm_counts_cell_rank.shape[0])]

                    # Rank gene expression and append across chunks
                    adata_dict['gene_expr_cell'] += [
                        norm_counts_cell_count[j][
                            rank_gene_order(
                                norm_counts_cell_rank[j],
                                coding_miRNA_tokens_cell,
                                stable=self.stable_rank_ties,
                                tie_break_values=coding_miRNA_tie_values)][
                                :self.model_input_size]
                        for j in range(norm_counts_cell_count.shape[0])]

                else:
                    norm_counts_cell_rank = sp.csr_matrix(
                        X_rank_coding[i : i + self.chunk_size])
                    norm_counts_cell_count = sp.csr_matrix(
                        X_count_coding[i : i + self.chunk_size])

                    # Each row's stored entries are read from the CSR arrays
                    # (row j is data[indptr[j]:indptr[j + 1]], in storage
                    # order, as csr[j] returns it, without building a one-row
                    # matrix), and the genes are ranked once per cell for
                    # both the tokens and the expression (the same,
                    # deterministic ranking was computed twice before).
                    r_ptr = norm_counts_cell_rank.indptr
                    r_ind = norm_counts_cell_rank.indices
                    r_dat = norm_counts_cell_rank.data
                    c_ptr = norm_counts_cell_count.indptr
                    c_dat = norm_counts_cell_count.data
                    for j in range(norm_counts_cell_rank.shape[0]):
                        row_scores = r_dat[r_ptr[j]:r_ptr[j + 1]]
                        row_genes = r_ind[r_ptr[j]:r_ptr[j + 1]]
                        row_tokens = coding_miRNA_tokens_cell[row_genes]
                        order = rank_gene_order(
                            row_scores, row_tokens,
                            stable=self.stable_rank_ties,
                            tie_break_values=(
                                None if coding_miRNA_tie_values is None
                                else coding_miRNA_tie_values[row_genes]))
                        # Rank gene tokens (capped at model_input_size -- the
                        # most any segment can consume)
                        adata_dict['gene_tokens_cell'].append(
                            row_tokens[order][:self.model_input_size])
                        # Rank gene expression
                        adata_dict['gene_expr_cell'].append(
                            c_dat[c_ptr[j]:c_ptr[j + 1]][order][
                                :self.model_input_size])

        else: # conversion to dense arrays which requires higher memory
            logger.info('Ranking gene tokens based on normalized counts (dense version).')
            # Raw counts (adata.X is not normalized) to identify expressed genes
            mask_by_counts = (self.zero_expr_from_raw_counts
                              and not self.include_zero_expr_genes)
            if mask_by_counts:
                X_raw_coding = adata.X[:, coding_miRNA_idx]
            if self.stable_rank_ties:
                # Arrange the genes by token id (with
                # rank_tie_break_norm_factor: by ascending value, then token
                # id), so that the stable sorts below order tied genes that way
                if coding_miRNA_tie_values is None:
                    token_order = np.argsort(coding_miRNA_tokens_cell,
                                             kind='stable')
                else:
                    token_order = np.lexsort((coding_miRNA_tokens_cell,
                                              coding_miRNA_tie_values))
                coding_miRNA_tokens_cell = coding_miRNA_tokens_cell[
                    token_order]
                X_rank_coding = X_rank_coding[:, token_order]
                X_count_coding = X_count_coding[:, token_order]
                if mask_by_counts:
                    X_raw_coding = X_raw_coding[:, token_order]
            for i in range(0, len(adata), self.chunk_size):
                rank_block = X_rank_coding[i:i+self.chunk_size]
                count_block = X_count_coding[i:i+self.chunk_size]

                if sp.issparse(rank_block):
                    rank_block = rank_block.toarray()
                else:
                    rank_block = np.asarray(rank_block)

                if sp.issparse(count_block):
                    count_block = count_block.toarray()
                else:
                    count_block = np.asarray(count_block)

                # Rank every cell in the chunk at once (vectorized) instead of
                # a per-row Python loop. Per row we want lexsort((-count,
                # -rank)) = primary key rank desc, tie-break count desc. That
                # equals a STABLE argsort by -count followed by a STABLE
                # argsort by -rank, done row-wise with axis=1 -- byte-identical
                # to the per-row np.lexsort (verified, incl. ties).
                if coding_miRNA_tie_values is None:
                    idx_sec = np.argsort(-count_block, axis=1, kind='stable')
                    rank_bysec = np.take_along_axis(rank_block, idx_sec,
                                                    axis=1)
                    idx_pri = np.argsort(-rank_bysec, axis=1, kind='stable')
                    order = np.take_along_axis(idx_sec, idx_pri, axis=1)
                else:
                    # rank_tie_break_norm_factor: no count tie-break; tied
                    # genes keep the column order (ascending value, then
                    # token id), as on the sparse path
                    order = np.argsort(-rank_block, axis=1, kind='stable')

                if mask_by_counts:
                    raw_block = X_raw_coding[i:i+self.chunk_size]
                    if sp.issparse(raw_block):
                        raw_block = raw_block.toarray()
                    expressed = np.asarray(raw_block) > 0
                    # Move non-expressed genes behind all expressed genes
                    # (stable, so the rank/count order is kept otherwise)
                    idx_expr = np.argsort(
                        ~np.take_along_axis(expressed, order, axis=1),
                        axis=1, kind='stable')
                    order = np.take_along_axis(order, idx_expr, axis=1)

                sorted_tokens = coding_miRNA_tokens_cell[order]            # (R, C)
                sorted_expr = np.take_along_axis(
                    count_block, order, axis=1).astype(np.float64)

                if not self.include_zero_expr_genes:
                    if mask_by_counts:
                        zero_mask = ~np.take_along_axis(expressed, order, axis=1)
                    else:
                        sorted_rank = np.take_along_axis(
                            rank_block, order, axis=1)
                        zero_mask = sorted_rank == 0
                    sorted_tokens = sorted_tokens.copy()
                    sorted_tokens[zero_mask] = 0
                    sorted_expr[zero_mask] = 0.0

                # Cap stored length at model_input_size: no cell- or
                # neighbor-segment in _format_examples consumes more than this
                # (a cell with no neighbors uses exactly model_input_size;
                # every segment is smaller once neighbors exist), so the rest
                # would be truncated anyway. Bounds per-cell memory for large
                # gene panels. tolist() on the 2-D array yields the same
                # list-of-lists the per-row appends produced.
                adata_dict['gene_tokens_cell'] += sorted_tokens[
                    :, :self.model_input_size].tolist()
                adata_dict['gene_expr_cell'] += sorted_expr[
                    :, :self.model_input_size].tolist()

        # Coding-column count/rank matrices are no longer needed; free them
        # before the (memory-heavy) neighborhood assembly below.
        del X_rank_coding, X_count_coding

        adata_dict['gene_tokens_cell_neigh'] = adata_dict['gene_tokens_cell']
        adata_dict['gene_expr_cell_neigh'] = adata_dict['gene_expr_cell']

        logger.info('Retrieving tokens for neighborhood cells.')
        adata_dict['gene_tokens_neighborhood'] = [
            np.array([]) for i in range(len(adata))]
        adata_dict['gene_expr_neighborhood'] = [
            np.array([]) for i in range(len(adata))]
        adata_dict['seg_tokens_neighborhood'] = [
            np.array([]) for i in range(len(adata))]
        
        #adata_dict['cell_degrees'] = []

        # Add cell IDs for cell identification when applying perturbations
        if self.add_neigh_cell_ids:
            adata_dict['cell_ids'] = [
                [cell_id] * self.seq_len_cell for cell_id in adata.obs['cell_id'].values.tolist()]

        n_cells = len(adata)

        # Precompute graph structure and per-cell metadata ONCE, outside the
        # loop. Previously getnnz(axis=1) -- which rebuilds the full per-row
        # nnz array (O(n_cells)) -- was called twice per cell, making this
        # loop O(n_cells^2). Likewise the spatial coords and cell-id list were
        # re-read per neighbor.
        connectivities = adata_neigh.obsp['spatial_connectivities']
        distances = adata_neigh.obsp['spatial_distances']
        conn_nnz = connectivities.getnnz(axis=1)
        dist_nnz = distances.getnnz(axis=1)
        # Cast integer coordinates (e.g. 10x Visium pixel coordinates) to float
        # so the relative position encodings are float — the dataset fills
        # padded positions with -inf, which overflows an int tensor.
        coords = np.asarray(adata.obsm['spatial'])
        if not np.issubdtype(coords.dtype, np.floating):
            coords = coords.astype(np.float32)
        cell_id_list = (adata.obs['cell_id'].values.tolist()
                        if self.add_neigh_cell_ids else None)
        gene_tokens_cell_neigh = adata_dict['gene_tokens_cell_neigh']
        gene_expr_cell_neigh = adata_dict['gene_expr_cell_neigh']

        # Cells without an expressed vocabulary gene have an empty token list
        # on the sparse ranking path (the dense path stores their panel with
        # all tokens masked to 0)
        pad_token = self.token_dict.get('<pad>', 0)
        n_empty_cells = sum(1 for tokens in gene_tokens_cell_neigh
                            if np.count_nonzero(tokens) == 0)
        n_shifted_cells = 0

        # Loop through all cells to add neighbor cell gene tokens based on
        # position of neighbor cell compared to index cell. Gene tokens of cells
        # that are closer to the index cell will be added first.
        # The neighbors of cell i are the stored nonzero entries of row i of
        # a CSR connectivity matrix (what connectivities[i].nonzero()[1]
        # returns, in storage order), read from its arrays without building
        # a one-row matrix per cell
        conn_csr = (sp.issparse(connectivities)
                    and connectivities.format == 'csr')
        for i in range(len(adata_neigh)):
            # Collect all neighbors of cell i
            if conn_csr:
                start = connectivities.indptr[i]
                end = connectivities.indptr[i + 1]
                neighbors_i = connectivities.indices[start:end][
                    connectivities.data[start:end] != 0]
            else:
                neighbors_i = connectivities[i].nonzero()[1]

            # Take into account case where neighbor cells can have 0 distance
            if conn_nnz[i] != dist_nnz[i]:
                cell_con_nz = np.nonzero(connectivities[i])[1]
                cell_dist_nz = np.nonzero(distances[i])[1]
                zero_dist_idx = set(cell_con_nz) - set(cell_dist_nz)
                for idx in zero_dist_idx:
                    distances[i, idx] = distances[i, idx] + 10**(-9)

            # Get sorted indices of neighbor cells based on (lower) distance to
            # index cell
            cell_start = distances.indptr[i]
            cell_end = distances.indptr[i+1]
            cell_distances = distances.data[cell_start:cell_end]

            # With stable_rank_ties, equidistant neighbors keep the order of
            # the distance row, whatever the CPU (numpy's default sort is not
            # stable and differs between CPU types for ties)
            sorted_indices = np.argsort(
                cell_distances,
                kind='stable' if self.stable_rank_ties else None)
            assert len(neighbors_i) == len(cell_distances), (
                'Number of neighbors does not equal number of distances.')
            ordered_neighbors = neighbors_i[sorted_indices]

            # Pre-truncate each neighbor's contribution to the per-segment
            # length that _format_examples will keep, instead of storing the
            # full per-neighbor array and truncating later. _format_examples
            # makes one segment per NON-EMPTY neighbor and truncates each to
            # int(model_input_size / (1 + n_nonempty_neighbors)) via
            # process_gene_tokens; pre-truncating to that same length here is
            # idempotent with that step -> byte-identical output, but bounds
            # the stored neighborhood arrays to ~model_input_size per cell
            # instead of (n_neighbors x model_input_size).
            n_nonempty = sum(1 for k in ordered_neighbors
                             if len(gene_tokens_cell_neigh[k]) > 0)
            if self.pad_empty_neighbors:
                # Every neighbor keeps its segment (empty ones as padding)
                n_nonempty = len(ordered_neighbors)
            elif n_nonempty < len(ordered_neighbors):
                n_shifted_cells += 1
            seg_length = self.model_input_size // (1 + n_nonempty)
            # Guard: if the per-segment length rounds to 0 (pathologically high
            # degree), store the full arrays so the stored segment set -- and
            # hence the n_gene_segments / cell-segment length that
            # _format_examples derives -- matches the legacy behaviour exactly.
            cap = seg_length if seg_length >= 1 else None

            # Build each distance-sorted neighborhood sequence with a SINGLE
            # concatenation per cell (previously np.hstack per neighbor ->
            # O(neighbors^2) reallocation/copy).
            gene_token_parts = [adata_dict['gene_tokens_neighborhood'][i]]
            gene_expr_parts = [adata_dict['gene_expr_neighborhood'][i]]
            seg_token_parts = [adata_dict['seg_tokens_neighborhood'][i]]
            for j, k in enumerate(ordered_neighbors):
                neigh_tokens = gene_tokens_cell_neigh[k]
                neigh_expr = gene_expr_cell_neigh[k]
                if self.pad_empty_neighbors and len(neigh_tokens) == 0:
                    # One pad token labels the neighbor's segment, which
                    # _format_examples then pads to its full length
                    neigh_tokens = [pad_token]
                    neigh_expr = [0.0]
                if cap is not None:
                    neigh_tokens = neigh_tokens[:cap]
                    neigh_expr = neigh_expr[:cap]
                gene_token_parts.append(neigh_tokens)
                gene_expr_parts.append(neigh_expr)
                seg_token_parts.append([j + 2] * len(neigh_tokens))
            adata_dict['gene_tokens_neighborhood'][i] = np.hstack(
                gene_token_parts)
            adata_dict['gene_expr_neighborhood'][i] = np.hstack(
                gene_expr_parts)
            adata_dict['seg_tokens_neighborhood'][i] = np.hstack(
                seg_token_parts)

            # Relative coordinates of each (distance-sorted) neighbor
            adata_dict['rel_x_coord'][i].extend(
                (coords[ordered_neighbors, 0] - coords[i, 0]).tolist())
            adata_dict['rel_y_coord'][i].extend(
                (coords[ordered_neighbors, 1] - coords[i, 1]).tolist())

            if self.add_neigh_cell_ids:
                for k in ordered_neighbors:
                    adata_dict['cell_ids'][i].extend(
                        [cell_id_list[k]] * self.seq_len_cell)

        del adata_dict['gene_tokens_cell_neigh']
        del adata_dict['gene_expr_cell_neigh']

        if n_empty_cells > 0:
            # A warning (not only a log record), so that it is shown without
            # logging configuration
            genes = ('among the genes it tokenizes (the model\'s training '
                     'genes)' if self.restrict_to_genes is not None
                     else 'of the model vocabulary')
            message = (
                f'{n_empty_cells} of {n_cells} cells have no expressed gene '
                f'{genes}, so their own segment holds only '
                'padding and their cell embeddings are empty.')
            if n_shifted_cells > 0:
                message += (
                    ' As neighbors they do not count as segments, which '
                    f'lengthens the segments of {n_shifted_cells} cells, moves '
                    'them away from the positions the model expects and drops '
                    'their farthest neighbors.')
            if self.restrict_to_genes is not None:
                # harmonize_adata's filter counts every gene of a cell
                message += (
                    ' Remove such cells before tokenization, e.g. keep the '
                    'cells that express a training gene: '
                    '`min_genes_per_cell` in `harmonize_adata` counts all '
                    'genes, not only the training genes, so it keeps them')
            else:
                message += (
                    ' Remove such cells before tokenization, e.g. with '
                    '`min_genes_per_cell >= 1` in `harmonize_adata` or '
                    '`harmonize_tokenize_embed_pipeline`')
            if n_shifted_cells > 0:
                message += (
                    ', or keep an all-padding segment for them as neighbors '
                    'with `pad_empty_neighbors=True` (model config key '
                    '`data.pad_empty_neighbors`)')
            warnings.warn(message + '.', UserWarning, stacklevel=2)

        # Add cell IDs for collecting metadata at inference time
        adata_dict['cell_id'] = adata.obs['cell_id'].values.tolist() 

        #adata_dict['batch_token'] = [self.token_dict['spt_batch']] * n_cells
        #adata_dict['gene_panel_token'] = [
        #    self.token_dict['spt_gene_panel']] * n_cells
        #adata_dict['assay_token'] = [self.token_dict['spt_assay']] * n_cells
        #adata_dict['species_token'] = [self.token_dict['spt_species']] * n_cells
        #adata_dict['tissue_token'] = [self.token_dict['spt_tissue']] * n_cells

        #adata_dict['batch_value_token'] = [
        #    self.token_dict[f'spv_{batch_id_key}']] * n_cells
        #adata_dict['gene_panel_value_token'] = [self.token_dict[
        #    f'spv_gene_panel{len(adata.var_names)}']
        #    ] * n_cells
        #adata_dict['assay_value_token'] = [
        #    self.token_dict[f'spv_{adata.uns["assay"]}']] * n_cells
        #adata_dict['species_value_token'] = [
        #    self.token_dict[f'spv_{adata.uns["species"]}']] * n_cells
        #adata_dict['tissue_value_token'] = [
        #    self.token_dict[f'spv_{adata.uns["tissue"]}']] * n_cells

        # Store values with right embedding index for count tokenizer
        # Leave space for <pad>, (optional) zero count embedding, and
        # <cls> tokens
        if self.include_special_tokens:
            adata_dict.update(self._special_token_values(
                adata, n_cells, gene_panel_gene_ids=gene_panel_gene_ids))

        return adata_dict
            
    def _format_examples(self,
                         example: dict) -> dict:
        """
        Format examples.
        """
        # Get example-specific number of gene segments
        n_gene_segments = 1 # index cell segment
        if len(example['seg_tokens_neighborhood']) > 0:
            n_gene_segments += len(set(example['seg_tokens_neighborhood']))

        # Retrieve cell gene tokens and gene expression
        gene_tokens_cell, n_nonzero_cell_tokens = process_gene_tokens(
            example['gene_tokens_cell'],
            int(self.model_input_size / n_gene_segments),
            self.token_dict)
        del example['gene_tokens_cell']
        gene_expr_cell = process_gene_expr(
            example['gene_expr_cell'],
            int(self.model_input_size / n_gene_segments))
        del example['gene_expr_cell']

        # Retrieve neighborhood gene tokens and gene expression
        gene_tokens_neighborhood = np.array([])
        seg_tokens_neighborhood = np.array([])
        gene_expr_neighborhood = np.array([])
        n_nonzero_neighborhood_tokens = 0

        if n_gene_segments > 1:
            # Convert the neighborhood arrays to numpy ONCE and select each
            # segment with a boolean mask, instead of re-scanning the Python
            # lists three times per segment via zip(). Boolean indexing
            # preserves element order, so each per-segment slice is identical
            # to the previous list comprehensions. Seeding the concat lists
            # with the empty np.array([]) reproduces the original dtype
            # promotion exactly (byte-identical intermediates).
            neigh_genes = np.asarray(example['gene_tokens_neighborhood'])
            neigh_segs = np.asarray(example['seg_tokens_neighborhood'])
            neigh_expr = np.asarray(example['gene_expr_neighborhood'])
            seg_length = int(self.model_input_size / n_gene_segments)

            gene_token_parts = [gene_tokens_neighborhood]
            seg_token_parts = [seg_tokens_neighborhood]
            gene_expr_parts = [gene_expr_neighborhood]
            for segment in range(2, n_gene_segments + 1): # neigh segments
                mask = neigh_segs == segment

                gene_tokens_neighborhood_segment, \
                n_nonzero_neighborhood_segment_tokens = process_gene_tokens(
                    neigh_genes[mask], seg_length, self.token_dict)

                seg_tokens_neighborhood_segment, _ = process_gene_tokens(
                    neigh_segs[mask], seg_length, self.token_dict)

                gene_expr_neighborhood_segment = process_gene_expr(
                    neigh_expr[mask], seg_length)

                gene_token_parts.append(gene_tokens_neighborhood_segment)
                seg_token_parts.append(seg_tokens_neighborhood_segment)
                gene_expr_parts.append(gene_expr_neighborhood_segment)

                n_nonzero_neighborhood_tokens += n_nonzero_neighborhood_segment_tokens

            gene_tokens_neighborhood = np.hstack(gene_token_parts)
            seg_tokens_neighborhood = np.hstack(seg_token_parts)
            gene_expr_neighborhood = np.hstack(gene_expr_parts)

        del example['gene_tokens_neighborhood']
        del example['gene_expr_neighborhood']
        del example['seg_tokens_neighborhood']
        example['gene_tokens'] = np.concatenate(
            (gene_tokens_cell, gene_tokens_neighborhood)).astype(int)
        example['gene_expr'] = np.concatenate(
            (gene_expr_cell, gene_expr_neighborhood)).astype(float)
        #example['seg_tokens'] = np.concatenate(
        #    (np.array([1 if gene_token != 0 else 0
        #               for gene_token in gene_tokens_cell]),
        #     seg_tokens_neighborhood)).astype(int)

        # Retrieve attributes
        example['n_nonzero_tokens'] = (
            n_nonzero_cell_tokens + n_nonzero_neighborhood_tokens)

        # Add padding to make all sequences have length 'model_input_size'
        if len(example['gene_tokens']) < self.model_input_size:
            example['gene_tokens'] = np.append(
                example['gene_tokens'],
                np.zeros(self.model_input_size - len(example['gene_tokens']),
                         dtype=int))
            #example['seg_tokens'] = np.append(
            #    example['seg_tokens'],
            #    np.zeros(self.model_input_size - len(example['seg_tokens']),
            #             dtype=int))
            example['gene_expr'] = np.append(example['gene_expr'], np.zeros(
                (self.model_input_size - len(example['gene_expr']))))
        
        # Retrieve special tokens
        #example['cls_tokens'] = [
        #    self.token_dict[f'<cls_{i}>'] for i in range(
        #        example['cell_degrees'] + 1)] # include cell itself
        #example['cls_tokens'] += [0] * (
        #    self.max_cls_tokens - len(example['cls_tokens']))    

        #example['assay_token'] = [example['assay_token']]
        #example['species_token'] = [example['species_token']]
        #example['tissue_token'] = [example['tissue_token']]
        #example['gene_panel_token'] = [example['gene_panel_token']]
        #example['batch_token'] = [example['batch_token']]

        #example['assay_value_token'] = [example['assay_value_token']]
        #example['species_value_token'] = [example['species_value_token']]
        #example['tissue_value_token'] = [example['tissue_value_token']]
        #example['gene_panel_value_token'] = [example['gene_panel_value_token']]
        #example['batch_value_token'] = [example['batch_value_token']] 

        # Retrieve special token values
        if self.include_special_tokens:
            example['assay_value'] = [example['assay_value']]
            example['species_value'] = [example['species_value']]
            example['tissue_value'] = [example['tissue_value']]
            example['gene_panel_value'] = [example['gene_panel_value']]
            example['batch_value'] = [example['batch_value']]

        if self.storage_format == 'compact':
            self._compact_example(example, n_gene_segments)

        return example

    def _compact_example(self,
                         example: dict,
                         n_gene_segments: int):
        """
        Store a formatted (padded) example in the compact format (see
        `terra.datasets.compact`), in place.
        """
        (example['gene_tokens'], example['gene_expr'],
         example['segment_lengths']) = compact_row(
            example['gene_tokens'], example['gene_expr'],
            n_segments=n_gene_segments,
            model_input_size=self.model_input_size,
            tok_dtype=self.token_dtype)
        example['model_input_size'] = np.int32(self.model_input_size)
        example['n_nonzero_tokens'] = np.int32(example['n_nonzero_tokens'])
        for key in ('rel_x_coord', 'rel_y_coord'):
            example[key] = np.asarray(example[key], dtype=np.float32)
        if self.include_special_tokens:
            for name in SPECIAL_TOKEN_NAMES:
                example[f'{name}_value'] = np.asarray(
                    example[f'{name}_value'], dtype=np.int32)


class CellNeighborhoodTokenizer(CellBaseTokenizer):
    def __init__(self,
                 split_cell_neigh_equally: bool = True,
                 aggregate_own_neighbors: bool = False,
                 **base_tokenizer_kwargs,
                 ):
        """
        CellNeighborhoodTokenizer class.

        Parameters
        -----------
        split_cell_neigh_equally:
            Whether to split the model input size equally between the index
            cell and neighborhood cells, or to allocate more space for the
            neighborhood. The default changed from `False` to `True` in April
            2026; data tokenized before used `model_input_size / (n_neighs + 1)`
            index-cell tokens.
        aggregate_own_neighbors:
            If `True`, the neighborhood counts are the sum over each cell's
            own neighbors; default `False` keeps the previous reverse-kNN
            aggregation (see `construct_neighbor_graph`).
        **base_tokenizer_kwargs:
            Keyword arguments for the initialization of the
            CellBaseTokenizer.
        """
        super().__init__(**base_tokenizer_kwargs)
        if self.storage_format != 'padded':
            raise ValueError("storage_format 'compact' is only implemented "
                             "for the CellGraphTokenizer.")

        if split_cell_neigh_equally:
            self.seq_len_cell = int(self.model_input_size / 2)
        else:
            self.seq_len_cell = int(self.model_input_size / (self.n_neighs + 1))
        self.aggregate_own_neighbors = aggregate_own_neighbors

    def _tokenize_adata(self,
                        adata_file_path: Path | str | None = None,
                        adata: ad.AnnData | None = None,
                        gene_panel_gene_ids=None,
                        ) -> dict:
        """
        Tokenize cells from an `.h5ad` (anndata) file.

        Parameters
        ----------
        adata_file_path:
            Path to anndata file containing cells to be tokenized.
        adata:
            AnnData object to be tokenized.
        gene_panel_gene_ids:
            With a gene panel registry, the Ensembl ids the gene panel is
            matched on instead of `adata.var['ensembl_id']` (e.g. the genes
            of the data before inference drops genes in harmonization).

        Returns
        ----------
        adata_dict:
            Dictionary with tokenized data stored in keys:
            - gene_tokens_cell:
                Cell-wise vector of ranked cell gene tokens.
            - gene_expr_cell:
                Cell-wise vector of ranked cell gene expression.
            - gene_tokens_neighborhood:
                Cell-wise vector of ranked neighborhood gene tokens.
            - gene_expr_neighborhood:
                Cell-wise vector of ranked neighborhood gene expression.
            - assay_token:
                List containing assay token.
            - species_tokens:
                List containing species token.
            - tissue_token:
                List containing tissue token.
            - gene_panel_token:
                List containing gene panel token.
            - batch_token:
                List containing batch token.
            - cell_ids:
                List of cell IDs.
            - cell_total_counts:
                Cell and neighborhood read depth.
            - cell_n_probed_genes:
                Number of genes probed.
        """
        # Initialize dict to collect tokens and cell ids
        adata_dict = {}

        # Read batch
        if adata is None:
            if adata_file_path is not None:
                adata = ad.read_h5ad(adata_file_path)
            else:
                raise ValueError(
                    'Specify either `adata` or `adata_file_path`.')
        else:
            if adata_file_path is not None:
                raise ValueError(
                    'Specify either `adata` or `adata_file_path`, not both.')
            # The caller's AnnData is not modified
            adata = _working_copy(adata)

        # Sorted indices and no duplicate entries in a sparse adata.X (the
        # ranking paths read the values by storage position). adata is not
        # the caller's AnnData here, and its matrix is copied if changed.
        adata.X = _canonical_X(adata.X)

        logger.info('Filtering cells.')
        # Filter to remove poor quality cells
        adata = filter_cells(adata)
        adata = self._handle_stored_zeros(adata)

        logger.info('Computing spatial neighborhood graph and aggregating counts.')
        # Aggregate neighborhood cell gene expression
        adata = construct_neighbor_graph(
            adata,
            n_neighs=self.n_neighs,
            radius=self.radius,
            delaunay=self.delaunay,
            include_self_loop=True,
            compute_neighbor_counts=True,
            aggregate_own_neighbors=self.aggregate_own_neighbors)

        logger.info('Normalizing gene expression counts...')
        # Perform normalization of counts per cell for rank and count
        # tokenization
        if self.rank_cell_norm_method == 'read_depth':
            adata.layers['X_rank'] = normalize_by_read_depth(adata.X)
            adata.layers['X_neighborhood_rank'] = normalize_by_read_depth(
                adata.layers['X_neighborhood'])

        elif self.rank_cell_norm_method == 'gene_corrected_read_depth':
            adata.layers['X_rank'] = normalize_by_gene_corrected_read_depth(
                adata.X, **self.gcrd_kwargs)
            adata.layers['X_neighborhood_rank'] = normalize_by_gene_corrected_read_depth(
                adata.layers['X_neighborhood'], **self.gcrd_kwargs) 

        elif self.rank_cell_norm_method == 'cell_area':
            adata.layers['X_rank'] = normalize_by_cell_area(
                adata.X,
                cell_areas=adata.obs['cell_area'].values)
            adata.layers['X_neighborhood_rank'] = normalize_by_cell_area(
                adata.layers['X_neighborhood'],
                cell_areas=adata.obs['neighborhood_cell_area'].values)
        else:
            if self.rank_cell_norm_method is None:
                adata.layers['X_rank'] = adata.X
                adata.layers['X_neighborhood_rank'] = adata.layers['X_neighborhood']
            else:
                raise ValueError(
                    f"Invalid 'cell_norm_method' {self.rank_cell_norm_method}.")

        if self.count_cell_norm_method == 'read_depth':
            adata.layers['X_count'] = normalize_by_read_depth(adata.X)
            adata.layers['X_neighborhood_count'] = normalize_by_read_depth(
                adata.layers['X_neighborhood'])

        elif self.count_cell_norm_method == 'gene_corrected_read_depth':
            adata.layers['X_count'] = normalize_by_gene_corrected_read_depth(
                adata.X, **self.gcrd_kwargs)
            adata.layers['X_neighborhood_count'] = normalize_by_gene_corrected_read_depth(
                adata.layers['X_neighborhood'], **self.gcrd_kwargs) 

        elif self.count_cell_norm_method == 'cell_area':
            adata.layers['X_count'] = normalize_by_cell_area(
                adata.X,
                cell_areas=adata.obs['cell_area'].values)
            adata.layers['X_neighborhood_count'] = normalize_by_cell_area(
                adata.layers['X_neighborhood'],
                cell_areas=adata.obs['neighborhood_cell_area'].values)
        else:
            if self.count_cell_norm_method is None:
                adata.layers['X_count'] = adata.X
                adata.layers['X_neighborhood_count'] = adata.layers['X_neighborhood']
            else:
                raise ValueError(
                    f"Invalid 'cell_norm_method' {self.count_cell_norm_method}.")

        # Perform normalization of counts per gene for rank and count
        # tokenization
        if self.rank_gene_norm_method == 'mean':
            if self.rank_cell_norm_method is None:
                norm_factor = 'mean'
            elif self.rank_cell_norm_method == 'read_depth':
                norm_factor = 'read_depth_mean'
            elif self.rank_cell_norm_method == 'gene_corrected_read_depth':
                norm_factor = 'gene_corrected_read_depth_mean'
            elif self.rank_cell_norm_method == 'cell_area':
                norm_factor = 'cell_area_mean'
            adata.layers['X_rank'] = normalize_by_factor(
                adata.layers['X_rank'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=norm_factor)
            adata.layers['X_neighborhood_rank'] = normalize_by_factor(
                adata.layers['X_neighborhood_rank'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=f"{norm_factor}_neighborhood")
        elif self.rank_gene_norm_method == 'nonzero_mean':
            if self.rank_cell_norm_method is None:
                norm_factor = 'nonzero_mean'
            elif self.rank_cell_norm_method == 'read_depth':
                norm_factor = 'read_depth_nonzero_mean'
            elif self.rank_cell_norm_method == 'gene_corrected_read_depth':
                norm_factor = 'gene_corrected_read_depth_nonzero_mean'
            elif self.rank_cell_norm_method == 'cell_area':
                norm_factor = 'cell_area_nonzero_mean'
            adata.layers['X_rank'] = normalize_by_factor(
                adata.layers['X_rank'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=norm_factor)
            adata.layers['X_neighborhood_rank'] = normalize_by_factor(
                adata.layers['X_neighborhood_rank'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=f"{norm_factor}_neighborhood")
        elif self.rank_gene_norm_method == 'seurat_v3':
            adata.layers['X_rank'] = normalize_by_seurat(adata.layers['X_rank'], loess_span=self.seurat_loess_span)
            adata.layers['X_neighborhood_rank'] = normalize_by_seurat(
                adata.layers['X_neighborhood_rank'], loess_span=self.seurat_loess_span)
        else:
            if self.rank_gene_norm_method is None:
                pass
            else:
                raise ValueError(
                    f"Invalid 'gene_norm_method' {self.rank_gene_norm_method}.")

        if self.count_gene_norm_method == 'mean':
            if self.count_cell_norm_method is None:
                norm_factor = 'mean'
            elif self.count_cell_norm_method == 'read_depth':
                norm_factor = 'read_depth_mean'
            elif self.count_cell_norm_method == 'gene_corrected_read_depth':
                norm_factor = 'gene_corrected_read_depth_mean'
            elif self.count_cell_norm_method == 'cell_area':
                norm_factor = 'cell_area_mean'
            adata.layers['X_count'] = normalize_by_factor(
                adata.layers['X_count'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=norm_factor)
            adata.layers['X_neighborhood_count'] = normalize_by_factor(
                adata.layers['X_neighborhood_count'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=f"{norm_factor}_neighborhood")
        elif self.count_gene_norm_method == 'nonzero_mean':
            if self.count_cell_norm_method is None:
                norm_factor = 'nonzero_mean'
            elif self.count_cell_norm_method == 'read_depth':
                norm_factor = 'read_depth_nonzero_mean'
            elif self.count_cell_norm_method == 'gene_corrected_read_depth':
                norm_factor = 'gene_corrected_read_depth_nonzero_mean'
            elif self.count_cell_norm_method == 'cell_area':
                norm_factor = 'cell_area_nonzero_mean'
            adata.layers['X_count'] = normalize_by_factor(
                adata.layers['X_count'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=norm_factor)
            adata.layers['X_neighborhood_count'] = normalize_by_factor(
                adata.layers['X_neighborhood_count'],
                norm_factor_file_path=self.norm_factor_file_path,
                probed_genes=adata.var['ensembl_id'],
                norm_factor=f"{norm_factor}_neighborhood")
        elif self.count_gene_norm_method == 'seurat_v3':
            adata.layers['X_count'] = normalize_by_seurat(
                adata.layers['X_count'], loess_span=self.seurat_loess_span)
            adata.layers['X_neighborhood_count'] = normalize_by_seurat(
                adata.layers['X_neighborhood_count'], loess_span=self.seurat_loess_span)
        else:
            if self.count_gene_norm_method is None:
                pass
            else:
                raise ValueError(
                    f"Invalid 'gene_norm_method' {self.count_gene_norm_method}.")

        # Perform normalization of counts for rank and count tokenization
        if self.rank_count_norm_method == 'analytic_pearson_residuals':
            if (self.rank_cell_norm_method is not None) or (
                self.rank_gene_norm_method is not None):
                raise ValueError('Invalid combination of norm methods.')
            adata.layers['X_rank'] = normalize_by_analytic_pearson_residuals(
                adata.layers['X_rank'])
            adata.layers['X_neighborhood_rank'] = normalize_by_analytic_pearson_residuals(
                adata.layers['X_neighborhood_rank'])
        elif self.rank_count_norm_method == 'shifted_log':
            adata.layers['X_rank'] = normalize_by_shifted_log(
                adata.layers['X_rank'])
            adata.layers['X_neighborhood_rank'] = normalize_by_shifted_log(
                adata.layers['X_neighborhood_rank'])
        else:
            if self.rank_count_norm_method is None:
                pass
            else:
                raise ValueError(
                    f"Invalid 'counts_norm_method': {self.rank_count_norm_method}.")

        if self.count_count_norm_method == 'analytic_pearson_residuals':
            if (self.count_cell_norm_method is not None) or (
                self.count_gene_norm_method is not None):
                raise ValueError('Invalid combination of norm methods.')
            adata.layers['X_count'] = normalize_by_analytic_pearson_residuals(
                adata.layers['X_count'])
            adata.layers['X_neighborhood_count'] = normalize_by_analytic_pearson_residuals(
                adata.layers['X_neighborhood_count'])
        elif self.count_count_norm_method == 'shifted_log':
            adata.layers['X_count'] = normalize_by_shifted_log(
                adata.layers['X_count'])
            adata.layers['X_neighborhood_count'] = normalize_by_shifted_log(
                adata.layers['X_neighborhood_count'])
        else:
            if self.count_count_norm_method is None:
                pass
            else:
                raise ValueError(
                    f"Invalid 'counts_norm_method': {self.count_count_norm_method}.")

        # Initialize dict to collect tokens and cell IDs
        adata_dict = {}

        # Retrieve gene tokens for genes contained in dataset and vocab, i.e.
        # protein-coding and miRNA genes
        logger.info('Retrieving gene tokens.')
        coding_miRNA_idx = self._gene_columns(adata.var['ensembl_id'])
        coding_miRNA_ids = adata.var['ensembl_id'].iloc[coding_miRNA_idx]

        coding_miRNA_tokens_cell = np.array(
            [self.token_dict[gene_id] for gene_id in coding_miRNA_ids])
        coding_miRNA_tokens_neighborhood = np.array(
            [self.token_dict[gene_id] for gene_id in coding_miRNA_ids])
        # Values that order tied genes before the token id (`None` without
        # rank_tie_break_norm_factor); cell and neighborhood rank the same
        # genes
        coding_miRNA_tie_values = self._get_rank_tie_break_values(
            coding_miRNA_ids)

        def tie_values(gene_idx: np.ndarray) -> np.ndarray | None:
            return (None if coding_miRNA_tie_values is None
                    else coding_miRNA_tie_values[gene_idx])

        # Prepare gene tokens for cell and neighborhood for this file
        adata_dict['gene_tokens_cell'] = []
        adata_dict['gene_expr_cell'] = []
        adata_dict['gene_tokens_neighborhood'] = []
        adata_dict['gene_expr_neighborhood'] = []
            
        # Divide cells into chunks and loop through chunks
        if not self.rank_differs_from_count:  # sparse-optimized path
            logger.info('Ranking gene tokens based on normalized counts (sparse version).')
            for i in range(0, len(adata), self.chunk_size):
                if self.include_zero_expr_genes:
                    norm_counts_cell_rank = adata[
                        i : i + self.chunk_size, coding_miRNA_idx].layers[
                            'X_rank'].toarray()
                    norm_counts_neighborhood_rank = adata[
                        i : i + self.chunk_size, coding_miRNA_idx].layers[
                            'X_neighborhood_rank'].toarray()
                    norm_counts_cell_count = adata[
                        i : i + self.chunk_size, coding_miRNA_idx].layers[
                            'X_count'].toarray()
                    norm_counts_neighborhood_count = adata[
                        i : i + self.chunk_size, coding_miRNA_idx].layers[
                            'X_neighborhood_count'].toarray()

                    # Rank gene tokens and append across chunks
                    adata_dict['gene_tokens_cell'] += [
                        rank_gene_tokens(norm_counts_cell_rank[j],
                        coding_miRNA_tokens_cell,
                        stable=self.stable_rank_ties,
                        tie_break_values=coding_miRNA_tie_values)
                        for j in range(norm_counts_cell_rank.shape[0])]
                    adata_dict['gene_tokens_neighborhood'] += [
                        rank_gene_tokens(norm_counts_neighborhood_rank[j],
                        coding_miRNA_tokens_neighborhood,
                        stable=self.stable_rank_ties,
                        tie_break_values=coding_miRNA_tie_values)
                        for j in range(norm_counts_neighborhood_rank.shape[0])]

                    # Rank gene expression and append across chunks
                    adata_dict['gene_expr_cell'] += [
                        norm_counts_cell_count[j][
                            rank_gene_order(
                                norm_counts_cell_rank[j],
                                coding_miRNA_tokens_cell,
                                stable=self.stable_rank_ties,
                                tie_break_values=coding_miRNA_tie_values)]
                        for j in range(norm_counts_cell_count.shape[0])]
                    adata_dict['gene_expr_neighborhood'] += [
                        norm_counts_neighborhood_count[j][
                            rank_gene_order(
                                norm_counts_neighborhood_rank[j],
                                coding_miRNA_tokens_neighborhood,
                                stable=self.stable_rank_ties,
                                tie_break_values=coding_miRNA_tie_values)]
                        for j in range(norm_counts_neighborhood_count.shape[0])]

                else:
                    norm_counts_cell_rank = sp.csr_matrix(adata[
                        i : i + self.chunk_size, coding_miRNA_idx].layers[
                            'X_rank'])
                    norm_counts_neighborhood_rank = sp.csr_matrix(adata[
                        i : i + self.chunk_size, coding_miRNA_idx].layers[
                            'X_neighborhood_rank'])
                    norm_counts_cell_count = sp.csr_matrix(adata[
                        i : i + self.chunk_size, coding_miRNA_idx].layers[
                            'X_count'])
                    norm_counts_neighborhood_count = sp.csr_matrix(adata[
                        i : i + self.chunk_size, coding_miRNA_idx].layers[
                            'X_neighborhood_count'])

                    # Rank gene tokens and append across chunks
                    adata_dict['gene_tokens_cell'] += [
                        rank_gene_tokens(
                            norm_counts_cell_rank[j].data,
                            coding_miRNA_tokens_cell[
                                norm_counts_cell_rank[j].indices],
                            stable=self.stable_rank_ties,
                            tie_break_values=tie_values(
                                norm_counts_cell_rank[j].indices))
                        for j in range(norm_counts_cell_rank.shape[0])]
                    adata_dict['gene_tokens_neighborhood'] += [
                        rank_gene_tokens(
                            norm_counts_neighborhood_rank[j].data,
                            coding_miRNA_tokens_neighborhood[
                                norm_counts_neighborhood_rank[j].indices],
                            stable=self.stable_rank_ties,
                            tie_break_values=tie_values(
                                norm_counts_neighborhood_rank[j].indices))
                        for j in range(norm_counts_neighborhood_rank.shape[0])]

                    # Rank gene expression and append across chunks
                    adata_dict['gene_expr_cell'] += [
                        norm_counts_cell_count[j].data[
                            rank_gene_order(
                                norm_counts_cell_rank[j].data,
                                coding_miRNA_tokens_cell[
                                    norm_counts_cell_rank[j].indices],
                                stable=self.stable_rank_ties,
                                tie_break_values=tie_values(
                                    norm_counts_cell_rank[j].indices))]
                        for j in range(norm_counts_cell_rank.shape[0])]
                    adata_dict['gene_expr_neighborhood'] += [
                        norm_counts_neighborhood_count[j].data[
                            rank_gene_order(
                                norm_counts_neighborhood_rank[j].data,
                                coding_miRNA_tokens_neighborhood[
                                    norm_counts_neighborhood_rank[j].indices],
                                stable=self.stable_rank_ties,
                                tie_break_values=tie_values(
                                    norm_counts_neighborhood_rank[j].indices))]
                        for j in range(norm_counts_neighborhood_rank.shape[0])]

        else:  # dense path with lexsort tie-breaking
            logger.info('Ranking gene tokens based on normalized counts (dense version).')
            # Raw counts (adata.X, X_neighborhood are not normalized) to
            # identify expressed genes
            mask_by_counts = (self.zero_expr_from_raw_counts
                              and not self.include_zero_expr_genes)
            # Tie-breaks after rank and count (lexsort: last key first): with
            # stable_rank_ties the rank_tie_break_norm_factor value (if set),
            # then the token id, otherwise the gene order (lexsort is stable).
            # With rank_tie_break_norm_factor there is no count tie-break, as
            # on the sparse path.
            cell_tie_keys, neigh_tie_keys = (
                ((coding_miRNA_tokens_cell,), (coding_miRNA_tokens_neighborhood,))
                if self.stable_rank_ties else ((), ()))
            if coding_miRNA_tie_values is not None:
                cell_tie_keys += (coding_miRNA_tie_values,)
                neigh_tie_keys += (coding_miRNA_tie_values,)
            use_count_key = coding_miRNA_tie_values is None
            for i in range(0, len(adata), self.chunk_size):
                # --- Cell ---
                cell_rank_block = adata[
                    i : i + self.chunk_size, coding_miRNA_idx].layers['X_rank']
                cell_count_block = adata[
                    i : i + self.chunk_size, coding_miRNA_idx].layers['X_count']

                if sp.issparse(cell_rank_block):
                    cell_rank_block = cell_rank_block.toarray()
                else:
                    cell_rank_block = np.asarray(cell_rank_block)

                if sp.issparse(cell_count_block):
                    cell_count_block = cell_count_block.toarray()
                else:
                    cell_count_block = np.asarray(cell_count_block)

                # --- Neighborhood ---
                neigh_rank_block = adata[
                    i : i + self.chunk_size, coding_miRNA_idx].layers[
                        'X_neighborhood_rank']
                neigh_count_block = adata[
                    i : i + self.chunk_size, coding_miRNA_idx].layers[
                        'X_neighborhood_count']

                if sp.issparse(neigh_rank_block):
                    neigh_rank_block = neigh_rank_block.toarray()
                else:
                    neigh_rank_block = np.asarray(neigh_rank_block)

                if sp.issparse(neigh_count_block):
                    neigh_count_block = neigh_count_block.toarray()
                else:
                    neigh_count_block = np.asarray(neigh_count_block)

                if mask_by_counts:
                    adata_chunk = adata[i : i + self.chunk_size, coding_miRNA_idx]
                    cell_expressed_block, neigh_expressed_block = [
                        np.asarray(raw.toarray() if sp.issparse(raw) else raw) > 0
                        for raw in (adata_chunk.X,
                                    adata_chunk.layers['X_neighborhood'])]

                for j in range(cell_rank_block.shape[0]):
                    # --- Cell: lexsort with tie-breaking ---
                    cell_rank_row = cell_rank_block[j]
                    cell_count_row = cell_count_block[j]
                    cell_count_key = ((-cell_count_row,) if use_count_key
                                      else ())

                    if mask_by_counts:
                        # Expressed genes first, then rank, then count (if
                        # used)
                        cell_order = np.lexsort(
                            cell_tie_keys + cell_count_key
                            + (-cell_rank_row, ~cell_expressed_block[j]))
                    else:
                        cell_order = np.lexsort(
                            cell_tie_keys + cell_count_key
                            + (-cell_rank_row,))

                    sorted_cell_tokens = coding_miRNA_tokens_cell[
                        cell_order].copy()
                    sorted_cell_rank = cell_rank_row[cell_order]
                    sorted_cell_expr = cell_count_row[cell_order].astype(
                        np.float64, copy=True)

                    if not self.include_zero_expr_genes:
                        if mask_by_counts:
                            zero_mask = ~cell_expressed_block[j][cell_order]
                        else:
                            zero_mask = (sorted_cell_rank == 0)
                        sorted_cell_tokens[zero_mask] = 0
                        sorted_cell_expr[zero_mask] = 0.0

                    adata_dict['gene_tokens_cell'].append(
                        sorted_cell_tokens.tolist())
                    adata_dict['gene_expr_cell'].append(
                        sorted_cell_expr.tolist())

                    # --- Neighborhood: lexsort with tie-breaking ---
                    neigh_rank_row = neigh_rank_block[j]
                    neigh_count_row = neigh_count_block[j]
                    neigh_count_key = ((-neigh_count_row,) if use_count_key
                                       else ())

                    if mask_by_counts:
                        neigh_order = np.lexsort(
                            neigh_tie_keys + neigh_count_key
                            + (-neigh_rank_row, ~neigh_expressed_block[j]))
                    else:
                        neigh_order = np.lexsort(
                            neigh_tie_keys + neigh_count_key
                            + (-neigh_rank_row,))

                    sorted_neigh_tokens = coding_miRNA_tokens_neighborhood[
                        neigh_order].copy()
                    sorted_neigh_rank = neigh_rank_row[neigh_order]
                    sorted_neigh_expr = neigh_count_row[neigh_order].astype(
                        np.float64, copy=True)

                    if not self.include_zero_expr_genes:
                        if mask_by_counts:
                            zero_mask = ~neigh_expressed_block[j][neigh_order]
                        else:
                            zero_mask = (sorted_neigh_rank == 0)
                        sorted_neigh_tokens[zero_mask] = 0
                        sorted_neigh_expr[zero_mask] = 0.0

                    adata_dict['gene_tokens_neighborhood'].append(
                        sorted_neigh_tokens.tolist())
                    adata_dict['gene_expr_neighborhood'].append(
                        sorted_neigh_expr.tolist())

        # Add cell IDs for collecting metadata at inference time
        adata_dict['cell_id'] = adata.obs['cell_id'].values.tolist()
        
        n_cells = len(adata)

        # Add read depth and number of genes
        #adata_dict['cell_total_counts'] = [
        #    [total_counts, total_neighborhood_counts] for 
        #    total_counts, total_neighborhood_counts in zip(
        #        adata.X.sum(axis=1).A1.tolist(),
        #        adata.layers['X_neighborhood'].sum(axis=1).A1.tolist())]
        #adata_dict['cell_n_probed_genes'] = [adata.X.shape[1]] * n_cells

        #adata_dict['batch_token'] = [self.token_dict['spt_batch']] * n_cells
        #adata_dict['gene_panel_token'] = [
        #    self.token_dict['spt_gene_panel']] * n_cells
        #adata_dict['assay_token'] = [self.token_dict['spt_assay']] * n_cells
        #adata_dict['species_token'] = [self.token_dict['spt_species']] * n_cells
        #adata_dict['tissue_token'] = [self.token_dict['spt_tissue']] * n_cells

        #adata_dict['batch_value_token'] = [
        #    self.token_dict[f'spv_{batch_id_key}']] * n_cells
        #adata_dict['gene_panel_value_token'] = [self.token_dict[
        #    f'spv_gene_panel{len(adata.var_names)}']
        #    ] * n_cells
        #adata_dict['assay_value_token'] = [
        #    self.token_dict[f'spv_{adata.uns["assay"]}']] * n_cells
        #adata_dict['species_value_token'] = [
        #    self.token_dict[f'spv_{adata.uns["species"]}']] * n_cells
        #adata_dict['tissue_value_token'] = [
        #    self.token_dict[f'spv_{adata.uns["tissue"]}']] * n_cells

        # Store values with right embedding index for count tokenizer
        # Leave space for <pad>, <mask> and <cls> tokens
        if self.include_special_tokens:
            adata_dict.update(self._special_token_values(
                adata, n_cells, gene_panel_gene_ids=gene_panel_gene_ids))

        return adata_dict
            
    def _format_examples(self,
                         example: dict) -> dict:
        """
        Format examples.
        """
        # Retrieve gene tokens
        seq_len_cell = self.seq_len_cell  # model_input_size / (n_neighs + 1)
        seq_len_neighborhood = self.model_input_size - seq_len_cell

        gene_tokens_cell, n_nonzero_cell_tokens = process_gene_tokens(
            example['gene_tokens_cell'],
            seq_len_cell,
            self.token_dict)
        del example['gene_tokens_cell']
        gene_tokens_neighborhood, \
        n_nonzero_neighborhood_tokens = process_gene_tokens(
            example['gene_tokens_neighborhood'],
            seq_len_neighborhood,
            self.token_dict)
        del example['gene_tokens_neighborhood']
        example['gene_tokens'] = np.concatenate(
            (gene_tokens_cell.copy(), gene_tokens_neighborhood.copy())).astype(
                int)

        # Retrieve gene expression
        gene_expr_cell = process_gene_expr(
            example['gene_expr_cell'],
            seq_len_cell)
        del example['gene_expr_cell']
        gene_expr_neighborhood = process_gene_expr(
            example['gene_expr_neighborhood'],
            seq_len_neighborhood)
        del example['gene_expr_neighborhood']
        example['gene_expr'] = np.concatenate(
            (gene_expr_cell.copy(), gene_expr_neighborhood.copy())).astype(
                float)

        # Retrieve attributes
        example['n_nonzero_tokens'] = (
            n_nonzero_cell_tokens + n_nonzero_neighborhood_tokens)

        # Define segments (leave space for special token segments)
        #example['seg_tokens'] = np.concatenate(
        #    (np.array([1 if gene_token != 0 else 0 for 
        #               gene_token in gene_tokens_cell]),
        #     np.array([2 if gene_token != 0 else 0
        #               for gene_token in gene_tokens_neighborhood])
        #               )).astype(int)

        # Add padding to make all sequences have length 'model_input_size'
        if len(example['gene_tokens']) < self.model_input_size:
            example['gene_tokens'] = np.append(
                example['gene_tokens'],
                np.zeros(self.model_input_size - len(example['gene_tokens']),
                         dtype=int))
            example['gene_expr'] = np.append(
                example['gene_expr'],
                np.zeros(self.model_input_size - len(example['gene_expr'])))
        
        # Retrieve special tokens
        #example['cls_tokens'] = [self.token_dict['<cls_0>'],
        #                         self.token_dict['<cls_1>']]
        #example['assay_token'] = [example['assay_token']]
        #example['species_token'] = [example['species_token']]
        #example['tissue_token'] = [example['tissue_token']]
        #example['gene_panel_token'] = [example['gene_panel_token']]
        #example['batch_token'] = [example['batch_token']]

        #example['assay_value_token'] = [example['assay_value_token']]
        #example['species_value_token'] = [example['species_value_token']]
        #example['tissue_value_token'] = [example['tissue_value_token']]
        #example['gene_panel_value_token'] = [example['gene_panel_value_token']]
        #example['batch_value_token'] = [example['batch_value_token']]        

        # Retrieve special token values
        if self.include_special_tokens:
            example['assay_value'] = [example['assay_value']]
            example['species_value'] = [example['species_value']]
            example['tissue_value'] = [example['tissue_value']]
            example['gene_panel_value'] = [example['gene_panel_value']]
            example['batch_value'] = [example['batch_value']]

        return example