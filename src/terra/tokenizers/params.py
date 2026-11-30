"""
Tokenizer settings recorded next to a tokenized dataset.

A tokenized dataset carries no record of how it was tokenized, so a model
config could claim settings (e.g. `data.stable_rank_ties`) that its training
data were not tokenized with; inference reads the settings from the model
config and would then tokenize new data differently from the training data.
`CellTokenizer.tokenize_data` therefore writes the settings that determine the
tokens into the saved dataset folder, and `train` checks them against the
model config and records them in it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# File written into the saved `.dataset` folder
TOKENIZER_PARAMS_FILE = 'terra_tokenizer_params.json'

# Model-config 'data' keys that must equal the dataset's tokenization
NORM_METHOD_KEYS = (
    'rank_cell_norm_method',
    'rank_gene_norm_method',
    'rank_count_norm_method',
    'count_cell_norm_method',
    'count_gene_norm_method',
    'count_count_norm_method',
)
# Optional settings that inference reads from the model config when present
# (see terra.inference.tokenize); absent keys mean the tokenizer default
OPTIONAL_KEYS = (
    'stable_rank_ties',
    'rank_tie_break_norm_factor',
    'zero_expr_from_raw_counts',
    'gcrd_basis_target_read_depth',
    'gcrd_target_read_depth_per_gene',
    'seurat_loess_span',
    'eliminate_stored_zeros',
    'pad_empty_neighbors',
    'aggregate_own_neighbors',
)
TOKENIZER_TYPES = {
    'CellGraphTokenizer': 'cell_graph',
    'CellNeighborhoodTokenizer': 'cell_neigh',
}


def _sha256(file_path: Path | str | None) -> str | None:
    if file_path is None or not os.path.exists(file_path):
        return None
    with open(file_path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def tokenizer_params(tokenizer) -> dict:
    """Settings of `tokenizer` that determine the tokens it produces."""
    norm_methods = {key: getattr(tokenizer, key) for key in NORM_METHOD_KEYS}
    uses_pf_targets = 'pflog1ppf' in (tokenizer.rank_count_norm_method,
                                      tokenizer.count_count_norm_method)
    # The norm-factor file is read for the 'mean' / 'nonzero_mean' gene
    # normalizations and for the rank tie-break column
    uses_norm_factors = (
        tokenizer.rank_gene_norm_method in ('mean', 'nonzero_mean')
        or tokenizer.count_gene_norm_method in ('mean', 'nonzero_mean')
        or tokenizer.rank_tie_break_norm_factor is not None)
    optional = {
        'stable_rank_ties': tokenizer.stable_rank_ties,
        'rank_tie_break_norm_factor': tokenizer.rank_tie_break_norm_factor,
        'zero_expr_from_raw_counts': tokenizer.zero_expr_from_raw_counts,
        'gcrd_basis_target_read_depth':
            tokenizer.gcrd_kwargs['basis_target_read_depth'],
        'gcrd_target_read_depth_per_gene':
            tokenizer.gcrd_kwargs['target_read_depth_per_gene'],
        'seurat_loess_span': tokenizer.seurat_loess_span,
        'eliminate_stored_zeros': tokenizer.eliminate_stored_zeros,
    }
    for key in ('pad_empty_neighbors', 'aggregate_own_neighbors'):
        if hasattr(tokenizer, key):
            optional[key] = getattr(tokenizer, key)
    # Recorded only for the compact format, so the records of padded datasets
    # are unchanged (concatenate_datasets.py compares the records of the parts)
    storage_format = getattr(tokenizer, 'storage_format', 'padded')
    if storage_format != 'padded':
        optional['storage_format'] = storage_format
    # Recorded only when a gene panel registry set the stored gene_panel
    # values (the records of other datasets are unchanged); not an optional
    # key that train() copies into the model config, which must name the
    # registry file itself (data.gene_panel_registry_path)
    registry = getattr(tokenizer, 'gene_panel_registry', None)
    if (registry is not None and tokenizer.include_special_tokens
            and (tokenizer.special_tokens is None
                 or 'gene_panel' in tokenizer.special_tokens)):
        optional['gene_panel_registry_sha256'] = registry.sha256
    # Recorded only for a tokenization restricted to a gene list (e.g. a
    # model's training genes), so the records of other datasets are
    # unchanged; not checked by reconcile_tokenizer_params
    restrict_to_genes = getattr(tokenizer, 'restrict_to_genes', None)
    if restrict_to_genes is not None:
        from .training_genes import genes_sha256
        optional['restrict_to_genes_sha256'] = genes_sha256(restrict_to_genes)
        optional['restrict_to_genes_n'] = len(restrict_to_genes)
    try:
        from terra import __version__ as terra_version
    except ImportError:
        terra_version = None
    return {
        'tokenizer': type(tokenizer).__name__,
        'terra_version': terra_version,
        'model_input_size': tokenizer.model_input_size,
        'n_neighs': tokenizer.n_neighs,
        'include_zero_expr_genes': tokenizer.include_zero_expr_genes,
        'include_special_tokens': tokenizer.include_special_tokens,
        'special_tokens': tokenizer.special_tokens,
        **norm_methods,
        **optional,
        'pf_targets_file_path': (
            str(tokenizer.pf_targets_file_path) if uses_pf_targets
            and tokenizer.pf_targets_file_path is not None else None),
        'pf_targets_sha256': (
            _sha256(tokenizer.pf_targets_file_path) if uses_pf_targets
            else None),
        'uses_pf_targets': uses_pf_targets,
        'norm_factor_file_path': (
            str(tokenizer.norm_factor_file_path) if uses_norm_factors
            else None),
        'norm_factor_sha256': (
            _sha256(tokenizer.norm_factor_file_path) if uses_norm_factors
            else None),
        'uses_norm_factors': uses_norm_factors,
        'token_dictionary_sha256': _sha256(
            tokenizer.token_dictionary_file_path),
    }


def write_tokenizer_params(tokenizer, dataset_path: Path | str):
    """Write the settings of `tokenizer` into the saved dataset folder."""
    with open(Path(dataset_path) / TOKENIZER_PARAMS_FILE, 'w') as f:
        json.dump(tokenizer_params(tokenizer), f, indent=2, sort_keys=True)


def read_tokenizer_params(dataset_path: Path | str) -> dict | None:
    """The recorded tokenizer settings of a dataset, or None if absent."""
    file_path = Path(dataset_path) / TOKENIZER_PARAMS_FILE
    if not file_path.exists():
        return None
    with open(file_path) as f:
        return json.load(f)


def _layout_mismatches(data_config: dict, recorded: dict) -> list[str]:
    """
    Settings of a model config's `data` section that do not fit the layout of
    the cell-graph dataset with the record `recorded`.

    The dataset's rows hold `n_neighs + 1` segments of
    `int(model_input_size / (n_neighs + 1))` entries (the stride; the
    tokenizer's segment length). A model reads the first `seq_len_cell`
    entries of each of its first `n_segments` segments, with the stride given
    by `tokenized_seq_len_cell` (default `seq_len_cell`) and fewer segments
    only with `truncate_neighbors`; settings that do not fit raise an error
    in the cell dataset or, for some, misread the rows silently (e.g. a model
    with fewer segments reading every segment). Settings the config leaves
    out are not checked; records of other tokenizers, or without
    `n_neighs`, give no mismatch.
    """
    if (recorded.get('tokenizer') != 'CellGraphTokenizer'
            or recorded.get('n_neighs') is None
            or not recorded.get('model_input_size')):
        return []
    n_seg = int(recorded['n_neighs']) + 1
    stride = int(recorded['model_input_size'] / n_seg)
    seq_len_cell = data_config.get('seq_len_cell')
    tokenized_seq_len_cell = data_config.get('tokenized_seq_len_cell')
    n_segments = data_config.get('n_segments')
    seq_len_neighborhood = data_config.get('seq_len_neighborhood')
    mismatches = []
    read_stride = tokenized_seq_len_cell or seq_len_cell
    if read_stride is not None and int(read_stride) != stride:
        mismatches.append(
            f"tokenized_seq_len_cell: config {tokenized_seq_len_cell!r} "
            f"(seq_len_cell {seq_len_cell!r}), dataset segments of {stride} "
            f"entries; set data.tokenized_seq_len_cell: {stride}")
    if seq_len_cell is not None and int(seq_len_cell) > stride:
        mismatches.append(
            f"seq_len_cell: config {seq_len_cell!r}, more than the {stride} "
            "entries per segment of the dataset")
    if n_segments is not None:
        if int(n_segments) > n_seg:
            mismatches.append(
                f"n_segments: config {n_segments!r}, more than the dataset's "
                f"{n_seg} segments")
        elif (int(n_segments) < n_seg
              and not data_config.get('truncate_neighbors', False)):
            mismatches.append(
                f"n_segments: config {n_segments!r}, fewer than the dataset's "
                f"{n_seg} segments; set data.truncate_neighbors: true")
    if (None not in (n_segments, seq_len_cell, seq_len_neighborhood)
            and int(seq_len_neighborhood)
            != (int(n_segments) - 1) * int(seq_len_cell)):
        mismatches.append(
            f"seq_len_neighborhood: config {seq_len_neighborhood!r}, expected "
            f"(n_segments - 1) * seq_len_cell = "
            f"{(int(n_segments) - 1) * int(seq_len_cell)}")
    return mismatches


def _inference_layout_warning(data_config: dict,
                              recorded: dict) -> str | None:
    """
    Warning for a model config whose `n_neighs` / `model_input_size` differ
    from those of its cell-graph dataset (`None` if they agree, or if the
    config or record leaves them out).

    Training does not read them, but inference tokenizes new data with them.
    For a model that reads fewer neighbours (or genes) than its dataset holds,
    new data are then not read like the training rows: a fresh k-NN graph
    differs from the first k neighbours of the dataset's larger graph when
    neighbour distances tie (duplicate coordinates, grids). With the dataset's
    values, inference reads new data with `truncate_neighbors` /
    `tokenized_seq_len_cell` as training reads the dataset
    (`terra.inference.embed._truncation_settings`).
    """
    if (recorded.get('tokenizer') != 'CellGraphTokenizer'
            or recorded.get('n_neighs') is None
            or not recorded.get('model_input_size')
            or data_config.get('n_neighs') is None
            or not data_config.get('model_input_size')):
        return None
    dataset_layout = (int(recorded['n_neighs']),
                      int(recorded['model_input_size']))
    config_layout = (int(data_config['n_neighs']),
                     int(data_config['model_input_size']))
    if config_layout == dataset_layout:
        return None
    return (
        f"data.n_neighs / data.model_input_size are {config_layout[0]} / "
        f"{config_layout[1]}, the dataset's {dataset_layout[0]} / "
        f"{dataset_layout[1]}. Training does not read them, but inference "
        "tokenizes new data with them, so new data are not read like the "
        f"training rows (a fresh {config_layout[0]}-NN graph differs from "
        f"the first {config_layout[0]} neighbours of a "
        f"{dataset_layout[0]}-NN graph when neighbour distances tie). Set "
        f"data.n_neighs: {dataset_layout[0]} and data.model_input_size: "
        f"{dataset_layout[1]}: inference then reads new data with "
        "truncate_neighbors / tokenized_seq_len_cell as training reads the "
        "dataset.")


def reconcile_tokenizer_params(data_config: dict):
    """
    Check a model config's `data` section against the tokenizer settings
    recorded with its tokenized dataset, and record them in it.

    Raises a ValueError when the config states a setting the dataset was not
    tokenized with, or when it would make inference use other normalization
    files than the tokenization did, and, for cell-graph datasets, when the
    layout the model reads does not fit the dataset's (see
    `_layout_mismatches`). Warns when the config's `n_neighs` /
    `model_input_size`, with which inference tokenizes new data, differ from
    the dataset's (see `_inference_layout_warning`). Optional settings the
    config leaves out are added to `data_config`, so that the saved model
    config makes inference tokenize new data as the training data were
    tokenized. Datasets without a record (tokenized before it was written)
    are accepted with a warning.

    Parameters
    ----------
    data_config:
        The model config's `data` section (modified in place). Its
        `norm_factor_file_path` and `pf_targets_file_path` must already be
        resolved.
    """
    dataset_path = data_config.get('tokenized_data_folder_path')
    if dataset_path is None:
        # Dataset passed in directly (e.g. tests): nothing to check against
        return
    recorded = read_tokenizer_params(dataset_path)
    if recorded is None:
        logger.warning(
            f"The dataset '{dataset_path}' has no record of its tokenizer "
            f"settings ({TOKENIZER_PARAMS_FILE}), so they cannot be checked "
            "against the model config: make sure the config's data keys "
            "(normalization methods, stable_rank_ties, pad_empty_neighbors, "
            "...) state how it was tokenized, as inference tokenizes new "
            "data with them.")
        return

    mismatches = []
    tokenizer_type = TOKENIZER_TYPES.get(recorded['tokenizer'])
    if (tokenizer_type is not None
            and data_config.get('tokenizer_type') != tokenizer_type):
        mismatches.append(
            f"tokenizer_type: config {data_config.get('tokenizer_type')!r}, "
            f"dataset {tokenizer_type!r}")
    for key in NORM_METHOD_KEYS:
        if data_config.get(key) != recorded[key]:
            mismatches.append(
                f"{key}: config {data_config.get(key)!r}, "
                f"dataset {recorded[key]!r}")
    for key in OPTIONAL_KEYS:
        if key not in recorded:
            continue
        if key in data_config and data_config[key] != recorded[key]:
            mismatches.append(
                f"{key}: config {data_config[key]!r}, "
                f"dataset {recorded[key]!r}")
    # Gene panel values stored with a registry are read with that registry;
    # a dataset tokenized without one (legacy values) is read with the
    # configured registry, which remaps them (GenePanelLookup)
    recorded_registry = recorded.get('gene_panel_registry_sha256')
    config_registry = data_config.get('gene_panel_registry_sha256')
    if recorded_registry is not None and recorded_registry != config_registry:
        mismatches.append(
            "gene_panel_registry: the dataset was tokenized with gene panel "
            f"registry {recorded_registry[:12]}, the config gives "
            f"{config_registry[:12] if config_registry else 'none'}; set "
            "data.gene_panel_registry_path to that registry")
    for kind, used_key in (('pf_targets', 'uses_pf_targets'),
                           ('norm_factor', 'uses_norm_factors')):
        if not recorded[used_key]:
            continue
        config_path = data_config.get(f'{kind}_file_path')
        recorded_sha = recorded[f'{kind}_sha256']
        config_sha = _sha256(config_path)
        if recorded_sha is None and config_path is not None:
            mismatches.append(
                f"{kind}_file_path: the dataset was tokenized without this "
                f"file, but the config gives '{config_path}'")
        elif recorded_sha is not None and config_sha != recorded_sha:
            mismatches.append(
                f"{kind}_file_path: config '{config_path}' "
                f"({'missing' if config_sha is None else 'other contents'}), "
                f"dataset tokenized with '{recorded[f'{kind}_file_path']}'")
    if mismatches:
        raise ValueError(
            f"The model config does not match how '{dataset_path}' was "
            "tokenized (inference tokenizes new data with the config's "
            "settings):\n  " + "\n  ".join(mismatches))
    layout_mismatches = _layout_mismatches(data_config, recorded)
    if layout_mismatches:
        raise ValueError(
            f"The layout the model reads does not fit the dataset "
            f"'{dataset_path}' ({recorded['n_neighs']} neighbours per cell, "
            f"rows of {recorded['model_input_size']} entries):\n  "
            + "\n  ".join(layout_mismatches))
    layout_warning = _inference_layout_warning(data_config, recorded)
    if layout_warning:
        logger.warning(layout_warning)

    added = [key for key in OPTIONAL_KEYS
             if key in recorded and key not in data_config]
    for key in added:
        data_config[key] = recorded[key]
    if added:
        logger.info(
            "Recorded the dataset's tokenizer settings in the model config: "
            + ", ".join(f"{key}={recorded[key]!r}" for key in added) + ".")
