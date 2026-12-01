import copy
import logging
import os
import pickle
import time
import warnings
import yaml
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from datasets import concatenate_datasets, Dataset
from functools import partial
from tqdm import tqdm
from pyensembl import EnsemblRelease
from scipy.sparse import issparse

from terra.utils.helper import (init_model_from_config, load_checkpoint,
                       log_inference_time, resolve_special_token_padding,
                       sync_cuda)
from terra.datasets.cell_datasets import CellBaseDataset, init_cell_dataset
from terra.datasets.compact import padded_row_length
from terra.datasets.gene_filter import scan_dataset
from terra.datasets.special_values import check_model_special_values
from terra.datasets.dataloaders import init_dataloader_and_sampler
from terra.masks.block_masking  import BlockMaskCollator
from terra.masks.cell_masking import CellMaskCollator
from terra.models.multimask import EncoderMultiMaskWrapper
from terra.tokenizers import cell_tokenizers
from terra.tokenizers.gene_panels import (gene_panel_record, gene_panel_used,
                                          model_lookup,
                                          resolve_model_registry,
                                          vocabulary_gene_ids)
from terra.tokenizers.training_genes import (UNS_KEY, GeneExclusionReport,
                                             TrainingGenes,
                                             check_training_genes,
                                             model_has_training_genes,
                                             resolve_training_genes)
from terra.utils.embedding import (create_binary_selection_mask,
                                       compute_mean_unmasked_emb,
                                       compute_softmax_weighted_mean_emb,
                                       compute_unmasked_rank_based_weights,
                                       collect_adata_from_folder,
                                       retrieve_gene_emb,
                                       compute_count_mean_cosine_sim,
                                       compute_sum_and_nonzero_count,
                                       batch_rowwise_distances)
from terra.utils.logging import CSVLogger
from .harmonize import harmonize_adata
from .tokenize import special_tokens_to_read, tokenize_adata
from typing import Dict, List


_GLOBAL_SEED = 0
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True


logger = logging.getLogger(__name__)

# Keys of `adata.uns` from which the tokenizer reads the special token values
# (include_special_tokens=True)
SPECIAL_TOKEN_UNS_KEYS = ('dataset_id', 'batch', 'assay', 'species', 'tissue')


def _check_special_token_metadata(adata: ad.AnnData,
                                  token_dict: dict,
                                  special_tokens: list[str] | None = None,
                                  ) -> None:
    """
    Check that `adata` has the special token values the tokenizer reads.

    With ``include_special_tokens=True`` the tokenizer reads the batch from
    ``adata.uns['dataset_id']`` and ``adata.uns['batch']`` (token
    ``spv_<dataset_id>_<batch>``) and the assay, species and tissue from
    ``adata.uns`` (tokens ``spv_<value>``), for the model's special tokens.
    Their tokens exist only for values seen in training: there is no
    metatoken for a batch the model was not trained on.

    Parameters
    -----------
    adata:
        AnnData object to be tokenized with its special tokens.
    token_dict:
        Token dictionary of the model.
    special_tokens:
        The model's special tokens (``meta.special_tokens``); only their
        values are checked. `None` checks all of them.

    Raises
    -----------
    ValueError:
        If a key is missing from ``adata.uns`` or a value has no token.
    """
    uns_keys = {'batch': ('dataset_id', 'batch'), 'assay': ('assay',),
                'species': ('species',), 'tissue': ('tissue',)}
    if special_tokens is not None:
        uns_keys = {name: keys for name, keys in uns_keys.items()
                    if name in special_tokens}
    required = [key for key in SPECIAL_TOKEN_UNS_KEYS
                if any(key in keys for keys in uns_keys.values())]
    missing = [key for key in required if key not in adata.uns]
    if missing:
        raise ValueError(
            "keep_special_tokens=True reads the special token values from "
            "adata.uns, which has no "
            f"{', '.join(repr(key) for key in missing)} (required: "
            f"{', '.join(repr(key) for key in required)}; the "
            "batch token is spv_<dataset_id>_<batch>). Set them to the values "
            "of the training data, or use keep_special_tokens=False.")
    tokens = {
        'batch': lambda: f"spv_{adata.uns['dataset_id']}_{adata.uns['batch']}",
        'assay': lambda: f"spv_{adata.uns['assay']}",
        'species': lambda: f"spv_{adata.uns['species']}",
        'tissue': lambda: f"spv_{adata.uns['tissue']}"}
    tokens = {name: token() for name, token in tokens.items()
              if name in uns_keys}
    unknown = [f'{name} ({token})' for name, token in tokens.items()
               if token not in token_dict]
    if unknown:
        raise ValueError(
            "keep_special_tokens=True needs special token values the model "
            "was trained with, but its token dictionary has no "
            f"{', '.join(unknown)}. Data from a batch the model was not "
            "trained on has no metatoken: use keep_special_tokens=False "
            "(special tokens padded).")


def _check_special_token_columns(dataset: Dataset,
                                 special_tokens: list[str],
                                 ) -> None:
    """
    Check that a tokenized dataset holds the values of the special tokens
    (columns ``<special token>_value``), which are kept at inference.

    Raises
    -----------
    ValueError:
        If a column is missing.
    """
    missing = [f'{token}_value' for token in special_tokens
               if f'{token}_value' not in dataset.column_names]
    if missing:
        raise ValueError(
            "keep_special_tokens=True needs the special token values, but "
            f"the dataset has no column {', '.join(missing)}. Tokenize the "
            "data with include_special_tokens=True (as "
            "harmonize_tokenize_embed_pipeline(keep_special_tokens=True) "
            "does), or use keep_special_tokens=False.")


def _first_row_value(dataset: Dataset, column: str) -> int:
    """The value of a metatoken column in the first row (0 without it)."""
    if column not in dataset.column_names or len(dataset) == 0:
        return 0
    return int(np.asarray(dataset[0][column]).reshape(-1)[0])


def _excluded_gene_tokens(agg_excluded_genes: list[str] | None,
                          token_dict: dict) -> list[int] | None:
    """
    Map the Ensembl IDs in ``agg_excluded_genes`` to token ids, with a clear
    error for genes that are not in the model's vocabulary.
    """
    if not agg_excluded_genes:
        return None
    unknown = [gene for gene in agg_excluded_genes if gene not in token_dict]
    if unknown:
        raise ValueError(
            'agg_excluded_genes must be Ensembl IDs of genes in the model '
            f"vocabulary; not in the token dictionary: {unknown[:10]}"
            f"{' ...' if len(unknown) > 10 else ''}")
    return [token_dict[gene] for gene in agg_excluded_genes]


# Names of the gene mapping in a model bundle: current name first, then the
# name in bundles published before June 2026 (e.g. the Hugging Face 'v1.0'
# revisions of TERRA-96M and TERRA-112M)
BUNDLE_GENE_MAPPING_FILE_NAMES = ('ensembl_dictionary.pkl', 'ensembl_dic.pkl')


def _bundle_gene_mapping_path(model_folder_path: str | Path) -> str | None:
    """
    Path of the gene-name-to-Ensembl-ID mapping of a model bundle, under its
    current or its earlier file name; `None` if the bundle has none.
    """
    for name in BUNDLE_GENE_MAPPING_FILE_NAMES:
        path = Path(model_folder_path) / name
        if path.is_file():
            return str(path)
    return None


@contextmanager
def _unique_obs_names(adata: ad.AnnData):
    """
    Context in which the cell names of `adata` are unique.

    Duplicated names are made unique as by ``obs_names_make_unique`` and
    restored on exit, so that the caller's AnnData is not modified (a view is
    copied instead, since renaming its cells would make it an actual AnnData
    in place).

    Parameters
    -----------
    adata:
        AnnData object of the caller.

    Yields
    -----------
    adata:
        `adata` (or a copy of a view) with unique cell names.
    """
    if adata.obs_names.is_unique:
        yield adata
    elif adata.is_view:
        adata = adata.copy()
        adata.obs_names_make_unique()
        yield adata
    else:
        obs_names = adata.obs_names
        adata.obs_names_make_unique()
        try:
            yield adata
        finally:
            adata.obs_names = obs_names


def _encoder_backbone(encoder: torch.nn.Module) -> torch.nn.Module:
    """
    Return the gene transformer of an encoder, which ``init_model`` wraps in
    an ``EncoderMultiMaskWrapper`` for `api_version` v3 and v4 (the
    training default).
    """
    if isinstance(encoder, EncoderMultiMaskWrapper):
        return encoder.backbone
    return encoder


def _set_cell_only_seq_len(encoder: torch.nn.Module,
                           model_config: dict,
                           ) -> None:
    """
    Set the number of index-cell tokens of the encoder's cell-only context
    (cell embeddings) to the configured `seq_len_cell`.

    The encoder derives ``(seq_len - n_special_tokens) // n_segments``, which
    is the index-cell length of the cell graph layout only (e.g. 11 instead
    of 64 for a 64/64 cell-neighborhood model with 11 segments).

    Parameters
    -----------
    encoder:
        Trained (target) encoder, wrapped or not.
    model_config:
        Model config (``model_config.yaml`` / ``params.yaml``).
    """
    _encoder_backbone(encoder).cell_only_seq_len = (
        model_config['data']['seq_len_cell'])


def _truncation_settings(dataset: Dataset,
                         data_config: dict,
                         ) -> tuple[bool, int | None]:
    """
    Neighbor and gene truncation settings of the cell dataset for `dataset`.

    `truncate_neighbors` and `tokenized_seq_len_cell` describe the layout of
    the pretraining dataset (e.g. 256 genes per cell, read as the top
    `seq_len_cell`). Data tokenized for the model with ``tokenize_adata`` is
    `model_input_size` long with `model_input_size // (n_neighs + 1)` genes
    per cell instead, so it is read with that stride.

    Parameters
    -----------
    dataset:
        Tokenized Hugging Face dataset.
    data_config:
        The `data` section of the model config.

    Returns
    -----------
    truncate_neighbors:
        Value for the cell dataset.
    tokenized_seq_len_cell:
        Value for the cell dataset.
    """
    truncate_neighbors = data_config.get('truncate_neighbors', False)
    tokenized_seq_len_cell = data_config.get('tokenized_seq_len_cell', None)
    model_input_size = data_config.get('model_input_size')
    n_neighs = data_config.get('n_neighs')
    if (tokenized_seq_len_cell is not None
            and data_config['tokenizer_type'] == 'cell_graph'
            and model_input_size and n_neighs and len(dataset) > 0
            and padded_row_length(dataset[0]) == model_input_size):
        tokenized_seq_len_cell = model_input_size // (n_neighs + 1)
    return truncate_neighbors, tokenized_seq_len_cell


def _restrict_special_attention(model_config: dict,
                                pad_special_tokens: bool,
                                ) -> bool:
    """
    Whether the special tokens attend only to themselves at inference.

    The option is read from the `mask` section of the config, as in training.
    It only applies if the special tokens are kept: a padded special token
    has no key left to attend to (NaN outputs without flash attention), and
    the gene tokens never attend to padded special tokens.

    Parameters
    -----------
    model_config:
        Model config (``model_config.yaml`` / ``params.yaml``).
    pad_special_tokens:
        `True` if the special tokens are padded.

    Returns
    -----------
    restrict_special_attention:
        Value for the mask collator.
    """
    restrict = (model_config.get('mask') or {}).get(
        'restrict_special_attention', False)
    return bool(restrict) and not pad_special_tokens


def _training_gene_filter(dataset: Dataset,
                          model_folder_path: str | Path | None,
                          model_config: dict,
                          token_dict: dict,
                          training_genes='auto',
                          full_list: str = 'the INFO log of terra',
                          ) -> tuple[np.ndarray | None, GeneExclusionReport]:
    """
    The genes a model is not given in a tokenized dataset (dataset stage of
    `terra.tokenizers.training_genes`).

    Resolves the training-gene list; with a list, scans the rows the cell
    dataset reads (`terra.datasets.gene_filter.scan_dataset`, with the
    layout of `_truncation_settings`) and warns about the dataset's genes
    that are left out.

    Parameters
    -----------
    dataset:
        Tokenized Hugging Face dataset.
    model_folder_path:
        The model (or run) folder.
    model_config:
        Its model config.
    token_dict:
        Its token dictionary.
    training_genes:
        'auto', a path, a `TrainingGenes` or `None` (see
        `resolve_training_genes`).
    full_list:
        Where the warning says the full list is.

    Returns
    -----------
    drop_gene_tokens:
        The lookup table for the cell dataset (`None`: no list).
    report:
        The `GeneExclusionReport` (not applied without a list).
    """
    restriction, reason = resolve_training_genes(
        training_genes, model_folder_path, model_config)
    if restriction is None:
        logger.info(f'Training genes: {reason}.')
        return None, GeneExclusionReport.not_applied(reason, stage='dataset')
    # A list without a gene of the model (e.g. a file of another format)
    # would leave out every gene
    check_training_genes(restriction, vocabulary_gene_ids(token_dict))
    lut = restriction.untrained_token_lut(token_dict)
    data = model_config['data']
    seq_len_cell = int(data['seq_len_cell'])
    if data['tokenizer_type'] == 'cell_neigh':
        seq_len_neighborhood = int(data['seq_len_neighborhood'])
        scan = scan_dataset(
            dataset, lut, seq_len_cell=seq_len_cell,
            window=[0, seq_len_cell, seq_len_cell + seq_len_neighborhood],
            read_lengths=[seq_len_cell, seq_len_neighborhood])
    else:
        truncate_neighbors, tokenized_seq_len_cell = _truncation_settings(
            dataset, data)
        scan = scan_dataset(
            dataset, lut, seq_len_cell=seq_len_cell,
            window=tokenized_seq_len_cell or seq_len_cell,
            n_read_segments=(int(data['n_segments']) if truncate_neighbors
                             else None))
    report = GeneExclusionReport.from_scan(scan, restriction, token_dict)
    report.check_genes_left()
    report.warn(full_list, stacklevel=4)
    return lut, report


def _skip_untrained_genes(gene_ids: list,
                          restriction: TrainingGenes | None,
                          what: str) -> list:
    """
    The requested genes (Ensembl ids) in the training-gene list; the others
    get no gene embedding (their tokens are left out of the input), with a
    warning.
    """
    if restriction is None:
        return list(gene_ids)
    removed = [gene for gene in gene_ids if gene not in restriction.genes]
    if removed:
        warnings.warn(
            f'{len(removed)} requested {what} genes were not present in the '
            "model's training data and get no embedding: "
            f"{', '.join(map(str, removed[:10]))}"
            f"{' ...' if len(removed) > 10 else ''}.", UserWarning,
            stacklevel=3)
    return [gene for gene in gene_ids if gene in restriction.genes]


def _skip_untrained_tokens(gene_ids: list,
                           drop_gene_tokens: np.ndarray | None,
                           token_dict: dict,
                           what: str) -> list:
    """
    The requested genes (token ids) the model is given (not in
    `drop_gene_tokens`); the others get no gene embedding, with a warning.
    """
    if drop_gene_tokens is None:
        return gene_ids
    untrained = [g for g in gene_ids
                 if 0 <= int(g) < len(drop_gene_tokens)
                 and drop_gene_tokens[int(g)]]
    if not untrained:
        return gene_ids
    id_to_ensembl = {v: k for k, v in token_dict.items()}
    warnings.warn(
        f'{len(untrained)} requested {what} genes were not present in the '
        "model's training data and get no embedding: "
        + ', '.join(str(id_to_ensembl.get(int(g), g)) for g in untrained[:10])
        + (' ...' if len(untrained) > 10 else '') + '.', UserWarning,
        stacklevel=3)
    untrained = set(int(g) for g in untrained)
    return [g for g in gene_ids if int(g) not in untrained]


def _model_training_genes(model_folder_path: str | Path,
                          training_genes) -> TrainingGenes | None:
    """`resolve_training_genes` for a model folder (`None`: no list)."""
    if training_genes is None or isinstance(training_genes, TrainingGenes):
        return training_genes
    with open(Path(model_folder_path) / 'model_config.yaml', 'r') as file:
        model_config = yaml.safe_load(file)
    restriction, reason = resolve_training_genes(
        training_genes, model_folder_path, model_config)
    if restriction is None:
        logger.info(f'Training genes: {reason}.')
    return restriction


def _init_inference_loader(dataset: Dataset,
                           model_config: dict,
                           vocab_size: int,
                           pad_special_tokens: bool,
                           batch_size: int,
                           pin_memory: bool,
                           num_workers: int,
                           gene_panel_lookup=None,
                           token_dict: dict | None = None,
                           drop_gene_tokens: np.ndarray | None = None,
                           ) -> torch.utils.data.DataLoader:
    """
    Initialize the dataloader of the inference entry points.

    The cell dataset and the mask collator are set up from the model config,
    so that every entry point (embeddings, gene embeddings, token distances)
    feeds the model the same input.

    Parameters
    -----------
    dataset:
        Tokenized Hugging Face dataset.
    model_config:
        Model config (``model_config.yaml`` of the model folder).
    vocab_size:
        Size of the model's token dictionary.
    pad_special_tokens:
        If `True`, pad the special tokens (metatokens), as returned by
        ``resolve_special_token_padding``.
    batch_size:
        Dataloader param.
    pin_memory:
        Dataloader param.
    num_workers:
        Number of workers used.
    gene_panel_lookup:
        The model's gene panel lookup (`gene_panels.model_lookup`), with
        which the cell dataset reads the gene_panel values; `None` reads the
        stored values.
    token_dict:
        The model's token dictionary: with kept special tokens, their values
        are checked against the model's special value table.
    drop_gene_tokens:
        Genes left out of the input (`_training_gene_filter`); `None` keeps
        every gene.

    Returns
    -----------
    loader:
        Torch dataloader yielding collated batches and attention masks.
    """
    meta = model_config['meta']
    data = model_config['data']
    if not pad_special_tokens:
        _check_special_token_columns(dataset, meta['special_tokens'])
        if token_dict is not None:
            check_model_special_values(model_config, token_dict, dataset,
                                       gene_panel_lookup)
    truncate_neighbors, tokenized_seq_len_cell = _truncation_settings(
        dataset, data)

    # Create mask collator
    mask_collator = BlockMaskCollator(
        n_targets=model_config['mask']['n_targets'],
        n_contexts=model_config['mask']['n_contexts'],
        n_segments=data['n_segments'],
        seq_len_cell=data['seq_len_cell'],
        seq_len_neighborhood=data['seq_len_neighborhood'],
        n_special_tokens=len(meta['special_tokens']),
        per_block_mask_ratio=model_config['mask']['per_block_mask_ratio'],
        sample_segments=False,
        sample_gene_masks=False,
        restrict_special_attention=_restrict_special_attention(
            model_config, pad_special_tokens),
        special_token_pad_ratio=1.0 if pad_special_tokens else 0.0)

    # Create torch dataset (the special token segments follow the model's
    # `nz_spc`, which defaults to False as in training)
    cell_dataset = init_cell_dataset(
        dataset=dataset,
        vocab_size=vocab_size,
        seq_len_cell=data['seq_len_cell'],
        seq_len_neighborhood=data['seq_len_neighborhood'],
        tokenizer_type=data['tokenizer_type'],
        gt_type=meta['gt_type'],
        cell_pos_enc=meta['cell_pos_enc'],
        special_tokens=meta['special_tokens'],
        sampling_strategy=None,
        n_nonzero_tokens_list=[],
        include_cell_id=True,
        sep_gene_tokens_neb=data['sep_gene_tokens_neb'],
        nz_spc=data.get('nz_spc', False),
        pad_special_tokens=pad_special_tokens,
        truncate_neighbors=truncate_neighbors,
        tokenized_seq_len_cell=tokenized_seq_len_cell,
        gene_panel_lookup=gene_panel_lookup,
        drop_gene_tokens=drop_gene_tokens)

    # Initialize dataloader
    loader, _ = init_dataloader_and_sampler(
        cell_dataset=cell_dataset,
        batch_size=batch_size,
        distributed=False,
        world_size=1,
        rank=0,
        collate_fn=mask_collator,
        pin_memory=pin_memory,
        num_workers=num_workers,
        drop_last=False,
        persistent_workers=False,
        mega_batch_mult_max=data.get('mega_batch_mult_max', 1000))
    return loader


@torch.inference_mode()
def embed_dataset(dataset: Dataset,
                  model_folder_path: str,
                  emb_layer: int | None = None,
                  agg_excluded_genes: list[str] | None = None,
                  top_k: int | None = None,
                  batch_size: int = 128,
                  pin_memory: bool = False,
                  num_workers: int = 12,
                  include_spatial_cell_emb: bool = True,
                  return_token_embeddings: bool = False,
                  ignore_spc_tokens: bool = True,
                  agg_type: Literal['avg',
                                    'softmax'] = 'avg',
                  keep_special_tokens: bool = False,
                  training_genes='auto',
                  return_training_genes_report: bool = False,
                  ) -> dict | tuple[dict, GeneExclusionReport]:
    """
    Embed a tokenized dataset, returning cell-, neighborhood- and gene-level embeddings.

    Parameters
    -----------
    dataset:
        Tokenized Hugging Face dataset.
    model_folder_path:
        Path to the folder containing the model config, token dictionary, and
        normalization factors.
    emb_layer:
        Layer for which to retrieve the embedding.
    agg_excluded_genes:
        Ensembl IDs of genes whose embeddings are left out when the gene
        embeddings are aggregated into cell and neighborhood embeddings (in
        every segment). The genes remain part of the model input.
    top_k:
        Include only top_k genes in aggregation.
    batch_size:
        Dataloader param.
    pin_memory:
        Dataloader param.
    num_workers:
        Number of workers used.
    include_spatial_cell_emb:
        If `True`, also return a spatially contextualized cell embedding that
        attends to the neighborhood.
    return_token_embeddings:
        If `True`, also return per-token embeddings for each sequence position
        (cell and neighborhood tokens; special tokens are excluded).
    ignore_spc_tokens:
        Whether to ignore special tokens when retrieving layer embeddings.
    agg_type:
        How gene embeddings are aggregated into cell and neighborhood
        embeddings (`'avg'` for an unweighted mean or `'softmax'` for a
        count-softmax-weighted mean).
    keep_special_tokens:
        If `True`, keep the special tokens (metatokens) instead of padding
        them. Requires a dataset tokenized with `include_special_tokens=True`
        (a `ValueError` names the missing columns otherwise). Default `False`
        (padded, as before).
    training_genes:
        Genes the model may be given (`terra.tokenizers.training_genes`).
        'auto' (default): the model folder's ``training_genes.json`` (models
        trained with a training-gene list; models without one get all
        genes); a path to a list file; `None` for all genes. The other genes
        are removed from each stored segment of the rows, whose remaining
        genes move up (`terra.datasets.gene_filter`), with a warning naming
        them. Pass the value given to `tokenize_adata`. The returned arrays
        do not record the restriction (only the warning and the INFO log
        do): use `return_training_genes_report` to keep a record.
    return_training_genes_report:
        If `True`, also return the record of the restriction
        (`terra.tokenizers.training_genes.GeneExclusionReport`: the list
        applied, or why none was, and the genes it left out; ``to_uns()``
        gives the record that `harmonize_tokenize_embed_pipeline` and
        `infer` keep in ``adata.uns['terra_training_genes']``).

    Returns
    -----------
    output_embed : dict
        Dictionary with one numpy array per embedding type. Always contains
        ``cell_emb`` (cell embedding) and ``neighborhood_emb`` (neighborhood
        embedding). If `include_spatial_cell_emb` is `True`, also contains
        ``spatial_cell_emb`` (spatially contextualized cell embedding). If
        `return_token_embeddings` is `True`, also contains ``token_emb``
        (per-token embeddings).
    training_genes_report : GeneExclusionReport
        Only with `return_training_genes_report`.
    """
    logger.info('STEP 1: LOADING CONFIG...')
    model_config_file_path = Path(model_folder_path) / 'model_config.yaml'
    token_dictionary_file_path = Path(model_folder_path) / 'token_dictionary.pkl'
    norm_factor_file_path = Path(model_folder_path) / 'norm_factors.csv'
    model_checkpoint_path = Path(model_folder_path) / 'model_checkpoint.pt'

    # Load model config
    with open(model_config_file_path, 'r') as file:
        model_config = yaml.safe_load(file)

    # Get number of special tokens
    n_special_tokens = len(model_config['meta']['special_tokens'])

    # Specify last emb layer if not defined
    if emb_layer is None:
        emb_layer = model_config['meta']['enc_depth']

    # Load token dict and get token dict-specfic params
    with open(token_dictionary_file_path, 'rb') as file:
        token_dict = pickle.load(file)
    vocab_size = len(token_dict)

    agg_excluded_tokens = _excluded_gene_tokens(agg_excluded_genes, token_dict)

    logger.info('STEP 2: GENERATING EMBEDDINGS...')
    # Set device
    if not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)

    # Initialize encoder, predictor, and target encoder
    target_encoder, _ = init_model_from_config(
        model_config, token_dict, device)
    _set_cell_only_seq_len(target_encoder, model_config)
    return_layer_emb_fn = _encoder_backbone(target_encoder).return_layer_emb

    # Pad the special tokens unless asked to keep them (warns if the model
    # never saw padded special tokens in training)
    pad_spc_tokens = resolve_special_token_padding(
        model_config, keep_special_tokens)
    # The gene panel values of the model's registry (if it reads the gene
    # panel and was trained with one)
    gene_panel_lookup = model_lookup(
        model_config, model_folder_path, token_dict,
        pad_special_tokens=pad_spc_tokens)
    # The genes the model is not given (training-gene list)
    drop_gene_tokens, training_genes_report = _training_gene_filter(
        dataset, model_folder_path, model_config, token_dict, training_genes)

    # Initialize dataloader
    loader = _init_inference_loader(
        dataset=dataset,
        model_config=model_config,
        vocab_size=vocab_size,
        pad_special_tokens=pad_spc_tokens,
        batch_size=batch_size,
        pin_memory=pin_memory,
        num_workers=num_workers,
        gene_panel_lookup=gene_panel_lookup,
        token_dict=token_dict,
        drop_gene_tokens=drop_gene_tokens)

    # Load model checkpoint
    _, _, target_encoder, _, _, start_epoch, _ = load_checkpoint(
            device=device,
            r_path=model_checkpoint_path,
            encoder=None,
            predictor=None,
            target_encoder=target_encoder,
            opt=None,
            scaler=None,
            is_training=False)
    target_encoder.eval()

    # Retrieve embeddings
    all_cell_emb_list = []
    if include_spatial_cell_emb:
        all_spatial_cell_emb_list = []
    all_neighborhood_emb_list = []
    if return_token_embeddings:
        all_token_emb_list = []

    _inference_start = time.perf_counter()
    for itr, (udata, _, _, masks_attention, pad_special_tokens) in tqdm(enumerate(loader)):
        for key in udata.keys():
            if key != 'cell_id':
                udata[key] = udata[key].to(device, non_blocking=True)
        masks_attention = masks_attention.to(device, non_blocking=True)

        # Aggregate gene embeddings into cell and neighborhood embeddings
        ns_tokens = udata['tokens'][:, n_special_tokens:]

        # Retrieve gene embeddings from different layers
        with torch.cuda.amp.autocast(
            dtype=torch.bfloat16,
            enabled=model_config['meta']['use_bfloat16']):

            emb_layers = [emb_layer]

            full_ctx, cell_only_ctx = return_layer_emb_fn(
                layers=emb_layers,
                batch=udata,
                masks_attention=masks_attention,
                need_cell_only_context=True,
                ignore_spc_tokens=ignore_spc_tokens,
            )

            c_emb = cell_only_ctx[emb_layer].cpu()
            n_emb = full_ctx[emb_layer].cpu()
            if return_token_embeddings:
                # n_emb contains embeddings for all tokens
                all_token_emb_list.append(n_emb)
        
        # Create mask for index cell genes
        cell_mask = create_binary_selection_mask(
            ns_tokens,
            selection_type="agg_cell",
            excluded_tokens=agg_excluded_tokens,
            seq_len_cell=model_config['data']['seq_len_cell'],
            top_k=top_k).cpu()

        #torch.set_printoptions(threshold=float('inf'))
        #raise ValueError

        # Create mask for neighbor cell genes
        if model_config['data']['tokenizer_type'] == 'cell_neigh':
            neighborhood_mask = create_binary_selection_mask(
                ns_tokens,
                selection_type="agg_neighborhood",
                excluded_tokens=agg_excluded_tokens,
                seq_len_cell=model_config['data']['seq_len_cell'],
                top_k=top_k).cpu()
        elif model_config['data']['tokenizer_type'] == 'cell_graph':
            neighborhood_mask = create_binary_selection_mask(
                ns_tokens,
                selection_type="agg_graph",
                excluded_tokens=agg_excluded_tokens,
                seq_len_cell=model_config['data']['seq_len_cell'],
                top_k=top_k,
                n_segments=model_config['data']['n_segments']).cpu()

        # Average gene embeddings into cell and neighborhood embedding
        if agg_type == 'avg':                    
            cell_emb = compute_mean_unmasked_emb(c_emb, cell_mask)
            if include_spatial_cell_emb:
                spatial_cell_emb = compute_mean_unmasked_emb(n_emb, cell_mask)
            neighborhood_emb = compute_mean_unmasked_emb(n_emb, neighborhood_mask)
        elif agg_type == 'softmax':
            # Weights: softmax of the count values over the selected genes
            # (applied once, in compute_softmax_weighted_mean_emb)
            values = udata['values'][:, n_special_tokens:].detach().cpu()
            cell_emb = compute_softmax_weighted_mean_emb(
                c_emb, values, mask=cell_mask)
            if include_spatial_cell_emb:
                spatial_cell_emb = compute_softmax_weighted_mean_emb(
                    n_emb, values, mask=cell_mask)
            neighborhood_emb = compute_softmax_weighted_mean_emb(
                n_emb, values, mask=neighborhood_mask)

        all_cell_emb_list.append(cell_emb)
        if include_spatial_cell_emb:
            all_spatial_cell_emb_list.append(spatial_cell_emb)
        all_neighborhood_emb_list.append(neighborhood_emb)
    # Report inference runtime (and throughput) so runs can be compared
    # across configurations, e.g. different attention backends.
    sync_cuda()
    log_inference_time(
        time.perf_counter() - _inference_start,
        description='Embedding',
        n_cells=len(loader.dataset),
        detail=f"attention_backend="
               f"{model_config['meta'].get('attention_backend', 'auto')}",
        logger_=logger)

    output_embed = {}        

    # Store cell, spatially contextualized cell and neighborhood embeddings of
    # all observations
    output_embed["cell_emb"] = np.array(torch.cat(
        all_cell_emb_list,
        dim=0))
    output_embed["neighborhood_emb"] = np.array(torch.cat(
        all_neighborhood_emb_list,
        dim=0))
    if include_spatial_cell_emb:
        output_embed["spatial_cell_emb"] = np.array(torch.cat(
            all_spatial_cell_emb_list,
            dim=0))        
    if return_token_embeddings:
        output_embed["token_emb"] = np.array(torch.cat(
            all_token_emb_list,
            dim=0))
    if return_training_genes_report:
        return output_embed, training_genes_report
    return output_embed


@torch.inference_mode()
def harmonize_tokenize_embed_pipeline(
        adata: ad.AnnData,
        sample_key: str | None,
        batch_key: str,
        model_folder_path: str,
        cache_directory_path: str,
        gene_mapping_dict_file_path: str | None = None,
        gene_occurrence_count_file_path: str | None = None,
        gene_occurrence_count_filter_value: int = 10,
        ensembl_release: int = 111,
        species: str = 'human',
        min_cells_per_gene: int = 0,
        min_genes_per_cell: int = 0,
        gene_perturb_df: pd.DataFrame | None = None,               
        nproc: int = 4,
        processing_mode: Literal['sequential',
                                 'parallel'] = 'parallel',
        harmonized_adata_save_path: Path | str | None = None,
        save_dataset_path: Path | str | None = None,
        num_shards: int = 32,
        emb_layer: int | None = None,
        agg_excluded_genes: list[str] | None = None,
        top_k: int | None = None,
        batch_size: int = 128,
        pin_memory: bool = False,
        num_workers: int = 12,
        use_generator: bool = True,
        add_neigh_cell_ids: bool = False,
        ignore_spc_tokens: bool = True,
        agg_type: Literal['avg',
                    'softmax'] = 'avg',
        keep_special_tokens: bool = False,
        training_genes='auto',
        ) -> ad.AnnData:
    """
    Harmonize, tokenize and embed an AnnData object.

    Parameters
    -----------
    adata:
        An unharmonized AnnData object to be tokenized.
    sample_key:
        Key in `adata.obs` where the sample information is stored.
    batch_key:
        Key in `adata.obs` where the batch identifier in the harmonized AnnData
        will be stored. With `sample_key`, it is the sample; otherwise
        `adata.uns['batch']`, an existing `batch_key` column, the file name of
        `harmonized_adata_save_path` or 'sample', in this order.
    model_folder_path:
        Path to the folder containing the model config, token dictionary, and
        normalization factors.
    cache_directory_path:
        Path where the cache is stored during dataset creation.
    gene_mapping_dict_file_path:
        Path to a pickled gene-name-to-ensembl-ID mapping dictionary used during
        harmonization. If `None`, defaults to the model bundle's
        `ensembl_dictionary.pkl` (or `ensembl_dic.pkl`, its name in bundles
        published before June 2026) when present, otherwise falls back to an
        Ensembl release lookup (with a warning).
    gene_occurrence_count_file_path:
        Path to a pickled dictionary of per-gene pretraining occurrence counts. If
        `None`, defaults to the model bundle's `gene_count_dictionary.pkl` when
        present; otherwise the occurrence filter is skipped (with a warning).
    gene_occurrence_count_filter_value:
        Minimum number of pretraining occurrences a gene must have to be kept.
    ensembl_release:
        Ensembl release used to retrieve ensembl IDs when no mapping dictionary is
        provided.
    species:
        Species passed to the Ensembl release lookup.
    min_cells_per_gene:
        Minimum number of cells a gene must be expressed in to be kept during
        harmonization.
    min_genes_per_cell:
        Minimum number of genes a cell must express to be kept during
        harmonization. The default 0 keeps cells without any expressed
        (harmonized) gene, which reproduces existing results. Such cells have
        no tokens of their own, so their cell embeddings are empty (e.g.
        all-zero with `agg_type='avg'`), and they shift the neighbor segments
        of the cells around them (see `CellGraphTokenizer`); the tokenizer
        warns when it finds them. 1 removes them.
    gene_perturb_df:
        Not supported: perturbations were never applied by the pipeline, so a
        DataFrame raises a `ValueError`. Perturb the tokenized data with
        `perturb_dataset` and embed it with `embed_dataset` instead (e.g. with
        `save_dataset_path` to keep the tokenized data). Must be `None`.
    nproc:
        Number of processes used for tokenization.
    processing_mode:
        Mode of processing used for tokenization.
    harmonized_adata_save_path:
        If specified, harmonized AnnData is written to disk at this path.
    save_dataset_path:
        If specified, Hugging Face dataset is written to disk at this path.
    num_shards:
        Number of shards with which Hugging Face dataset is saved.
    emb_layer:
        Layer for which to retrieve the embedding.
    agg_excluded_genes:
        Ensembl IDs of genes whose embeddings are left out when the gene
        embeddings are aggregated into cell and neighborhood embeddings (in
        every segment). The genes remain part of the model input.
    top_k:
        Include only top_k genes in aggregation.
    batch_size:
        Dataloader param.
    pin_memory:
        Dataloader param.  
    num_workers:
        Number of workers used for model inference.
    use_generator:
        Whether to use generator for dataset creation.  
    add_neigh_cell_ids:
        Whether neighbor cell IDs should be stored in tokenized data (used for
        perturbations).
    ignore_spc_tokens:
        Whether to ignore special tokens when retrieving layer embeddings.
    agg_type:
        How gene embeddings are aggregated into cell and neighborhood
        embeddings (`'avg'` or `'softmax'`).
    keep_special_tokens:
        If `True`, tokenize with special tokens and keep them at inference
        instead of padding them. The special token values are read from
        `adata.uns` (keys 'dataset_id', 'batch', 'assay', 'species' and
        'tissue'; one set of values for the whole AnnData) and must exist in
        the model's token dictionary, i.e. the batch must be one the model was
        trained on; otherwise a `ValueError` names what is missing. Has no
        effect for models without special tokens. Default `False`. For a
        model that reads the gene_panel metatoken and was trained with a gene
        panel registry, the panel is matched on the genes of `adata` that map
        to Ensembl IDs, before genes are filtered by their pretraining
        occurrences and `min_cells_per_gene` (with `sample_key`, the same
        genes for every sample), and cells whose panel is unknown or one the
        model was not trained on get all their metatokens padded.
    training_genes:
        Genes the model may be given (`terra.tokenizers.training_genes`).
        'auto' (default): the model folder's ``training_genes.json`` (models
        trained with a training-gene list); models without one (e.g. the
        released TERRA-96M / TERRA-112M) get all genes. A path to a list
        file uses that list; `None` all genes. The other genes of the
        harmonized data are left out at tokenization (they still count in
        the normalization), with one warning: "<N> of <M> genes in this
        dataset were not present in the model's training data and are
        excluded". The full list is in
        ``adata.uns['terra_training_genes']`` and, when files are written,
        in ``<harmonized_adata_save_path stem>_excluded_genes.tsv`` and
        ``terra_excluded_genes.tsv`` / ``terra_training_genes_report.json``
        inside `save_dataset_path`.

    Returns
    -----------
    adata : anndata.AnnData
        A harmonized AnnData object with embeddings stored in `adata.obsm`.
        With `keep_special_tokens` and a gene panel registry,
        `adata.uns['terra_gene_panel']` records the registry, the matched
        panel and the value the model was fed
        (`terra.tokenizers.gene_panels.gene_panel_record`).
        `adata.uns['terra_training_genes']` records the training-gene list
        that was applied and the genes it left out
        (`terra.tokenizers.training_genes.GeneExclusionReport`), or that
        the model's list was not applied (`training_genes=None`); outputs of
        models without a list have no such record.
    """
    if gene_perturb_df is not None:
        raise ValueError(
            'harmonize_tokenize_embed_pipeline does not apply perturbations '
            '(gene_perturb_df was ignored before, so the embeddings were '
            'unperturbed). Tokenize the data (e.g. with save_dataset_path), '
            'perturb it with perturb_dataset and embed it with embed_dataset; '
            'pass gene_perturb_df=None.')
    # Gene-reference files default to the ones shipped inside the model bundle
    # (see terra.hub.BUNDLE_FILES), so a downloaded HF model reproduces the
    # model's training-time harmonization without any external paths. An explicit
    # path always overrides; a missing bundle file falls back to harmonize_adata's
    # built-in behavior (Ensembl-release lookup / skipping the occurrence filter),
    # which can select other genes than the model's training did, so it warns.
    if gene_mapping_dict_file_path is None:
        gene_mapping_dict_file_path = _bundle_gene_mapping_path(
            model_folder_path)
        if gene_mapping_dict_file_path is None:
            warnings.warn(
                f"The model folder '{model_folder_path}' has no gene mapping "
                "('ensembl_dictionary.pkl'), so gene names are mapped to "
                f"Ensembl IDs with Ensembl release {ensembl_release}, which "
                "can differ from the mapping the model was trained with. "
                "Pass gene_mapping_dict_file_path to use a mapping file.",
                UserWarning, stacklevel=2)
    if gene_occurrence_count_file_path is None:
        _ref = Path(model_folder_path) / 'gene_count_dictionary.pkl'
        if _ref.is_file():
            gene_occurrence_count_file_path = str(_ref)
        else:
            warnings.warn(
                f"The model folder '{model_folder_path}' has no "
                "'gene_count_dictionary.pkl', so genes are not filtered by "
                "their number of pretraining occurrences "
                "(gene_occurrence_count_filter_value). Pass "
                "gene_occurrence_count_file_path to apply the filter.",
                UserWarning, stacklevel=2)
    with open(Path(model_folder_path) / 'model_config.yaml', 'r') as file:
        model_config = yaml.safe_load(file)
    # Special tokens are only tokenized for models that have them; check
    # their values before any processing
    include_special_tokens = (
        keep_special_tokens and bool(model_config['meta']['special_tokens']))
    gene_panel_registry = None
    if include_special_tokens:
        with open(Path(model_folder_path) / 'token_dictionary.pkl', 'rb') as file:
            token_dict = pickle.load(file)
        _check_special_token_metadata(
            adata, token_dict,
            special_tokens=special_tokens_to_read(model_config))
        if gene_panel_used(model_config):
            # The model's gene panel registry (an error now if the model
            # folder lacks it); the data's panel is matched on its genes
            # before harmonization filters genes
            gene_panel_registry = resolve_model_registry(
                model_config, model_folder_path, token_dict)
    match_gene_panel = gene_panel_registry is not None
    gene_panel_gene_ids = None
    gene_panel_match = None
    # The model's training genes (resolved once for every sample): the other
    # genes are left out at tokenization
    restriction, restriction_reason = resolve_training_genes(
        training_genes, model_folder_path, model_config)
    if restriction is None:
        logger.info(f'Training genes: {restriction_reason}.')
    datasets = []
    if sample_key:
        logger.info(f"Harmonizing AnnData...")
        # The harmonized AnnData (a copy) gets unique cell names; the
        # caller's AnnData keeps its names
        with _unique_obs_names(adata) as adata_unique:
            adata = harmonize_adata(
                adata_unique,
                gene_mapping_dict_file_path=gene_mapping_dict_file_path,
                gene_occurrence_count_file_path=gene_occurrence_count_file_path,
                gene_occurrence_count_filter_value=gene_occurrence_count_filter_value,
                ensembl_release=ensembl_release,
                species=species,
                min_cells_per_gene=0,
                min_genes_per_cell=0,
                return_mapped_gene_ids=match_gene_panel)
        if match_gene_panel:
            # Every sample is matched on the genes of the whole AnnData
            adata, gene_panel_gene_ids = adata
        # The genes of the samples are selected by name below, which needs
        # unique gene names (previously an InvalidIndexError after every
        # sample was tokenized)
        duplicated_genes = adata.var_names[
            adata.var_names.duplicated()].unique().tolist()
        if duplicated_genes:
            raise ValueError(
                f'{len(duplicated_genes)} genes occur in more than one column '
                f"of adata ({', '.join(duplicated_genes[:10])}"
                f"{', ...' if len(duplicated_genes) > 10 else ''}). With "
                '`sample_key`, each gene must occur in one column: make '
                'adata.var_names unique (e.g. with '
                'adata.var_names_make_unique()) or sum the counts of the '
                'duplicated columns.')
            
        samples = adata.obs[sample_key].unique().tolist()
        idx_list = []
        gene_list = []
        batch_ids = []

        for sample in samples:
            adata_sample = adata[adata.obs[sample_key] == sample]
            logger.info(f"Start processing sample: {sample}...")
            logger.info(f"Harmonizing sample {sample}...")
            adata_sample = harmonize_adata(
                adata_sample,
                gene_mapping_dict_file_path=gene_mapping_dict_file_path,
                gene_occurrence_count_file_path=gene_occurrence_count_file_path,
                gene_occurrence_count_filter_value=gene_occurrence_count_filter_value,
                ensembl_release=ensembl_release,
                species=species,
                min_cells_per_gene=min_cells_per_gene,
                min_genes_per_cell=min_genes_per_cell)
            # Each cell needs n_neighs neighbors within its sample
            n_neighs = model_config['data']['n_neighs']
            if adata_sample.n_obs <= n_neighs:
                raise ValueError(
                    f'Sample {sample!r} has {adata_sample.n_obs} cells (after '
                    f'harmonization), but the model needs at least '
                    f'{n_neighs + 1} cells per sample ({n_neighs} neighbors '
                    'per cell). Remove the sample from adata.')
            idx_list.extend(adata_sample.obs.index.tolist())
            gene_list.extend(adata_sample.var.index.tolist())
            batch_ids.extend([sample] * len(adata_sample))
            logger.info(f"Harmonized sample {sample}.")
            logger.info(f"Tokenizing sample {sample}...")
            dataset_sample = tokenize_adata(
                adata=adata_sample,
                model_folder_path=model_folder_path,
                cache_directory_path=cache_directory_path,
                nproc=nproc,
                processing_mode=processing_mode,
                add_neigh_cell_ids=add_neigh_cell_ids,
                include_special_tokens=include_special_tokens,
                gene_panel_gene_ids=gene_panel_gene_ids,
                return_gene_panel_match=match_gene_panel,
                training_genes=restriction,
                warn_excluded_genes=False)
            if match_gene_panel:
                dataset_sample, gene_panel_match = dataset_sample
            datasets.append(dataset_sample)
            logger.info(f"Tokenized sample {sample}.")

        # The genes of any sample, in the order of the input (the order of a
        # set changed between Python processes)
        genes = set(gene_list)
        adata = adata[idx_list,
                      [gene for gene in adata.var_names if gene in genes]]
        adata.obs[batch_key] = batch_ids

        logger.info(f"Concatenating tokenized data...")
        dataset = concatenate_datasets(datasets)
        logger.info(f"Concatenated tokenized data.")

    else:
        logger.warning("No `sample_key` specified. Start processing entire AnnData. "
              "This is the intended behavior if the AnnData object contains only one sample. "
              "Otherwise please specify a `sample_key` or results will be invalid!!!")
        logger.info(f"Harmonizing AnnData...")
        with _unique_obs_names(adata) as adata_unique:
            adata = harmonize_adata(
                adata_unique,
                gene_mapping_dict_file_path=gene_mapping_dict_file_path,
                gene_occurrence_count_file_path=gene_occurrence_count_file_path,
                gene_occurrence_count_filter_value=gene_occurrence_count_filter_value,
                ensembl_release=ensembl_release,
                species=species,
                min_cells_per_gene=min_cells_per_gene,
                min_genes_per_cell=min_genes_per_cell,
                return_mapped_gene_ids=match_gene_panel)
        if match_gene_panel:
            adata, gene_panel_gene_ids = adata
        if 'batch' in adata.uns:
            adata.obs[batch_key] = adata.uns['batch']
        elif batch_key not in adata.obs:
            # Single sample with no batch label supplied: use a constant (the
            # file name of the harmonized AnnData, if saved) so the whole
            # AnnData is treated as one batch.
            adata.obs[batch_key] = (
                Path(harmonized_adata_save_path).stem
                if harmonized_adata_save_path else 'sample')
        logger.info(f"Harmonized AnnData.")
        logger.info(f"Tokenizing AnnData.")
        dataset = tokenize_adata(
            adata=adata,
            model_folder_path=model_folder_path,
            cache_directory_path=cache_directory_path,         
            nproc=nproc,
            processing_mode=processing_mode,
            add_neigh_cell_ids=add_neigh_cell_ids,
            use_generator=use_generator,
            include_special_tokens=include_special_tokens,
            gene_panel_gene_ids=gene_panel_gene_ids,
            return_gene_panel_match=match_gene_panel,
            training_genes=restriction,
            warn_excluded_genes=False)
        if match_gene_panel:
            dataset, gene_panel_match = dataset

    # The genes the training-gene list left out (of every sample), warned
    # about once and recorded with the outputs (for a model without a list,
    # nothing is recorded)
    gene_report = None
    if restriction is None:
        if model_has_training_genes(model_folder_path, model_config):
            gene_report = GeneExclusionReport.not_applied(
                restriction_reason, stage='tokenizer')
    else:
        with open(Path(model_folder_path) / 'token_dictionary.pkl',
                  'rb') as file:
            vocabulary = vocabulary_gene_ids(pickle.load(file))
        gene_report = GeneExclusionReport.from_adata(adata, restriction,
                                                     vocabulary)
        full_list = f"adata.uns['{UNS_KEY}']['excluded_genes']"
        if gene_report.n_excluded_genes and harmonized_adata_save_path:
            tsv = Path(harmonized_adata_save_path)
            tsv = tsv.with_name(f'{tsv.stem}_excluded_genes.tsv')
            gene_report.write_tsv(tsv)
            full_list += f' and {tsv}'
        gene_report.warn(full_list)
    if gene_report is not None:
        adata.uns[UNS_KEY] = gene_report.to_uns()

    if harmonized_adata_save_path:
        logger.info(f"Saving harmonized data...")
        adata.write(harmonized_adata_save_path)
        logger.info(f"Saved harmonized data.")

    if save_dataset_path:
        logger.info(f"Saving tokenized data...")
        dataset.save_to_disk(
            save_dataset_path,
            num_shards=num_shards)
        if gene_report is not None and gene_report.applied:
            # Next to the dataset's files (load_from_disk ignores them)
            saved_file = gene_report.excluded_genes_file
            if gene_report.n_excluded_genes:
                gene_report.write_tsv(
                    Path(save_dataset_path) / 'terra_excluded_genes.tsv')
            gene_report.write_json(
                Path(save_dataset_path) / 'terra_training_genes_report.json')
            # The record names the file next to the harmonized data first
            gene_report.excluded_genes_file = (
                saved_file or gene_report.excluded_genes_file)
        logger.info(f"Saved tokenized data.")

    logger.info(f"Embedding tokenized data...")
    output_embed = embed_dataset(
        dataset=dataset,
        model_folder_path=model_folder_path,
        emb_layer=emb_layer,
        agg_excluded_genes=agg_excluded_genes,
        top_k=top_k,
        batch_size=batch_size,
        pin_memory=pin_memory,
        num_workers=num_workers,
        ignore_spc_tokens=ignore_spc_tokens,
        agg_type=agg_type,
        keep_special_tokens=keep_special_tokens,
        # The data were tokenized with the training genes only
        training_genes=None)
    logger.info(f"Embedded tokenized data.")

    # Add embeddings to adata
    for key, values in output_embed.items():
        adata.obsm[key] = values
    if gene_report is not None:
        adata.uns[UNS_KEY] = gene_report.to_uns()

    # Record the gene panel the model was fed (with a registry)
    if gene_panel_match is not None:
        adata.uns['terra_gene_panel'] = gene_panel_record(
            gene_panel_match, gene_panel_registry, model_config, token_dict,
            batch_value=_first_row_value(dataset, 'batch_value'))

    return adata


@torch.inference_mode()
def gene_embed_dataset(dataset: Dataset,
                       model_folder_path: str,
                       emb_layer: int | None = None,
                       cell_gene_ids: list = [],
                       neighborhood_gene_ids: list = [],
                       batch_size: int = 128,
                       pin_memory: bool = False,
                       num_workers: int = 12,
                       return_gene: bool=False,
                       return_gene_per_data: bool=False,
                       compute_cosine_with_list:  list[str] = [],
                       return_distance: bool=False,
                       return_cosine_sim: bool=False,
                       return_receptor_average: bool=False,
                       include_spatial_cell_emb: bool = True,
                       description: str='',
                       ignore_spc_tokens: bool = True,
                       keep_special_tokens: bool = False,
                       training_genes='auto',
                       ) -> tuple | dict | None:
    """
    Compute per-gene embeddings or co-occurrence statistics over a tokenized dataset.

    Parameters
    -----------
    dataset:
        Tokenized Hugging Face dataset.
    model_folder_path:
        Path to the folder containing the model config, token dictionary, and
        normalization factors.
    emb_layer:
        Layer for which to retrieve the embedding.
    cell_gene_ids:
        List with gene IDs for which cell gene embeddings will be retrieved.
    neighborhood_gene_ids:
        List with gene IDs for which neighborhood gene embeddings will be
        retrived.
    batch_size:
        Dataloader param.
    pin_memory:
        Dataloader param.
    num_workers:
        Number of workers used.
    return_gene:
        If `True` will return per-gene cell and neighborhood embeddings (and, when
        `include_spatial_cell_emb` is `True`, spatially contextualized cell gene
        embeddings).
    return_gene_per_data:
        If `True` will return gene_embedding for each gene per dataset.
    compute_cosine_with_list:
       A list that defines the items with which we want to compute cosine similarity.
       It could have value of `cell` or/and `neighborhood`.
    return_distance:
        If `True` will compute and return distance between cosine sim of cell_neb
        and cell_cell matrix. Compares each gene's similarities to the other
        genes, so `cell_gene_ids` and `neighborhood_gene_ids` must list the
        same genes in the same order (a `ValueError` is raised otherwise).
    return_cosine_sim:
        If `True` will compute and return cosine_sim matrix.
    return_receptor_average:
        If `True` will compute and return receptor average embeddings for cell-neighborhood gene pairs.
    include_spatial_cell_emb:
        If `True`, also return gene embeddings for spatially contextualized cell embedding that
        attends to the neighborhood.
    description:
        Description for task that is currently using this function.
    ignore_spc_tokens:
        Whether to ignore special tokens when retrieving layer embeddings.
    keep_special_tokens:
        If `True`, keep the special tokens (metatokens) instead of padding
        them. Requires a dataset tokenized with `include_special_tokens=True`
        (a `ValueError` names the missing columns otherwise). Default `False`
        (padded, as before).
    training_genes:
        Genes the model may be given, as for `embed_dataset`. Requested genes
        that the list leaves out get no embedding (a warning names them).
        The outputs do not record the restriction (the warnings and the INFO
        log name the left-out genes).

    Returns
    -----------
    output : tuple | dict | None
        The return value depends on which flag is set (checked in this order):

        - If `return_gene` is `True`: a tuple of per-gene embedding dictionaries
          keyed by gene ID. With `include_spatial_cell_emb` it is
          ``(cell_gene_emb, neighborhood_gene_emb, spatial_cell_gene_emb)``;
          otherwise ``(cell_gene_emb, neighborhood_gene_emb)``.
        - If `return_gene_per_data` is `True`: a tuple of per-gene
          ``(sum, count)`` accumulator dictionaries. With
          `include_spatial_cell_emb` it is
          ``(cell_gene_emb_per_data, neighborhood_gene_emb_per_data,
          spatial_cell_gene_emb_per_data)``; otherwise the first two.
        - If `return_cosine_sim` is `True`: a single dict mapping each entry of
          `compute_cosine_with_list` to ``(sum_cos_sim, pair_count, cell_count)``.
        - If `return_distance` is `True`: a 2-tuple of lists
          ``(emd_list, emd_matrix_list)``.
        - If `return_receptor_average` is `True`: a single dict keyed by
          ``(cell_gene_id, neighborhood_gene_id, 'present'|'absent')`` mapping to
          ``[sum, count]``.
        - If none of the above flags is set: `None`.
    """
    if return_distance and list(cell_gene_ids) != list(neighborhood_gene_ids):
        # The distances exclude each gene's similarity to itself, i.e. the
        # diagonal of the (cell gene, neighborhood gene) matrices
        raise ValueError(
            'return_distance=True compares the similarities of each gene to '
            'the other genes in the cell and the neighborhood context, so the '
            'cell and neighborhood gene lists must be the same genes in the '
            f'same order (got {len(cell_gene_ids)} cell genes and '
            f'{len(neighborhood_gene_ids)} neighborhood genes).')
    logger.info('STEP 1: LOADING CONFIG...')
    model_config_file_path = Path(model_folder_path) / 'model_config.yaml'
    token_dictionary_file_path = Path(model_folder_path) / 'token_dictionary.pkl'
    norm_factor_file_path = Path(model_folder_path) / 'norm_factors.csv'
    model_checkpoint_path = Path(model_folder_path) / 'model_checkpoint.pt'

    # Load model config
    with open(model_config_file_path, 'r') as file:
        model_config = yaml.safe_load(file)

    # Get number of special tokens
    n_special_tokens = len(model_config['meta']['special_tokens'])
    seq_len_cell = model_config['data']['seq_len_cell']
    # Specify last emb layer if not defined
    if emb_layer is None:
        emb_layer = model_config['meta']['enc_depth'] 

    # Load token dict and get token dict-specfic params
    with open(token_dictionary_file_path, 'rb') as file:
        token_dict = pickle.load(file)
    vocab_size = len(token_dict)

    logger.info(f'STEP 2: {description}')
    # Set device
    if not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)

    # Initialize encoder, predictor, and target encoder
    target_encoder, _ = init_model_from_config(
        model_config, token_dict, device)
    _set_cell_only_seq_len(target_encoder, model_config)
    return_layer_emb_fn = _encoder_backbone(target_encoder).return_layer_emb

    # Pad the special tokens unless asked to keep them (warns if the model
    # never saw padded special tokens in training)
    pad_spc_tokens = resolve_special_token_padding(
        model_config, keep_special_tokens)
    # The gene panel values of the model's registry (if it reads the gene
    # panel and was trained with one)
    gene_panel_lookup = model_lookup(
        model_config, model_folder_path, token_dict,
        pad_special_tokens=pad_spc_tokens)
    # The genes the model is not given (training-gene list); requested
    # genes among them get no embedding
    drop_gene_tokens, _ = _training_gene_filter(
        dataset, model_folder_path, model_config, token_dict, training_genes)
    cell_gene_ids = _skip_untrained_tokens(
        cell_gene_ids, drop_gene_tokens, token_dict, 'cell')
    neighborhood_gene_ids = _skip_untrained_tokens(
        neighborhood_gene_ids, drop_gene_tokens, token_dict, 'neighborhood')

    # Initialize dataloader
    loader = _init_inference_loader(
        dataset=dataset,
        model_config=model_config,
        vocab_size=vocab_size,
        pad_special_tokens=pad_spc_tokens,
        batch_size=batch_size,
        pin_memory=pin_memory,
        num_workers=num_workers,
        gene_panel_lookup=gene_panel_lookup,
        token_dict=token_dict,
        drop_gene_tokens=drop_gene_tokens)

    # Load model checkpoint
    _, _, target_encoder, _, _, start_epoch, _ = load_checkpoint(
            device=device,
            r_path=model_checkpoint_path,
            encoder=None,
            predictor=None,
            target_encoder=target_encoder,
            opt=None,
            scaler=None,
            is_training=False)
    target_encoder.eval()

    # Retrieve embeddings
    all_cell_gene_emb_dict = {}
    all_neighborhood_gene_emb_dict = {}
    all_cell_gene_emb_per_data_dict = {}
    all_neighborhood_gene_emb_per_data_dict = {}
    if include_spatial_cell_emb:
        all_spatial_cell_gene_emb_dict = {}
        all_spatial_cell_gene_emb_per_data_dict = {}
    cos_sim_dict = {}
    emd_list = []
    emd_matrix_list = []
    receptor_average_dict = {}
    MAX_OCC = model_config['data']['n_segments'] -1 


    _inference_start = time.perf_counter()
    for itr, (udata, _, _, masks_attention, pad_special_tokens) in tqdm(enumerate(loader)):
        for key in udata.keys():
            if key != 'cell_id':
                udata[key] = udata[key].to(device, non_blocking=True)
        masks_attention = masks_attention.to(device, non_blocking=True)

        # Aggregate gene embeddings into cell and neighborhood embeddings
        ns_tokens = udata['tokens'][:, n_special_tokens:]

        # Retrieve gene embeddings from different layers
        with torch.cuda.amp.autocast(
            dtype=torch.bfloat16,
            enabled=model_config['meta']['use_bfloat16']):

            emb_layers = [emb_layer]

            full_ctx, cell_only_ctx = return_layer_emb_fn(
                layers=emb_layers,
                batch=udata,
                masks_attention=masks_attention,
                need_cell_only_context=True,
                ignore_spc_tokens=ignore_spc_tokens,
            )

            # Keep embeddings on device for vectorized ops; move to CPU only when storing
            c_emb = cell_only_ctx[emb_layer]  # (N, total_seq_len, D) cell-only context embeddings
            n_emb = full_ctx[emb_layer]       # (N, total_seq_len, D) full context embeddings (attends neighborhood)
        emb = c_emb
        if len(cell_gene_ids) != 0 or len(neighborhood_gene_ids) != 0:
            N, L, D = emb.shape  # batch size, sequence length, embedding dim
            Gc = len(cell_gene_ids)  # number of requested cell genes
            Gn = len(neighborhood_gene_ids)  # number of requested neighborhood genes

            # Vectorized extraction for cell genes (first occurrence in cell segment)
            if Gc > 0:
                ns_cell = ns_tokens[:, :seq_len_cell]  # (N, Lc) token IDs in the cell segment
                cell_gene_ids_tensor = torch.as_tensor(cell_gene_ids, device=ns_tokens.device, dtype=ns_tokens.dtype)  # (Gc,)
                # Build equality mask across all cell genes and positions: True where token equals gene ID
                eq_cell = (ns_cell.unsqueeze(1) == cell_gene_ids_tensor.view(1, -1, 1))  # (N, Gc, Lc)
                # Presence for each gene in each sequence (1 if present)
                cell_presence = eq_cell.any(dim=2).float()  # (N, Gc)
                # Compute first occurrence index by assigning unmatched positions a large sentinel and taking min
                pos_cell = torch.arange(seq_len_cell, device=ns_tokens.device).view(1, 1, -1)  # (1,1,Lc)
                masked_pos = torch.where(eq_cell, pos_cell, torch.full_like(pos_cell, seq_len_cell))  # (N,Gc,Lc)
                first_idx = masked_pos.min(dim=2).values  # (N, Gc), equals sentinel if absent
                # Gather embeddings at first occurrence from both contexts; clamp handles absent sentinel safely
                gather_idx = first_idx.clamp(max=L - 1)  # (N, Gc)
                cell_embs = torch.gather(emb, 1, gather_idx.unsqueeze(-1).expand(-1, -1, D))  # (N, Gc, D)
                cell_embs = cell_embs * cell_presence.unsqueeze(-1)  # zero-out entries where gene absent
                if include_spatial_cell_emb:
                    spatial_cell_embs = torch.gather(n_emb, 1, gather_idx.unsqueeze(-1).expand(-1, -1, D))  # (N,Gc,D)
                    spatial_cell_embs = spatial_cell_embs * cell_presence.unsqueeze(-1)  # zero-out when absent

                # Return per-gene embeddings
                if return_gene:
                    for j, gene_id in enumerate(cell_gene_ids):  # store per-gene batch embeddings for later concatenation
                        if itr == 0:
                            all_cell_gene_emb_dict[gene_id] = [cell_embs[:, j, :].detach().cpu()]
                            if include_spatial_cell_emb:
                                all_spatial_cell_gene_emb_dict[gene_id] = [spatial_cell_embs[:, j, :].detach().cpu()]
                        else:
                            all_cell_gene_emb_dict[gene_id].append(cell_embs[:, j, :].detach().cpu())
                            if include_spatial_cell_emb:
                                all_spatial_cell_gene_emb_dict[gene_id].append(spatial_cell_embs[:, j, :].detach().cpu())

                # Accumulate per-data averages (sum and count)
                if return_gene_per_data:
                    sum_per_gene = cell_embs.sum(dim=0)  # (Gc, D) sum over batch for each gene
                    count_per_gene = cell_presence.sum(dim=0)  # (Gc,) number of cells where gene present
                    for j, gene_id in enumerate(cell_gene_ids):
                        gene_sum = sum_per_gene[j]
                        gene_count = count_per_gene[j]
                        if itr == 0:
                            # Copies: on CPU, .cpu() returns views, so the cell
                            # and spatial accumulators shared one count tensor,
                            # which was then increased twice per batch
                            all_cell_gene_emb_per_data_dict[gene_id] = (
                                gene_sum.detach().cpu().clone(), gene_count.detach().cpu().clone())
                            if include_spatial_cell_emb:
                                spatial_sum_per_gene = spatial_cell_embs.sum(dim=0)  # (Gc, D)
                                spatial_count_per_gene = count_per_gene           # (Gc,)
                                all_spatial_cell_gene_emb_per_data_dict[gene_id] = (
                                    spatial_sum_per_gene[j].detach().cpu().clone(),
                                    spatial_count_per_gene[j].detach().cpu().clone()
                                )
                        else:
                            all_cell_gene_emb_per_data_dict[gene_id][0].add_(gene_sum.detach().cpu())
                            all_cell_gene_emb_per_data_dict[gene_id][1].add_(gene_count.detach().cpu())
                            if include_spatial_cell_emb:
                                spatial_sum_per_gene = spatial_cell_embs.sum(dim=0)
                                spatial_count_per_gene = count_per_gene
                                all_spatial_cell_gene_emb_per_data_dict[gene_id][0].add_(spatial_sum_per_gene[j].detach().cpu())
                                all_spatial_cell_gene_emb_per_data_dict[gene_id][1].add_(spatial_count_per_gene[j].detach().cpu())

            # Compute receptor averages for cell-neighborhood gene pairs (vectorized)
            if return_receptor_average and Gc > 0 and Gn > 0:
                ns_neb = ns_tokens[:, seq_len_cell:]  # (N, L_neb) neighborhood segment tokens
                neigh_gene_ids_tensor = torch.as_tensor(neighborhood_gene_ids, device=ns_tokens.device, dtype=ns_tokens.dtype)  # (Gn,)
                # Equality mask across neighborhood genes
                eq_neb = (ns_neb.unsqueeze(1) == neigh_gene_ids_tensor.view(1, -1, 1))  # (N, Gn, L_neb)
                neigh_presence = eq_neb.any(dim=2).float()  # (N, Gn) presence per sequence/gene

                # Build masks: both present vs cell present and neighborhood absent
                both_mask = (cell_presence.unsqueeze(2) * neigh_presence.unsqueeze(1))  # (N, Gc, Gn)
                absent_mask = (cell_presence.unsqueeze(2) * (1.0 - neigh_presence.unsqueeze(1)))  # (N, Gc, Gn)

                # Accumulate sums and counts for each (cell_gene, neighborhood_gene)
                present_sum = (cell_embs.unsqueeze(2) * both_mask.unsqueeze(-1)).sum(dim=0)  # (Gc, Gn, D)
                present_count = both_mask.sum(dim=0)  # (Gc, Gn)
                absent_sum = (cell_embs.unsqueeze(2) * absent_mask.unsqueeze(-1)).sum(dim=0)  # (Gc, Gn, D)
                absent_count = absent_mask.sum(dim=0)  # (Gc, Gn)

                # Update dictionary with sum and count per pair, keeping CPU tensors
                for ci, cell_gene_id in enumerate(cell_gene_ids):
                    for ni, neigh_gene_id in enumerate(neighborhood_gene_ids):
                        if present_count[ci, ni] > 0:
                            key_present = (cell_gene_id, neigh_gene_id, 'present')
                            if key_present not in receptor_average_dict:
                                receptor_average_dict[key_present] = [present_sum[ci, ni].detach().cpu().clone(), int(present_count[ci, ni].item())]
                            else:
                                receptor_average_dict[key_present][0] += present_sum[ci, ni].detach().cpu()
                                receptor_average_dict[key_present][1] += int(present_count[ci, ni].item())
                        if absent_count[ci, ni] > 0:
                            key_absent = (cell_gene_id, neigh_gene_id, 'absent')
                            if key_absent not in receptor_average_dict:
                                receptor_average_dict[key_absent] = [absent_sum[ci, ni].detach().cpu().clone(), int(absent_count[ci, ni].item())]
                            else:
                                receptor_average_dict[key_absent][0] += absent_sum[ci, ni].detach().cpu()
                                receptor_average_dict[key_absent][1] += int(absent_count[ci, ni].item())

            # Process neighborhood genes (multiple occurrences) in a vectorized way
            neb_occ_dict = {}
            if Gn > 0:
                neigh_gene_ids_tensor = torch.as_tensor(neighborhood_gene_ids, device=ns_tokens.device, dtype=ns_tokens.dtype)
                for compute_cosine_with in compute_cosine_with_list:
                    emb_ctx = n_emb if compute_cosine_with == 'neighborhood' else c_emb  # select embedding context
                    if compute_cosine_with == 'neighborhood':
                        seg = ns_tokens[:, seq_len_cell:]  # (N, L_neb) neighborhood tokens
                        base_offset = seq_len_cell        # offset indices into full sequence positions
                    else:
                        seg = ns_tokens[:, :seq_len_cell]  # (N, L_cell) cell tokens
                        base_offset = 0                     # no offset in cell segment
                    Lseg = seg.shape[1]
                    # Equality mask across all genes: True where token equals the gene id
                    eq_all = (seg.unsqueeze(1) == neigh_gene_ids_tensor.view(1, -1, 1))  # (N, Gn, Lseg)
                    occ_counts = eq_all.sum(dim=2)  # (N, Gn) number of occurrences per gene per sample
                    pos = torch.arange(Lseg, device=seg.device).view(1, 1, -1)  # (1,1,Lseg) absolute positions
                    # Replace non-matches with sentinel Lseg and sort to bring valid positions first
                    indices_all = torch.where(eq_all, pos, torch.full_like(pos, Lseg))  # (N,Gn,Lseg)
                    sorted_pos, _ = indices_all.sort(dim=2)  # (N,Gn,Lseg) ascending order
                    K = MAX_OCC  # always return up to MAX_OCC occurrences to match previous API
                    occ_indices = sorted_pos[:, :, :K] + base_offset  # (N, Gn, K) positions into full sequence
                    # Clamp indices to valid range; invalid positions are masked out later
                    occ_indices = occ_indices.clamp_max(L - 1)
                    range_k = torch.arange(K, device=seg.device).view(1, 1, -1)  # (1,1,K)
                    occ_mask = (range_k < occ_counts.unsqueeze(-1)).float()  # (N, Gn, K) 1 for valid, 0 for padded
                    # Gather embeddings along sequence dimension with expanded gene axis
                    emb_ctx_exp = emb_ctx.unsqueeze(1).expand(-1, Gn, -1, -1)  # (N, Gn, L, D)
                    gene_occ = torch.gather(emb_ctx_exp, 2, occ_indices.unsqueeze(-1).expand(-1, -1, -1, D))  # (N, Gn, K, D)

                    # Optionally store per-gene mean embeddings for 'neighborhood'
                    if return_gene and compute_cosine_with == 'neighborhood':
                        sum_occ = (gene_occ * occ_mask.unsqueeze(-1)).sum(dim=2)         # (N, Gn, D) sum over occurrences
                        cnt_occ = occ_mask.sum(dim=2).unsqueeze(-1)                       # (N, Gn, 1) count per sample/gene
                        mean_emb = sum_occ / (cnt_occ + 1e-9)                              # (N, Gn, D) mean over valid occs
                        for j, gene_id in enumerate(neighborhood_gene_ids):
                            if itr == 0:
                                all_neighborhood_gene_emb_dict[gene_id] = [mean_emb[:, j, :].detach().cpu()]
                            else:
                                all_neighborhood_gene_emb_dict[gene_id].append(mean_emb[:, j, :].detach().cpu())

                    if return_gene_per_data and compute_cosine_with == 'neighborhood':
                        # Compute per-sample mean embedding for each gene first
                        sum_occ = (gene_occ * occ_mask.unsqueeze(-1)).sum(dim=2)         # (N, Gn, D)
                        cnt_occ = occ_mask.sum(dim=2).unsqueeze(-1)                      # (N, Gn, 1)
                        mean_emb = sum_occ / (cnt_occ + 1e-9)                             # (N, Gn, D)
                        # For each gene, accumulate sum of non-zero rows and count of non-zero rows across batch
                        for j, gene_id in enumerate(neighborhood_gene_ids):
                            gene_sum, gene_count = compute_sum_and_nonzero_count(mean_emb[:, j, :].detach().cpu())
                            if itr == 0:
                                all_neighborhood_gene_emb_per_data_dict[gene_id] = (gene_sum, gene_count)
                            else:
                                all_neighborhood_gene_emb_per_data_dict[gene_id][0].add_(gene_sum)
                                all_neighborhood_gene_emb_per_data_dict[gene_id][1].add_(gene_count)

                    # For cosine/distance, keep stacked occurrence tensors
                    if len(neighborhood_gene_ids) != 0 and (return_cosine_sim or return_distance):
                        neb_occ_dict[compute_cosine_with] = (gene_occ, occ_mask)

            # Compute cosine similarity components using our function for multiple occurrences.
            if return_cosine_sim:
                for compute_cosine_with in compute_cosine_with_list: 
                    if itr == 0:
                        s, p, c = compute_count_mean_cosine_sim(cell_embs,
                                                                 cell_presence, 
                                                                 neb_occ_dict[compute_cosine_with][0], 
                                                                 neb_occ_dict[compute_cosine_with][1])
                        cos_sim_dict[compute_cosine_with] = (
                            s.detach().cpu(), p.detach().cpu(), c.detach().cpu()  # move to CPU for numpy compatibility
                        )
                    else:
                        sum_cos_sim_temp, pair_count_temp, cell_count_temp = compute_count_mean_cosine_sim(cell_embs,
                                                                                                           cell_presence,                                
                                                                                                           neb_occ_dict[compute_cosine_with][0],  
                                                                                                           neb_occ_dict[compute_cosine_with][1])
                        sum_cos_sim, pair_count, cell_count = cos_sim_dict[compute_cosine_with]
                        cos_sim_dict[compute_cosine_with] = (
                                sum_cos_sim + sum_cos_sim_temp.detach().cpu(),   # accumulate on CPU
                                pair_count + pair_count_temp.detach().cpu(),
                                cell_count + cell_count_temp.detach().cpu()
                        )
            if return_distance:
                cos_sim_temp = []
                for compute_cosine_with in compute_cosine_with_list:
                    sum_cos_sim, pair_count, _ = compute_count_mean_cosine_sim(
                    cell_embs, 
                    cell_presence,
                    neb_occ_dict[compute_cosine_with][0], 
                    neb_occ_dict[compute_cosine_with][1],
                    return_per_cell=True
                    )
                    cos_sim_temp.append((sum_cos_sim.detach().cpu())/(pair_count.detach().cpu()))  # per-sample matrices on CPU
                _, emd_out, emd_matrix = batch_rowwise_distances(cos_sim_temp[0], cos_sim_temp[1])
                emd_list.append(emd_out)
                emd_matrix_list.append(emd_matrix)
    # Report inference runtime (and throughput) so runs can be compared
    # across configurations, e.g. different attention backends.
    sync_cuda()
    log_inference_time(
        time.perf_counter() - _inference_start,
        description='Gene embedding',
        n_cells=len(loader.dataset),
        detail=f"attention_backend="
               f"{model_config['meta'].get('attention_backend', 'auto')}",
        logger_=logger)
    # last layer
    if return_gene:
        if include_spatial_cell_emb:
            return all_cell_gene_emb_dict, all_neighborhood_gene_emb_dict, all_spatial_cell_gene_emb_dict
        else:
            return all_cell_gene_emb_dict, all_neighborhood_gene_emb_dict
    if return_gene_per_data:
        if include_spatial_cell_emb:
            return all_cell_gene_emb_per_data_dict, all_neighborhood_gene_emb_per_data_dict, all_spatial_cell_gene_emb_per_data_dict
        else:
            return all_cell_gene_emb_per_data_dict, all_neighborhood_gene_emb_per_data_dict
    if return_cosine_sim:
        return cos_sim_dict
    if return_distance:
        return emd_list, emd_matrix_list
    if return_receptor_average:
        return receptor_average_dict


@torch.inference_mode()
def get_gene_embed(
    dataset: Dataset,
    model_folder_path: str,
    emb_layer: int | None = None,
    cell_gene_ensembl_id: list = [],
    neighborhood_gene_ensembl_id: list = [],
    batch_size: int = 128,
    pin_memory: bool = False,
    num_workers: int = 12,
    include_spatial_cell_emb: bool = False,
    training_genes='auto',
) -> dict[str, np.ndarray]:
    """
    Retrieve gene embeddings for specified cell and neighborhood gene IDs.

    Parameters
    -----------
    dataset:
        Tokenized Hugging Face dataset.
    model_folder_path:
        Path to the folder containing the model config, token dictionary, and
        normalization factors.
    emb_layer:
        Layer for which to retrieve the embedding.
    cell_gene_ensembl_id:
        List with gene IDs for which cell gene embeddings will be retrieved
        (a gene listed more than once is returned once).
    neighborhood_gene_ensembl_id:
        List with gene IDs for which neighborhood gene embeddings will be
        retrieved (a gene listed more than once is returned once).
    batch_size:
        Dataloader param.
    pin_memory:
        Dataloader param.
    num_workers:
        Number of workers used.
    include_spatial_cell_emb:
        If `True`, also return gene embeddings for the spatially contextualized
        cell embedding.
    training_genes:
        Genes the model may be given, as for `embed_dataset`. Requested genes
        that the list leaves out get no embedding (a warning names them).
        The outputs do not record the restriction (the warnings and the INFO
        log name the left-out genes).

    Returns
    -------
    output_gene_embed : dict[str, numpy.ndarray]
        Dictionary mapping embedding names to numpy arrays.
    """
    # Load token dictionary
    token_dictionary_file_path = Path(model_folder_path) / 'token_dictionary.pkl'
    with open(token_dictionary_file_path, 'rb') as f:
        token_dict = pickle.load(f)

    # Requested genes outside the model's training genes get no embedding
    training_genes = _model_training_genes(model_folder_path, training_genes)
    cell_gene_ensembl_id = _skip_untrained_genes(
        list(cell_gene_ensembl_id), training_genes, 'cell')
    neighborhood_gene_ensembl_id = _skip_untrained_genes(
        list(neighborhood_gene_ensembl_id), training_genes, 'neighborhood')

    # A gene listed more than once is embedded (and returned) once
    neighborhood_gene_ids = [
        token_dict[ensg] for ensg in dict.fromkeys(neighborhood_gene_ensembl_id)]
    cell_gene_ids = [
        token_dict[ensg] for ensg in dict.fromkeys(cell_gene_ensembl_id)]

    # Create reverse mapping from token id to ensembl id
    id_to_ensembl = {v: k for k, v in token_dict.items()}

    if include_spatial_cell_emb:
        all_cell_gene_emb_dict, all_neighborhood_gene_emb_dict, all_spatial_cell_gene_emb_dict = gene_embed_dataset(
            dataset=dataset,
            model_folder_path=model_folder_path,
            emb_layer=emb_layer,
            cell_gene_ids=list(set(cell_gene_ids)),
            neighborhood_gene_ids=list(set(neighborhood_gene_ids)),
            batch_size=batch_size,
            pin_memory=pin_memory,
            num_workers=num_workers,
            return_gene=True,
            compute_cosine_with_list=['neighborhood'],
            include_spatial_cell_emb=include_spatial_cell_emb,
            description='GETTING GENE EMBEDDINGS',
            training_genes=training_genes,
        )
    else:
        all_cell_gene_emb_dict, all_neighborhood_gene_emb_dict = gene_embed_dataset(
            dataset=dataset,
            model_folder_path=model_folder_path,
            emb_layer=emb_layer,
            cell_gene_ids=list(set(cell_gene_ids)),
            neighborhood_gene_ids=list(set(neighborhood_gene_ids)),
            batch_size=batch_size,
            pin_memory=pin_memory,
            num_workers=num_workers,
            return_gene=True,
            compute_cosine_with_list=['neighborhood'],
            include_spatial_cell_emb=include_spatial_cell_emb,
            description='GETTING GENE EMBEDDINGS',
            training_genes=training_genes,
        )
    output_gene_embed = {}        
    for gene_id in cell_gene_ids:
        ensg = id_to_ensembl[gene_id]
        output_gene_embed[f"cell_emb_gene{ensg}"] = np.array(torch.cat(
            all_cell_gene_emb_dict[gene_id],
            dim=0).cpu())
        del all_cell_gene_emb_dict[gene_id]
        if include_spatial_cell_emb:
            output_gene_embed[f"spatial_cell_emb_gene{ensg}"] = np.array(torch.cat(
                all_spatial_cell_gene_emb_dict[gene_id],
                dim=0).cpu())
            del all_spatial_cell_gene_emb_dict[gene_id]
    for gene_id in neighborhood_gene_ids:
        ensg = id_to_ensembl[gene_id]
        output_gene_embed[f"neighborhood_emb_gene{ensg}"] = np.array(torch.cat(
            all_neighborhood_gene_emb_dict[gene_id],
            dim=0).cpu())
        del all_neighborhood_gene_emb_dict[gene_id]
    return output_gene_embed


@torch.inference_mode()
def get_average_gene_embed(
    dataset: Dataset,
    model_folder_path: str,
    emb_layer: int | None = None,
    cell_gene_ensembl_id: list = [],
    neighborhood_gene_ensembl_id: list = [],
    batch_size: int = 128,
    pin_memory: bool = False,
    num_workers: int = 12,
    include_spatial_cell_emb: bool = True,
    training_genes='auto',
) -> dict[str, np.ndarray]:
    """
    Retrieve average gene embeddings for each gene per dataset.

    Parameters
    -----------
    dataset:
        Tokenized Hugging Face dataset.
    model_folder_path:
        Path to the folder containing the model config, token dictionary, and
        normalization factors.
    emb_layer:
        Layer for which to retrieve the embedding.
    cell_gene_ensembl_id:
        List with gene IDs for which cell gene embeddings will be retrieved.
    neighborhood_gene_ensembl_id:
        List with gene IDs for which neighborhood gene embeddings will be
        retrieved.
    batch_size:
        Dataloader param.
    pin_memory:
        Dataloader param.
    num_workers:
        Number of workers used.
    include_spatial_cell_emb:
        If `True`, also return average gene embeddings for the spatially
        contextualized cell embedding.
    training_genes:
        Genes the model may be given, as for `embed_dataset`. Requested genes
        that the list leaves out get no embedding (a warning names them).
        The outputs do not record the restriction (the warnings and the INFO
        log name the left-out genes).

    Returns
    -------
    output_average_gene_embed : dict[str, numpy.ndarray]
        Dictionary mapping average embedding/statistics names to numpy arrays.
    """
    # Load token dictionary
    token_dictionary_file_path = Path(model_folder_path) / 'token_dictionary.pkl'
    with open(token_dictionary_file_path, 'rb') as f:
        token_dict = pickle.load(f)

    # Requested genes outside the model's training genes get no embedding
    training_genes = _model_training_genes(model_folder_path, training_genes)
    cell_gene_ensembl_id = _skip_untrained_genes(
        list(cell_gene_ensembl_id), training_genes, 'cell')
    neighborhood_gene_ensembl_id = _skip_untrained_genes(
        list(neighborhood_gene_ensembl_id), training_genes, 'neighborhood')

    neighborhood_gene_ids = [token_dict[ensg] for ensg in neighborhood_gene_ensembl_id]
    cell_gene_ids         = [token_dict[ensg] for ensg in cell_gene_ensembl_id]

    if include_spatial_cell_emb:
        all_cell_gene_emb_per_data_dict, all_neighborhood_gene_emb_per_data_dict, all_spatial_cell_gene_emb_per_data_dict = gene_embed_dataset(
            dataset=dataset,
            model_folder_path=model_folder_path,
            emb_layer=emb_layer,
            cell_gene_ids=list(set(cell_gene_ids)),
            neighborhood_gene_ids=list(set(neighborhood_gene_ids)),
            batch_size=batch_size,
            pin_memory=pin_memory,
            num_workers=num_workers,
            return_gene_per_data=True,
            compute_cosine_with_list=['neighborhood'],
            include_spatial_cell_emb=include_spatial_cell_emb,
            description='GETTING AVERAGE GENE EMBEDDINGS',
            training_genes=training_genes,
        )
    else:
        all_cell_gene_emb_per_data_dict, all_neighborhood_gene_emb_per_data_dict = gene_embed_dataset(
            dataset=dataset,
            model_folder_path=model_folder_path,
            emb_layer=emb_layer,
            cell_gene_ids=list(set(cell_gene_ids)),
            neighborhood_gene_ids=list(set(neighborhood_gene_ids)),
            batch_size=batch_size,
            pin_memory=pin_memory,
            num_workers=num_workers,
            return_gene_per_data=True,
            compute_cosine_with_list=['neighborhood'],
            include_spatial_cell_emb=include_spatial_cell_emb,
            description='GETTING AVERAGE GENE EMBEDDINGS',
            training_genes=training_genes,
        )
    cell_gene_emb_features = []
    cell_gene_emb_counts = []
    if include_spatial_cell_emb:
        spatial_cell_gene_emb_features = []
        spatial_cell_gene_emb_counts = []

    neighborhood_gene_emb_features = []
    neighborhood_gene_emb_counts = []

    for gene_id in cell_gene_ids:
        if gene_id in all_cell_gene_emb_per_data_dict.keys():
            sum_emb = all_cell_gene_emb_per_data_dict[gene_id][0].numpy()
            count_emb = all_cell_gene_emb_per_data_dict[gene_id][1].numpy()
            cell_gene_emb_features.append((sum_emb / count_emb).reshape(1, -1))
            cell_gene_emb_counts.append(count_emb.reshape(1, -1))
        if include_spatial_cell_emb and gene_id in all_spatial_cell_gene_emb_per_data_dict.keys():
            spatial_sum_emb = all_spatial_cell_gene_emb_per_data_dict[gene_id][0].numpy()
            spatial_count_emb = all_spatial_cell_gene_emb_per_data_dict[gene_id][1].numpy()
            spatial_cell_gene_emb_features.append((spatial_sum_emb / spatial_count_emb).reshape(1, -1))
            spatial_cell_gene_emb_counts.append(spatial_count_emb.reshape(1, -1))

    for gene_id in neighborhood_gene_ids:
        if gene_id in all_neighborhood_gene_emb_per_data_dict.keys():
            sum_emb = all_neighborhood_gene_emb_per_data_dict[gene_id][0].numpy()
            count_emb = all_neighborhood_gene_emb_per_data_dict[gene_id][1].numpy()
            neighborhood_gene_emb_features.append((sum_emb / count_emb).reshape(1, -1))
            neighborhood_gene_emb_counts.append(count_emb.reshape(1, -1))

    output_average_gene_embed = {}        

    # Concatenate all features, sums, and counts into single numpy arrays
    if cell_gene_emb_features:
        output_average_gene_embed['cell_gene_emb_average_per_data'] = np.concatenate(cell_gene_emb_features, axis=0)
        output_average_gene_embed['cell_gene_emb_counts_per_data'] = np.concatenate(cell_gene_emb_counts, axis=0)
    else:
        output_average_gene_embed['cell_gene_emb_average_per_data'] =np.array([])
        output_average_gene_embed['cell_gene_emb_counts_per_data'] = np.array([])

    if include_spatial_cell_emb:
        if spatial_cell_gene_emb_features:
            output_average_gene_embed['spatial_cell_gene_emb_average_per_data'] = np.concatenate(spatial_cell_gene_emb_features, axis=0)
            output_average_gene_embed['spatial_cell_gene_emb_counts_per_data'] = np.concatenate(spatial_cell_gene_emb_counts, axis=0)
        else:
            output_average_gene_embed['spatial_cell_gene_emb_average_per_data'] = np.array([])
            output_average_gene_embed['spatial_cell_gene_emb_counts_per_data'] = np.array([])

    if neighborhood_gene_emb_features:
        output_average_gene_embed['neighborhood_gene_emb_average_per_data'] = np.concatenate(neighborhood_gene_emb_features, axis=0)
        output_average_gene_embed['neighborhood_gene_emb_counts_per_data'] = np.concatenate(neighborhood_gene_emb_counts, axis=0)
    else:
        output_average_gene_embed['neighborhood_gene_emb_average_per_data'] = np.array([])
        output_average_gene_embed['neighborhood_gene_emb_counts_per_data'] = np.array([])
    
    return output_average_gene_embed


@torch.inference_mode()
def average_receptor_embedding(
    dataset: Dataset,
    model_folder_path: str,
    emb_layer: int | None = None,
    cell_gene_ensembl_id: list = [],
    neighborhood_gene_ensembl_id: list = [],
    batch_size: int = 128,
    pin_memory: bool = False,
    num_workers: int = 12,
    training_genes='auto',
) -> dict:
    """
    Compute the average embedding for each gene in cell_gene_ensembl_id based on its co-occurrence with genes in neighborhood_gene_ensembl_id.

    For each gene i in cell_gene_ensembl_id and each gene j in neighborhood_gene_ensembl_id, 
    accumulate the sum and count of gene i's embedding when both i and j co-occur in cell and neighborhood, 
    respectively. Return the sum, count, and average for each (i, j) pair.

    With a training-gene list (`training_genes`, as for `embed_dataset`),
    requested genes that the list leaves out get no entry (a warning names
    them).

    Returns
    -------
    result : dict
        Dictionary with keys (i, j) for each gene pair, 
        each containing sum, count, and average embedding for gene i when co-occurring with gene j.
    """
    #check for duplicates
    if len(cell_gene_ensembl_id) != len(set(cell_gene_ensembl_id)):
        raise ValueError("The list cell_gene_ensembl_id has duplication.")
    if len(neighborhood_gene_ensembl_id) != len(set(neighborhood_gene_ensembl_id)):
        raise ValueError("The list neighborhood_gene_ensembl_id has duplication.")

    # Load token dictionary
    token_dictionary_file_path = Path(model_folder_path) / 'token_dictionary.pkl'
    with open(token_dictionary_file_path, 'rb') as f:
        token_dict = pickle.load(f)

    # Requested genes outside the model's training genes get no entry
    training_genes = _model_training_genes(model_folder_path, training_genes)
    cell_gene_ensembl_id = _skip_untrained_genes(
        list(cell_gene_ensembl_id), training_genes, 'cell')
    neighborhood_gene_ensembl_id = _skip_untrained_genes(
        list(neighborhood_gene_ensembl_id), training_genes, 'neighborhood')

    neighborhood_gene_ids = [token_dict[ensg] for ensg in neighborhood_gene_ensembl_id]
    cell_gene_ids         = [token_dict[ensg] for ensg in cell_gene_ensembl_id]
    id_to_ensembl = {v: k for k, v in token_dict.items()}

    # Call gene_embed_dataset with a new flag for receptor averaging
    receptor_sum_count = gene_embed_dataset(
        dataset=dataset,
        model_folder_path=model_folder_path,
        emb_layer=emb_layer,
        cell_gene_ids=cell_gene_ids,
        neighborhood_gene_ids=neighborhood_gene_ids,
        batch_size=batch_size,
        pin_memory=pin_memory,
        num_workers=num_workers,
        return_receptor_average=True,  # This flag should be handled in gene_embed_dataset
        description='GETTING AVERAGE RECEPTOR EMBEDDINGS',
        training_genes=training_genes,
    )

    # receptor_sum_count is expected to be a dict[(cell_gene_id, neighborhood_gene_id, context)] = (sum, count)
    result = {}
    for key, (sum_emb, count_emb) in receptor_sum_count.items():
        if len(key) == 3:  # New format with context ('present' or 'absent')
            cell_id, neigh_id, context = key
            ensg_cell = id_to_ensembl[cell_id]
            ensg_neigh = id_to_ensembl[neigh_id]
            result_key = (ensg_cell, ensg_neigh, context)
        else:  # Old format without context (backward compatibility)
            cell_id, neigh_id = key
            ensg_cell = id_to_ensembl[cell_id]
            ensg_neigh = id_to_ensembl[neigh_id]
            result_key = (ensg_cell, ensg_neigh)
        
        avg_emb = sum_emb.numpy() / count_emb if count_emb > 0 else np.zeros_like(sum_emb.numpy())
        result[result_key] = {
            'sum': sum_emb.numpy(),
            'count': count_emb,
            'average': avg_emb
        }
    return result