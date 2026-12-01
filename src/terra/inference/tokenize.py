import copy
import logging
import os
import pickle
import sys
import yaml
from collections import defaultdict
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

from terra.utils.helper import init_model, load_checkpoint
from terra.datasets.cell_datasets import CellBaseDataset, init_cell_dataset
from terra.datasets.dataloaders import init_dataloader_and_sampler
from terra.masks.block_masking  import BlockMaskCollator
from terra.masks.cell_masking import CellMaskCollator
from terra.tokenizers import cell_tokenizers
from terra.tokenizers.gene_panels import (RANK_REGISTRY_MESSAGE,
                                          gene_panel_used,
                                          resolve_model_registry,
                                          vocabulary_gene_ids)
from terra.tokenizers.training_genes import (GeneExclusionReport,
                                             check_training_genes,
                                             resolve_training_genes)
from terra.utils.embedding import (create_binary_selection_mask,
                                       compute_mean_unmasked_emb,
                                       compute_unmasked_rank_based_weights,
                                       collect_adata_from_folder,
                                       retrieve_gene_emb,
                                       compute_count_mean_cosine_sim,
                                       compute_sum_and_nonzero_count,
                                       batch_rowwise_distances)
from terra.utils.logging import CSVLogger
from typing import Dict, List


logger = logging.getLogger(__name__)


# Optional tokenizer settings that a model config may record under 'data'
# (absent keys keep the tokenizer defaults, i.e. the previous behaviour)
TOKENIZER_CONFIG_KEYS = (
    'stable_rank_ties',
    'rank_tie_break_norm_factor',
    'zero_expr_from_raw_counts',
    'gcrd_basis_target_read_depth',
    'gcrd_target_read_depth_per_gene',
    'seurat_loess_span',
    'eliminate_stored_zeros',
)


def special_tokens_to_read(model_config: dict) -> list[str] | None:
    """
    The special tokens whose values inference reads for a model: its
    `meta.special_tokens`, or all of them (None) when an enabled
    special-token correction mechanism (AdaLN, adversarial classifier, ...)
    may read other values.
    """
    correction = (model_config.get('special_token_correction')
                  or model_config.get('batch_correction') or {})
    if any(isinstance(block, dict) and block.get('enabled', False)
           for block in correction.values()):
        return None
    return list(model_config['meta'].get('special_tokens') or [])


def _normalization_file(model_folder_path: Path | str,
                        model_config: dict,
                        config_key: str,
                        file_name: str,
                        ) -> str | None:
    """
    Path of a normalization artifact of a model: the copy in the model folder
    if it exists, else the path recorded in the model config (`None` if the
    config has none).

    Parameters
    -----------
    model_folder_path:
        Path to the model folder.
    model_config:
        Model config.
    config_key:
        Key of the path in the `data` section of the config.
    file_name:
        File name of the copy in the model folder.

    Returns
    -----------
    path:
        Path of the artifact, or `None`.
    """
    bundled = Path(model_folder_path) / file_name
    if bundled.is_file():
        return str(bundled)
    return model_config['data'].get(config_key)


def cell_neigh_split_is_equal(data_config: dict) -> bool:
    """
    Return the `split_cell_neigh_equally` value of a cell-neighborhood model.

    The index-cell part of the input is `seq_len_cell` tokens in the model
    config: `model_input_size / 2` (equal split, the tokenizer default since
    April 2026) or `model_input_size / (n_neighs + 1)` (the earlier default).
    """
    model_input_size = data_config['model_input_size']
    seq_len_cell = data_config['seq_len_cell']
    n_neighs = data_config.get('n_neighs')
    if seq_len_cell == int(model_input_size / 2):
        return True
    if (n_neighs is not None
            and seq_len_cell == int(model_input_size / (n_neighs + 1))):
        return False
    raise ValueError(
        f"seq_len_cell {seq_len_cell} matches neither cell-neighborhood split "
        f"of model_input_size {model_input_size} with n_neighs {n_neighs} "
        "(model_input_size / 2 or model_input_size / (n_neighs + 1)).")


def tokenize_adata(adata: ad.AnnData,
                   model_folder_path: str,
                   cache_directory_path: str,             
                   nproc: int = 4,
                   processing_mode: Literal['sequential',
                                            'parallel'] = 'parallel',
                   add_neigh_cell_ids: bool = False,
                   use_generator: bool = True,
                   keep_in_memory: bool = False,
                   include_special_tokens: bool = False,
                   gene_panel_gene_ids: list[str] | None = None,
                   return_gene_panel_match: bool = False,
                   training_genes='auto',
                   warn_excluded_genes: bool = True,
                   ) -> Dataset:
    """
    Tokenize an AnnData object based on the parameters in the model config and
    return the tokenized Hugging Face dataset.

    With `include_special_tokens`, a model that reads the gene_panel
    metatoken and was trained with a gene panel registry (its copy in the
    model folder, `terra.tokenizers.gene_panels`) gets the value of the
    registry panel that the data's genes match; data matching no panel get 0
    and an `UnknownGenePanelWarning` (with kept metatokens, all their
    metatokens are then padded). The dataset records the registry in its
    info (`terra.datasets.special_values.dataset_gene_panel_registry`), so
    that a model trained with another registry refuses it.

    Parameters
    -----------
    adata:
        AnnData object to be tokenized.
    model_folder_path:
        Path to the folder containing the model config, token dictionary, and
        normalization factors.
    cache_directory_path:
        Path where the cache is stored during dataset creation.
    nproc:
        Number of processes used.
    processing_mode:
        Mode of processing.
    add_neigh_cell_ids:
        Whether neighbor cell IDs should be stored in tokenized data (used for
        perturbations).
    use_generator:
        Whether to use generator for dataset creation.
    keep_in_memory:
        Whether to keep dataset in memory.
    include_special_tokens:
        Whether to include special tokens in the tokenized output.
    gene_panel_gene_ids:
        Ensembl IDs on which the gene panel is matched instead of
        `adata.var['ensembl_id']` (with a gene panel registry only), e.g. the
        genes of the data before harmonization filtered genes
        (`harmonize_adata(..., return_mapped_gene_ids=True)`).
    return_gene_panel_match:
        If `True`, also return the panel match (`gene_panels.PanelMatch`, or
        `None` if no registry set the gene_panel value).
    training_genes:
        Genes the model may be given (`terra.tokenizers.training_genes`).
        'auto' (default): the model folder's ``training_genes.json`` (models
        trained with a training-gene list); models without one (e.g. the
        released TERRA-96M / TERRA-112M) get all genes. A path to a list
        file (JSON or one Ensembl id per line) uses that list; `None` all
        genes. Genes of `adata` not in the list are left out at tokenization
        (after normalization, like genes outside the vocabulary), with a
        warning: "<N> of <M> genes in this dataset were not present in the
        model's training data and are excluded". `excluded_training_genes`
        returns the full list.
    warn_excluded_genes:
        Warn about the left-out genes (default); the pipeline warns once for
        all samples instead.

    Returns
    -----------
    dataset : datasets.Dataset
        The tokenized data stored in a Hugging Face dataset.
    gene_panel_match : gene_panels.PanelMatch | None
        Only with `return_gene_panel_match`.
    """
    logger.info('STEP 1: LOADING CONFIG...')
    model_config_file_path = Path(model_folder_path) / 'model_config.yaml'
    token_dictionary_file_path = Path(model_folder_path) / 'token_dictionary.pkl'

    # Load model config
    with open(model_config_file_path, 'r') as file:
        model_config = yaml.safe_load(file)

    # Normalization artifacts: the copies in the model folder
    # (<model_folder>/norm_factors.csv and /pf_targets.csv, which training
    # writes there and terra.hub downloads with the model), else the paths
    # recorded in the config at training time (e.g. on the training cluster).
    # If neither exists, nothing is read and a warning notes the fallback.
    # This keeps the inference normalization explicit and matched to how the
    # model was trained -- no silent mismatch.
    norm_factor_file_path = _normalization_file(
        model_folder_path, model_config, 'norm_factor_file_path',
        'norm_factors.csv')
    pf_targets_file_path = _normalization_file(
        model_folder_path, model_config, 'pf_targets_file_path',
        'pf_targets.csv')

    if norm_factor_file_path:
        logger.info("Gene norm factors: reading from "
              f"'{norm_factor_file_path}'.")
    else:
        logger.warning("The model folder has no norm_factors.csv and "
              "'norm_factor_file_path' is not set in the model "
              "config['data'] -> gene-level norm factors will NOT be loaded. "
              "This is correct only if the model uses no gene-level norm "
              "method (e.g. shifted_log / pflog1ppf) and no "
              "'rank_tie_break_norm_factor'.")

    if pf_targets_file_path:
        logger.info("PFlog1pPF: reading FROZEN corpus targets from "
              f"'{pf_targets_file_path}'.")
    else:
        logger.warning("The model folder has no pf_targets.csv and "
              "'pf_targets_file_path' is not set in the model "
              "config['data'] -> PFlog1pPF will use PER-FILE targets. This is "
              "correct only if the model was trained with per-file targets.")

    logger.info('STEP 2: TOKENIZING ANNDATA OBJECT...')
    # Tokenize adata
    tokenizer_kwargs = {}
    # The genes the model may be given (its training genes, if it has a
    # list): the others are left out at tokenization
    restriction, reason = resolve_training_genes(
        training_genes, model_folder_path, model_config)
    if restriction is None:
        logger.info(f'Training genes: {reason}.')
    else:
        with open(token_dictionary_file_path, 'rb') as file:
            vocabulary = vocabulary_gene_ids(pickle.load(file))
        # A list without a gene of the model (e.g. a file of another
        # format), or one that leaves out every gene of the data, would give
        # the model no gene
        check_training_genes(restriction, vocabulary)
        report = GeneExclusionReport.from_adata(adata, restriction,
                                                vocabulary)
        report.check_genes_left()
        if warn_excluded_genes:
            report.warn(
                'the INFO log, or terra.tokenizers.training_genes.'
                'excluded_training_genes(adata, model_folder_path)')
        tokenizer_kwargs['restrict_to_genes'] = restriction.genes
    if include_special_tokens:
        # Read only the special tokens the model uses, so that e.g. an
        # assay-only model can keep its assay token on a new batch
        tokenizer_kwargs['special_tokens'] = special_tokens_to_read(
            model_config)
        if gene_panel_used(model_config):
            # The gene panel registry the model was trained with (its copy
            # in the model folder); without one, the legacy size rule (the
            # tokenizer warns)
            with open(token_dictionary_file_path, 'rb') as file:
                token_dict = pickle.load(file)
            registry = resolve_model_registry(
                model_config, model_folder_path, token_dict)
            if registry is not None:
                if model_config['meta'].get('gt_type') == 'rank':
                    raise ValueError(RANK_REGISTRY_MESSAGE)
                tokenizer_kwargs['gene_panel_registry_path'] = registry.path
    if model_config['data']['tokenizer_type'] == 'cell_neigh':
        Tokenizer = cell_tokenizers.CellNeighborhoodTokenizer
        # Split the input between index cell and neighborhood as in the
        # model's training data (the tokenizer default changed in April 2026)
        tokenizer_kwargs['split_cell_neigh_equally'] = (
            cell_neigh_split_is_equal(model_config['data']))
        if 'aggregate_own_neighbors' in model_config['data']:
            tokenizer_kwargs['aggregate_own_neighbors'] = (
                model_config['data']['aggregate_own_neighbors'])
    elif model_config['data']['tokenizer_type'] == 'cell_graph':
        Tokenizer = cell_tokenizers.CellGraphTokenizer
        if 'pad_empty_neighbors' in model_config['data']:
            tokenizer_kwargs['pad_empty_neighbors'] = (
                model_config['data']['pad_empty_neighbors'])
    tk = Tokenizer(
        nproc=nproc,
        processing_mode=processing_mode,
        model_input_size=model_config['data']['model_input_size'],
        n_neighs=model_config['data']['n_neighs'],
        radius=None,
        delaunay=False,
        rank_cell_norm_method=model_config['data']['rank_cell_norm_method'],
        rank_gene_norm_method=model_config['data']['rank_gene_norm_method'],
        rank_count_norm_method=model_config['data']['rank_count_norm_method'],
        count_cell_norm_method=model_config['data']['count_cell_norm_method'],
        count_gene_norm_method=model_config['data']['count_gene_norm_method'],
        count_count_norm_method=model_config['data']['count_count_norm_method'],
        norm_factor_file_path=norm_factor_file_path,
        pf_targets_file_path=pf_targets_file_path,
        token_dictionary_file_path=token_dictionary_file_path,
        add_neigh_cell_ids=add_neigh_cell_ids,
        include_special_tokens=include_special_tokens,
        # Optional tokenizer settings are read from the model config so that
        # inference tokenizes like the model's training data
        **{key: model_config['data'][key] for key in TOKENIZER_CONFIG_KEYS
           if key in model_config['data']},
        **tokenizer_kwargs)
    dataset_dict = tk._tokenize_adata(
        adata=adata, gene_panel_gene_ids=gene_panel_gene_ids)
    dataset = tk._create_dataset(
        dataset_dict=dataset_dict,
        use_generator=use_generator,
        cache_directory_path=cache_directory_path,
        keep_in_memory=keep_in_memory)

    columns = list(dataset.features.keys())
    columns.remove("cell_id")
    if "cell_ids" in columns:
        # Neighborhood cell-id strings (added when add_neigh_cell_ids=True) can't
        # be torch-formatted; keep them as a plain (output_all_columns) column.
        columns.remove("cell_ids")
    dataset.set_format(
        type="torch",
        columns=columns,
        output_all_columns=True)

    if return_gene_panel_match:
        return dataset, tk.last_gene_panel_match
    return dataset