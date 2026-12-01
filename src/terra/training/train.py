"""
Adapted from Assran, M. et al. Self-supervised learning from images with a 
Joint-Embedding Predictive Architecture. Proc. IEEE Comput. Soc. Conf. Comput.
Vis. Pattern Recognit. 15619–15629 (2023);
https://github.com/facebookresearch/ijepa/blob/main/src/train.py (05.06.2024).
"""

import os
import shutil

"""
# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['SLURM_LOCALID']
except Exception:
    pass
"""

import copy
import logging
import yaml
from datetime import datetime

import datasets
import numpy as np
import pandas as pd
import pickle
import random
import sys
import warnings
import torch
import torch.nn.functional as F
import torch.profiler
from datasets import load_from_disk
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from terra.utils.helper import (build_batch_classifier_head,
                       init_model, init_opt, load_checkpoint,
                       parse_distribution_alignment_kwargs,
                       parse_protein_init_kwargs)
from terra.models.batch_classifier import (
    grad_reverse, mean_pool_cell_embedding)
from terra.models.cycle_consistency import (
    check_swapped_label_range, cycle_consistency_loss, make_swapped_batch,
    special_token_positions)
from terra.models.distribution_alignment import (
    compute_distribution_alignment_loss)
from terra.datasets.cell_datasets import (
    init_cell_dataset, rank_special_value_offset)
from terra.datasets.dataloaders import init_dataloader_and_sampler
from terra.datasets.panel_subsampling import (
    EPOCH as PANEL_STATS_EPOCH, PanelStatsTotals, check_key_placement,
    panel_dependent_normalizations, panel_subsampler_from_config,
    recorded_data_keys, recorded_without_subsampling)
from terra.datasets.special_values import (
    RANK_REGISTRY_MESSAGE, SPECIAL_VALUE_NAMES, check_dataset_registry,
    check_gene_panel_label_range, check_special_value_range,
    special_value_maxima)
from terra.masks.block_masking  import BlockMaskCollator
from terra.masks.cell_masking import CellMaskCollator
from terra.masks.utils import apply_masks, padding_key_masks
from terra.models.utils import repeat_interleave_batch
from terra.tokenizers.gene_panels import (
    REGISTRY_FILE_NAME, GenePanelRegistry, file_sha256,
    gene_panel_label_readers, gene_panel_used, legacy_gene_panel_warning)
from terra.tokenizers.params import reconcile_tokenizer_params
from terra.tokenizers.training_genes import write_run_training_genes
from terra.utils.distributed import init_distributed
from terra.utils.schedulers import (ema_momentum_schedule,
                                    schedule_values_at_step)
from terra.utils.logging import (AverageMeter,
                                     CSVLogger,
                                     grad_logger)


def _all_gather_with_local_grad(
        local: torch.Tensor) -> torch.Tensor:
    """All-gather a per-rank tensor across DDP ranks.

    Gradients flow through THIS rank's contribution only -- other
    ranks' slots are detached values produced by ``dist.all_gather``
    (which has no autograd). This is the standard pattern used by
    MoCo / SimCLR / VICReg / Barlow Twins distributed training:
    each rank computes the loss on the concatenated pool from all
    ranks (so the cov / var statistics see a large effective sample
    size), but backprop only updates the local subset's parameters,
    which is exactly what DDP's all-reduce of gradients then
    averages across ranks.

    Returns ``local`` unchanged when distributed is not initialized
    or world_size == 1.
    """
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return local
    ws = dist.get_world_size()
    if ws == 1:
        return local
    rank = dist.get_rank()
    gathered = [torch.zeros_like(local) for _ in range(ws)]
    dist.all_gather(gathered, local.contiguous())
    # Restore the gradient-tracked local tensor in this rank's slot
    # so backward() can flow through the loss term.
    gathered[rank] = local
    return torch.cat(gathered, dim=0)

def _reduction_device(device: torch.device) -> torch.device:
    """Device of the tensors of a collective: the GPU for NCCL, else CPU."""
    import torch.distributed as dist
    return device if dist.get_backend() == 'nccl' else torch.device('cpu')


def _mean_over_ranks(value: float | torch.Tensor,
                     device: torch.device) -> float:
    """
    Mean of a scalar over the DDP ranks, for logging. A collective: every rank
    must call it at the same step. Without distributed training (or with one
    rank) it returns the value itself.
    """
    import torch.distributed as dist
    value = float(value)
    if not (dist.is_available() and dist.is_initialized()):
        return value
    world_size = dist.get_world_size()
    if world_size == 1:
        return value
    total = torch.tensor(value, dtype=torch.float64,
                         device=_reduction_device(device))
    dist.all_reduce(total)
    return float(total) / world_size


def _meter_average_over_ranks(meter: AverageMeter,
                              device: torch.device) -> float:
    """
    Average of the values an AverageMeter recorded on all DDP ranks (sum of
    the sums over sum of the counts), for logging. A collective, like
    `_mean_over_ranks`; the meter's own average without distributed training.
    """
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return meter.avg
    if dist.get_world_size() == 1:
        return meter.avg
    totals = torch.tensor([meter.sum, meter.count], dtype=torch.float64,
                          device=_reduction_device(device))
    dist.all_reduce(totals)
    return float(totals[0] / totals[1]) if totals[1] > 0 else meter.avg


def _any_over_ranks(flag: torch.Tensor, device: torch.device) -> bool:
    """
    Whether a boolean scalar tensor is true on any DDP rank. A collective,
    like `_mean_over_ranks`, so that all ranks take the same decision; the
    flag itself without distributed training.
    """
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return bool(flag)
    if dist.get_world_size() == 1:
        return bool(flag)
    flag = flag.to(device=_reduction_device(device), dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag)


def _nonfinite_state_entries(state: dict,
                             device: torch.device) -> list[str]:
    """
    Names of the floating-point tensors with NaN or infinite values in a
    (nested) state dict, e.g. of the models and the optimizer, checked with a
    single host synchronization.
    """
    names, finite = [], []

    def collect(obj, name):
        if torch.is_tensor(obj):
            if obj.is_floating_point():
                names.append(name)
                finite.append(torch.isfinite(obj).all().to(device))
        elif isinstance(obj, dict):
            for key, value in obj.items():
                collect(value, f'{name}.{key}' if name else str(key))
        elif isinstance(obj, (list, tuple)):
            for i, value in enumerate(obj):
                collect(value, f'{name}.{i}')

    collect(state, '')
    if not finite:
        return []
    finite = torch.stack(finite).cpu()
    return [name for name, ok in zip(names, finite.tolist()) if not ok]


def _rng_state(device: torch.device) -> dict:
    """
    State of the Python, NumPy, torch CPU and (on GPU) CUDA random number
    generators of this process, in types that `torch.load` reads with
    `weights_only=True`.
    """
    np_state = np.random.get_state(legacy=False)
    return {
        'python': random.getstate(),
        'numpy': {'bit_generator': np_state['bit_generator'],
                  'key': np_state['state']['key'].tolist(),
                  'pos': int(np_state['state']['pos']),
                  'has_gauss': int(np_state['has_gauss']),
                  'gauss': float(np_state['gauss'])},
        'torch': torch.get_rng_state(),
        'cuda': (torch.cuda.get_rng_state(device)
                 if device.type == 'cuda' else None),
    }


def _set_rng_state(state: dict, device: torch.device) -> None:
    """Restore random number generator states saved by `_rng_state`."""
    random.setstate(state['python'])
    np_state = state['numpy']
    np.random.set_state({
        'bit_generator': np_state['bit_generator'],
        'state': {'key': np.asarray(np_state['key'], dtype=np.uint32),
                  'pos': np_state['pos']},
        'has_gauss': np_state['has_gauss'],
        'gauss': np_state['gauss']})
    torch.set_rng_state(state['torch'].cpu())
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'].cpu(), device)


def _load_rng_states(path: str) -> list | None:
    """
    Per-rank random number generator states of a training checkpoint, or
    `None` (with a warning) for checkpoints saved without them. The
    checkpoint is memory-mapped, so its weights are not read again.
    """
    try:
        rng_states = torch.load(
            path, map_location='cpu', mmap=True).get('rng_state')
    except Exception as e:
        logger.warning(
            f"Could not read the random number generator states of "
            f"checkpoint '{path}': {e}.")
        return None
    if rng_states is None:
        warnings.warn(
            f"Checkpoint '{path}' has no random number generator states "
            "(saved by an earlier TERRA version). The resumed run draws its "
            "masks and DataLoader worker seeds as from the start of a run "
            "instead of continuing the random stream of the interrupted "
            "run.", UserWarning, stacklevel=2)
    return rng_states


def _all_gather_objects(obj) -> list:
    """
    ``obj`` of every DDP rank, in rank order (a collective); ``[obj]``
    without distributed training.
    """
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    if dist.get_world_size() == 1:
        return [obj]
    objs = [None] * dist.get_world_size()
    dist.all_gather_object(objs, obj)
    return objs


os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1" # Better error propagation

_GLOBAL_SEED = 0


logger = logging.getLogger(__name__)


def _dataloader_start_method(num_workers: int) -> str | None:
    """
    Start method of the DataLoader workers, set explicitly: 'fork' on Linux
    (and the other platforms where it is Python's default up to 3.13), the
    platform default ('spawn') on macOS and Windows, and `None` without
    workers.

    This is what ran so far: the ``mp.set_start_method('spawn')`` train()
    called never took effect when training from main.py, as
    ``load_from_disk`` had already fixed the default context. From Python
    3.14 the default is 'forkserver', which pickles the dataset into every
    worker in every epoch.
    """
    if num_workers == 0 or sys.platform in ('darwin', 'win32'):
        return None
    return 'fork'


def _grad_global_norm(parameters) -> torch.Tensor:
    """
    Global L2 norm of the gradients of `parameters`, as returned by
    ``clip_grad_norm_``, without modifying them. Computed every step, so it
    uses the same fused (foreach) kernels as ``clip_grad_norm_`` where
    available (PyTorch >= 2.6).
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.)
    if hasattr(torch.nn.utils, 'get_total_norm'):
        return torch.nn.utils.get_total_norm(grads, 2.0)
    norms = [torch.linalg.vector_norm(g.detach(), 2.0) for g in grads]
    return torch.linalg.vector_norm(torch.stack(norms), 2.0)


def broadcast_from_rank0(obj):
    """
    Return rank 0's ``obj`` on every rank (``obj`` unchanged if not
    distributed).
    """
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return obj
    if dist.get_world_size() == 1:
        return obj
    obj_list = [obj]
    dist.broadcast_object_list(obj_list, src=0)
    return obj_list[0]


def resolve_seed(args: dict) -> int:
    """
    Return the training seed from the optional top-level ``seed`` config key.

    Without the key the historical seed ``0`` is used, so existing configs
    train exactly as before. The seed drives the weight initialization, the
    order of the length-grouped sampler and, through the DataLoader worker
    seeds, the masks; replicate runs therefore need different seeds.
    """
    seed = args.get('seed')
    return _GLOBAL_SEED if seed is None else int(seed)


def _check_n_nonzero_lengths(length_lists: list,
                             datasets_: list,
                             file_path: str):
    """
    Raise when a precomputed n_nonzero_tokens list does not have one entry per
    row of the training split it is used with: the sampler would pair lengths
    with the wrong cells, drop cells or index past the split.
    """
    if len(length_lists) != len(datasets_):
        raise ValueError(
            f"The n_nonzero_tokens file '{file_path}' holds "
            f"{len(length_lists)} lists, but there are {len(datasets_)} "
            "training splits.")
    for lengths, dataset in zip(length_lists, datasets_):
        if len(lengths) != len(dataset):
            raise ValueError(
                f"The n_nonzero_tokens list '{file_path}' has {len(lengths)} "
                f"entries, but the training split has {len(dataset)} cells, so "
                "lengths would be paired with the wrong cells. Rebuild the "
                "list from the split it is used with.")


def _gene_panel_registry(args: dict,
                         token_dict: dict,
                         gt_type: str,
                         train_splits: list,
                         ):
    """
    The gene panel registry of a training run (opt-in) and its lookup.

    The registry is `data.gene_panel_registry_path` (or `paths.
    gene_panel_registry_path`); its path and sha256 are recorded in
    `args['data']`, so that `params.yaml` names it. The lookup replaces the
    stored gene_panel values of the training rows by the panel values of
    their batches (`terra.datasets.special_values.GenePanelLookup`); it is
    only built when the model reads the gene panel ('gene_panel' metatoken,
    or `gene_panel_value` as a correction key). Without a registry such a
    model gets a `LegacyGenePanelWarning`.

    Returns
    ----------
    registry, lookup, label_readers:
        The registry (`None` without one), the lookup (`None` unless the
        model reads the gene panel with a registry), and the correction
        mechanisms reading `gene_panel_value`
        (`gene_panel_label_readers`).

    Raises
    ----------
    ValueError:
        For a recorded sha256 without a path or with another file, a rank
        model reading the gene panel with a registry, or training data
        tokenized with another registry.
    """
    data = args['data']
    path = (data.get('gene_panel_registry_path')
            or (args.get('paths') or {}).get('gene_panel_registry_path'))
    configured_sha256 = data.get('gene_panel_registry_sha256')
    label_readers = gene_panel_label_readers(args)
    reads_gene_panel = ('gene_panel' in (args['meta']['special_tokens'] or [])
                        or bool(label_readers))
    registry = None
    if path is None:
        if configured_sha256:
            raise ValueError(
                "data.gene_panel_registry_sha256 is set, but "
                "data.gene_panel_registry_path is not: give the registry "
                "file.")
    else:
        registry = GenePanelRegistry.load(path, token_dict)
        if configured_sha256 and configured_sha256 != registry.sha256:
            raise ValueError(
                f"The gene panel registry '{path}' has sha256 "
                f"{registry.sha256[:12]}, but the config records "
                f"data.gene_panel_registry_sha256 {configured_sha256[:12]}: "
                "the file changed.")
        data['gene_panel_registry_path'] = str(path)
        data['gene_panel_registry_sha256'] = registry.sha256
        logger.info(
            f"Gene panel registry '{path}' ({registry.n_panels} panels, "
            f"values {registry.base} to {registry.max_value}, sha256 "
            f"{registry.sha256[:12]}).")
    # Data tokenized with a registry hold its panel values
    for split in train_splits:
        check_dataset_registry(split, None if registry is None
                               else registry.sha256)
    if registry is None:
        if reads_gene_panel:
            legacy_gene_panel_warning(
                'The model reads the gene_panel metatoken',
                'Set data.gene_panel_registry_path.')
        return None, None, label_readers
    if not reads_gene_panel:
        logger.warning(
            "A gene panel registry is configured, but the model does not read "
            "the gene panel ('gene_panel' metatoken or gene_panel_value as a "
            "correction key): it is recorded and copied, but not used.")
        return registry, None, label_readers
    if gt_type == 'rank':
        raise ValueError(RANK_REGISTRY_MESSAGE)
    lookup = registry.lookup(
        token_dict, on_unknown='raise',
        labels_read_by=[name for name, _, _ in label_readers])
    return registry, lookup, label_readers


def _check_panel_subsampling(args: dict,
                             tokenizer_type: str,
                             sampling_strategy,
                             use_sampler: bool) -> None:
    """
    Refuse the options gene-panel subsampling (`data.panel_subsample`) does
    not work with, and warn when the length-grouped sampler is off.
    """
    unsupported = []
    if tokenizer_type != 'cell_graph':
        unsupported.append(f"data.tokenizer_type '{tokenizer_type}' (only "
                           "'cell_graph' is supported)")
    if sampling_strategy is not None:
        unsupported.append(f"data.sampling_strategy '{sampling_strategy}'")
    if gene_panel_used(args):
        unsupported.append(
            "the gene panel as a model input (the 'gene_panel' metatoken, or "
            'an enabled correction mechanism reading gene_panel_value): a '
            'subsampled row would carry the value of its full panel')
    norms = panel_dependent_normalizations(
        args.get('data'), (args.get('meta') or {}).get('gt_type'))
    if norms:
        unsupported.append(
            f"{', '.join(norms)} (normalized by sums over a cell's genes: "
            'each kept value or gene order of a subsampled row would carry '
            'its full panel; use per-gene normalizations such as '
            'shifted_log)')
    if unsupported:
        raise ValueError('data.panel_subsample is not supported with '
                         + '; '.join(unsupported) + '.')
    if not use_sampler:
        warnings.warn(
            'data.panel_subsample with data.use_sampler false: the '
            'length-grouped sampler, which sorts the rows of each epoch by '
            'their subsampled lengths, is not used, so trimmed masks keep '
            'fewer gene tokens.', UserWarning, stacklevel=3)


def _panel_subsampling_resume_mismatch(run_folder: str,
                                       panel_subsampler) -> str | None:
    """
    The error of a resumed run whose gene-panel subsampling (on, off and the
    values of `data.panel_subsample*`) differs from the one its run folder's
    `params.yaml` records (off for runs started before the option existed,
    and for a record that a TERRA without the option wrote from a config with
    the keys), or `None`. A folder without a readable `params.yaml` is not
    checked.
    """
    path = os.path.join(run_folder, 'params.yaml')
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as f:
            recorded = yaml.safe_load(f) or {}
    except (OSError, ValueError, yaml.YAMLError) as e:
        logger.warning(
            f"Could not read '{path}' ({type(e).__name__}), so the gene-panel "
            "subsampling of the run is not checked against this run's.")
        return None
    recorded_data = (recorded.get('data') if isinstance(recorded, dict)
                     else None)
    before = recorded_data_keys(recorded_data)
    now = (panel_subsampler.as_data_keys() if panel_subsampler is not None
           else {})
    # A TERRA without the option dumped the keys of its config (without
    # panel_subsample_rng) and trained without subsampling
    ignored = recorded_without_subsampling(recorded_data)
    if before == now:
        if ignored:
            logger.warning(
                f"'{path}' sets data.panel_subsample: true without "
                'data.panel_subsample_rng: a TERRA without gene-panel '
                'subsampling wrote it, which ignored the keys and trained '
                'without subsampling. The run resumes without it.')
        return None
    if ignored:
        return (f"'{path}' sets data.panel_subsample: true without "
                'data.panel_subsample_rng: a TERRA without gene-panel '
                'subsampling wrote it, which ignored the panel_subsample keys '
                'and trained the run without subsampling. Resume it with '
                'data.panel_subsample: false (or without the keys), or train '
                'into a new folder.')

    def describe(keys):
        if not keys:
            return 'off'
        return '{' + ', '.join(f'{key}: {value!r}'
                               for key, value in keys.items()) + '}'

    return (f"The run folder '{run_folder}' was trained with gene-panel "
            f'subsampling {describe(before)}, but this run has '
            f'{describe(now)}: resume with the same data.panel_subsample* '
            'keys, or train into a new folder.')


def _panel_subsample_batch_log(udata: dict,
                               masks_enc,
                               masks_pred,
                               n_special_tokens: int,
                               padded_masks: bool) -> dict:
    """
    Token use of a collated batch under gene-panel subsampling, counted on
    the CPU tensors before the transfer: the lengths of the context and
    target lists (trimmed: their length; padded: the valid entries per
    cell), the gene tokens per cell (after `sample_segments`), and the share
    of them that are context or target entries (metatokens excluded).
    """
    tokens = udata['tokens']
    n_cells = max(int(tokens.shape[0]), 1)
    n_genes = int((tokens[:, n_special_tokens:] != 0).sum())
    lengths, gene_entries = [0.0, 0.0], 0
    for i, (masks, valid_key) in enumerate((
            (masks_enc, 'masks_enc_valid'), (masks_pred, 'masks_pred_valid'))):
        valid = udata.get(valid_key) if padded_masks else None
        for k, mask in enumerate(masks):
            genes = mask >= n_special_tokens
            if valid is not None:
                genes = genes & valid[k]
            gene_entries += int(genes.sum())
            if k == 0:
                lengths[i] = (float(valid[0].sum()) / n_cells
                              if valid is not None else float(mask.shape[-1]))
    return {
        'panel_subsample/context_len': lengths[0],
        'panel_subsample/target_len': lengths[1],
        'panel_subsample/gene_tokens_per_cell': n_genes / n_cells,
        'panel_subsample/mask_token_use': (gene_entries / n_genes
                                           if n_genes else 0.0),
    }


def _panel_subsample_summary(totals: PanelStatsTotals) -> str:
    """One line of the statistics of the rows `totals` counted."""
    means = totals.means()
    return (f"{totals.n_rows} rows, {means['applied']:.3f} of them "
            f"subsampled (mean keep fraction {means['keep_fraction']:.3f}, "
            f"floor raised in {means['floor_raised']:.3f}); read gene tokens "
            f"kept {means['read_genes_kept']:.3f}; per subsampled row "
            f"{means['emptied_neighbours']:.4f} emptied neighbours and "
            f"{means['short_segments']:.4f} short segments")


def train(args: dict,
          train_dataset: datasets.Dataset,
          resume_preempt: bool = False,
          save_folder_path: str | None = None,
          LOCAL_RANK: int | None = None,
          WORLD_RANK: int | None = None,
          ):
    """
    Train model.

    Parameters
    -----------
    args:
        Dictionary containing the hyperparams from the config file.
    train_dataset:
        Train split of the Hugging Face dataset.
    resume_preempt:
        If `True`, resume a preempted job.
    save_folder_path:
        Path for saving model artifacts.
    LOCAL_RANK:
        Local rank of the process.
    WORLD_RANK:
        World rank of the process.
    """
    # `wandb` ships in the optional ``[train]`` extra. Import it lazily here so
    # that merely importing ``terra.training`` (e.g. for ``decode``) does not
    # require it; it is only needed to actually run training.
    try:
        import wandb
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Training requires `wandb`. Install the training extra with "
            "`pip install terra-st[train]`."
        ) from exc

    # Set random seeds (optional top-level `seed` config key; 0 if absent)
    seed = resolve_seed(args)
    logger.info(f'Random seed: {seed}.')
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False # set to True for reproducibility
    torch.backends.cudnn.benchmark = True # set to False for reproducibility

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # Set device
    if not torch.cuda.is_available():
        device = torch.device('cpu')
    elif LOCAL_RANK is not None:
        device = torch.device(f"cuda:{LOCAL_RANK}")
    elif LOCAL_RANK is None:
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)

    # Load params from config file
    dataset_name = args['data']['dataset_name']
    token_dict_folder_path = args['data']['token_dict_folder_path']
    tokenizer_type = args['data']['tokenizer_type']
    seq_len_cell = args['data']['seq_len_cell']
    seq_len_neighborhood = args['data']['seq_len_neighborhood']
    n_segments = args['data']['n_segments']
    sampling_strategy = args['data']['sampling_strategy']
    batch_size = args['data']['batch_size']
    num_workers = args['data']['num_workers']
    pin_memory = args['data']['pin_memory']

    if 'sep_gene_tokens_neb' in args['data'].keys():
        sep_gene_tokens_neb = args['data']['sep_gene_tokens_neb']
    else:
        sep_gene_tokens_neb = False

    if 'nz_spc' in args['data'].keys():
        nz_spc = args['data']['nz_spc']
    else:
        nz_spc = False

    if 'use_sampler' in args['data'].keys():
        use_sampler = args['data']['use_sampler']
    else:
        use_sampler = False
    if 'mega_batch_mult_max' in args['data'].keys():
        mega_batch_mult_max = args['data']['mega_batch_mult_max']
    else:
        mega_batch_mult_max = 1000
    # Gene-panel subsampling of the training rows (opt-in,
    # data.panel_subsample; None when off). Its keys are checked also when
    # it is off (only their names), so a misspelt key, or one outside the
    # data section, cannot go unnoticed
    check_key_placement(args)
    panel_subsampler = panel_subsampler_from_config(
        args['data'], seed=seed, seq_len_cell=seq_len_cell)

    add_cls = args['meta']['add_cls']
    gt_type = args['meta']['gt_type']
    count_encoding = args['meta']['count_encoding']
    n_value_bins = args['meta']['n_value_bins']
    if 'cell_pos_enc' in args['meta'].keys():
        cell_pos_enc = args['meta']['cell_pos_enc']
    else:
        cell_pos_enc = 'segment'
    enc_depth = args['meta']['enc_depth'] 
    enc_emb_dim = args['meta']['enc_emb_dim']    
    pred_depth = args['meta']['pred_depth']
    pred_emb_dim = args['meta']['pred_emb_dim']
    if 'num_heads' in args['meta'].keys():
        num_heads = args['meta']['num_heads']
    else:
        num_heads = 8
    if 'mlp_ratio' in args['meta'].keys():
        mlp_ratio = args['meta']['mlp_ratio']
    else:
        mlp_ratio = 4.0
    if 'loss_fn_type' in args['meta'].keys():
        loss_fn_type = args['meta']['loss_fn_type']
    else:
        loss_fn_type = 'l1'
    if 'predict_gene' in args['meta'].keys():
        predict_gene = args['meta']['predict_gene']
    else:
        predict_gene = True
    if 'pos_learnable' in args['meta'].keys():
        pos_learnable = args['meta']['pos_learnable']
    else:
        pos_learnable = False
    special_tokens = args['meta']['special_tokens']
    use_bfloat16 = args['meta']['use_bfloat16']
    use_flash_attention = args['meta']['use_flash_attention']
    attention_backend = args['meta'].get('attention_backend', 'auto')
    use_layer_norm = args['meta']['use_layer_norm']
    if 'new_spc' in args['meta'].keys():
        new_spc = args['meta']['new_spc']
    else:
        new_spc = False
    if 'excl_spc_from_loss' in args['meta'].keys():
        excl_spc_from_loss = args['meta']['excl_spc_from_loss']
    else:
        excl_spc_from_loss = False

    if 'target_enc_layer_norm' in args['meta'].keys():
        target_enc_layer_norm = args['meta']['target_enc_layer_norm']
    else:
        target_enc_layer_norm = False
    if 'mlp_bias' in args['meta'].keys():
        mlp_bias = args['meta']['mlp_bias']
    else:
        mlp_bias = True

    # Optional Laplacian PE hyperparameters. Only consumed when
    # cell_pos_enc == 'laplacian'; harmlessly ignored otherwise.
    laplacian_k = args['meta'].get('laplacian_k', 8)
    laplacian_sigma = float(args['meta'].get('laplacian_sigma', 1.0))

    # Optional RoPE 2D hyperparameters. Only consumed when
    # cell_pos_enc == 'rope'. ``rope_freq_scale`` defaults to math.pi
    # (in init_model) which gives ~one full oscillation per neighborhood
    # if coords are normalized to [-1, 1] -- tune to your tissue scale:
    # the tokenizers give micrometres, for which about pi / (largest
    # neighbor distance in um) avoids aliasing (warned about otherwise).
    rope_freq_scale = args['meta'].get('rope_freq_scale', None)
    rope_rotation_augment = bool(
        args['meta'].get('rope_rotation_augment', True))
    # Opt-in: compute the phases of the coordinate position encodings
    # ('coord', 'polar', 'polar+alibi', 'rope') in float32 also under bf16
    # autocast. Off by default, as the released models were trained.
    fp32_position_encoding = bool(
        args['meta'].get('fp32_position_encoding', False))
    # Opt-in: attention query rows without any valid key (e.g. a cell whose
    # context is only padding, without a metatoken) output zeros instead of
    # NaN, whatever the attention kernel. Off by default.
    zero_fully_masked_attention_rows = bool(
        args['meta'].get('zero_fully_masked_attention_rows', False))

    # Optional batch-correction kwargs (off by default; existing
    # behavior preserved). Two independent features:
    #   adaln: per-batch AdaLN modulation inside the encoder + predictor
    #   adv_classifier: gradient-reversal batch classifier on the cell
    #                   embedding (DANN-style)
    # Both read the per-cell batch label directly from the
    # ``batch_value`` column that the dataset (CellGraphDataset /
    # CellNeighborhoodDataset) exposes in every item.
    # Accept either ``special_token_correction`` (new, recommended
    # name -- decoupled from ``special_tokens`` in the input
    # sequence) or ``batch_correction`` (legacy alias).
    bc_cfg = (
        args.get('special_token_correction', None)
        or args.get('batch_correction', None)
        or {}
    )

    # SHARED multi-key spec at the top of the bc_cfg block. Each
    # mechanism inherits unless it provides its own ``keys`` /
    # ``n_classes`` / ``offsets``. This is what lets you write the
    # routing once and have AdaLN + adv_classifier +
    # distribution_alignment + cycle_consistency + special_token_moe
    # all use the same set of metadata fields.
    from terra.models.batch_labels import (
        extract_batch_label as _xb,
        extract_batch_labels as _xbs,
        resolve_label_spec as _rspec,
    )
    shared_spec = _rspec(bc_cfg)
    shared_keys = shared_spec['keys']
    shared_n_classes = shared_spec['n_classes']
    shared_offsets = shared_spec['offsets']
    if shared_keys:
        logger.info(
            f"[special_token_correction] shared spec: "
            f"keys={shared_keys}, n_classes={shared_n_classes}, "
            f"offsets={shared_offsets}. All mechanisms inherit "
            "unless they specify their own keys.")

    # Legacy single-key fallback for backward compat with the
    # previous ``batch_label_key`` API.
    shared_batch_label_key = bc_cfg.get('batch_label_key', None)
    shared_batch_label_offset = int(
        bc_cfg.get('batch_label_offset', 0))
    if shared_batch_label_key is not None and not shared_keys:
        # Promote the legacy single-key fields into the shared list.
        shared_keys = [shared_batch_label_key]
        shared_offsets = [shared_batch_label_offset]
        if bc_cfg.get('n_batches') is not None:
            shared_n_classes = [int(bc_cfg['n_batches'])]

    adaln_kwargs = bc_cfg.get('adaln', None)
    if adaln_kwargs and not adaln_kwargs.get('enabled', False):
        adaln_kwargs = None
    elif adaln_kwargs is not None:
        adaln_kwargs = dict(adaln_kwargs)
        # Resolve per-mechanism spec with fallback to shared.
        ad_spec = _rspec(adaln_kwargs, shared={
            'keys': shared_keys,
            'n_classes': shared_n_classes,
            'offsets': shared_offsets,
        })
        if ad_spec['keys']:
            adaln_kwargs.setdefault('keys', ad_spec['keys'])
            adaln_kwargs.setdefault('n_classes', ad_spec['n_classes'])
            adaln_kwargs.setdefault('offsets', ad_spec['offsets'])
        else:
            # Single-key legacy path: still require n_batches.
            adaln_kwargs.setdefault(
                'n_batches', bc_cfg.get('n_batches'))
            if adaln_kwargs.get('n_batches') is None:
                raise ValueError(
                    "adaln.enabled=True requires either a multi-key "
                    "spec (keys/n_classes/offsets) at the mechanism "
                    "or shared level, or the legacy n_batches scalar.")
        # Validate scope upfront so a typo blows up at config-load time.
        scope = str(adaln_kwargs.get('scope', 'both')).lower()
        if scope not in ('encoder', 'predictor', 'both'):
            raise ValueError(
                "adaln.scope must be one of "
                f"'encoder', 'predictor', 'both' (got {scope!r}).")
        adaln_kwargs['scope'] = scope

    # Read-Depth-Aware (RDA) conditioning (scFoundation-style).
    # Reads top-level ``rda`` config; encoder-only (no predictor
    # wiring). Disabled by default; zero-init makes RDA-at-step-0 a
    # no-op even when enabled.
    rda_kwargs = args.get('rda', None)
    if rda_kwargs and not rda_kwargs.get('enabled', False):
        rda_kwargs = None
    elif rda_kwargs is not None:
        rda_kwargs = dict(rda_kwargs)

    # Special-token MoE predictor head. Adds a summed per-slot
    # zero-init learnable bias on top of the predictor output,
    # routed by one or more values columns (e.g. batch slot,
    # assay slot, or both). Accepts both the new ``special_token_moe``
    # block name and the legacy ``protocol_moe`` block name for
    # backward compat.
    moe_kwargs = bc_cfg.get('special_token_moe', None)
    if moe_kwargs is None:
        moe_kwargs = bc_cfg.get('protocol_moe', None)
    if moe_kwargs and not moe_kwargs.get('enabled', False):
        moe_kwargs = None
    elif moe_kwargs is not None:
        moe_kwargs = dict(moe_kwargs)
        # Resolve multi-key spec with fallback to shared. This lets
        # MoE inherit the same ``keys`` / ``n_classes`` / ``offsets``
        # used by adaln / adv_classifier / dist_align / cycle when
        # the top-level shared spec is set.
        moe_spec = _rspec(moe_kwargs, shared={
            'keys': shared_keys,
            'n_classes': shared_n_classes,
            'offsets': shared_offsets,
        })
        if moe_spec['keys']:
            # MoE uses ``routing_keys`` / ``n_experts`` /
            # ``routing_offsets`` internally for backward compat
            # with the original protocol_moe API. Translate from
            # the unified spec.
            moe_kwargs.setdefault('routing_keys', moe_spec['keys'])
            moe_kwargs.setdefault('n_experts', moe_spec['n_classes'])
            moe_kwargs.setdefault('routing_offsets', moe_spec['offsets'])
        # After resolution, MoE needs SOMETHING to route by: either
        # ``routing_keys`` (metadata, recommended), ``routing_indices``
        # (sequence columns, legacy), or the singular variants.
        has_routing = any(
            moe_kwargs.get(name) is not None for name in (
                'routing_keys', 'routing_key',
                'routing_indices', 'routing_index',
            )
        )
        if not has_routing:
            raise ValueError(
                "special_token_moe.enabled=True requires a routing "
                "spec. Set one of:\n"
                "  - special_token_correction.keys (shared, "
                "recommended), or\n"
                "  - special_token_moe.routing_keys (metadata field "
                "names), or\n"
                "  - special_token_moe.routing_indices (values "
                "column ints, legacy).")
        if moe_kwargs.get('n_experts') is None:
            raise ValueError(
                "special_token_moe.enabled=True requires n_experts "
                "(scalar for single-slot or list for multi-slot). "
                "If using shared spec, set "
                "special_token_correction.n_classes.")

    # Cycle-consistency: re-encode each minibatch with random batch
    # labels and penalize the MSE between original and swapped
    # outputs. Encourages batch-invariant encoder features.
    cycle_kwargs = bc_cfg.get('cycle_consistency', None)
    if cycle_kwargs and not cycle_kwargs.get('enabled', False):
        cycle_kwargs = None
    elif cycle_kwargs is not None:
        cycle_kwargs = dict(cycle_kwargs)
        cy_spec = _rspec(cycle_kwargs, shared={
            'keys': shared_keys,
            'n_classes': shared_n_classes,
            'offsets': shared_offsets,
        })
        if cy_spec['keys']:
            cycle_kwargs.setdefault('keys', cy_spec['keys'])
            cycle_kwargs.setdefault('n_classes', cy_spec['n_classes'])
            cycle_kwargs.setdefault('offsets', cy_spec['offsets'])
        else:
            cycle_kwargs.setdefault(
                'n_batches', bc_cfg.get('n_batches'))
            if cycle_kwargs.get('n_batches') is None:
                raise ValueError(
                    "cycle_consistency.enabled=True requires either "
                    "a multi-key spec (keys/n_classes/offsets) or "
                    "the legacy n_batches scalar.")
    lambda_cycle = float(
        (cycle_kwargs or {}).get('lambda_cycle', 0.0)
    ) if cycle_kwargs else 0.0
    cycle_swap_fraction = float(
        (cycle_kwargs or {}).get('swap_fraction', 1.0)
    ) if cycle_kwargs else 0.0
    # Multi-key cycle spec; falls back to single-key legacy
    # n_batches with the FIRST shared key (or the legacy
    # batch_label_key, or None for the values[:,0] fallback).
    if cycle_kwargs and cycle_kwargs.get('keys'):
        cycle_keys = list(cycle_kwargs['keys'])
        cycle_n_classes_per_key = list(cycle_kwargs['n_classes'])
        cycle_offsets = list(cycle_kwargs['offsets'])
    elif cycle_kwargs:
        # Prefer the new shared multi-key spec's first slot when the
        # user set ``special_token_correction.keys`` but only used
        # legacy single-key ``n_batches`` in cycle. Fall back to the
        # legacy ``batch_label_key`` field, then to None (values[:,0]).
        if shared_keys:
            cycle_keys = [shared_keys[0]]
            cycle_offsets = [shared_offsets[0]]
        else:
            cycle_keys = [shared_batch_label_key]
            cycle_offsets = [shared_batch_label_offset]
        cycle_n_classes_per_key = [int(cycle_kwargs['n_batches'])]
    else:
        cycle_keys = []
        cycle_n_classes_per_key = []
        cycle_offsets = []

    adv_classifier_kwargs = bc_cfg.get('adv_classifier', None)
    if adv_classifier_kwargs and not adv_classifier_kwargs.get(
            'enabled', False):
        adv_classifier_kwargs = None
    elif adv_classifier_kwargs is not None:
        adv_classifier_kwargs = dict(adv_classifier_kwargs)
        # Resolve multi-key spec with fallback to shared.
        adv_spec = _rspec(adv_classifier_kwargs, shared={
            'keys': shared_keys,
            'n_classes': shared_n_classes,
            'offsets': shared_offsets,
        })
        if adv_spec['keys']:
            adv_classifier_kwargs.setdefault('keys', adv_spec['keys'])
            adv_classifier_kwargs.setdefault(
                'n_classes', adv_spec['n_classes'])
            adv_classifier_kwargs.setdefault(
                'offsets', adv_spec['offsets'])
        else:
            adv_classifier_kwargs.setdefault(
                'n_batches', bc_cfg.get('n_batches'))
            if adv_classifier_kwargs.get('n_batches') is None:
                raise ValueError(
                    "adv_classifier.enabled=True requires either a "
                    "multi-key spec (keys/n_classes/offsets) or the "
                    "legacy n_batches scalar.")

    lambda_adv = float(
        (adv_classifier_kwargs or {}).get('lambda_adv', 0.1))
    grl_alpha = float(
        (adv_classifier_kwargs or {}).get('grl_alpha', 1.0))

    # Optional distribution-alignment (CORAL / MMD) loss between
    # batches in each minibatch. Non-adversarial alternative to the
    # batch classifier -- no arms race, no collapse attractor.
    dist_align_kwargs = parse_distribution_alignment_kwargs(args)
    lambda_align = float(
        (dist_align_kwargs or {}).get('lambda', 0.0)
    ) if dist_align_kwargs else 0.0

    # Optional protein-embedding initialization for the gene-token
    # embedding layer (UCE-style: frozen ESM matrix + learnable
    # projection). Enabled by a top-level `protein_init` block in the
    # config; absent or `enabled: false` falls back to the default
    # learnable nn.Embedding.
    protein_init_kwargs = parse_protein_init_kwargs(args)

    n_contexts = args['mask']['n_contexts']
    n_targets = args['mask']['n_targets']
    block_masking = args['mask']['block_masking']
    cell_masking = args['mask']['cell_masking']
    context_mask_size = args['mask']['context_mask_size']
    target_mask_size = args['mask']['target_mask_size']
    per_block_mask_ratio = args['mask']['per_block_mask_ratio']
    if 'restrict_special_attention' in args['mask'].keys():
        restrict_special_attention = args['mask']['restrict_special_attention']
    else:
        restrict_special_attention = False
    if 'special_token_pad_ratio' in args['mask'].keys():
        special_token_pad_ratio = args['mask']['special_token_pad_ratio']
    else:
        special_token_pad_ratio = 0.0
    if 'sample_segments' in args['mask'].keys():
        sample_segments = args['mask']['sample_segments']
    else:
        sample_segments = False
    targets_list = args['mask']['targets_list']
    # Opt-in: pad context/target masks to the longest cell in the batch
    # instead of trimming them to the shortest (see BlockMaskCollator)
    pad_masks_to_batch_max = args['mask'].get('pad_masks_to_batch_max', False)
    # Opt-in: every cell with more than this many gene tokens keeps at least
    # this many of them in the context (0: previous behaviour, where a cell
    # with 1-2 gene tokens has all of them as targets)
    min_context_genes = int(args['mask'].get('min_context_genes', 0))

    warmup = args['optimization']['warmup']
    num_epochs = args['optimization']['epochs']
    if isinstance(args['optimization']['ema'], list):
       ema = args['optimization']['ema']
    else:
       ema = [args['optimization']['ema'], 1]
    start_lr = args['optimization']['start_lr']
    lr = args['optimization']['lr']
    final_lr = args['optimization']['final_lr']
    wd = float(args['optimization']['weight_decay'])
    final_wd = float(args['optimization']['final_weight_decay'])
    ipe_scale = args['optimization']['ipe_scale'] # scheduler scale factor
    clip_grad = args['optimization']['clip_grad']
    if 'lambda_var' in args['optimization'].keys():
        lambda_var = args['optimization']['lambda_var']
    else:
        lambda_var = 0.
    if 'lambda_cov' in args['optimization'].keys():
        lambda_cov = args['optimization']['lambda_cov']
    else:
        lambda_cov = 0.
    # VICReg granularity:
    #   'token' (default, I-JEPA convention): each gene-token embedding
    #           counts as one sample. N = total gene tokens in minibatch.
    #   'cell'  (original VICReg convention): mean-pool gene tokens per
    #           cell first, then apply var/cov on the (B, D) cell-level
    #           embedding. One sample per cell. Aligned with the
    #           adversarial classifier / distribution alignment recipe.
    vicreg_granularity = str(args['optimization'].get(
        'vicreg_granularity', 'token')).lower()
    if vicreg_granularity not in ('token', 'cell'):
        raise ValueError(
            "optimization.vicreg_granularity must be 'token' or 'cell' "
            f"(got {vicreg_granularity!r}).")
    if lambda_var > 0 or lambda_cov > 0:
        # Note: this fires BEFORE init_distributed() so we can't
        # reference world_size here. The DDP-aware cell-mode
        # diagnostic (and the rank-deficiency sanity check) live
        # below init_distributed.
        logger.info(
            f"[VICReg] lambda_var={lambda_var}, lambda_cov={lambda_cov}, "
            f"granularity='{vicreg_granularity}'. Computed on encoder "
            "output, gene tokens only, float32-cast for numerical "
            "stability under bfloat16 autocast.")

    log_freq = args['state']['log_freq']
    checkpoint_freq = args['state']['checkpoint_freq']
    checkpoint_freq_iter = args['state']['checkpoint_freq_iter']
    write_tag = args['state']['write_tag']
    load_model = args['state']['load_checkpoint'] or resume_preempt
    r_file = args['state']['read_checkpoint']
    load_folder_path = args['state']['folder_path']
    # Opt-in to the previous behaviour of silently training from scratch
    # when the checkpoint cannot be loaded
    allow_checkpoint_load_failure = args['state'].get(
        'allow_checkpoint_load_failure', False)
    use_profiler = args['state'].get('use_profiler', False)

    # Without precomputed lists, the cell datasets take the lengths from the
    # (split) datasets; compact datasets (terra.datasets.compact) derive them
    # for the layout read from their segment lengths, so the lists are
    # optional
    n_nonzero_tokens = None
    epoch_n_nonzero_tokens = ([None] * len(train_dataset)
                              if isinstance(train_dataset, list) else None)
    if args['data'].get('precomputed_epoch_n_nonzero_tokens'):
        if not isinstance(train_dataset, list):
            # (a NameError before)
            raise ValueError(
                "data.precomputed_epoch_n_nonzero_tokens holds one list per "
                "epoch split; it needs data.precomputed_epoch_splits.")
        with open(args['data']['precomputed_epoch_n_nonzero_tokens'], "rb") as f:
            epoch_n_nonzero_tokens = pickle.load(f)
        _check_n_nonzero_lengths(
            epoch_n_nonzero_tokens,
            (train_dataset if isinstance(train_dataset, list)
             else [train_dataset] * len(epoch_n_nonzero_tokens)),
            args['data']['precomputed_epoch_n_nonzero_tokens'])
    elif args['data'].get('precomputed_n_nonzero_tokens'):
        with open(args['data']['precomputed_n_nonzero_tokens'], "rb") as f:
            n_nonzero_tokens = pickle.load(f)
        _check_n_nonzero_lengths(
            [n_nonzero_tokens], [train_dataset],
            args['data']['precomputed_n_nonzero_tokens'])

    # Load token dict and get token dict-specfic params
    with open(token_dict_folder_path, 'rb') as file:
        token_dict = pickle.load(file)
    vocab_size = len(token_dict)
    # Inject the loaded token_dict into protein_init_kwargs so the
    # encoder can align ESM rows to TERRA token IDs.
    if protein_init_kwargs is not None:
        protein_init_kwargs['token_dict'] = token_dict
    #n_special_values = sum(
    #    1 for key in token_dict if "spv" in key) # this only works now because of the dummy special values
    n_special_values = args['data']['n_special_values']
    max_special_tokens = sum(
        1 for key in token_dict if "cls" in key) + sum(
        1 for key in token_dict if "spt" in key)

    # Gene panel registry (opt-in): the gene_panel metatoken carries the
    # panel of the row's batch instead of the legacy size rule's value
    train_splits = (train_dataset if isinstance(train_dataset, list)
                    else [train_dataset])
    gene_panel_registry, gene_panel_lookup, gene_panel_label_readers_ = (
        _gene_panel_registry(args, token_dict, gt_type, train_splits))
    if panel_subsampler is not None:
        _check_panel_subsampling(args, tokenizer_type, sampling_strategy,
                                 use_sampler)
        logger.info(f'Gene-panel subsampling of the training rows: '
                    f'{panel_subsampler}.')

    # Define tokenizer-specific params: with add_cls, CLS tokens (index cell
    # and neighborhood for cell_neigh, one per cell for cell_graph) precede
    # the special tokens. The cell_neigh branch compared with
    # 'cell_neighborhood', a name the datasets do not accept, so add_cls was
    # silently ignored for cell_neigh.
    if tokenizer_type == 'cell_neigh':
        if add_cls:
            special_tokens = ['cls_0', 'cls_1'] + special_tokens
    elif tokenizer_type == 'cell_graph':
        if add_cls:
            special_tokens = [
                f'cls_{i}' for i in range(n_segments)] + special_tokens
    if add_cls:
        # The datasets read every special token from per-cell
        # `<token>_value` (and, except for rank models, `<token>_token`)
        # columns, which the TERRA tokenizers do not write for CLS tokens
        required = [
            f'{token}_{field}' for token in special_tokens
            if token.startswith('cls_')
            for field in (('value',) if gt_type == 'rank'
                          else ('token', 'value'))]
        for d in (train_dataset if isinstance(train_dataset, list)
                  else [train_dataset]):
            columns = getattr(d, 'column_names', None)
            missing = [c for c in required
                       if columns is not None and c not in columns]
            if missing:
                raise ValueError(
                    f"meta.add_cls needs the dataset columns {missing}, "
                    "which the TERRA tokenizers do not write; set "
                    "add_cls: false.")

    # Get token sequence length and number of special tokens
    n_special_tokens = len(special_tokens)
    seq_len = seq_len_cell + seq_len_neighborhood + n_special_tokens

    # Cycle consistency: the encoder sees a cell's metadata label (e.g.
    # `batch_value`) through its special token (e.g. `batch`), and through
    # AdaLN only if the encoder's AdaLN reads the key. Swapping the metadata
    # field alone therefore left the encoder input unchanged (zero loss), so
    # the swapped labels are also written into the special tokens.
    cycle_positions = special_token_positions(cycle_keys, special_tokens)
    # Keys the encoder reads directly (AdaLN), besides their special tokens
    encoder_adaln_keys = (
        list(adaln_kwargs.get('keys') or [])
        if adaln_kwargs and adaln_kwargs['scope'] in ('encoder', 'both')
        else [])
    if cycle_kwargs is not None and lambda_cycle > 0:
        unreachable = [
            key for key, position in zip(cycle_keys, cycle_positions)
            if key is not None and position is None
            and key not in encoder_adaln_keys]
        if unreachable:
            message = (
                f"cycle_consistency keys {unreachable} have no special "
                f"token in the input sequence (special_tokens "
                f"{special_tokens}) and are not read by the encoder's "
                "AdaLN, so swapping them cannot change the encoder output.")
            if len(unreachable) == len(cycle_keys):
                raise ValueError(message)
            logger.warning(message)
        if gt_type == 'rank':
            # Swapped labels are written into the special token ids
            token_offset = rank_special_value_offset(vocab_size)
            check_swapped_label_range(
                cycle_keys, cycle_n_classes_per_key, cycle_offsets,
                cycle_positions, n_labels=vocab_size - token_offset,
                label_description=(
                    f"special value token ids of the token dictionary "
                    f"(token ids {token_offset} to {vocab_size - 1})"))
        elif nz_spc:
            # Swapped labels index the special value embedding
            check_swapped_label_range(
                cycle_keys, cycle_n_classes_per_key, cycle_offsets,
                cycle_positions, n_labels=n_special_values + 2,
                label_description=(
                    f"special values of the model (n_special_values "
                    f"{n_special_values} + 2)"))

    # Metatoken values beyond the model's special value table fail at the
    # first batch holding them (IndexError on CPU, device-side assert on
    # GPU): check the training rows now, on every rank (no process group
    # exists yet). The gene panel lookup feeds only registry values and 0.
    metatoken_names = [name for name in args['meta']['special_tokens']
                       if name in SPECIAL_VALUE_NAMES]
    if metatoken_names:
        check_special_value_range(
            metatoken_names,
            special_value_maxima(train_splits, [
                name for name in metatoken_names
                if not (name == 'gene_panel'
                        and gene_panel_lookup is not None)]),
            gt_type=gt_type, nz_spc=nz_spc,
            n_special_values=n_special_values, vocab_size=vocab_size,
            gene_panel_max_value=(gene_panel_lookup.max_value
                                  if gene_panel_lookup is not None
                                  else None))
    if gene_panel_lookup is not None:
        check_gene_panel_label_range(
            gene_panel_label_readers_, gene_panel_registry.base,
            gene_panel_registry.n_panels)
        # Every training row needs a panel (raises otherwise); the panels of
        # the training rows are recorded, so that inference reads panels the
        # model never saw (e.g. only in held-out batches) as unknown
        rows_per_panel = {}
        for split in train_splits:
            summary = gene_panel_lookup.for_dataset(split).check(split)
            for panel_id, rows in summary['rows_per_panel'].items():
                rows_per_panel[panel_id] = rows_per_panel.get(
                    panel_id, 0) + rows
        args['data']['gene_panel_training_panel_ids'] = sorted(
            rows_per_panel)
        logger.info(
            f"Gene panels of the training rows ({len(rows_per_panel)} of "
            f"{gene_panel_registry.n_panels}): {rows_per_panel}.")

    multiprocessing_context = _dataloader_start_method(num_workers)

    # Initialize torch distributed backend
    world_size, rank = init_distributed()
    logger.info(f'Initialized (rank/world-size) {rank}/{world_size}.')
    if rank > 0:
        logger.setLevel(logging.ERROR)

    # VICReg cell-mode DDP behavior + sample-size sanity check.
    # The variance hinge is well-conditioned at any N>=2, so we
    # ONLY all-gather across ranks when lambda_cov > 0 (cov is the
    # sample-hungry term). When cov is off, each rank computes the
    # variance loss on its own local batch and DDP all-reduces the
    # gradient -- equivalent in expectation to global var and saves
    # the extra communication round.
    if vicreg_granularity == 'cell' and (
            lambda_var > 0 or lambda_cov > 0):
        if lambda_cov > 0:
            logger.info(
                "[VICReg] cell mode + lambda_cov>0: per-cell "
                "embeddings are all-gathered across DDP ranks so "
                f"the cov estimator sees effective_N = "
                f"world_size ({world_size}) * batch_size "
                f"({batch_size}) = {world_size * batch_size} "
                "samples. Watch vicreg/n_samples in WandB.")
        else:
            logger.info(
                "[VICReg] cell mode + lambda_cov=0 (variance "
                "hinge only): no cross-rank gather, var loss is "
                f"computed per-rank on local batch_size ({batch_size}) "
                "samples; DDP all-reduces the gradient.")

    # In 'cell' granularity with lambda_cov > 0, the covariance
    # loss requires the effective sample count to exceed the
    # feature dimension; otherwise the empirical cov is
    # rank-deficient and the off-diagonal gradient is noise. The
    # previous failure mode here was silent: training would appear
    # to run but the encoder learned nothing useful. Hard-error so
    # misconfigured runs fail loud. To override (e.g. you know you
    # need lambda_cov for variance regularization context even at
    # small N), set ``vicreg_allow_underdetermined_cov: True`` in
    # the optimization block.
    if vicreg_granularity == 'cell' and lambda_cov > 0:
        effective_n = world_size * batch_size
        allow_underdetermined = bool(args['optimization'].get(
            'vicreg_allow_underdetermined_cov', False))
        if effective_n <= enc_emb_dim and not allow_underdetermined:
            raise ValueError(
                "VICReg cell-mode covariance loss is statistically "
                "ill-posed at the configured scale: "
                f"effective_N = world_size ({world_size}) * "
                f"batch_size ({batch_size}) = {effective_n}, but "
                f"enc_emb_dim = {enc_emb_dim}. The empirical "
                f"covariance matrix (D x D = {enc_emb_dim}x{enc_emb_dim}) "
                "has rank at most effective_N - 1, so its "
                "off-diagonal entries are dominated by sampling "
                "noise. Fix one of:\n"
                f"  (1) Increase world_size or batch_size so that "
                f"world_size * batch_size > {enc_emb_dim} (ideally "
                f">= {2 * enc_emb_dim}).\n"
                "  (2) Set optimization.vicreg_granularity: 'token' "
                "(thousands of samples, well-conditioned).\n"
                "  (3) Set optimization.lambda_cov: 0 (keep the "
                "variance hinge, drop the decorrelation term).\n"
                "  (4) Set "
                "optimization.vicreg_allow_underdetermined_cov: "
                "True to suppress this check (you accept noisy "
                "cov gradients)."
            )
        if effective_n <= enc_emb_dim and allow_underdetermined:
            logger.warning(
                f"[VICReg] cell mode with effective_N={effective_n} "
                f"<= enc_emb_dim={enc_emb_dim}: cov estimate is "
                "rank-deficient. Proceeding because "
                "vicreg_allow_underdetermined_cov=True. The cov "
                "gradient may be noisy.")

    # Create folder to store artifacts
    if not save_folder_path:
        artifact_folder_path = os.path.join(
            os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))), "artifacts")
        current_timestamp = (
            datetime.now().strftime("%d%m%Y_%H%M%S") +
            f"_{datetime.now().microsecond // 1000:03d}")
        save_folder_path = os.path.join(artifact_folder_path,
                                        dataset_name,
                                        current_timestamp)
    # All ranks use rank 0's folder. Ranks > 0 are not given a folder by
    # main.py and built their own timestamped one, so resuming from
    # '<folder>/<write_tag>-latest.pth.tar' (read_checkpoint: null) reloaded
    # only rank 0 while the other ranks silently restarted from scratch.
    save_folder_path = broadcast_from_rank0(save_folder_path)
    if rank==0:
        os.makedirs(save_folder_path, exist_ok=True)
    # A run folder (e.g. of a resumed run) that holds another gene panel
    # registry: its checkpoints were trained with other panel values. Checked
    # on every rank, so that all ranks stop together.
    run_registry_path = os.path.join(save_folder_path, REGISTRY_FILE_NAME)
    if gene_panel_registry is not None and os.path.exists(run_registry_path):
        if file_sha256(run_registry_path) != gene_panel_registry.sha256:
            raise ValueError(
                f"The run folder '{save_folder_path}' holds a "
                f"{REGISTRY_FILE_NAME} with another sha256 than the "
                f"configured registry '{gene_panel_registry.path}' "
                f"({gene_panel_registry.sha256[:12]}): its checkpoints were "
                "trained with other gene panel values. Resume with that "
                "registry, or train into a new folder.")
    elif gene_panel_registry is None and os.path.exists(run_registry_path):
        logger.warning(
            f"The run folder '{save_folder_path}' holds a "
            f"{REGISTRY_FILE_NAME}, but no gene panel registry is configured: "
            "the model config will record none, and inference ignores the "
            "file.")
    # A resumed run keeps the gene-panel subsampling its run folder's
    # params.yaml records (on or off, and its values): rank 0 reads the file
    # before it is written again below, and every rank stops with its answer
    if load_model:
        panel_mismatch = (
            _panel_subsampling_resume_mismatch(save_folder_path,
                                               panel_subsampler)
            if rank == 0 else None)
        panel_mismatch = broadcast_from_rank0(panel_mismatch)
        if panel_mismatch:
            raise ValueError(panel_mismatch)
    # Recorded in params.yaml with every value it uses (configs without the
    # option are saved as they are)
    if panel_subsampler is not None:
        args['data'].update(panel_subsampler.as_data_keys())

    # Record the normalization-artifact source paths under args['data'] so they
    # are saved in the model config (allow them to be configured under 'data'
    # or a top-level 'paths' section). These let inference re-apply the SAME
    # normalization the model was trained with.
    for _src_key in ('norm_factor_file_path', 'pf_targets_file_path'):
        args['data'][_src_key] = (
            args['data'].get(_src_key)
            or args.get('paths', {}).get(_src_key))

    # Check the config against the tokenizer settings recorded with the
    # dataset and record them in it: inference tokenizes new data with the
    # saved config's settings
    reconcile_tokenizer_params(args['data'])

    # The training-gene list (vocabulary genes expressed in the training
    # cells, from the train-only norm factors, or data.training_genes_file_
    # path): rank 0 writes it into the run folder as training_genes.json,
    # params.yaml records it, and inference leaves the other genes out by
    # default. Without a list training continues (a warning says why) and
    # inference uses all genes. Every rank checks a list the run folder
    # already holds (a resumed run never changes its list). A run that
    # resumes or starts from a checkpoint gets no new list (status
    # 'not_written'): a run started before training-gene lists keeps being
    # evaluated with all genes unless a list is added when asked
    # (terra-reproducibility make_training_gene_list.py).
    args['data']['training_genes'] = write_run_training_genes(
        args['data'], token_dict, train_dataset, save_folder_path,
        write=(rank == 0), resumed=bool(load_model))

    # Store config file with model
    if rank==0:
        dump = os.path.join(save_folder_path, 'params.yaml')
        with open(dump, 'w') as f:
            yaml.dump(args, f)

        # Copy the normalization artifacts INTO the model folder so inference
        # finds them by name (<model_folder>/norm_factors.csv and
        # /pf_targets.csv) and applies the same normalization as training.
        # pf_targets is optional: per-file-trained models have none, and
        # inference then correctly falls back to per-file targets.
        for _src_key, _dst_name in (
                ('norm_factor_file_path', 'norm_factors.csv'),
                ('pf_targets_file_path', 'pf_targets.csv')):
            _src = args['data'].get(_src_key)
            if _src and os.path.exists(_src):
                shutil.copyfile(
                    _src, os.path.join(save_folder_path, _dst_name))
                logger.info(
                    f"Copied normalization artifact '{_src}' -> "
                    f"{os.path.join(save_folder_path, _dst_name)}.")
            elif _src:
                logger.warning(
                    f"'{_src_key}' = '{_src}' does not exist; NOT copied into "
                    "the model folder -- inference may mismatch training.")

        # The gene panel registry travels with the model: inference reads
        # <model_folder>/gene_panel_registry.json. The bytes that were loaded
        # are written (atomically, as the other ranks may check the file),
        # so the copy has the sha256 recorded in params.yaml.
        if gene_panel_registry is not None:
            gene_panel_registry.write_copy(run_registry_path)
            logger.info(
                f"Copied the gene panel registry '{gene_panel_registry.path}' "
                f"-> {run_registry_path}.")

    # Define log/checkpointing paths
    log_file = os.path.join(save_folder_path, f'{write_tag}_r{rank}.csv')
    save_path = os.path.join(save_folder_path,
                             f'{write_tag}' + '-ep{epoch}.pth.tar')
    latest_path = os.path.join(save_folder_path, f'{write_tag}-latest.pth.tar')
    load_path = None
    if load_model:
        # read_checkpoint is a file in state.folder_path or, if that is not
        # set, in the run folder (os.path.join(None, ...) raised a TypeError)
        load_path = os.path.join(
            load_folder_path or save_folder_path,
            r_file) if r_file is not None else latest_path

    # Initialize csv logger
    #if rank==0:
    #    csv_logger = CSVLogger(log_file,
    #                       ('%d', 'epoch'),
    #                       ('%d', 'itr'),
    #                       ('%.5f', 'loss'),
    #                       ('%.5f', 'mask-A'),
    #                       ('%.5f', 'mask-B'),
    #                       ('%d', 'time (ms)'))

    # Initialize encoder, predictor and target encoder
    encoder, predictor = init_model(
        gt_type=gt_type,
        count_encoding=count_encoding,
        n_value_bins=n_value_bins,
        cell_pos_enc=cell_pos_enc,
        device=device,
        vocab_size=vocab_size,
        seq_len=seq_len,
        n_special_tokens=n_special_tokens,
        n_segments=n_segments,
        n_special_values=n_special_values,
        enc_emb_dim=enc_emb_dim,
        enc_depth=enc_depth,
        pred_emb_dim=pred_emb_dim,
        pred_depth=pred_depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        use_flash_attention=use_flash_attention,
        attention_backend=attention_backend,
        use_layer_norm=use_layer_norm,
        sep_gene_tokens_neb=sep_gene_tokens_neb,
        predict_gene=predict_gene,
        pos_learnable=pos_learnable,
        nz_spc=nz_spc,
        new_spc=new_spc,
        mlp_bias=mlp_bias,
        protein_init_kwargs=protein_init_kwargs,
        laplacian_k=laplacian_k,
        laplacian_sigma=laplacian_sigma,
        rope_freq_scale=rope_freq_scale,
        rope_rotation_augment=rope_rotation_augment,
        adaln_kwargs=adaln_kwargs,
        rda_kwargs=rda_kwargs,
        special_token_moe_kwargs=moe_kwargs,
        fp32_position_encoding=fp32_position_encoding,
        zero_fully_masked_attention_rows=zero_fully_masked_attention_rows)
    # Build the adversarial batch classifier head (returns None when
    # disabled, so default training is unchanged).
    batch_classifier = build_batch_classifier_head(
        adv_classifier_kwargs, embed_dim=enc_emb_dim, device=device)
    # The target encoder only computes targets: eval mode (with RoPE
    # rotation augmentation it otherwise drew random rotations; no other
    # module behaves differently, all dropout rates are 0)
    target_encoder = copy.deepcopy(encoder).eval()

    if pad_masks_to_batch_max:
        # Padded mask entries are only excluded from attention and from the
        # JEPA loss; reject settings that would consume them elsewhere
        unsupported = {
            'block_masking: false': not block_masking,
            'n_contexts != 1 or n_targets != 1': (
                n_contexts != 1 or n_targets != 1),
            f"cell_pos_enc '{cell_pos_enc}'": cell_pos_enc in (
                'alibi', 'polar+alibi'),
            'VICReg (lambda_var/lambda_cov > 0)': (
                lambda_var > 0 or lambda_cov > 0),
            'adversarial batch classifier': batch_classifier is not None,
            'distribution alignment': (
                dist_align_kwargs is not None and lambda_align > 0),
            'cycle consistency': (
                cycle_kwargs is not None and lambda_cycle > 0),
        }
        unsupported = [name for name, used in unsupported.items() if used]
        if unsupported:
            raise ValueError(
                'mask.pad_masks_to_batch_max is not supported with: '
                f'{", ".join(unsupported)}.')
        # Without metatokens in the context (none configured, or padded), a
        # cell whose gene tokens are all targets (1-2 gene tokens at ratio
        # 0.6) has no valid context entry: its attention rows are fully
        # masked, which gives NaN unless such rows are zeroed
        # (mask.allow_empty_context: true skips this check, e.g. to test the
        # non-finite stop)
        if ((n_special_tokens == 0 or special_token_pad_ratio > 0)
                and not zero_fully_masked_attention_rows
                and not args['mask'].get('allow_empty_context', False)):
            raise ValueError(
                'mask.pad_masks_to_batch_max without metatokens in every '
                'context (meta.special_tokens empty, or '
                'mask.special_token_pad_ratio > 0) requires '
                'meta.zero_fully_masked_attention_rows: true. Without it, a '
                'cell with 1-2 gene tokens has no context entry, and the NaN '
                'of its fully masked attention rows stops training.')

    # Initialize mask collator
    if block_masking:
       mask_collator = BlockMaskCollator(
            n_targets=n_targets,
            n_contexts=n_contexts,
            n_segments=n_segments,
            seq_len_cell=seq_len_cell,
            seq_len_neighborhood=seq_len_neighborhood,
            n_special_tokens=n_special_tokens,
            per_block_mask_ratio=per_block_mask_ratio,
            sample_segments=sample_segments,
            sample_gene_masks=True,
            restrict_special_attention=restrict_special_attention,
            special_token_pad_ratio=special_token_pad_ratio,
            pad_masks_to_batch_max=pad_masks_to_batch_max,
            min_context_genes=min_context_genes)
    elif cell_masking:
       mask_collator = CellMaskCollator(
            n_targets=n_targets,
            n_contexts=n_contexts,
            n_segments=n_segments,
            seq_len_cell=seq_len_cell,
            seq_len_neighborhood=seq_len_neighborhood,
            n_special_tokens=n_special_tokens,
            per_block_mask_ratio=per_block_mask_ratio,
            targets_list=targets_list)
    
    # Initialize train and test datasets, dataloaders and samplers
    if isinstance(train_dataset, list):
        train_cell_datasets = []
        for d, nz in zip(train_dataset, epoch_n_nonzero_tokens):
            cell_d = init_cell_dataset(
                dataset=d,
                vocab_size=vocab_size,
                seq_len_cell=seq_len_cell,
                seq_len_neighborhood=seq_len_neighborhood,
                tokenizer_type=tokenizer_type,
                gt_type=gt_type,
                cell_pos_enc=cell_pos_enc,
                special_tokens=special_tokens,
                sampling_strategy=sampling_strategy,
                n_nonzero_tokens_list=nz,
                include_cell_id=False,
                sep_gene_tokens_neb=sep_gene_tokens_neb,
                nz_spc=nz_spc,
                truncate_neighbors=args['data'].get('truncate_neighbors', False),
                tokenized_seq_len_cell=args['data'].get('tokenized_seq_len_cell', None),
                gene_panel_lookup=gene_panel_lookup,
                panel_subsampler=panel_subsampler)
            train_cell_datasets.append(cell_d)

    else:
        train_cell_dataset = init_cell_dataset(
            dataset=train_dataset,
            vocab_size=vocab_size,
            seq_len_cell=seq_len_cell,
            seq_len_neighborhood=seq_len_neighborhood,
            tokenizer_type=tokenizer_type,
            gt_type=gt_type,
            cell_pos_enc=cell_pos_enc,
            special_tokens=special_tokens,
            sampling_strategy=sampling_strategy,
            n_nonzero_tokens_list=n_nonzero_tokens,
            include_cell_id=False,
            sep_gene_tokens_neb=sep_gene_tokens_neb,
            nz_spc=nz_spc,
            truncate_neighbors=args['data'].get('truncate_neighbors', False),
            tokenized_seq_len_cell=args['data'].get('tokenized_seq_len_cell', None),
            gene_panel_lookup=gene_panel_lookup,
            panel_subsampler=panel_subsampler)

    if isinstance(train_dataset, list):
        train_loaders = []
        train_samplers = []
        for cell_d in train_cell_datasets:
            train_loader, train_sampler = init_dataloader_and_sampler(
                cell_dataset=cell_d,
                batch_size=batch_size,
                distributed=use_sampler,
                world_size=world_size,
                rank=rank,
                collate_fn=mask_collator,
                pin_memory=pin_memory,
                num_workers=num_workers,
                drop_last=True,
                prefetch_factor=(4 if num_workers > 0 else None),
                # Workers are made at every iter(), so they copy the cell
                # dataset with its epoch (gene-panel subsampling refuses
                # persistent workers, which would keep their first copy)
                persistent_workers=False,
                multiprocessing_context=multiprocessing_context,
                mega_batch_mult_max=mega_batch_mult_max,
                seed=seed)
            train_loaders.append(train_loader)
            train_samplers.append(train_sampler)

    else:
        train_loader, train_sampler = init_dataloader_and_sampler(
            cell_dataset=train_cell_dataset,
            batch_size=batch_size,
            distributed=use_sampler,
            world_size=world_size,
            rank=rank,
            collate_fn=mask_collator,
            pin_memory=pin_memory,
            num_workers=num_workers,
            drop_last=True,
            prefetch_factor=(4 if num_workers > 0 else None),
            # Workers are made at every iter(), so they copy the cell dataset
            # with its epoch (gene-panel subsampling refuses persistent
            # workers, which would keep their first copy)
            persistent_workers=False,
            multiprocessing_context=multiprocessing_context,
            mega_batch_mult_max=mega_batch_mult_max,
            seed=seed)

    if panel_subsampler is not None:
        # The epoch reaches the workers only because they copy the dataset
        # when each epoch's iterator is made
        for loader in (train_loaders if isinstance(train_dataset, list)
                       else [train_loader]):
            if getattr(loader, 'persistent_workers', False):
                raise ValueError(
                    'data.panel_subsample needs DataLoader workers that are '
                    'made again in every epoch: persistent workers keep the '
                    "cell dataset's first epoch.")

    logger.info(f"Length of train loader: {len(train_loader)}.")
    ipe = len(train_loader)

    # Initialize optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        use_bfloat16=use_bfloat16)

    # Add adversarial batch classifier head params to the optimizer.
    # Use a separate param group so its weight decay can be controlled
    # independently if needed; for now apply the same WD as the
    # encoder's weight-decay group, and no-WD for biases / 1-D params.
    if batch_classifier is not None:
        cls_decay_params, cls_no_decay_params = [], []
        for n, p in batch_classifier.named_parameters():
            if 'bias' in n or p.dim() == 1:
                cls_no_decay_params.append(p)
            else:
                cls_decay_params.append(p)
        if cls_decay_params:
            optimizer.add_param_group({'params': cls_decay_params})
        if cls_no_decay_params:
            optimizer.add_param_group({
                'params': cls_no_decay_params,
                'WD_exclude': True,
                'weight_decay': 0,
            })
        logger.info(
            f"Added {len(cls_decay_params)} decay + "
            f"{len(cls_no_decay_params)} no-decay param groups for the "
            "adversarial batch classifier head.")
    
    #encoder = torch.compile(encoder)
    #predictor = torch.compile(predictor)

    if use_profiler and WORLD_RANK == 0:

        def trace_handler(p):
            cpu_output = p.key_averages(group_by_stack_n=5).table(
                sort_by="cpu_time_total", row_limit=100)
            logger.info(f"Profiler CPU output: {cpu_output}.")
            gpu_output = p.key_averages(group_by_stack_n=5).table(
                sort_by="cuda_time_total", row_limit=100)
            logger.info(f"Profiler CPU output: {cpu_output}.")
            logger.info(f"Profiler GPU output: {gpu_output}.")
            p.export_chrome_trace(
                os.path.join(
                    save_folder_path,
                    "profiler_logs/trace_" + str(p.step_num) + ".json"))

        profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=10,
                warmup=1,
                active=3,
                repeat=1),
            on_trace_ready=trace_handler,
            record_shapes=False,
            profile_memory=False,
            with_stack=True,
        )
        profiler.start()

    encoder = DistributedDataParallel(
        encoder,
        static_graph=True,
        device_ids=[LOCAL_RANK],
        output_device=LOCAL_RANK,
        gradient_as_bucket_view=True,
        broadcast_buffers=False)
    predictor = DistributedDataParallel(
        predictor,
        static_graph=True,
        device_ids=[LOCAL_RANK],
        output_device=LOCAL_RANK,
        gradient_as_bucket_view=True,
        broadcast_buffers=False)
    for p in target_encoder.parameters():
        p.requires_grad = False
    # Wrap the adversarial batch classifier in DDP too so its grads
    # are reduced across ranks. None when adv classifier is disabled.
    if batch_classifier is not None:
        batch_classifier = DistributedDataParallel(
            batch_classifier,
            static_graph=True,
            device_ids=[LOCAL_RANK],
            output_device=LOCAL_RANK,
            gradient_as_bucket_view=True,
            broadcast_buffers=False)

    # Define momentum schedule (with ipe_scale < 1 it stays at ema[1] after
    # its end; the generator used to run out and stop training)
    momentum_scheduler = ema_momentum_schedule(
        ema, iterations_per_epoch=ipe, num_epochs=num_epochs,
        ipe_scale=ipe_scale)

    # The schedules span ipe_scale * epochs; log where training actually ends
    # them (ipe_scale > 1: before final_lr / final_weight_decay / ema[1])
    end_values = schedule_values_at_step(
        step=ipe*num_epochs, iterations_per_epoch=ipe, num_epochs=num_epochs,
        warmup=warmup, start_lr=start_lr, ref_lr=lr, final_lr=final_lr,
        wd=wd, final_wd=final_wd, ema=ema, ipe_scale=ipe_scale)
    logger.info(
        f"Schedules at the last training step (ipe_scale {ipe_scale}): "
        f"lr {end_values['lr']:.4g} (final_lr {final_lr:.4g}), weight decay "
        f"{end_values['weight_decay']:.4g} (final {final_wd:.4g}), EMA "
        f"momentum {end_values['ema_momentum']:.6f} (final {ema[1]}).")

    start_epoch = 0
    rng_states = None
    # Load training checkpoint
    if load_model:
        try:
            encoder, predictor, target_encoder, optimizer, scaler, start_epoch, iter_number = load_checkpoint(
                device=device,
                r_path=load_path,
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                opt=optimizer,
                scaler=scaler)
            checkpoint_loaded = True
        except RuntimeError as e:
            if not allow_checkpoint_load_failure:
                raise
            # Start like a fresh run, including its random streams
            logger.warning(
                f'{e}. Continuing WITHOUT the checkpoint (randomly '
                'initialized modules, epoch 0).')
            start_epoch, iter_number, checkpoint_loaded = 0, None, False
        for _ in range(start_epoch*ipe):
            scheduler.step()
            wd_scheduler.step()
            next(momentum_scheduler)
            #mask_collator.step()
        # Every rank loads the same checkpoint; make sure they all resume
        # from the same epoch
        start_epochs = _all_gather_objects((start_epoch, iter_number))
        if len(set(start_epochs)) > 1:
            raise RuntimeError(
                "The ranks resumed from different epochs (epoch, iteration "
                f"checkpoint per rank: {start_epochs}).")
        rng_states = (_load_rng_states(load_path) if checkpoint_loaded
                      else None)
        if rng_states is not None and len(rng_states) != world_size:
            logger.warning(
                f"The checkpoint holds the random number generator states "
                f"of {len(rng_states)} ranks, but the run has {world_size}; "
                "they are not restored.")
            rng_states = None

    def save_checkpoint(epoch, iter_number=None):
        save_dict = {'encoder': encoder.state_dict(),
                     'predictor': predictor.state_dict(),
                     'target_encoder': target_encoder.state_dict(),
                     'opt': optimizer.state_dict(),
                     'scaler': None if scaler is None else scaler.state_dict(),
                     'epoch': epoch,
                     'zero_epoch_tracking': True,
                     # Over all ranks (every rank saves a checkpoint here)
                     'loss': _meter_average_over_ranks(loss_meter, device),
                     'batch_size': batch_size,
                     'world_size': world_size,
                     'lr': lr,
                     # Random number generator states of every rank, so a
                     # resumed run continues the random stream
                     'rng_state': _all_gather_objects(_rng_state(device))}
        if iter_number is not None:
            save_dict['iter_number'] = iter_number
        # Never overwrite a checkpoint with a non-finite state (every rank
        # saves a checkpoint here, so all ranks stop together)
        nonfinite = _nonfinite_state_entries(
            {key: save_dict[key] for key in (
                'encoder', 'predictor', 'target_encoder', 'opt')}, device)
        if _any_over_ranks(torch.tensor(bool(nonfinite)), device):
            raise FloatingPointError(
                f"Non-finite model or optimizer state at epoch {epoch} on at "
                f"least one rank (this rank: {nonfinite[:5] or 'none'}"
                f"{' ...' if len(nonfinite) > 5 else ''}). The checkpoint "
                "was not saved.")
        if rank == 0:
            # '-latest', which a resume reads with read_checkpoint: null,
            # holds end-of-epoch states only. A resume restarts the epoch of
            # its checkpoint at iteration 0 with the schedules of the epoch
            # start (load_checkpoint): from a mid-epoch state it would train
            # the epoch's first iterations twice, with LR, weight decay and
            # EMA momentum set back, while from the end of the previous
            # epoch it continues like the uninterrupted run. Mid-epoch
            # states are snapshots in their '-ep{epoch}_{k}' files only.
            if iter_number is None:
                # Write to a temporary file and rename it, so that a job
                # killed while saving keeps the previous checkpoint instead
                # of leaving a truncated file that fails to load on resume
                torch.save(save_dict, f'{latest_path}.tmp')
                os.replace(f'{latest_path}.tmp', latest_path)
            if (epoch + 1) % checkpoint_freq == 0:
                if iter_number is None:
                    torch.save(save_dict, save_path.format(epoch=f'{epoch}'))
                else:
                    torch.save(save_dict, save_path.format(epoch=f'{epoch}_{iter_number}'))

    # Flag for the one-time Laplacian PE diagnostic. Using a flag
    # rather than `epoch == 0 and itr == 0` so it still fires when
    # training is resumed from a checkpoint (where start_epoch != 0).
    _laplacian_diag_logged = False

    # One-shot runtime sanity check for VICReg cell mode. Same
    # rationale as _laplacian_diag_logged: survives checkpoint resume.
    _vicreg_runtime_checked = False

    # Reset the function-level one-shot flag for the adv_classifier
    # range check. Without this, a second invocation of ``train()``
    # in the same Python process (e.g. notebook re-runs / unit
    # tests) would skip the range check against a freshly-built
    # classifier, masking config mismatches at startup. The AdaLN
    # range-check flag lives on the encoder/predictor instances,
    # which are re-created on each call to ``train()``, so they
    # don't need this dance.
    if hasattr(train, '_adv_range_logged'):
        train._adv_range_logged = False

    # Continue the random streams of the checkpointed run (masks, segment
    # counts, metatoken drops, DataLoader worker seeds), after the start-up
    # seeding and the model initialization
    if rng_states is not None:
        _set_rng_state(rng_states[rank], device)
        logger.info('Restored the random number generator states of the '
                    'checkpoint.')

    # Run training loop
    for epoch in range(start_epoch, num_epochs):
        logger.info(f"Epoch {epoch}")
        if isinstance(train_dataset, list):
            logger.info(f"Using train loader and sampler from epoch {epoch}.")
            train_loader = train_loaders[epoch]
            train_sampler = train_samplers[epoch] 

        # Update distributed dataloader epoch
        train_sampler.set_epoch(epoch)
        if panel_subsampler is not None:
            # The epoch of the subsampling draws, set before the epoch's
            # iterator makes the workers that copy the dataset
            train_loader.dataset.set_epoch(epoch)
            # Per-item statistics since the last log and in the epoch
            panel_log_totals = PanelStatsTotals()
            panel_epoch_totals = PanelStatsTotals()

        loss_meter = AverageMeter()
        #maskA_meter = AverageMeter()
        #maskB_meter = AverageMeter()

        for itr, (udata, masks_enc, masks_pred, masks_attention, pad_special_tokens) in enumerate(train_loader):
            if panel_subsampler is not None:
                panel_stats = udata.pop('panel_subsample_stats')
                drawn_epochs = panel_stats[:, PANEL_STATS_EPOCH]
                if bool((drawn_epochs != epoch).any()):
                    raise RuntimeError(
                        f'Gene-panel subsampling: a batch of epoch {epoch} '
                        f'holds rows drawn for epoch(s) '
                        f'{sorted({int(e) for e in drawn_epochs.tolist()})}: '
                        'DataLoader workers kept an old copy of the cell '
                        'dataset, or its set_epoch was not called before '
                        "the epoch's iterator was made.")
                panel_log_totals.add(panel_stats.numpy())
                panel_epoch_totals.add(panel_stats.numpy())
                if WORLD_RANK == 0 and itr % log_freq == 0:
                    panel_batch_log = _panel_subsample_batch_log(
                        udata, masks_enc, masks_pred, n_special_tokens,
                        pad_masks_to_batch_max)
            for key, val in udata.items():
                udata[key] = val.to(device, non_blocking=True)
            masks_enc = [u.to(device, non_blocking=True) for u in masks_enc]
            masks_pred = [u.to(device, non_blocking=True) for u in masks_pred]
            masks_attention = masks_attention.to(device, non_blocking=True)
            if pad_masks_to_batch_max:
                # [1, B, L] validity of the padded context / target entries
                masks_enc_valid = udata.pop('masks_enc_valid')
                masks_pred_valid = udata.pop('masks_pred_valid')

            assert len(masks_enc) == 1, 'Currently require num encoder masks = 1'

            #maskA_meter.update(len(masks_enc[0][0]))
            #maskB_meter.update(len(masks_pred[0][0]))

            if WORLD_RANK == 0 and (itr % log_freq == 0):
                compute_grad_stats = True
            else:
                compute_grad_stats = False

            # Log Laplacian-PE graph diagnostics once, on the first
            # batch the process actually sees. Survives checkpoint
            # resumes (no epoch==0 / itr==0 condition). Static
            # diagnostic; depends only on the data distribution, not
            # on training state. Useful for sigma / k tuning.
            if (WORLD_RANK == 0
                    and not _laplacian_diag_logged
                    and cell_pos_enc == 'laplacian'):
                try:
                    # Unwrap DDP + EncoderMultiMaskWrapper.
                    _enc = encoder.module
                    if hasattr(_enc, 'backbone'):
                        _enc = _enc.backbone
                    diag = _enc.compute_laplacian_diagnostic(udata)
                except Exception as exc:
                    logger.exception(
                        "Laplacian PE diagnostic computation failed: %s",
                        exc)
                    diag = {}
                if diag:
                    banner = (
                        "\n"
                        "================ Laplacian PE diagnostic ================\n"
                        + "\n".join(
                            f"  {k:<40s} = {v}"
                            for k, v in diag.items())
                        + "\n"
                        "=========================================================\n"
                        "  Tuning targets:\n"
                        "    laplacian/adj_offdiag_mean in [0.2, 0.7]\n"
                        "    -> if much lower, increase laplacian_sigma\n"
                        "    -> if much higher, decrease laplacian_sigma\n"
                        "    A good first try: laplacian_sigma ~= dist_offdiag_median\n"
                        "========================================================="
                    )
                    logger.info(banner)
                    # Use wandb.log without an explicit step so it
                    # piggybacks on the auto-incremented step counter
                    # used by the regular loss log. An explicit
                    # step=0 can be silently dropped if wandb has
                    # already advanced.
                    try:
                        wandb.log(diag)
                    except Exception as exc:
                        logger.warning(
                            "wandb.log of Laplacian diagnostic failed: %s",
                            exc)
                _laplacian_diag_logged = True

            _new_lr = scheduler.step()
            _new_wd = wd_scheduler.step()

            # Step 1: forward pass
            with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bfloat16):
                # Forward pass of target encoder
                with torch.no_grad():
                    h, _ = target_encoder(
                        batch=udata, masks_attention=masks_attention)
                    if target_enc_layer_norm:
                        h = F.layer_norm(h, (h.size(-1),))
                    h = apply_masks(h, masks_pred, concat=False)

                # Key masks for padded mask entries (None: no padding)
                enc_masks_attention, pred_masks_attention = None, None
                if pad_masks_to_batch_max:
                    enc_masks_attention, pred_masks_attention = \
                        padding_key_masks(
                            masks_enc_valid[0], masks_pred_valid[0],
                            n_special_tokens=n_special_tokens,
                            new_spc=new_spc,
                            pad_special_tokens=pad_special_tokens)

                # Forward pass of context encoder
                z, token_emb = encoder(
                    batch=udata,
                    masks=masks_enc,
                    masks_attention=enc_masks_attention)
                # Keep a reference to the encoder's outputs (a list of
                # one tensor per context mask) for the adversarial
                # classifier head. The predictor call below REBINDS
                # ``z`` to its own output, so without this save the
                # encoder output would be inaccessible by the time the
                # adversarial loss is computed.
                z_encoder_output = z

                # Forward pass of predictor (its input layout depends on
                # whether the special tokens of this batch are padded)
                z = predictor(
                    z=z,
                    token_emb=token_emb,
                    batch=udata,
                    masks_enc=masks_enc,
                    masks_pred=masks_pred,
                    masks_attention=pred_masks_attention,
                    pad_special_tokens=pad_special_tokens)

                # Compute loss
                loss_exp = 1.0
                loss = 0.
                if pad_masks_to_batch_max:
                    # Mean over valid (non-padded) target entries only
                    for zi, hi, vi in zip(z, h, masks_pred_valid):
                        if excl_spc_from_loss and not pad_special_tokens:
                            zi = zi[:, n_special_tokens:, :]
                            hi = hi[:, n_special_tokens:, :]
                            vi = vi[:, n_special_tokens:]
                        if loss_fn_type == 'smooth_l1':
                            token_loss = F.smooth_l1_loss(
                                zi.float(), hi.float(), reduction='none')
                        elif loss_fn_type == 'l1':
                            token_loss = torch.abs(
                                zi.float() - hi.float())**loss_exp / loss_exp
                        else:
                            raise ValueError(
                                f'Unknown loss_fn_type {loss_fn_type}.')
                        weight = vi.unsqueeze(-1).to(token_loss.dtype)
                        loss += (token_loss * weight).sum() / (
                            weight.sum() * token_loss.size(-1)).clamp_min(1)
                else:
                    for zi, hi in zip(z, h):
                        if loss_fn_type == 'smooth_l1':
                            if excl_spc_from_loss and not pad_special_tokens:
                                loss += F.smooth_l1_loss(zi[:, n_special_tokens:, :], hi[:, n_special_tokens:, :])
                            else:
                                loss += F.smooth_l1_loss(zi, hi)
                        elif loss_fn_type == 'l1':
                            if excl_spc_from_loss and not pad_special_tokens:
                                loss += torch.mean(
                                    torch.abs(zi[:, n_special_tokens:, :] - hi[:, n_special_tokens:, :])**loss_exp) / loss_exp
                            else:
                                loss += torch.mean(
                                    torch.abs(zi - hi)**loss_exp) / loss_exp
                loss /= len(masks_pred)

                # ----------------------------------------------------
                # VICReg-style variance + covariance regularization
                # ----------------------------------------------------
                # Operates on the ENCODER output ``z_encoder_output``
                # (saved above before the predictor overwrites z),
                # restricted to gene-token positions (special tokens
                # and pad excluded via the JEPA mask indices).
                #
                # Granularity:
                #   'token' -- each gene-token embedding is one sample
                #              (I-JEPA convention; high N, dense signal,
                #              but tokens within a cell are correlated).
                #   'cell'  -- mean-pool gene tokens per cell first;
                #              one sample per cell (original VICReg
                #              convention; matches the granularity used
                #              by the adversarial classifier and the
                #              distribution-alignment losses).
                #
                # Numerical note: under amp.autocast(bfloat16) the
                # encoder output is bfloat16. Computing std and
                # (z.T @ z) on N x D bfloat16 tensors with N in the
                # thousands accumulates large rounding error in the
                # sum dimension, which can corrupt the gradient signal.
                # We explicitly cast to float32 before reducing.
                loss_var = None
                loss_cov = None
                vicreg_n_samples = 0
                if lambda_var > 0 or lambda_cov > 0:

                    # z_encoder_output is a list (one per context mask).
                    enc_z_list = z_encoder_output
                    if not isinstance(enc_z_list, list):
                        enc_z_list = [enc_z_list]

                    # Build the gene-token sample tensor per context
                    # mask. Each mask has its own (B, mask_size) layout,
                    # so we recompute the gene-token filter per mask --
                    # the previous shared-filter version was wrong for
                    # len(masks_enc) > 1.
                    samples_list = []
                    for mi, zi in enumerate(enc_z_list):
                        mask_positions = masks_enc[mi]              # (B, M_i)
                        masked_tokens = torch.gather(
                            udata['tokens'], 1, mask_positions)     # (B, M_i)
                        is_special = mask_positions < n_special_tokens
                        is_pad = (masked_tokens == 0)
                        is_gene = (~is_special) & (~is_pad)         # (B, M_i)

                        if vicreg_granularity == 'token':
                            samples_list.append(zi[is_gene])         # (N_i, D)
                        else:  # 'cell'
                            # Mean-pool gene tokens per cell. Cells
                            # with zero gene tokens after masking are
                            # dropped (no valid mean).
                            gene_count = is_gene.sum(dim=1)          # (B,)
                            zi_masked = (
                                zi * is_gene.unsqueeze(-1).to(zi.dtype))
                            sum_per_cell = zi_masked.sum(dim=1)      # (B, D)
                            denom = gene_count.clamp(min=1).to(
                                zi.dtype).unsqueeze(-1)
                            mean_per_cell = sum_per_cell / denom     # (B, D)
                            valid_local = (gene_count > 0)           # (B,) bool

                            # Cast to float32 for stable downstream
                            # var/cov accumulation. (Encoder output
                            # is bfloat16 under autocast.)
                            mean_per_cell_fp32 = mean_per_cell.float()

                            if lambda_cov > 0:
                                # Cov needs large N. All-gather
                                # across ranks so the cov estimator
                                # sees (B * world_size) samples,
                                # matching MoCo / SimCLR / VICReg /
                                # Barlow Twins DDP convention.
                                # Gradients flow only through this
                                # rank's slot (DDP all-reduce then
                                # averages). If B*world_size < ~2*D
                                # the cov is still rank-deficient --
                                # see startup sanity check.
                                mean_gathered = _all_gather_with_local_grad(
                                    mean_per_cell_fp32)               # (B*ws, D)
                                valid_gathered = _all_gather_with_local_grad(
                                    valid_local.to(torch.float32)
                                ) > 0.5                               # (B*ws,)
                                samples_list.append(
                                    mean_gathered[valid_gathered])
                            else:
                                # Variance-only: per-feature std is
                                # well-conditioned at any N>=2 so we
                                # compute locally. DDP all-reduces
                                # the gradient (effectively averaging
                                # per-rank std gradients), which
                                # is equivalent in expectation to a
                                # global var hinge -- no cross-rank
                                # communication needed.
                                samples_list.append(
                                    mean_per_cell_fp32[valid_local])

                    # Concatenate samples across context masks, then
                    # cast to float32 for numerically stable reductions.
                    vicreg_samples = torch.cat(samples_list, dim=0).float()

                    # ----- variance loss (per-feature std hinge) -----
                    def variance_loss(z, gamma=1.0, eps=1e-4):
                        std = z.std(dim=0) + eps
                        return torch.mean(torch.relu(gamma - std))

                    # ----- covariance loss (off-diag squared) -----
                    def covariance_loss(z):
                        z = z - z.mean(dim=0)
                        N, D = z.shape
                        cov = (z.T @ z) / (N - 1)
                        off_diag = cov - torch.diag(torch.diag(cov))
                        return (off_diag ** 2).sum() / D

                    # Guard against degenerate batches (no valid samples,
                    # e.g. all cells had zero gene tokens in the mask).
                    # std/cov need at least 2 samples to be defined.
                    vicreg_n_samples = int(vicreg_samples.size(0))

                    # One-shot runtime sanity check: confirm the
                    # actual post-gather sample count is what the
                    # startup check assumed. If gather silently
                    # failed (e.g. dist not initialized) or a lot of
                    # cells got filtered, this catches it on the
                    # first batch. Errors out unless explicitly
                    # allowed. Defer when vicreg_n_samples == 0
                    # (no valid cells this step): we can't evaluate
                    # cov rank-deficiency without samples, so wait
                    # for the next iteration with real data.
                    if (vicreg_granularity == 'cell'
                            and lambda_cov > 0
                            and not _vicreg_runtime_checked
                            and vicreg_n_samples > 0):
                        if vicreg_n_samples <= enc_emb_dim and not bool(
                                args['optimization'].get(
                                    'vicreg_allow_underdetermined_cov',
                                    False)):
                            raise RuntimeError(
                                "VICReg cell-mode runtime check: "
                                f"vicreg_samples.size(0) = "
                                f"{vicreg_n_samples} <= enc_emb_dim "
                                f"= {enc_emb_dim} on first VICReg "
                                "iteration. Cov is rank-deficient. "
                                "Either DDP all-gather isn't firing "
                                "(check dist.is_initialized() and "
                                f"world_size = {world_size}), too "
                                "many cells were filtered as "
                                "invalid (empty gene_count after "
                                "masking), or your effective batch "
                                "is genuinely too small. See "
                                "startup banner for fixes.")
                        logger.info(
                            f"[VICReg] cell-mode runtime check passed: "
                            f"vicreg_n_samples={vicreg_n_samples}, "
                            f"enc_emb_dim={enc_emb_dim}, "
                            f"ratio={vicreg_n_samples / enc_emb_dim:.2f}.")
                        _vicreg_runtime_checked = True

                    if vicreg_n_samples >= 2:
                        # CRITICAL: torch.matmul (and @) is on the
                        # autocast cast list, so the (z.T @ z) inside
                        # covariance_loss would be silently demoted
                        # back to bf16 by the enclosing
                        # ``with torch.cuda.amp.autocast(dtype=bf16)``
                        # block -- undoing the .float() cast above
                        # and putting the cov gradient back in
                        # bf16 noise. Disable autocast for the var/cov
                        # CALL SITE (defining the funcs inside
                        # autocast(False) does nothing -- autocast
                        # follows the call site, not the def site).
                        with torch.cuda.amp.autocast(enabled=False):
                            loss_var = variance_loss(vicreg_samples)
                            loss_cov = covariance_loss(vicreg_samples)
                        loss = (loss
                                + lambda_var * loss_var
                                + lambda_cov * loss_cov)

                # ----------------------------------------------------
                # Adversarial batch classifier (DANN-style)
                # ----------------------------------------------------
                # Pull a single-scalar batch label per cell from the
                # special-token-position value, mean-pool the encoder's
                # context-mask output to a per-cell embedding, send it
                # through the gradient-reversal layer, then a small MLP
                # classifier head. CE loss is ADDED to the total with
                # weight lambda_adv. Gradient reversal pushes the
                # encoder to produce batch-invariant representations.
                adv_loss = None
                adv_accuracy = None
                dist_align_loss_val = None
                dist_align_info = None
                # `cell_emb` is shared between the adversarial path
                # and the distribution-alignment path. Computed lazily:
                # set to None here and populated in whichever block
                # fires first.
                cell_emb = None
                if batch_classifier is not None:
                    cell_emb = mean_pool_cell_embedding(
                        z_encoder_output[0],
                        n_special_tokens=n_special_tokens,
                        pad_special_tokens=pad_special_tokens,
                    )
                    cell_emb_rev = grad_reverse(cell_emb, alpha=grl_alpha)
                    # Multi-head classifier: returns list of logits
                    # (one per key). Single-key returns a one-element
                    # list to keep the codepath uniform.
                    batch_logits_per_key = batch_classifier(cell_emb_rev)
                    # Per-key batch labels.
                    bc_keys = (
                        adv_classifier_kwargs.get('keys')
                        if adv_classifier_kwargs else None
                    ) or [shared_batch_label_key]
                    bc_offsets = (
                        adv_classifier_kwargs.get('offsets')
                        if adv_classifier_kwargs else None
                    ) or [shared_batch_label_offset]
                    labels_per_key = _xbs(
                        udata, keys=bc_keys, offsets=bc_offsets)
                    # Sum CE over heads. Range-check each head's
                    # labels against that head's output dim ONCE
                    # per process (first iteration only -- saves a
                    # CUDA sync per step). After the one-shot
                    # check, any OOB would still surface as a CUDA
                    # async assertion from inside F.cross_entropy.
                    do_adv_range_check = not getattr(
                        train, '_adv_range_logged', False)
                    adv_loss = 0.0
                    adv_accuracy_per_key = []
                    for k, (logits, label) in enumerate(zip(
                            batch_logits_per_key, labels_per_key)):
                        n_cls = logits.size(-1)
                        if do_adv_range_check:
                            with torch.no_grad():
                                max_obs = int(label.max().item())
                                min_obs = int(label.min().item())
                            if max_obs >= n_cls or min_obs < 0:
                                raise RuntimeError(
                                    f"adv_classifier head {k} "
                                    f"(key={bc_keys[k]!r}): labels in "
                                    f"[{min_obs}, {max_obs}] but "
                                    f"n_classes={n_cls}. Increase "
                                    f"n_classes[{k}] (or set "
                                    f"offsets[{k}]={min_obs}).")
                        ce = F.cross_entropy(logits, label)
                        adv_loss = adv_loss + ce
                        with torch.no_grad():
                            adv_accuracy_per_key.append(float(
                                (logits.argmax(dim=-1) == label)
                                .float().mean().item()))
                    loss = loss + lambda_adv * adv_loss
                    if do_adv_range_check:
                        train._adv_range_logged = True
                    # Report mean accuracy across heads for the WandB
                    # log; per-head values are also logged below.
                    adv_accuracy = (
                        sum(adv_accuracy_per_key)
                        / len(adv_accuracy_per_key))

                # ----------------------------------------------------
                # Distribution alignment (CORAL / MMD)
                # ----------------------------------------------------
                # Non-adversarial batch correction. Pulls per-batch
                # embedding distributions toward each other without a
                # classifier. Safe to combine with VICReg variance
                # loss (recommended) so the alignment can't be
                # trivially satisfied by collapsing all batches to a
                # single point.
                dist_align_loss_val = None
                dist_align_info = None
                if dist_align_kwargs is not None and lambda_align > 0:
                    # Per-cell embedding (same recipe as for the
                    # adversarial classifier). Pool over non-special
                    # token positions.
                    if 'cell_emb' not in locals() or cell_emb is None:
                        cell_emb_for_align = mean_pool_cell_embedding(
                            z_encoder_output[0],
                            n_special_tokens=n_special_tokens,
                            pad_special_tokens=pad_special_tokens,
                        )
                    else:
                        cell_emb_for_align = cell_emb
                    # Multi-key: compute one alignment loss per key
                    # and sum. Each key defines its own grouping of
                    # cells in the minibatch.
                    da_keys = (
                        dist_align_kwargs.get('keys')
                        or shared_keys
                        or [shared_batch_label_key]
                    )
                    da_offsets = (
                        dist_align_kwargs.get('offsets')
                        or shared_offsets
                        or [shared_batch_label_offset]
                    )
                    labels_per_key = _xbs(
                        udata, keys=da_keys, offsets=da_offsets)
                    dist_align_loss_val = None
                    dist_align_info = {'per_key': []}
                    for label_align in labels_per_key:
                        per_key_loss, per_key_info = (
                            compute_distribution_alignment_loss(
                                cell_emb=cell_emb_for_align,
                                batch_label=label_align,
                                method=dist_align_kwargs['method'],
                                mmd_sigmas=dist_align_kwargs['mmd_sigmas'],
                                sinkhorn_eps=(
                                    dist_align_kwargs['sinkhorn_eps']),
                                sinkhorn_n_iter=(
                                    dist_align_kwargs['sinkhorn_n_iter']),
                                max_pairs=dist_align_kwargs['max_pairs'],
                            )
                        )
                        dist_align_loss_val = (
                            per_key_loss if dist_align_loss_val is None
                            else dist_align_loss_val + per_key_loss)
                        dist_align_info['per_key'].append(per_key_info)
                    # Backward-compat: also surface aggregate stats
                    # under the keys the WandB logger already reads.
                    if dist_align_info['per_key']:
                        dist_align_info['n_batches_in_minibatch'] = sum(
                            d['n_batches_in_minibatch']
                            for d in dist_align_info['per_key'])
                        dist_align_info['n_pairs'] = sum(
                            d['n_pairs']
                            for d in dist_align_info['per_key'])
                    loss = loss + lambda_align * dist_align_loss_val

                # ----------------------------------------------------
                # Cycle consistency (batch-swap)
                # ----------------------------------------------------
                # With probability ``swap_fraction``, re-encode the
                # current minibatch with random batch labels and
                # penalize the MSE between original and swapped
                # encoder outputs. Stochastic gating keeps the
                # double-forward cost manageable.
                cycle_loss_val = None
                cycle_n_changed = 0
                if (cycle_kwargs is not None
                        and lambda_cycle > 0
                        and cycle_swap_fraction > 0
                        and torch.rand(()).item() < cycle_swap_fraction):
                    swapped_batch, changed_mask = make_swapped_batch(
                        udata,
                        n_classes_per_key=cycle_n_classes_per_key,
                        keys=cycle_keys,
                        offsets=cycle_offsets,
                        sequence_positions=cycle_positions,
                        label_in_tokens=(gt_type == 'rank'),
                        keys_read_by_encoder=encoder_adaln_keys,
                    )
                    cycle_n_changed = int(changed_mask.sum().item())
                    if cycle_n_changed > 0:
                        z_swapped, _ = encoder(
                            batch=swapped_batch,
                            masks=masks_enc,
                            masks_attention=None)
                        cycle_loss_val = cycle_consistency_loss(
                            z_encoder_output, z_swapped,
                            changed_mask=changed_mask)
                        loss = loss + lambda_cycle * cycle_loss_val

            # Step 2: backward pass and step
            _enc_norm, _pred_norm = None, None
            loss.backward()
            # Clip gradients after the warmup: from epoch `warmup` on, or for
            # a fractional warmup after warmup * ipe iterations of the run
            # (counting only the iterations of the current epoch turned
            # clipping off again at the start of every epoch)
            if warmup >= 1:
                if (epoch >= warmup) and (clip_grad is not None):
                    _enc_norm = torch.nn.utils.clip_grad_norm_(
                        encoder.parameters(), clip_grad)
                    _pred_norm = torch.nn.utils.clip_grad_norm_(
                        predictor.parameters(), clip_grad)
            elif ((epoch * ipe + itr > warmup * ipe)
                    and (clip_grad is not None)):
                _enc_norm = torch.nn.utils.clip_grad_norm_(
                    encoder.parameters(), clip_grad)
                _pred_norm = torch.nn.utils.clip_grad_norm_(
                    predictor.parameters(), clip_grad)

            # Global gradient norms before clipping (as returned by
            # clip_grad_norm_), also without clipping
            if _enc_norm is None:
                _enc_norm = _grad_global_norm(encoder.parameters())
                _pred_norm = _grad_global_norm(predictor.parameters())

            # Gradient statistics for logging, read before the gradients are
            # zeroed (they were read after zero_grad, and without clipping,
            # e.g. during warmup, the global norms were logged as 0). The
            # global norms are those before clipping.
            if compute_grad_stats:
                grad_stats = grad_logger(encoder.named_parameters())
                grad_stats.global_norm = float(_enc_norm)
                grad_stats_pred = grad_logger(predictor.named_parameters())
                grad_stats_pred.global_norm = float(_pred_norm)
            else:
                grad_stats = None
                grad_stats_pred = None

            # Stop at the first non-finite loss or gradient norm, before the
            # optimizer step writes it into the weights (the loss was checked
            # only after the step). The flag is reduced over the ranks, so
            # all ranks stop at the same step instead of waiting for each
            # other at the next collective.
            nonfinite = ~(torch.isfinite(loss.detach())
                          & torch.isfinite(_enc_norm.to(loss.device))
                          & torch.isfinite(_pred_norm.to(loss.device)))
            if _any_over_ranks(nonfinite, device):
                raise FloatingPointError(
                    f"Non-finite loss or gradient norm at epoch {epoch}, "
                    f"iteration {itr} on at least one rank (this rank: loss "
                    f"{float(loss)}, gradient norms: encoder "
                    f"{float(_enc_norm)}, predictor {float(_pred_norm)}). "
                    "Training stopped before the optimizer step; the "
                    "checkpoints are unchanged.")

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if use_profiler and WORLD_RANK == 0:
                profiler.step()

            # Step 3: momentum update of target encoder
            with torch.no_grad():
                m = next(momentum_scheduler)
                q_params = [p.detach() for p in encoder.parameters()]
                k_params = [p for p in target_encoder.parameters()]
                torch._foreach_mul_(k_params, m)
                tmp = torch._foreach_mul(q_params, (1.0 - m))
                torch._foreach_add_(k_params, tmp)

            loss_meter.update(float(loss))

            # Logging
            #def log_stats():
            #    csv_logger.log(epoch,
            #                   itr,
            #                   loss,
            #                   grad_stats.global_norm,
            #                   grad_stats_pred.global_norm,
            #                   maskA_meter.val,
            #                   maskB_meter.val,
            #                   etime)
            #    if (itr % log_freq == 0) or np.isnan(loss) or np.isinf(loss):
            #        logger.info('[%d, %5d] loss: %.3f '
            #                    'masks: %.1f %.1f '
            #                    '[wd: %.2e] [lr: %.2e] '
            #                    '[mem: %.2e] '
            #                    '(%.1f ms)'
            #                    % (epoch, itr,
            #                       loss_meter.avg,
            #                       maskA_meter.avg,
            #                       maskB_meter.avg,
            #                       _new_wd,
            #                       _new_lr,
            #                       torch.cuda.max_memory_allocated() / 1024.**2,
            #                       time_meter.avg))
            #
            #        if grad_stats is not None:
            #            logger.info(
            #                '[%d, %5d] grad_stats: [%.2e %.2e] (%.2e, %.2e)'
            #                % (epoch, itr,
            #                grad_stats.first_layer,
            #                grad_stats.last_layer,
            #                grad_stats.min,
            #                grad_stats.max))

            #log_stats()
            if itr % log_freq == 0:
                # Loss of the global batch: mean over the ranks (a collective,
                # so every rank computes it; it was rank 0's own loss before)
                logged_loss = _mean_over_ranks(loss.detach(), device)
            if WORLD_RANK == 0 and (itr % log_freq == 0):
                log_payload = {
                    "loss": logged_loss,
                    "lr": float(_new_lr),
                    "epoch": int(epoch),
                    "global_norm_enc": float(grad_stats.global_norm),
                    "global_norm_pred": float(grad_stats_pred.global_norm),
                }
                # Diagnostic metrics for the adversarial batch
                # classifier when it's enabled. Target accuracy is
                # ~1/n_batches (random chance): the closer it gets,
                # the more the encoder has succeeded at producing
                # batch-invariant representations.
                if adv_loss is not None:
                    log_payload["adv/batch_classifier_loss"] = float(
                        adv_loss.detach()
                        if hasattr(adv_loss, 'detach') else adv_loss)
                    log_payload["adv/batch_classifier_accuracy"] = float(
                        adv_accuracy)
                    # Per-key accuracy when adv runs multi-head.
                    if (adv_classifier_kwargs
                            and adv_classifier_kwargs.get('keys')):
                        for k, (key, acc) in enumerate(zip(
                                adv_classifier_kwargs['keys'],
                                adv_accuracy_per_key)):
                            slot = key if key else f"slot{k}"
                            log_payload[
                                f"adv/accuracy/{slot}"] = float(acc)
                # Distribution-alignment diagnostics. Target: loss
                # decreasing over training. n_batches_in_minibatch
                # shows how many distinct batches the alignment loss
                # actually had to work with -- if it's small, the
                # signal is weak (consider increasing batch_size).
                if dist_align_loss_val is not None:
                    log_payload[
                        f"align/{dist_align_kwargs['method']}_loss"
                    ] = float(dist_align_loss_val.detach())
                    if dist_align_info is not None:
                        log_payload["align/n_batches_in_minibatch"] = int(
                            dist_align_info["n_batches_in_minibatch"])
                        log_payload["align/n_pairs"] = int(
                            dist_align_info["n_pairs"])
                if cycle_loss_val is not None:
                    log_payload["cycle/loss"] = float(
                        cycle_loss_val.detach())
                    log_payload["cycle/n_changed"] = int(cycle_n_changed)
                if loss_var is not None:
                    log_payload["vicreg/var_loss"] = float(loss_var.detach())
                    log_payload["vicreg/n_samples"] = int(vicreg_n_samples)
                    log_payload["vicreg/granularity"] = vicreg_granularity
                if loss_cov is not None:
                    log_payload["vicreg/cov_loss"] = float(loss_cov.detach())
                # Gene-panel subsampling: this rank's rows since the last
                # log, and the token use of the current batch
                if panel_subsampler is not None:
                    log_payload.update({
                        f'panel_subsample/{name}': value for name, value
                        in panel_log_totals.means().items()})
                    log_payload.update(panel_batch_log)
                wandb.log(log_payload)
            if panel_subsampler is not None and itr % log_freq == 0:
                panel_log_totals.reset()
            # Mid-epoch checkpoint k after k * checkpoint_freq_iter iterations
            # of the epoch (`itr % checkpoint_freq_iter == 0` also saved one
            # after the first iteration of every epoch, a near copy of the
            # previous end-of-epoch checkpoint, whatever checkpoint_freq_iter);
            # the end of the epoch is saved below
            n_iterations_done = itr + 1
            if (n_iterations_done % checkpoint_freq_iter == 0
                    and n_iterations_done < len(train_loader)):
                logger.info(f'Saving checkpoint at epoch {epoch} iteration '
                            f'{n_iterations_done}')
                save_checkpoint(
                    epoch, n_iterations_done // checkpoint_freq_iter)

        # -- Save Checkpoint after every epoch
        logger.info('avg. loss %.3f'
                    % _meter_average_over_ranks(loss_meter, device))
        if panel_subsampler is not None:
            logger.info(f'Gene-panel subsampling, epoch {epoch} (this rank): '
                        f'{_panel_subsample_summary(panel_epoch_totals)}.')
        save_checkpoint(epoch)

    if use_profiler and WORLD_RANK == 0 :
        # Close profiler
        profiler.stop()