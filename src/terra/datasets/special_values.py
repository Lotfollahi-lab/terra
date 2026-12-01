"""
Metatoken values and the special value table of a model.

The tokenizers store the value of each metatoken in a ``<name>_value`` column,
one value per row (``CellBaseTokenizer._special_token_values``): the id of its
``spv_`` token in the token dictionary minus ``S = min(spv id) - 2 - n_cls``
(``n_cls``: the number of keys containing 'cls'). The values of the ``spv_``
block thus start at ``2 + n_cls``, after <pad> (0), the zero count embedding
(1) and the <cls> tokens; 0 is padding (a metatoken that is not read).

A model reads the values of its metatokens (``meta.special_tokens``) as
follows (``terra.models.gene_transformers``):

- ``counts`` / ``combined`` with ``data.nz_spc``: they index
  ``special_value_embed``, a table of ``2 + data.n_special_values`` rows
  (+105 for ``meta.api_version`` v1), without a range check: a value outside
  the table is an IndexError on CPU and a device-side assert on GPU;
- ``rank``: the token id ``value + rank_special_value_offset(vocab_size)``
  indexes the token embedding;
- ``counts`` / ``combined`` without ``nz_spc``: the values are fed to the
  count encoder as numbers (no table).

``check_special_value_range`` raises a clear error before a model is fed a
value outside its table. ``GenePanelLookup`` replaces the stored
``gene_panel_value`` of a row by the value of its batch's panel in a gene
panel registry (``terra.tokenizers.gene_panels``), so that a corpus tokenized
with the legacy size rule is read with the registry's panel values without
re-tokenizing it. Data tokenized with a registry record it (the tokenizer
record of their folder, or their dataset info, ``record_dataset_registry``):
their values are kept, a row whose genes matched no panel stays 0, and data
of another registry are refused (``dataset_gene_panel_registry``).
"""

from __future__ import annotations

import copy
import logging
import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .compact import _selected_rows, _underlying_table

logger = logging.getLogger(__name__)

# Metatokens whose values the tokenizers store (as compact.SPECIAL_TOKEN_NAMES)
SPECIAL_VALUE_NAMES = ('batch', 'gene_panel', 'assay', 'species', 'tissue')
# Rows that the special value table of api_version v1 models adds
API_V1_EXTRA_ROWS = 105
# Rows of a dataset's table read at a time (bounds the memory of a scan)
GROUP_ROWS = 1 << 24
# Batches named in a message
_MAX_LISTED = 20
# Line of `dataset.info.description` naming the gene panel registry of the
# stored gene_panel values (`record_dataset_registry`)
REGISTRY_INFO_KEY = 'terra_gene_panel_registry_sha256'

RANK_REGISTRY_MESSAGE = (
    "A gene panel registry cannot be used with gt_type 'rank': rank models "
    "feed the metatoken value v as token id v + rank_special_value_offset, so "
    "the registry's panel values (after the spv_ block) and the value 0 of an "
    "unknown panel are not special value tokens of the token dictionary. "
    "Remove data.gene_panel_registry_path or 'gene_panel' from the model's "
    "metatokens.")


@dataclass(frozen=True)
class SpvLayout:
    """
    Value layout of the ``spv_`` block of a token dictionary.

    Attributes
    ----------
    subtract:
        Token id minus stored value, ``min(spv id) - 2 - n_cls`` (the
        ``spv_idx_subtract`` of the tokenizers).
    n_cls:
        Number of keys containing 'cls'.
    value_min, value_max:
        Smallest and largest stored value of the ``spv_`` keys.
    max_spv_id:
        Largest token id of the ``spv_`` keys.
    vocab_size:
        Number of keys of the token dictionary.
    """
    subtract: int
    n_cls: int
    value_min: int
    value_max: int
    max_spv_id: int
    vocab_size: int


def spv_layout(token_dict: dict) -> SpvLayout:
    """
    Value layout of the ``spv_`` block of `token_dict`, computed as the
    tokenizers compute the stored values.

    Raises
    ----------
    ValueError:
        If the token dictionary has no ``spv_`` key.
    """
    spv_ids = [int(token_id) for key, token_id in token_dict.items()
               if str(key).startswith('spv_')]
    if not spv_ids:
        raise ValueError(
            "The token dictionary has no 'spv_' keys (special values), so it "
            "has no metatoken values.")
    n_cls = sum(1 for key in token_dict if 'cls' in str(key))
    subtract = min(spv_ids) - 2 - n_cls
    return SpvLayout(subtract=subtract, n_cls=n_cls, value_min=2 + n_cls,
                     value_max=max(spv_ids) - subtract,
                     max_spv_id=max(spv_ids), vocab_size=len(token_dict))


def model_n_special_values(data_config: dict, token_dict: dict) -> int:
    """
    `data.n_special_values` of a model config, or, for configs of models
    trained before the key existed, the number of ``spv`` keys of the token
    dictionary (as ``init_model_from_config`` builds the model).
    """
    n_special_values = data_config.get('n_special_values')
    if n_special_values is None:
        n_special_values = sum(1 for key in token_dict if 'spv' in str(key))
    return int(n_special_values)


def special_value_table_rows(n_special_values: int,
                             api_version: str | None = None) -> int:
    """Rows of ``special_value_embed``: <pad>, zero count, the values."""
    return (2 + int(n_special_values)
            + (API_V1_EXTRA_ROWS if api_version == 'v1' else 0))


def min_n_special_values(max_value: int,
                         api_version: str | None = None) -> int:
    """Smallest `data.n_special_values` whose table holds `max_value`."""
    return int(max_value) + 1 - special_value_table_rows(0, api_version)


def special_value_limit(gt_type: str,
                        nz_spc: bool,
                        n_special_values: int | None,
                        vocab_size: int,
                        api_version: str | None = None,
                        ) -> tuple[int | None, str]:
    """
    Largest metatoken value a model can be fed.

    Returns
    ----------
    max_value:
        The largest valid value, or `None` for models without a table
        (`counts` / `combined` without `nz_spc`).
    description:
        Where the limit comes from, for messages.
    """
    if gt_type == 'rank':
        from .cell_datasets import rank_special_value_offset
        offset = rank_special_value_offset(vocab_size)
        max_value = vocab_size - 1 - offset
        return max_value, (
            f"rank models feed the token id value + {offset}, which must be "
            f"an id of the token dictionary ({vocab_size} tokens), i.e. "
            f"values up to {max_value}")
    if not nz_spc:
        return None, (
            "without data.nz_spc the metatoken values are fed to the count "
            "encoder as numbers")
    rows = special_value_table_rows(n_special_values, api_version)
    extra = (f' + {API_V1_EXTRA_ROWS} for api_version v1'
             if api_version == 'v1' else '')
    return rows - 1, (
        f"the table has {rows} rows (data.n_special_values "
        f"{n_special_values} + 2{extra}), i.e. values up to {rows - 1}")


def _to_numpy(array) -> np.ndarray:
    """Numpy values of an Arrow array or chunked array (nulls as 0)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    array = pc.fill_null(array, 0)
    if isinstance(array, pa.ChunkedArray):
        if array.num_chunks == 0:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate([chunk.to_numpy(zero_copy_only=False)
                               for chunk in array.chunks])
    return array.to_numpy(zero_copy_only=False)


def _column_values(column) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Values of a ``<name>_value`` column (Arrow): the flattened values and, for
    a list column, the number of values of each row (`None` for a column of
    scalars, one value per row).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    if (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)
            or pa.types.is_fixed_size_list(column.type)):
        lengths = _to_numpy(pc.list_value_length(column)).astype(np.int64)
        values = _to_numpy(pc.list_flatten(column))
        return np.asarray(values, dtype=np.int64), lengths
    return np.asarray(_to_numpy(column), dtype=np.int64), None


def _row_values(column, name: str) -> np.ndarray:
    """One value per row of a ``<name>_value`` column (Arrow)."""
    values, lengths = _column_values(column)
    if lengths is not None and not (lengths == 1).all():
        raise ValueError(
            f"The column {name} holds rows with {int(lengths.min())} to "
            f"{int(lengths.max())} values; a metatoken column holds one value "
            "per row.")
    return values


def _row_blocks(dataset, columns: list[str], group_rows: int = GROUP_ROWS):
    """
    Yield ``(table, mask)`` for the rows of `dataset`'s underlying Arrow table
    in blocks of `group_rows` rows (only `columns`), where `mask` selects the
    rows of the block that the dataset reads (`None`: all of them; datasets
    selected with an indices mapping, e.g. epoch splits, read some rows).
    Each row read counts once, also if the selection repeats it.
    """
    table = _underlying_table(dataset).select(columns)
    selected = _selected_rows(dataset)
    if selected is None:
        for start in range(0, table.num_rows, group_rows):
            yield table.slice(start, group_rows), None
        return
    if len(selected) == 0:
        return
    read = np.zeros(table.num_rows, dtype=bool)
    read[selected] = True
    for start in range(0, table.num_rows, group_rows):
        mask = read[start:start + group_rows]
        if mask.any():
            yield table.slice(start, group_rows), mask


def special_value_maxima(datasets_, names, group_rows: int = GROUP_ROWS,
                         ) -> dict[str, int]:
    """
    Largest stored value of each metatoken in `names` over the rows that a
    dataset (or each dataset of a list, e.g. epoch splits) reads.

    Columns a dataset does not have are skipped; names without any value are
    not in the result.
    """
    if not isinstance(datasets_, (list, tuple)):
        datasets_ = [datasets_]
    maxima = {}
    for dataset in datasets_:
        present = set(_underlying_table(dataset).column_names)
        columns = [f'{name}_value' for name in names
                   if f'{name}_value' in present]
        if not columns:
            continue
        for table, mask in _row_blocks(dataset, columns, group_rows):
            for column in columns:
                values, lengths = _column_values(table.column(column))
                if mask is not None:
                    values = values[mask if lengths is None
                                    else np.repeat(mask, lengths)]
                if values.size:
                    name = column[:-len('_value')]
                    largest = int(values.max())
                    maxima[name] = max(maxima.get(name, largest), largest)
    return maxima


def check_special_value_range(names,
                              maxima: dict[str, int],
                              *,
                              gt_type: str,
                              nz_spc: bool,
                              n_special_values: int | None,
                              vocab_size: int,
                              api_version: str | None = None,
                              gene_panel_max_value: int | None = None,
                              ) -> None:
    """
    Raise when a model would be fed a metatoken value outside its special
    value table (see the module docstring).

    Parameters
    ----------
    names:
        The model's metatokens (`meta.special_tokens`); names other than the
        five metatokens of the tokenizers (e.g. CLS tokens) are not checked.
    maxima:
        Largest stored value per metatoken (`special_value_maxima`).
    gt_type, nz_spc, n_special_values, vocab_size, api_version:
        The model's settings.
    gene_panel_max_value:
        With a gene panel lookup (`GenePanelLookup`), the largest value it
        feeds for the gene panel (the registry's largest panel value),
        which replaces the stored maximum of `gene_panel`.

    Raises
    ----------
    ValueError:
        If a value exceeds the table, or for a gene panel registry with a
        rank model.
    """
    names = [name for name in names if name in SPECIAL_VALUE_NAMES]
    if gene_panel_max_value is not None and gt_type == 'rank':
        raise ValueError(RANK_REGISTRY_MESSAGE)
    if not names:
        return
    limit, description = special_value_limit(
        gt_type, nz_spc, n_special_values, vocab_size, api_version)
    if limit is None:
        warnings.warn(
            f"The metatokens {names} are fed to the count encoder as numbers "
            "(data.nz_spc is false), not looked up in a special value table, "
            "so their values are not checked.", UserWarning, stacklevel=2)
        return
    fed = {}
    for name in names:
        if name == 'gene_panel' and gene_panel_max_value is not None:
            fed[name] = int(gene_panel_max_value)
        elif name in maxima:
            fed[name] = int(maxima[name])
    over = {name: value for name, value in fed.items() if value > limit}
    if not over:
        return
    message = (
        "Metatoken values exceed the special value table of the model: "
        + ', '.join(f'{name} up to {value}' for name, value in over.items())
        + f", but {description}.")
    if gt_type == 'rank':
        message += (" These values have no special value token in the token "
                    "dictionary.")
    else:
        message += (
            " Set data.n_special_values >= "
            f"{min_n_special_values(max(fed.values()), api_version)}")
        if gene_panel_max_value is not None:
            message += (
                " (the gene panel registry needs >= "
                f"{min_n_special_values(gene_panel_max_value, api_version)})")
        message += '.'
    raise ValueError(message)


def check_model_special_values(model_config: dict,
                               token_dict: dict,
                               dataset,
                               gene_panel_lookup=None,
                               ) -> None:
    """
    `check_special_value_range` for a trained model fed the metatoken values
    of `dataset` (inference with kept metatokens): its metatokens, table
    size and token dictionary from its config, and the gene panel values of
    its lookup (`GenePanelLookup`, if any) instead of the stored ones.

    Raises
    ----------
    ValueError:
        If a value exceeds the model's special value table.
    """
    meta, data = model_config['meta'], model_config['data']
    names = [name for name in (meta.get('special_tokens') or [])
             if name in SPECIAL_VALUE_NAMES]
    if not names:
        return
    check_special_value_range(
        names,
        special_value_maxima(dataset, [
            name for name in names
            if not (name == 'gene_panel' and gene_panel_lookup is not None)]),
        gt_type=meta['gt_type'], nz_spc=data.get('nz_spc', False),
        n_special_values=model_n_special_values(data, token_dict),
        vocab_size=len(token_dict), api_version=meta.get('api_version'),
        gene_panel_max_value=(gene_panel_lookup.max_value
                              if gene_panel_lookup is not None else None))


def check_gene_panel_label_range(readers, base: int, n_panels: int) -> None:
    """
    Raise when a special-token correction mechanism that reads
    `gene_panel_value` as a class label (label = value - offset) cannot
    represent every panel value of a gene panel registry.

    Parameters
    ----------
    readers:
        ``(mechanism, n_classes, offset)`` of each mechanism key that is
        `gene_panel_value` (``terra.tokenizers.gene_panels.
        gene_panel_label_readers``); keys with `n_classes` 0 are not checked.
    base, n_panels:
        The registry's panel values are ``base .. base + n_panels - 1``.
    """
    wrong = [
        f"{mechanism} (offset {offset}, n_classes {n_classes}: labels "
        f"{base - offset} to {base + n_panels - 1 - offset})"
        for mechanism, n_classes, offset in readers
        if n_classes > 0 and (offset > base
                              or base + n_panels - 1 - offset >= n_classes)]
    if wrong:
        raise ValueError(
            "The gene panel registry's panel values are "
            f"{base} to {base + n_panels - 1}, which these mechanisms that "
            "read gene_panel_value cannot take as class labels (label = value "
            f"- offset in [0, n_classes)): {'; '.join(wrong)}. Set their "
            f"offsets to {base} and n_classes to {n_panels}.")


def record_dataset_registry(dataset, registry_sha256: str):
    """
    Record in a tokenized dataset that its stored gene_panel values are the
    panel values of the gene panel registry `registry_sha256`: a line
    ``terra_gene_panel_registry_sha256: <sha256>`` in
    ``dataset.info.description``, which the tokenizers write for every
    dataset they create with a registry (also in memory, e.g.
    ``tokenize_adata``). The dataset info travels with the dataset
    (selections, ``map``, ``concatenate_datasets``, ``save_to_disk`` /
    ``load_from_disk``), so datasets without a tokenizer record of their
    folder (``terra_tokenizer_params.json``) carry it too. Returns the
    dataset (changed in place).
    """
    info = dataset.info
    lines = [line for line in (info.description or '').splitlines()
             if not line.startswith(f'{REGISTRY_INFO_KEY}:')]
    lines.append(f'{REGISTRY_INFO_KEY}: {registry_sha256}')
    info.description = '\n'.join(lines)
    return dataset


def _info_registries(dataset) -> set:
    """The registries that ``dataset.info.description`` records."""
    try:
        description = dataset.info.description or ''
    except AttributeError:
        return set()
    return {line.split(':', 1)[1].strip()
            for line in str(description).splitlines()
            if line.startswith(f'{REGISTRY_INFO_KEY}:')}


def dataset_gene_panel_registry(dataset) -> tuple[str | None, str | None]:
    """
    How the stored gene_panel values of a tokenized dataset were set.

    Returns
    ----------
    stored_with, registry_sha256:
        ('registry', sha256) for data tokenized with a gene panel registry
        (named by the tokenizer record of the dataset's folder,
        ``terra_tokenizer_params.json``, or by the dataset info,
        `record_dataset_registry`); ('legacy', None) for a dataset whose
        folder record names no registry (the legacy size rule, or no
        gene_panel metatoken: 0); (None, None) for a dataset without any
        record (e.g. tokenized in memory without a registry, or before
        TERRA recorded registries).

    Raises
    ----------
    ValueError:
        If the records name more than one registry (e.g. datasets tokenized
        with different registries were concatenated).
    """
    from .compact import _folder_record
    folder = _folder_record(dataset)
    recorded = set(_info_registries(dataset))
    if folder is not None and folder.get('gene_panel_registry_sha256'):
        recorded.add(str(folder['gene_panel_registry_sha256']))
    if len(recorded) > 1:
        raise ValueError(
            "The dataset records several gene panel registries "
            f"({', '.join(sorted(sha[:12] for sha in recorded))}), e.g. "
            "datasets tokenized with different registries were "
            "concatenated: their stored gene_panel values mean different "
            "panels. Tokenize all of them with one registry.")
    if recorded:
        return 'registry', recorded.pop()
    if folder is not None:
        return 'legacy', None
    return None, None


def _registry_mismatch(recorded: str, registry_sha256: str | None) -> str:
    return ("The dataset was tokenized with gene panel registry "
            f"{recorded[:12]}, but is read "
            + (f"with registry {registry_sha256[:12]}" if registry_sha256
               else "without a registry")
            + ": its stored gene_panel values are that registry's panel "
            "values. Set data.gene_panel_registry_path to that registry (a "
            "model reads data with the registry it was trained with: "
            "tokenize the data for that model).")


def check_dataset_registry(dataset, registry_sha256: str | None) -> None:
    """
    Raise when the record of a tokenized dataset (its folder's tokenizer
    record or its dataset info, `dataset_gene_panel_registry`) names a gene
    panel registry other than `registry_sha256` (`None`: the dataset is read
    without a registry). Its stored panel values then belong to that
    registry. Datasets without a record, or tokenized without a registry,
    are not checked.
    """
    _, recorded = dataset_gene_panel_registry(dataset)
    if recorded is not None and recorded != registry_sha256:
        raise ValueError(_registry_mismatch(recorded, registry_sha256))


def _first_int(value) -> int:
    """First value of a metatoken entry of an item (tensor, array or list)."""
    try:
        # A tensor or array of one value (the torch format of the columns)
        return int(value.item())
    except (AttributeError, ValueError, RuntimeError):
        pass
    if hasattr(value, 'reshape'):
        flat = value.reshape(-1)
        return int(flat[0]) if len(flat) else 0
    if isinstance(value, (list, tuple)):
        return int(value[0]) if value else 0
    return int(value)


def _like(value, new: int):
    """`value` (tensor, array, list or scalar) with every entry set to `new`."""
    import torch
    if isinstance(value, torch.Tensor):
        return torch.full_like(value, new)
    if isinstance(value, np.ndarray):
        return np.full_like(value, new)
    if isinstance(value, (list, tuple)):
        return type(value)([new] * len(value))
    return new


class GenePanelLookup:
    """
    Replaces the stored `gene_panel_value` of a row by the value of its panel
    in a gene panel registry (built by
    ``terra.tokenizers.gene_panels.GenePanelRegistry.lookup``).

    The row's panel is found through its `batch_value` (one panel per batch
    key ``spv_<dataset_id>_<batch>``). Per item (`__call__`):

    (a) a stored value in the registry's range ``[base, base + n_panels)``
        (data tokenized with the registry) is kept;
    (b) otherwise, in data tokenized with this registry (`stored_with`
        'registry', `for_dataset`), the row gets 0: its genes matched no
        panel when it was tokenized (or it was tokenized without its
        gene_panel metatoken);
    (c) otherwise (legacy values of the size rule, 0) the row gets the panel
        value of its batch, or 0 (padding) if its batch has no panel:
        training refuses such rows (`check`);
    (d) a panel the model was not trained on (`trained`, inference) gets 0.

    The cell datasets bind the lookup to the dataset they read
    (`for_dataset`): rule (b) applies to data whose record names this
    registry, rule (c) to data whose record names none (the legacy size
    rule) and to data without a record (with a warning if such data hold
    values in the registry's range, `check`).

    A cell dataset that keeps its metatokens and has 'gene_panel' among them
    pads all metatokens of the rows that get 0 (rules (b) to (d)): a model
    never sees an unknown gene panel next to kept metatokens, whereas all
    metatokens padded together is the state training gives them when it pads
    metatokens (`mask.special_token_pad_ratio` > 0; for a model trained with
    ratio 0 these rows are out of its training distribution, as with padded
    metatokens, and the warning of `check` says so).

    The lookup is a few KB and is pickled into the DataLoader workers with
    the cell dataset.

    Parameters
    ----------
    lut:
        Panel value per batch value (-1: no panel).
    base, n_panels:
        The registry's panel values are ``base .. base + n_panels - 1``.
    panel_ids:
        Panel id per panel value (index value - base).
    trained:
        Per panel value (index value - base): whether the model was trained
        on the panel. `None`: all panels.
    on_unknown:
        'raise' (training): `check` raises for rows without a panel; 'pad'
        (inference): such rows get 0, with a warning.
    labels_read_by:
        Correction mechanisms that read `gene_panel_value` as a class label,
        which cannot be 0 (`check` raises for rows that would get 0).
    registry_sha256:
        sha256 of the registry file.
    batch_keys:
        Batch key per batch value of the registry's batches (for messages).
    spv_names:
        Name (key without 'spv_') per stored value of every ``spv_`` key of
        the token dictionary (for messages about batches outside the
        registry).
    special_token_pad_ratio:
        The model's `mask.special_token_pad_ratio` (inference), which the
        warning about rows whose metatokens are all padded names; `None` if
        unknown.

    Attributes
    ----------
    stored_with:
        How the stored values of the bound dataset were set (`for_dataset`):
        'registry' (tokenized with this registry), 'legacy' (the size rule)
        or `None` (unknown: no record; the default of an unbound lookup).
    """

    def __init__(self,
                 lut,
                 base: int,
                 n_panels: int,
                 panel_ids,
                 trained=None,
                 on_unknown: str = 'raise',
                 labels_read_by=(),
                 registry_sha256: str | None = None,
                 batch_keys: dict | None = None,
                 spv_names: dict | None = None,
                 special_token_pad_ratio: float | None = None,
                 ):
        if on_unknown not in ('raise', 'pad'):
            raise ValueError(
                f"on_unknown must be 'raise' or 'pad', got {on_unknown!r}.")
        self.lut = np.asarray(lut, dtype=np.int64)
        self.base = int(base)
        self.n_panels = int(n_panels)
        self.panel_ids = list(panel_ids)
        if len(self.panel_ids) != self.n_panels:
            raise ValueError('One panel id per panel value is needed.')
        self.trained = (np.ones(self.n_panels, dtype=bool) if trained is None
                        else np.asarray(trained, dtype=bool))
        self.on_unknown = on_unknown
        self.labels_read_by = list(labels_read_by)
        self.registry_sha256 = registry_sha256
        self.batch_keys = dict(batch_keys or {})
        self.spv_names = dict(spv_names or {})
        self.special_token_pad_ratio = (
            None if special_token_pad_ratio is None
            else float(special_token_pad_ratio))
        self.stored_with = None

    @property
    def max_value(self) -> int:
        """Largest value the lookup feeds (0 without panels)."""
        return self.base + self.n_panels - 1 if self.n_panels else 0

    def with_stored(self, stored_with: str | None) -> 'GenePanelLookup':
        """
        A copy for data whose stored values were set as `stored_with` says:
        'registry' (tokenized with this registry), 'legacy' (the size rule)
        or `None` (unknown).
        """
        if stored_with not in ('registry', 'legacy', None):
            raise ValueError(
                "stored_with must be 'registry', 'legacy' or None, got "
                f"{stored_with!r}.")
        bound = copy.copy(self)
        bound.stored_with = stored_with
        return bound

    def for_dataset(self, dataset) -> 'GenePanelLookup':
        """
        A copy bound to `dataset` (`with_stored`): its record
        (`dataset_gene_panel_registry`) says whether its values were set by
        this registry, by the legacy size rule, or is missing.

        Raises
        ----------
        ValueError:
            If the dataset was tokenized with another registry.
        """
        stored_with, recorded = dataset_gene_panel_registry(dataset)
        if recorded is not None and recorded != self.registry_sha256:
            raise ValueError(_registry_mismatch(recorded,
                                                self.registry_sha256))
        return self.with_stored(stored_with)

    def panel_value(self, stored: int, batch: int) -> int:
        """Value of a row by rules (a) to (c), before rule (d)."""
        if self.base <= stored < self.base + self.n_panels:
            return stored
        if self.stored_with == 'registry':
            # Tokenized with this registry: its genes matched no panel
            return 0
        if 0 <= batch < len(self.lut):
            return max(int(self.lut[batch]), 0)
        return 0

    def final_value(self, stored: int, batch: int) -> int:
        """Value a row is fed (rules (a) to (d))."""
        value = self.panel_value(stored, batch)
        if value and not self.trained[value - self.base]:
            return 0
        return value

    def __call__(self, item: dict) -> bool:
        """
        Replace `item['gene_panel_value']` in place (if the item has it).

        Returns
        ----------
        no_panel:
            Whether the row has no panel the model was trained on, i.e. its
            value is now 0 (rules (c) and (d)); `False` for an item without
            `gene_panel_value`. The cell datasets then pad all metatokens of
            the row (`CellBaseDataset`).
        """
        stored = item.get('gene_panel_value')
        if stored is None:
            return False
        value = _first_int(stored)
        batch = (_first_int(item['batch_value']) if 'batch_value' in item
                 else 0)
        new = self.final_value(value, batch)
        if new != value:
            item['gene_panel_value'] = _like(stored, new)
        return new == 0

    def batch_name(self, batch: int) -> str:
        """The batch key of a batch value, for messages."""
        if batch in self.batch_keys:
            return self.batch_keys[batch]
        if batch == 0:
            return 'batch value 0 (tokenized without batch values)'
        if batch in self.spv_names:
            return (f'{self.spv_names[batch]} (batch value {batch}, not in '
                    'the registry)')
        return f'batch value {batch}'

    def _listing(self, rows_per_batch: dict) -> str:
        items = sorted(rows_per_batch.items(), key=lambda kv: (-kv[1], kv[0]))
        listed = ', '.join(f'{self.batch_name(batch)}: {rows} rows'
                           for batch, rows in items[:_MAX_LISTED])
        if len(items) > _MAX_LISTED:
            listed += f', ... ({len(items)} batches)'
        return listed

    def check(self, dataset, group_rows: int = GROUP_ROWS,
              padded_metatokens=None) -> dict:
        """
        Scan the `batch_value` and `gene_panel_value` of the rows `dataset`
        reads (its indices mapping, e.g. an epoch split, is followed), and
        raise or warn about rows the registry gives no panel (see the class
        docstring). Each row read counts once.

        Parameters
        ----------
        dataset:
            The Hugging Face dataset.
        group_rows:
            Rows read at a time.
        padded_metatokens:
            The metatokens that a cell dataset pads in the rows that get 0
            (all of its metatokens, see the class docstring), named in the
            warning about these rows; `None`: only their gene_panel value is
            0.

        Returns
        ----------
        summary:
            Row counts ('rows', 'rows_in_registry_range', 'remapped_rows',
            'unknown_rows' (rows without a panel: rules (b) and (c)),
            'unmatched_rows' (those of rule (b)), 'untrained_rows'), the ids
            of the panels the rows
            get before rule (d) ('panel_ids_used'), and the rows per panel id
            ('rows_per_panel').

        Raises
        ----------
        ValueError:
            For 'raise': a dataset without `gene_panel_value`, or rows whose
            batch has no panel (or, in data tokenized with the registry,
            whose genes matched no panel). For mechanisms in
            `labels_read_by`: rows that get 0. For data tokenized with the
            registry: stored values that are neither its panel values nor 0.
        """
        import pyarrow as pa
        import pyarrow.compute as pc

        present = set(_underlying_table(dataset).column_names)
        summary = {'rows': 0, 'rows_in_registry_range': 0, 'remapped_rows': 0,
                   'unknown_rows': 0, 'unmatched_rows': 0,
                   'untrained_rows': 0, 'panel_ids_used': [],
                   'rows_per_panel': {}}
        if 'gene_panel_value' not in present:
            if self.on_unknown == 'raise':
                raise ValueError(
                    "The dataset has no gene_panel_value column, but the "
                    "model reads the gene_panel metatoken with a gene panel "
                    "registry: tokenize the data with "
                    "include_special_tokens=True.")
            summary['rows'] = len(dataset)
            return summary
        columns = ['gene_panel_value'] + (
            ['batch_value'] if 'batch_value' in present else [])
        # Row counts of the distinct (batch value, stored value) pairs
        pair_rows = defaultdict(int)
        for table, mask in _row_blocks(dataset, columns, group_rows):
            stored = _row_values(table.column('gene_panel_value'),
                                 'gene_panel_value')
            batch = (_row_values(table.column('batch_value'), 'batch_value')
                     if 'batch_value' in columns
                     else np.zeros_like(stored))
            if mask is not None:
                stored, batch = stored[mask], batch[mask]
            if stored.size and (stored.min() < 0 or batch.min() < 0
                                or stored.max() >= 2 ** 31
                                or batch.max() >= 2 ** 31):
                raise ValueError(
                    'Metatoken values outside [0, 2**31) in batch_value / '
                    'gene_panel_value.')
            keys = (batch << 32) | stored
            counts = pc.value_counts(pa.array(keys, type=pa.int64()))
            for key, n in zip(counts.field('values').to_numpy(),
                              counts.field('counts').to_numpy()):
                pair_rows[int(key)] += int(n)

        # Rows whose batch has no panel (rule (c)), rows of data tokenized
        # with the registry whose genes matched no panel (rule (b)), and rows
        # of such data with values that are no panel values of it
        unknown = defaultdict(int)
        unknown_legacy = defaultdict(int)
        unmatched = defaultdict(int)
        foreign = defaultdict(int)
        untrained = defaultdict(lambda: defaultdict(int))
        rows_per_panel = defaultdict(int)
        for key, n in pair_rows.items():
            batch, stored = key >> 32, key & 0xFFFFFFFF
            summary['rows'] += n
            in_range = self.base <= stored < self.base + self.n_panels
            if in_range:
                summary['rows_in_registry_range'] += n
            elif self.stored_with == 'registry' and stored != 0:
                foreign[batch] += n
            value = self.panel_value(stored, batch)
            final = self.final_value(stored, batch)
            if final != stored:
                summary['remapped_rows'] += n
            if value == 0:
                if self.stored_with == 'registry':
                    unmatched[batch] += n
                else:
                    unknown[batch] += n
                    if stored != 0:
                        unknown_legacy[batch] += n
                continue
            panel_id = self.panel_ids[value - self.base]
            rows_per_panel[panel_id] += n
            if final == 0:
                untrained[panel_id][batch] += n
        summary['unmatched_rows'] = sum(unmatched.values())
        summary['unknown_rows'] = (sum(unknown.values())
                                   + summary['unmatched_rows'])
        summary['untrained_rows'] = sum(
            sum(rows.values()) for rows in untrained.values())
        summary['panel_ids_used'] = sorted(rows_per_panel)
        summary['rows_per_panel'] = dict(sorted(rows_per_panel.items()))

        if foreign:
            raise ValueError(
                f"{sum(foreign.values())} rows of {len(foreign)} batches of "
                "data tokenized with the gene panel registry (sha256 "
                f"{str(self.registry_sha256)[:12]}) hold gene_panel values "
                "that are neither its panel values "
                f"({self.base} to {self.max_value}) nor 0: "
                f"{self._listing(foreign)}. The record of the data does not "
                "fit their values: re-tokenize them.")
        if self.stored_with is None and summary['rows_in_registry_range']:
            warnings.warn(
                f"{summary['rows_in_registry_range']} rows hold gene_panel "
                "values in the range of the gene panel registry (sha256 "
                f"{str(self.registry_sha256)[:12]}), but the dataset has no "
                "record of the registry it was tokenized with (its folder's "
                "terra_tokenizer_params.json or its dataset info): these "
                "values are read as panels of this registry, and the value 0 "
                "of other rows as a legacy value (the panel of their batch). "
                "Tokenize the data with a TERRA that records the registry.",
                UserWarning, stacklevel=2)
        if unknown and self.on_unknown == 'raise':
            raise ValueError(
                f"{sum(unknown.values())} rows of {len(unknown)} batches "
                "have no panel in the gene panel registry "
                f"(sha256 {str(self.registry_sha256)[:12]}): "
                f"{self._listing(unknown)}. Rebuild the registry from the "
                "silver files of every batch of the corpus.")
        if unmatched and self.on_unknown == 'raise':
            raise ValueError(
                f"{summary['unmatched_rows']} rows of {len(unmatched)} "
                "batches were tokenized with the gene panel registry (sha256 "
                f"{str(self.registry_sha256)[:12]}), but their genes matched "
                f"no panel of it (gene_panel 0): {self._listing(unmatched)}. "
                "Every training row needs a panel: rebuild the registry from "
                "the silver files of every batch of the corpus.")
        untrained_rows = defaultdict(int)
        for per_batch in untrained.values():
            for batch, n in per_batch.items():
                untrained_rows[batch] += n
        no_panel_rows = defaultdict(int, unknown)
        for rows in (unmatched, untrained_rows):
            for batch, n in rows.items():
                no_panel_rows[batch] += n
        if self.labels_read_by and no_panel_rows:
            raise ValueError(
                f"{', '.join(self.labels_read_by)} read gene_panel_value as a "
                "class label, but rows of these batches get gene_panel 0 "
                "(no panel in the registry, or a panel the model was not "
                f"trained on), which is no label: "
                f"{self._listing(no_panel_rows)}.")
        if padded_metatokens and no_panel_rows:
            reasons = []
            if unknown:
                reasons.append(
                    f"{sum(unknown.values())} have no panel in the gene "
                    f"panel registry ({self._listing(unknown)})")
            if unmatched:
                reasons.append(
                    f"{summary['unmatched_rows']} were tokenized with the "
                    "registry, and their genes matched none of its panels "
                    f"({self._listing(unmatched)})")
            if untrained:
                reasons.append(
                    f"{summary['untrained_rows']} have gene panels the model "
                    f"did not see in training ({', '.join(sorted(untrained))}"
                    f"; {self._listing(untrained_rows)})")
            ratio = self.special_token_pad_ratio
            if ratio is not None and not ratio:
                state = (
                    "The model never saw an unknown gene panel next to kept "
                    "metatokens, and it was trained with its metatokens in "
                    "every sequence (mask.special_token_pad_ratio 0): these "
                    "rows are embedded out of its training distribution, as "
                    "they would be with all metatokens padded "
                    "(keep_special_tokens=False).")
            else:
                state = (
                    "The model never saw an unknown gene panel next to kept "
                    "metatokens, but all metatokens padded together is the "
                    "state training gives them when it pads metatokens "
                    "(mask.special_token_pad_ratio > 0"
                    + (f"; this model: {ratio:g}" if ratio else '') + ").")
            warnings.warn(
                f"{sum(no_panel_rows.values())} rows of {len(no_panel_rows)} "
                f"batches get all their metatokens "
                f"({', '.join(padded_metatokens)}) padded (set to 0): "
                f"{'; '.join(reasons)}. {state}",
                UserWarning, stacklevel=2)
        else:
            if unknown_legacy:
                warnings.warn(
                    f"{sum(unknown_legacy.values())} rows of "
                    f"{len(unknown_legacy)} batches outside the gene panel "
                    "registry get gene_panel 0 (padding): "
                    f"{self._listing(unknown_legacy)}.", UserWarning,
                    stacklevel=2)
            if unmatched:
                warnings.warn(
                    f"{summary['unmatched_rows']} rows of {len(unmatched)} "
                    "batches were tokenized with the gene panel registry and "
                    "their genes matched none of its panels: their gene_panel "
                    f"value is 0 (padding) ({self._listing(unmatched)}).",
                    UserWarning, stacklevel=2)
            if untrained:
                warnings.warn(
                    f"{summary['untrained_rows']} rows of "
                    f"{len(untrained_rows)} batches have gene panels the "
                    "model did not see in training "
                    f"({', '.join(sorted(untrained))}): "
                    f"{self._listing(untrained_rows)}; their gene_panel "
                    "value is set to 0 (padding).",
                    UserWarning, stacklevel=2)
        logger.info(
            f"Gene panel registry {str(self.registry_sha256)[:12]}: "
            f"{summary['rows']} rows, {summary['remapped_rows']} with a new "
            f"gene_panel value, panels {summary['rows_per_panel']}.")
        return summary
