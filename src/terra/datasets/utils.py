import json
import logging
import pickle
import random
import re
import requests
from typing import Literal

import datasets
import numpy as np
import pyarrow.compute as pc
from datasets import load_from_disk

from .compact import is_compact
from .prefetch import dataset_threads, read_dataset_rows_ahead, read_groups


logger = logging.getLogger(__name__)


def get_ensembl_ids(gene_names: list[str],
                    species: Literal['homo_sapiens',
                                     'mus_musculus'],
                    ) -> dict:
    """
    Get gene Ensembl IDs based on gene names via Ensembl REST API.

    Parameters
    ----------
    gene_names:
        List of gene names.
    species:
        Species for which to retrieve Ensembl IDs.

    Returns
    ----------
    ensembl_ids:
        Dictionary where keys are gene names and values are Ensembl IDs.
    """
    server = 'https://rest.ensembl.org'
    endpoint = f'/lookup/symbol/{species}'
    headers = {
        'Content-Type': 'application/json', 'Accept': 'application/json'}

    data = {'symbols': gene_names}
    response = requests.post(f'{server}{endpoint}',
                             headers=headers,
                             data=json.dumps(data))
    
    if response.ok:
        ensembl_ids = {}
        for key, value in response.json().items():
            ensembl_ids[key] = value['id']
        if len(ensembl_ids.keys()) != len(gene_names):
            missing_genes = [
                gene for gene in gene_names if gene not in ensembl_ids.keys()]
            logger.warning(
                f'Could not find Ensembl IDs for genes: {missing_genes}.')
        return ensembl_ids
    else:
        response.raise_for_status()


# Format tag of the precomputed split files written by `save_precomputed_split`
PRECOMPUTED_SPLIT_FORMAT = 'terra_precomputed_split_v1'
# Number of evenly spaced rows whose cell ids identify the split's dataset
N_SPLIT_IDENTITY_ROWS = 1000


def _batch_ids_from_cell_ids(cell_ids: np.ndarray) -> np.ndarray:
    """Map cell ids '<part0>_<part1>_...' to batch ids '<part0>_<part1>'."""
    p1 = np.char.partition(cell_ids, '_')
    p2 = np.char.partition(p1[:, 2], '_')
    return np.char.add(np.char.add(p1[:, 0], '_'), p2[:, 0])


def _identity_positions(n_rows: int) -> list[int]:
    if n_rows == 0:
        return []
    n = min(N_SPLIT_IDENTITY_ROWS, n_rows)
    return sorted(set(
        np.linspace(0, n_rows - 1, num=n, dtype=np.int64).tolist()))


def _cell_ids_at(ds: datasets.Dataset, positions: list[int]) -> list[str]:
    # The rows are spread over the dataset, each in another record batch:
    # their cell ids are read ahead in parallel (terra.datasets.prefetch)
    read_dataset_rows_ahead(ds, ['cell_id'], positions)
    return list(ds.select_columns(['cell_id']).select(positions)['cell_id'])


def save_precomputed_split(dataset: datasets.Dataset,
                           indices: list,
                           file_path: str,
                           excluded_batch_ids: list[str] | None = None):
    """
    Save row indices of a tokenized dataset as a precomputed split.

    Besides the indices, the file records the dataset's number of rows and the
    cell ids of evenly spaced rows, so that `prepare_dataset` refuses the split
    when it is applied to another tokenization (e.g. after the corpus was
    re-tokenized and its row order changed).

    Parameters
    ----------
    dataset:
        The tokenized dataset (with its `cell_id` column) the indices refer to.
    indices:
        Row indices of the split (`data.precomputed_split`), or one list of
        row indices per epoch (`data.precomputed_epoch_splits`).
    file_path:
        Path of the pickle file to write.
    excluded_batch_ids:
        Batch ids whose cells the split was built to exclude (e.g. the
        held-out batches of a training split). Training then trusts the
        record instead of scanning every cell id at start-up when the
        configured test and validation batches are among them.
    """
    positions = _identity_positions(len(dataset))
    record = {
        'format': PRECOMPUTED_SPLIT_FORMAT,
        'n_rows': len(dataset),
        'identity_positions': positions,
        'identity_cell_ids': _cell_ids_at(dataset, positions),
        'excluded_batch_ids': (None if excluded_batch_ids is None
                               else sorted(excluded_batch_ids)),
        'indices': indices,
    }
    with open(file_path, 'wb') as f:
        pickle.dump(record, f)


def load_precomputed_split(file_path: str, dataset: datasets.Dataset):
    """
    Load the row indices of a precomputed split for `dataset`.

    Files written by `save_precomputed_split` are checked against the dataset
    (number of rows and the recorded cell ids) and a mismatch raises. A bare
    pickled list of row numbers (the legacy format) cannot be checked and is
    used as it is, with a warning.

    Parameters
    ----------
    file_path:
        Path of the pickle file.
    dataset:
        The tokenized dataset the split is applied to, with its `cell_id`
        column.

    Returns
    ----------
    indices:
        The row indices (or one list of row indices per epoch).
    """
    return _read_precomputed_split(file_path, dataset)[0]


def _row_arrays(indices):
    """
    Row numbers of a precomputed split (a list of them, or one list per
    epoch) as int64 arrays, which hold the same rows. While a list of the
    96M row numbers of a training split is alive, every full garbage
    collection walks its items (seconds each). Lists of other values are
    returned as they are, also lists with booleans (e.g. a mask saved
    instead of row numbers), which would become the rows 0 and 1: they are
    left to `Dataset.select`, as before (which refuses them).
    """
    import array

    def to_array(rows):
        if not isinstance(rows, list) or bool in map(type, rows):
            return rows
        try:
            return np.frombuffer(array.array('q', rows), dtype=np.int64)
        except (TypeError, OverflowError):
            return rows
    if (isinstance(indices, list) and indices
            and isinstance(indices[0], (list, np.ndarray))):
        return [to_array(rows) for rows in indices]
    return to_array(indices)


def _read_precomputed_split(file_path: str, dataset: datasets.Dataset,
                            as_arrays: bool = False):
    """
    The indices of a precomputed split (int64 arrays with `as_arrays`, see
    `_row_arrays`) and the rest of its record (None if legacy).
    """
    with open(file_path, 'rb') as f:
        split = pickle.load(f)
    if (isinstance(split, dict)
            and split.get('format') == PRECOMPUTED_SPLIT_FORMAT):
        indices = split.pop('indices')
        if as_arrays:
            indices = _row_arrays(indices)
        if split['n_rows'] != len(dataset):
            raise ValueError(
                f"The precomputed split '{file_path}' was made for a dataset "
                f"with {split['n_rows']} rows, but the dataset has "
                f"{len(dataset)} rows. Rebuild the split from this dataset.")
        if 'cell_id' in dataset.column_names:
            cell_ids = _cell_ids_at(dataset, split['identity_positions'])
            n_diff = sum(a != b for a, b in
                         zip(cell_ids, split['identity_cell_ids']))
            if n_diff:
                raise ValueError(
                    f"The precomputed split '{file_path}' was made for "
                    f"another tokenization of the data: {n_diff} of "
                    f"{len(cell_ids)} recorded rows hold other cells (e.g. "
                    "the dataset was re-tokenized and its row order "
                    "changed). Rebuild the split from this dataset.")
        return indices, split
    logger.warning(
        f"The precomputed split '{file_path}' is a bare list of row numbers, "
        "which cannot be checked against the dataset: if the dataset was "
        "re-tokenized since, its rows may hold other cells. Write splits with "
        "terra.datasets.utils.save_precomputed_split to have them checked.")
    return (_row_arrays(split) if as_arrays else split), None


def _rows_fingerprint(ds: datasets.Dataset, rows: np.ndarray) -> str:
    """
    Fingerprint of the selection of `rows` (int64) of `ds`: a hash of the
    dataset's fingerprint and the row numbers (as datasets derives the
    fingerprint of a transform from the dataset's and its arguments).
    """
    try:
        import xxhash
        digest = xxhash.xxh64()
    except ImportError:  # a dependency of datasets
        import hashlib
        digest = hashlib.blake2b(digest_size=8)
    digest.update(f'terra.select:{ds._fingerprint}:'.encode())
    digest.update(np.ascontiguousarray(rows, dtype=np.int64).data)
    return digest.hexdigest()


def _select_rows(ds: datasets.Dataset, indices) -> datasets.Dataset:
    """
    `ds.select(indices)` for many row numbers (e.g. the 96M rows of a
    training split): the same rows in the same order, with the format of
    `ds`.

    For a list, `Dataset.select` hashes the list for the fingerprint of the
    new dataset (about 70-90 s for 96M rows) and converts it several times
    in Python. Here the row numbers become an int64 array, the fingerprint
    is a hash of the dataset's fingerprint and the row numbers, and the
    indices mapping is made from the array as `select` makes it from the
    list. Contiguous (a slice of the table), empty and out-of-range
    selections go through `Dataset.select` with that fingerprint, and other
    kinds of indices (ranges, iterators, Arrow arrays, lists with booleans,
    which `array.array` would make the rows 0 and 1) through
    `Dataset.select` as they are.
    """
    import array

    if isinstance(indices, np.ndarray):
        rows = indices
    elif isinstance(indices, list):
        if bool in map(type, indices):  # as before (select refuses them)
            return ds.select(indices)
        try:
            rows = np.frombuffer(array.array('q', indices), dtype=np.int64)
        except (TypeError, OverflowError):  # not integers: select raises
            return ds.select(indices)
    else:
        return ds.select(indices)
    if rows.ndim != 1 or rows.dtype.kind not in 'iu':
        return ds.select(indices)
    if rows.dtype != np.int64:
        if (rows.size and rows.dtype.kind == 'u'
                and rows.max() > np.iinfo(np.int64).max):
            return ds.select(indices)
        rows = rows.astype(np.int64)
    fingerprint = _rows_fingerprint(ds, rows)
    n = len(ds)
    if (n == 0 or rows.size == 0 or len(ds.list_indexes()) > 0
            or rows.min() < 0 or rows.max() >= n):
        return ds.select(indices, new_fingerprint=fingerprint)
    if (rows[-1] - rows[0] == rows.size - 1
            and np.array_equal(rows, np.arange(rows[0], rows[-1] + 1))):
        # Contiguous rows: a slice of the table, as select makes it
        return ds.select(range(int(rows[0]), int(rows[-1]) + 1),
                         new_fingerprint=fingerprint)
    try:
        from datasets.arrow_dataset import transmit_format
        from datasets.table import InMemoryTable
    except ImportError:
        return ds.select(indices, new_fingerprint=fingerprint)

    def with_indices_mapping(dataset):
        import pyarrow as pa
        mapping = pa.array(rows.astype(np.uint64))
        if dataset._indices is not None:
            mapping = dataset._indices.column(0).take(mapping)
        return datasets.Dataset(
            dataset._data, info=dataset.info.copy(), split=dataset.split,
            indices_table=InMemoryTable(pa.table({'indices': mapping})),
            fingerprint=fingerprint)

    # transmit_format gives it the format of `ds`, as for `select`
    return transmit_format(with_indices_mapping)(ds)


def _heldout_row_mask(ds: datasets.Dataset,
                      heldout: set,
                      chunk_size: int = 1_000_000,
                      group_rows: int = 262_144) -> np.ndarray:
    """Rows of `ds` whose batch id (see `_batch_ids_from_cell_ids`) is held out."""
    if ds._indices is None:
        # Vectorized on the Arrow column: batch ids have one '_', and a cell
        # id belongs to batch b if it is b or starts with b + '_'. A group of
        # rows at a time, the record batches of the next groups read ahead
        # (terra.datasets.prefetch)
        ids = sorted(b for b in heldout if b.count('_') == 1)
        if not ids:
            return np.zeros(len(ds), dtype=bool)
        pattern = '^(?:' + '|'.join(re.escape(b) for b in ids) + ')(?:_|$)'
        table = ds.data
        table = getattr(table, 'table', table)
        mask = np.zeros(len(ds), dtype=bool)

        def match(start, part):
            matches = pc.match_substring_regex(part.column('cell_id'),
                                               pattern)
            mask[start:start + part.num_rows] = np.asarray(
                pc.fill_null(matches, False).to_numpy(zero_copy_only=False),
                dtype=bool)

        read_groups('held-out batch scan of the cell ids', table, ['cell_id'],
                    group_rows, None, dataset_threads(ds), match)
        return mask
    heldout_arr = np.array(sorted(heldout), dtype='U')
    cell_id_ds = ds.select_columns(['cell_id'])
    mask = np.zeros(len(ds), dtype=bool)
    for start in range(0, len(ds), chunk_size):
        stop = min(start + chunk_size, len(ds))
        cell_ids = np.asarray(cell_id_ds[start:stop]['cell_id'], dtype='U')
        mask[start:stop] = np.isin(_batch_ids_from_cell_ids(cell_ids),
                                   heldout_arr)
    return mask


def _batch_id_masks(ds: datasets.Dataset, id_sets: list,
                    group_rows: int = 262_144) -> list | None:
    """
    For each set of batch ids in `id_sets`, the mask of the rows of `ds`
    whose batch id (`_batch_ids_from_cell_ids` of their cell id) is in the
    set, as `prepare_dataset` computed it from the cell ids of every row
    made into numpy arrays of strings.

    Here the batch ids are made and matched on the Arrow cell id column, a
    group of rows at a time, with the record batches of the next groups read
    ahead (terra.datasets.prefetch): no Python string per row (minutes of
    CPU and gigabytes of memory for the 112.6M cell ids of the corpus).
    None (the caller computes the masks with numpy, as before) for a dataset
    with an indices mapping, cell ids that are missing or not Arrow strings
    (e.g. integers), ids that are not strings, NUL characters in an id or
    in the batch id of a cell (numpy strings drop them at the end of each
    part), and ids longer than every batch id of the dataset (numpy cuts the
    ids to the length of the batch ids' string dtype, so that such an id may
    match a shorter batch id there).
    """
    import pyarrow as pa

    if ds._indices is not None or any(
            not isinstance(i, str) or '\x00' in i
            for ids in id_sets for i in ids):
        return None
    table = ds.data
    table = getattr(table, 'table', table)
    if 'cell_id' not in table.column_names:
        return None
    cell_type = table.schema.field('cell_id').type
    if not (pa.types.is_string(cell_type)
            or pa.types.is_large_string(cell_type)):
        return None
    masks = [np.zeros(len(ds), dtype=bool) for _ in id_sets]
    longest, left_to_numpy = [0], [False]
    # The strings joined to a batch id, of the type of the cell ids
    empty, underscore = pa.scalar('', cell_type), pa.scalar('_', cell_type)

    def match(start, part):
        if left_to_numpy[0]:
            return
        cells = part.column('cell_id').combine_chunks()
        if cells.null_count:
            left_to_numpy[0] = True
            return
        # '<part0>_<part1>' of '<part0>_<part1>_...', '<cell id>_' of a cell
        # id without '_' (as np.char.partition gives them)
        head = pc.extract_regex(
            cells, r'^(?P<head>[^_]*(?:_[^_]*)?)').field('head')
        if pc.any(pc.match_substring(head, '\x00')).as_py():
            left_to_numpy[0] = True
            return
        batch = pc.if_else(pc.match_substring(head, '_'), head,
                           pc.binary_join_element_wise(head, empty,
                                                       underscore))
        if len(batch):
            longest[0] = max(longest[0],
                             int(pc.max(pc.utf8_length(batch)).as_py() or 0))
        for mask, ids in zip(masks, id_sets):
            if ids:
                found = pc.is_in(batch, value_set=pa.array(
                    sorted(ids), type=pa.string()).cast(batch.type))
                mask[start:start + part.num_rows] = np.asarray(
                    pc.fill_null(found, False).to_numpy(
                        zero_copy_only=False), dtype=bool)

    read_groups('batch ids of the cell ids', table, ['cell_id'], group_rows,
                None, dataset_threads(ds), match)
    if left_to_numpy[0]:
        return None
    long_ids = sorted(i for ids in id_sets for i in ids if len(i) > longest[0])
    if len(ds) and long_ids:
        logger.warning(
            f"The batch ids {long_ids} are longer than every batch id of the "
            "dataset: the test and validation rows are found from the cell "
            "ids as a numpy array of strings, as before.")
        return None
    return masks


def _check_split_excludes_heldout(args: dict,
                                  ds: datasets.Dataset,
                                  index_lists: list,
                                  file_path: str,
                                  record: dict | None = None):
    """
    Raise when a precomputed training split selects cells of the test or
    validation batches (`data.test_batch_ids` / `data.val_batch_ids`).
    A split whose record lists these batches as excluded is not scanned.
    """
    heldout = (set(args['data'].get('test_batch_ids') or [])
               | set(args['data'].get('val_batch_ids') or []))
    if not heldout or args['data'].get('allow_heldout_in_split', False):
        return
    if 'cell_id' not in ds.column_names:
        logger.warning(
            f"Cannot check that the precomputed split '{file_path}' excludes "
            "the test and validation batches: the dataset has no cell_id "
            "column.")
        return
    excluded = (record or {}).get('excluded_batch_ids')
    if excluded is not None and heldout <= set(excluded):
        logger.info(
            f"The precomputed split '{file_path}' records that it excludes "
            "the test and validation batches.")
        return
    heldout_mask = _heldout_row_mask(ds, heldout)
    for idx in index_lists:
        n_heldout = int(heldout_mask[np.asarray(idx, dtype=np.int64)].sum())
        if n_heldout:
            raise ValueError(
                f"{n_heldout} of the {len(idx)} rows that the precomputed "
                f"split '{file_path}' selects for training belong to test or "
                "validation batches (data.test_batch_ids / "
                "data.val_batch_ids). The split does not fit this dataset or "
                "these batch lists: rebuild it from this dataset. If training "
                "is meant to include these batches, remove them from the "
                "batch lists or set data.allow_heldout_in_split: true.")


def _check_storage_format(ds: datasets.Dataset, data_path: str):
    """
    Raise when the storage format recorded with a tokenized dataset
    (`terra_tokenizer_params.json`) is not the format of its columns, e.g. a
    folder with the record of another tokenization. Datasets without a record
    are not checked; the readers detect the format by the columns.
    """
    from terra.tokenizers.params import (TOKENIZER_PARAMS_FILE,
                                         read_tokenizer_params)
    record = read_tokenizer_params(data_path)
    if record is None:
        return
    recorded = record.get('storage_format', 'padded')
    stored = 'compact' if is_compact(ds) else 'padded'
    if recorded != stored:
        raise ValueError(
            f"The tokenizer record of '{data_path}' ({TOKENIZER_PARAMS_FILE}) "
            f"gives storage_format {recorded!r}, but its columns are those of "
            f"the {stored!r} format: the record belongs to another "
            "tokenization. Re-tokenize the data or restore its record.")


def prepare_dataset(args: dict, train_mode: bool = False):
    data_path = args['data']['tokenized_data_folder_path']
    ds = load_from_disk(data_path)
    _check_storage_format(ds, data_path)

    # 1) Remove obviously unneeded columns but KEEP cell_id for now
    fields_to_remove = [
        'cell_degrees','batch_value_token','gene_panel_value_token',
        'assay_value_token','species_value_token','tissue_value_token',
        'cls_tokens','cell_total_counts','cell_n_probed_genes'
    ]
    # Modes that don't need rel_x_coord / rel_y_coord at the per-cell
    # level: 'segment' (uses sincos by rank only), 'none' (no spatial
    # encoding at all), and the legacy case where the key is missing.
    if (
        'cell_pos_enc' not in args['meta']
        or args['meta']['cell_pos_enc'] in ('segment', 'none')
    ):
        fields_to_remove += ['rel_x_coord','rel_y_coord']

    existing = [c for c in fields_to_remove if c in ds.column_names]
    if existing:
        ds = ds.remove_columns(existing)

    # Early out with a precomputed evaluation split (data.precomputed_test_split,
    # e.g. written by terra-reproducibility's save_eval_splits.py): its rows,
    # checked against the dataset like every precomputed split, are the test
    # set, without finding them from the cell ids of every row
    # (data.test_batch_ids / data.val_batch_ids are not read). Evaluation
    # cells are held out by design, so they are not checked against the
    # held-out batches; training does not read such a split.
    if args['data'].get('precomputed_test_split'):
        file_path = args['data']['precomputed_test_split']
        if train_mode:
            raise ValueError(
                f"data.precomputed_test_split ('{file_path}') selects the "
                "cells of an evaluation; training reads "
                "data.precomputed_split or data.precomputed_epoch_splits.")
        indices, _ = _read_precomputed_split(file_path, ds)
        if len(indices) and isinstance(indices[0], (list, tuple, np.ndarray)):
            raise ValueError(
                f"data.precomputed_test_split ('{file_path}') holds one list "
                "of rows per epoch; an evaluation split is one list.")
        test_ds = ds.select(indices)
        test_ds.set_format(type="torch", columns=test_ds.column_names,
                           output_all_columns=False)
        logger.info(
            f"Test set: the {len(test_ds)} rows of the precomputed evaluation "
            f"split '{file_path}'.")
        return None, None, test_ds

    # Early outs with precomputed splits
    if args['data'].get('precomputed_epoch_splits'):
        file_path = args['data']['precomputed_epoch_splits']
        epoch_indices, record = _read_precomputed_split(file_path, ds,
                                                        as_arrays=True)
        if train_mode:
            _check_split_excludes_heldout(args, ds, epoch_indices, file_path,
                                          record)
        splits = [_select_rows(ds, idx) for idx in epoch_indices]
        # Drop cell_id if training
        if train_mode and 'cell_id' in splits[0].column_names:
            splits = [s.remove_columns(['cell_id']) for s in splits]
        # Set minimal torch format on each split
        for i in range(len(splits)):
            cols = [c for c in splits[i].column_names if c != 'cell_id' or not train_mode]
            splits[i].set_format(type="torch", columns=cols, output_all_columns=False)
        return splits, None, None
    if args['data'].get('precomputed_split'):
        file_path = args['data']['precomputed_split']
        indices, record = _read_precomputed_split(file_path, ds,
                                                  as_arrays=True)
        if train_mode:
            _check_split_excludes_heldout(args, ds, [indices], file_path,
                                          record)
        ds = _select_rows(ds, indices)
        # Drop cell_id if training
        if train_mode and 'cell_id' in ds.column_names:
            ds = ds.remove_columns(['cell_id'])
        # Set minimal torch format
        cols = [c for c in ds.column_names if c != 'cell_id' or not train_mode]
        ds.set_format(type="torch", columns=cols, output_all_columns=False)
        return ds, None, None

    # Early outs without test and validation sets
    test_set = set(args['data'].get('test_batch_ids', []) or [])
    val_set  = set(args['data'].get('val_batch_ids', [])  or [])

    if len(test_set) == 0 and len(val_set) == 0:
        # Drop cell_id if training
        if train_mode and 'cell_id' in ds.column_names:
            ds = ds.remove_columns(['cell_id'])
        # Set minimal torch format
        cols = [c for c in ds.column_names if c != 'cell_id' or not train_mode]
        ds.set_format(type="torch", columns=cols, output_all_columns=False)
        return ds, None, None

    # Rows of the test and validation batches, on the Arrow cell ids
    masks = _batch_id_masks(ds, [test_set, val_set])
    if masks is not None:
        test_mask, val_mask = masks
    else:
        # Vectorized batch_id extraction
        cell_ids = np.asarray(ds['cell_id'], dtype='U')  # zero-copy from Arrow buffers
        batch_ids = _batch_ids_from_cell_ids(cell_ids)  # "<part0>_<part1>"

        # Masks -> indices (single pass)
        test_mask = np.isin(batch_ids, np.fromiter(test_set, dtype=batch_ids.dtype)) if test_set else np.zeros(len(batch_ids), dtype=bool)
        val_mask  = np.isin(batch_ids, np.fromiter(val_set,  dtype=batch_ids.dtype)) if val_set  else np.zeros(len(batch_ids), dtype=bool)
    train_mask = ~(test_mask | val_mask)

    train_idx = np.nonzero(train_mask)[0]
    val_idx   = np.nonzero(val_mask)[0]
    test_idx  = np.nonzero(test_mask)[0]

    train_ds = _select_rows(ds, train_idx)
    val_ds   = _select_rows(ds, val_idx)
    test_ds  = _select_rows(ds, test_idx)

    # Now drop cell_id for training if requested
    if train_mode and 'cell_id' in train_ds.column_names:
        train_ds = train_ds.remove_columns(['cell_id'])
        if 'cell_id' in val_ds.column_names:  val_ds  = val_ds.remove_columns(['cell_id'])
        if 'cell_id' in test_ds.column_names: test_ds = test_ds.remove_columns(['cell_id'])

    # Minimal torch formatting per split
    def set_minimal_format(d):
        cols = [c for c in d.column_names if c != 'cell_id' or not train_mode]
        d.set_format(type="torch", columns=cols, output_all_columns=False)
        return d

    train_ds = set_minimal_format(train_ds)
    val_ds   = set_minimal_format(val_ds)
    test_ds  = set_minimal_format(test_ds)

    return train_ds, val_ds, test_ds