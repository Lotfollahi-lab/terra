"""
Precomputed splits hold row numbers of a tokenized dataset. A split applied to
another tokenization of the data (whose row order changed, e.g. after the
corpus was re-tokenized) silently selected other cells, including cells of
the held-out batches. Splits written by ``save_precomputed_split`` record the
dataset they were made for and are refused for any other; training refuses a
split that selects cells of the test or validation batches.
"""

import logging
import pickle

import pytest
from datasets import Dataset

from terra.datasets.utils import (load_precomputed_split, prepare_dataset,
                                  save_precomputed_split)

# 24 cells: 4 per batch of 1_batch0..1_batch2 and 2_batch0..2_batch2
CELL_IDS = [f'{d}_batch{b}_{c}' for d in (1, 2) for b in range(3)
            for c in range(4)]


def _dataset(cell_ids=CELL_IDS):
    return Dataset.from_dict({
        'cell_id': cell_ids,
        'tokens': [[i + 2, i + 3] for i in range(len(cell_ids))]})


def _args(dataset_path, **data):
    return {'data': {'tokenized_data_folder_path': str(dataset_path), **data},
            'meta': {'cell_pos_enc': 'segment'}}


def test_split_round_trip(tmp_path):
    ds = _dataset()
    save_precomputed_split(ds, [0, 5, 7], tmp_path / 'split.pkl')
    assert load_precomputed_split(tmp_path / 'split.pkl', ds) == [0, 5, 7]


def test_split_of_another_tokenization_raises(tmp_path):
    save_precomputed_split(_dataset(), list(range(12)), tmp_path / 'split.pkl')
    # Same cells, files tokenized in another order
    reordered = _dataset(CELL_IDS[12:] + CELL_IDS[:12])
    with pytest.raises(ValueError, match='another tokenization'):
        load_precomputed_split(tmp_path / 'split.pkl', reordered)


def test_split_of_dataset_with_other_length_raises(tmp_path):
    save_precomputed_split(_dataset(), [0, 1], tmp_path / 'split.pkl')
    with pytest.raises(ValueError, match='24 rows, but the dataset has 20'):
        load_precomputed_split(tmp_path / 'split.pkl', _dataset(CELL_IDS[:20]))


def test_legacy_split_is_used_with_a_warning(tmp_path, caplog):
    with open(tmp_path / 'split.pkl', 'wb') as f:
        pickle.dump([1, 2], f)
    with caplog.at_level(logging.WARNING):
        assert load_precomputed_split(tmp_path / 'split.pkl', _dataset()) == [
            1, 2]
    assert 'bare list of row numbers' in caplog.text


@pytest.mark.parametrize('legacy', [False, True])
def test_training_split_with_heldout_cells_raises(tmp_path, legacy):
    ds = _dataset()
    ds.save_to_disk(tmp_path / 'ds')
    # Rows 4-7 are the cells of 1_batch1
    if legacy:
        with open(tmp_path / 'split.pkl', 'wb') as f:
            pickle.dump(list(range(8)), f)
    else:
        save_precomputed_split(ds, list(range(8)), tmp_path / 'split.pkl')
    args = _args(tmp_path / 'ds', precomputed_split=str(tmp_path / 'split.pkl'),
                 test_batch_ids=['1_batch1'], val_batch_ids=None)
    with pytest.raises(ValueError, match='4 of the 8 rows'):
        prepare_dataset(args, train_mode=True)
    # Evaluation use is not checked, and training can opt out
    assert len(prepare_dataset(args)[0]) == 8
    args['data']['allow_heldout_in_split'] = True
    assert len(prepare_dataset(args, train_mode=True)[0]) == 8


def test_training_split_without_heldout_cells_is_accepted(tmp_path):
    ds = _dataset()
    ds.save_to_disk(tmp_path / 'ds')
    train_rows = [i for i, c in enumerate(CELL_IDS)
                  if not c.startswith(('1_batch1_', '2_batch2_'))]
    save_precomputed_split(ds, train_rows, tmp_path / 'split.pkl')
    args = _args(tmp_path / 'ds', precomputed_split=str(tmp_path / 'split.pkl'),
                 test_batch_ids=['1_batch1'], val_batch_ids=['2_batch2'])
    train, val, test = prepare_dataset(args, train_mode=True)
    assert len(train) == 16 and val is None and test is None


def test_epoch_splits_are_checked(tmp_path):
    ds = _dataset()
    ds.save_to_disk(tmp_path / 'ds')
    save_precomputed_split(ds, [[0, 1], [4, 9]], tmp_path / 'split.pkl')
    args = _args(tmp_path / 'ds',
                 precomputed_epoch_splits=str(tmp_path / 'split.pkl'),
                 test_batch_ids=['1_batch1'])
    with pytest.raises(ValueError, match='1 of the 2 rows'):
        prepare_dataset(args, train_mode=True)


def test_split_recording_its_excluded_batches_is_not_scanned(tmp_path,
                                                             monkeypatch):
    # The training split of split_dataset.py records the held-out batches it
    # excludes; training then skips the scan of every cell id
    ds = _dataset()
    ds.save_to_disk(tmp_path / 'ds')
    train_rows = [i for i, c in enumerate(CELL_IDS)
                  if not c.startswith('1_batch1_')]
    save_precomputed_split(ds, train_rows, tmp_path / 'split.pkl',
                           excluded_batch_ids=['1_batch1', '2_batch2'])
    import terra.datasets.utils as U

    def no_scan(*args, **kwargs):
        raise AssertionError('scanned')
    monkeypatch.setattr(U, '_heldout_row_mask', no_scan)
    args = _args(tmp_path / 'ds', precomputed_split=str(tmp_path / 'split.pkl'),
                 test_batch_ids=['1_batch1'])
    assert len(prepare_dataset(args, train_mode=True)[0]) == 20
    # Batches the record does not list are scanned
    args['data']['val_batch_ids'] = ['2_batch0']
    with pytest.raises(AssertionError, match='scanned'):
        prepare_dataset(args, train_mode=True)


def test_vectorized_heldout_scan_matches_the_batch_id_rule():
    from terra.datasets.utils import _heldout_row_mask
    cell_ids = CELL_IDS + ['1_batch10_0', '1_batch1', 'x-1_batch1_0', 'nobatch']
    ds = _dataset(cell_ids)
    heldout = {'1_batch1', 'x-1_batch1'}
    fast = _heldout_row_mask(ds, heldout)                     # Arrow column
    slow = _heldout_row_mask(ds.select(range(len(ds))), heldout)  # indices
    assert fast.tolist() == slow.tolist()
    assert [c for c, m in zip(cell_ids, fast) if m] == [
        '1_batch1_0', '1_batch1_1', '1_batch1_2', '1_batch1_3', '1_batch1',
        'x-1_batch1_0']


def test_identity_rows_are_read_ahead(tmp_path, monkeypatch):
    # The recorded rows are read ahead in parallel (each may be in another
    # record batch of a large corpus); the check is unchanged
    from datasets import load_from_disk

    from terra.datasets import prefetch as P
    real = P._read_range
    calls = []

    def read(scratch, address, size):
        calls.append((address, size))
        real(scratch, address, size)
    monkeypatch.setattr(P, '_read_range', read)
    _dataset().save_to_disk(tmp_path / 'ds', num_shards=3)
    ds = load_from_disk(str(tmp_path / 'ds'))
    save_precomputed_split(ds, [0, 5, 7], tmp_path / 'split.pkl')
    assert calls
    _dataset(CELL_IDS[12:] + CELL_IDS[:12]).save_to_disk(tmp_path / 'other',
                                                         num_shards=3)
    other = load_from_disk(str(tmp_path / 'other'))
    for threads in ('0', '1', '4'):
        monkeypatch.setenv('TERRA_PREFETCH_THREADS', threads)
        calls.clear()
        assert load_precomputed_split(tmp_path / 'split.pkl', ds) == [0, 5, 7]
        assert bool(calls) == (threads == '4')
        with pytest.raises(ValueError, match='another tokenization'):
            load_precomputed_split(tmp_path / 'split.pkl', other)
        # an in-memory dataset is not read ahead
        calls.clear()
        assert load_precomputed_split(tmp_path / 'split.pkl',
                                      _dataset()) == [0, 5, 7]
        assert calls == []


def _same_selection(a, b):
    """The same rows in the same order, with the same format."""
    assert len(a) == len(b)
    assert a.format == b.format
    assert a.column_names == b.column_names
    assert a.features == b.features
    assert (a._indices is None) == (b._indices is None)
    assert a.with_format(None)[:] == b.with_format(None)[:]
    for i in range(len(a)):
        x, y = a[i], b[i]
        assert list(x) == list(y)
        for key in x:
            if hasattr(x[key], 'tolist'):
                assert x[key].tolist() == y[key].tolist(), key
            else:
                assert x[key] == y[key], key


@pytest.mark.parametrize('kind', ['list', 'int64', 'int32', 'uint64'])
def test_select_rows_selects_as_select(tmp_path, kind):
    import numpy as np
    from datasets import load_from_disk

    from terra.datasets.utils import _select_rows
    _dataset().save_to_disk(tmp_path / 'ds', num_shards=3)
    loaded = load_from_disk(str(tmp_path / 'ds'))
    bases = {
        'loaded': loaded,
        'in memory': _dataset(),
        'mapped': loaded.select([20, 1, 2, 9, 9, 13, 0, 23, 4, 5, 11]),
        'torch': loaded.with_format('torch', columns=['tokens']),
        'numpy, all columns': loaded.with_format(
            'numpy', columns=['tokens'], output_all_columns=True),
        'sliced': loaded.select(range(3, 20)),
    }
    for name, base in bases.items():
        n = len(base)
        for rows in ([5, 0, n - 1, 7, 7], [3, 4, 5], list(range(n)), [n - 1],
                     [], [2, 1, 0], [1, 3, 2, 3]):
            if kind == 'list':
                idx = list(rows)
            else:
                idx = np.asarray(rows, dtype=kind)
            expected = base.select(list(rows))
            got = _select_rows(base, idx)
            _same_selection(got, expected)
            if got._indices is not None:
                assert got._indices.column(0).to_pylist() == \
                    expected._indices.column(0).to_pylist()
            # a fingerprint of the dataset and the rows
            assert got._fingerprint == _select_rows(base, idx)._fingerprint
            if rows:
                assert got._fingerprint != base._fingerprint
                assert got._fingerprint != _select_rows(
                    base, list(rows)[::-1] + [0])._fingerprint
    # rows out of range raise as for select
    for rows in ([24], [0, 30]):
        with pytest.raises(IndexError):
            loaded.select(rows)
        with pytest.raises(IndexError):
            _select_rows(loaded, rows if kind == 'list'
                         else np.asarray(rows, dtype=kind))


def test_select_rows_of_other_indices():
    from terra.datasets.utils import _select_rows
    ds = _dataset()
    for idx in (range(2, 9), iter([3, 1]), [1.5], (4, 2)):
        if isinstance(idx, list):
            with pytest.raises(Exception):
                ds.select(idx)
            with pytest.raises(Exception):
                _select_rows(ds, idx)
            continue
        expected = ds.select(list(range(2, 9)) if isinstance(idx, range)
                             else [3, 1] if not isinstance(idx, tuple)
                             else [4, 2])
        _same_selection(_select_rows(ds, idx), expected)


def test_prepare_dataset_does_not_hash_the_split(tmp_path, monkeypatch):
    # datasets hashes a list of row numbers given to select for the
    # fingerprint of the new dataset (70-90 s for the 96M rows of the corpus
    # split); prepare_dataset selects the rows without
    import datasets.fingerprint as F
    from datasets import load_from_disk
    real = F.update_fingerprint

    def update(fingerprint, transform, transform_args):
        indices = transform_args.get('indices')
        if (indices is not None and not isinstance(indices, range)
                and len(indices) > 1000):
            raise AssertionError('the row numbers were hashed')
        return real(fingerprint, transform, transform_args)
    monkeypatch.setattr(F, 'update_fingerprint', update)
    n = 3000
    cell_ids = [f'{1 + i % 2}_batch{i // 1000}_{i}' for i in range(n)]
    ds = Dataset.from_dict({'cell_id': cell_ids,
                            'tokens': [[i, i + 1] for i in range(n)]})
    ds.save_to_disk(tmp_path / 'ds', num_shards=2)
    loaded = load_from_disk(str(tmp_path / 'ds'))
    rows = [i for i in range(n) if cell_ids[i].split('_')[1] != 'batch1'][::-1]
    save_precomputed_split(loaded, rows, tmp_path / 'split.pkl',
                           excluded_batch_ids=['1_batch1', '2_batch1'])
    save_precomputed_split(loaded, [rows, rows[:1500]],
                           tmp_path / 'epochs.pkl',
                           excluded_batch_ids=['1_batch1', '2_batch1'])
    with pytest.raises(AssertionError, match='hashed'):
        loaded.select(rows)
    for train_mode in (False, True):
        args = _args(tmp_path / 'ds', precomputed_split=str(
            tmp_path / 'split.pkl'), test_batch_ids=['1_batch1', '2_batch1'])
        train = prepare_dataset(args, train_mode=train_mode)[0]
        assert len(train) == len(rows)
        assert train.with_format(None)['tokens'] == [[i, i + 1] for i in rows]
        args = _args(tmp_path / 'ds', precomputed_epoch_splits=str(
            tmp_path / 'epochs.pkl'), test_batch_ids=['1_batch1'])
        epochs = prepare_dataset(args, train_mode=train_mode)[0]
        assert [len(e) for e in epochs] == [len(rows), 1500]
        assert epochs[1].with_format(None)['tokens'] == [
            [i, i + 1] for i in rows[:1500]]
        # without a split: the rows of the batches
        args = _args(tmp_path / 'ds', test_batch_ids=['1_batch1'],
                     val_batch_ids=['2_batch1'])
        train, val, test = prepare_dataset(args, train_mode=train_mode)
        assert train.with_format(None)['tokens'] == [
            [i, i + 1] for i in sorted(rows)]
        assert len(val) == len(test) == 500


def test_heldout_scan_reads_ahead(tmp_path, monkeypatch):
    # The scan of every cell id (a split that does not record the held-out
    # batches) reads the record batches of the next groups of rows ahead
    from datasets import load_from_disk

    from terra.datasets import prefetch as P
    from terra.datasets.utils import _heldout_row_mask
    real = P._read_range
    calls = []

    def read(scratch, address, size):
        calls.append((address, size))
        real(scratch, address, size)
    monkeypatch.setattr(P, '_read_range', read)
    cell_ids = CELL_IDS * 5 + ['1_batch10_0', '1_batch1', 'x-1_batch1_0']
    ds = _dataset(cell_ids)
    ds.save_to_disk(tmp_path / 'ds', num_shards=4)
    loaded = load_from_disk(str(tmp_path / 'ds'))
    heldout = {'1_batch1', '2_batch2', 'x-1_batch1'}
    # the reference: the batch id rule on a selection with an indices
    # mapping (the rows in reverse order), which is not scanned by groups
    reverse = ds.select(list(range(len(ds)))[::-1])
    assert reverse._indices is not None
    expected = _heldout_row_mask(reverse, heldout)[::-1].tolist()
    assert sum(expected) == 42
    for threads in ('0', '4'):
        monkeypatch.setenv('TERRA_PREFETCH_THREADS', threads)
        for group_rows in (1, 7, 262_144):
            calls.clear()
            got = _heldout_row_mask(loaded, heldout, group_rows=group_rows)
            assert got.tolist() == expected
            assert bool(calls) == (threads == '4')
    assert not [t for t in __import__('threading').enumerate()
                if t.name.startswith('terra-prefetch')]


def test_split_of_int64_arrays(tmp_path):
    # A split whose row numbers were saved as int64 arrays (nothing to
    # convert from millions of unpickled Python ints) selects the same rows
    import numpy as np
    from datasets import load_from_disk
    n = 30
    cell_ids = [f'{1 + i % 2}_batch{i // 10}_{i}' for i in range(n)]
    ds = Dataset.from_dict({'cell_id': cell_ids,
                            'tokens': [[i, i + 1] for i in range(n)]})
    ds.save_to_disk(tmp_path / 'ds', num_shards=2)
    loaded = load_from_disk(str(tmp_path / 'ds'))
    rows = [i for i in range(n) if cell_ids[i].split('_')[1] != 'batch1'][::-1]
    excluded = ['1_batch1', '2_batch1']
    save_precomputed_split(loaded, np.asarray(rows, dtype=np.int64),
                           tmp_path / 'split.pkl', excluded_batch_ids=excluded)
    save_precomputed_split(loaded, [np.asarray(rows), np.asarray(rows[:7])],
                           tmp_path / 'epochs.pkl', excluded_batch_ids=excluded)
    for train_mode in (False, True):
        args = _args(tmp_path / 'ds', test_batch_ids=['1_batch1'],
                     precomputed_split=str(tmp_path / 'split.pkl'))
        train = prepare_dataset(args, train_mode=train_mode)[0]
        assert train.with_format(None)['tokens'] == [[i, i + 1] for i in rows]
        args = _args(tmp_path / 'ds', test_batch_ids=['1_batch1'],
                     precomputed_epoch_splits=str(tmp_path / 'epochs.pkl'))
        epochs = prepare_dataset(args, train_mode=train_mode)[0]
        assert [e.with_format(None)['tokens'] for e in epochs] == [
            [[i, i + 1] for i in r] for r in (rows, rows[:7])]
    # a split without the record of its excluded batches is scanned
    save_precomputed_split(loaded, np.asarray(rows + [10]),
                           tmp_path / 'heldout.pkl')
    args = _args(tmp_path / 'ds', test_batch_ids=['1_batch1'],
                 precomputed_split=str(tmp_path / 'heldout.pkl'))
    with pytest.raises(ValueError, match='belong to test or validation'):
        prepare_dataset(args, train_mode=True)
