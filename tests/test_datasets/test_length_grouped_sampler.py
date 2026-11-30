"""
The length-grouped sampler sorts each megabatch of a random permutation by
descending length. Integer lengths are sorted with numpy (about 50 s of
Python sorting per epoch for the 96M cells of the corpus split); the order
of the indices must be the one of the Python sort, also for equal lengths.
"""

import array

import numpy as np
import pytest
import torch

from terra.datasets.dataloaders import CustomDistributedLengthGroupedSampler


def _reference_indices(lengths, batch_size, generator, mega_batch_mult_max):
    """_get_length_grouped_indices as sorted in Python (TERRA 7abf568)."""
    mega_batch_mult = min(len(lengths) // (batch_size * 4),
                          mega_batch_mult_max)
    if mega_batch_mult == 0:
        mega_batch_mult = 1
    indices = torch.randperm(len(lengths), generator=generator)
    megabatch_size = mega_batch_mult * batch_size
    megabatches = [indices[i:i + megabatch_size].tolist()
                   for i in range(0, len(lengths), megabatch_size)]
    megabatches = [list(sorted(megabatch, key=lambda i: lengths[i],
                               reverse=True))
                   for megabatch in megabatches]
    megabatch_maximums = [lengths[megabatch[0]] for megabatch in megabatches]
    max_idx = torch.argmax(torch.tensor(megabatch_maximums)).item()
    megabatches[0][0], megabatches[max_idx][0] = (
        megabatches[max_idx][0], megabatches[0][0])
    return [item for sublist in megabatches for item in sublist]


class _CellDataset:
    def __init__(self, lengths):
        self.n_nz_tokens = lengths

    def __len__(self):
        return len(self.n_nz_tokens)


def _reference_order(lengths, batch_size, num_replicas, rank, seed, epoch,
                     drop_last, mega_batch_mult_max):
    """DistributedSampler.__iter__ of the sampler with the Python sort."""
    s = CustomDistributedLengthGroupedSampler(
        _CellDataset(lengths), batch_size=batch_size,
        num_replicas=num_replicas, rank=rank, seed=seed, drop_last=drop_last,
        mega_batch_mult_max=mega_batch_mult_max)
    g = torch.Generator()
    g.manual_seed(seed + epoch)
    indices = _reference_indices(lengths, batch_size, g, mega_batch_mult_max)
    if not drop_last:
        indices += indices[:(s.total_size - len(indices))]
    else:
        indices = indices[:s.total_size]
    return indices[rank:s.total_size:num_replicas]


def _cases():
    rng = np.random.default_rng(0)
    yield 'random', rng.integers(0, 8705, 5000).astype(np.int32)
    yield 'many ties', rng.integers(0, 4, 5000).astype(np.int32)
    yield 'all equal', np.full(3000, 7, dtype=np.int32)
    yield 'ascending', np.arange(4000, dtype=np.int32)
    yield 'descending', np.arange(4000, 0, -1).astype(np.int32)
    yield 'zeros and one max', np.r_[np.zeros(2999), 9].astype(np.int32)
    lengths = rng.integers(0, 50, 4096).astype(np.int32)
    lengths[[100, 2000, 4095]] = 60        # the maximum in several megabatches
    yield 'tied maximums', lengths
    yield 'large lengths', rng.integers(0, 2 ** 40, 3000)   # int64, no radix
    yield 'negative', rng.integers(-40000, 40000, 3000).astype(np.int64)
    yield 'uint16', rng.integers(0, 65535, 3000).astype(np.uint16)
    yield 'list', rng.integers(0, 300, 3000).tolist()
    yield 'array.array', array.array('i', rng.integers(0, 300, 3000).tolist())
    yield 'tensors', list(torch.tensor(rng.integers(0, 9, 700)))
    yield 'tiny', np.array([3, 1, 2], dtype=np.int32)
    yield 'one', np.array([5], dtype=np.int32)


@pytest.mark.parametrize('name,lengths', list(_cases()),
                         ids=[c[0] for c in _cases()])
def test_order_is_that_of_the_python_sort(name, lengths):
    # torch.argmax has no uint16 kernel: the Python sort raised for uint16
    # lengths, numpy sorts them as the Python sort sorts the same values
    reference_lengths = (lengths.astype(np.int32) if name == 'uint16'
                         else lengths)
    for batch_size, num_replicas, mult_max in ((8, 1, 1000), (4, 3, 1000),
                                               (16, 2, 5), (1, 1, 7),
                                               (3, 4, 2)):
        if len(lengths) < num_replicas:
            continue  # the sampler needs a cell per replica
        for drop_last in (False, True):
            for rank in sorted({0, num_replicas - 1}):
                s = CustomDistributedLengthGroupedSampler(
                    _CellDataset(lengths), batch_size=batch_size,
                    num_replicas=num_replicas, rank=rank, seed=11,
                    drop_last=drop_last, mega_batch_mult_max=mult_max)
                for epoch in (0, 3):
                    s.set_epoch(epoch)
                    got = list(s)
                    expected = _reference_order(
                        reference_lengths, batch_size, num_replicas, rank,
                        11, epoch, drop_last, mult_max)
                    assert got == expected, (name, batch_size, num_replicas,
                                             mult_max, drop_last, rank, epoch)
                    assert all(type(i) is int for i in got)


def test_non_integer_lengths_are_sorted_in_python():
    rng = np.random.default_rng(1)
    for lengths in (rng.random(500), [1.5, 2.0, 1.5, 0.5] * 50,
                    [3, 'a'] * 10):
        s = CustomDistributedLengthGroupedSampler(
            _CellDataset(lengths), batch_size=4, num_replicas=2, rank=1,
            seed=2)
        assert s._integer_lengths() is None
        if isinstance(lengths[1], str):
            with pytest.raises(TypeError):
                list(s)
            continue
        assert list(s) == _reference_order(lengths, 4, 2, 1, 2, 0, False,
                                           1000)
    # boolean lengths are sorted in Python too (where torch.argmax raises)
    s = CustomDistributedLengthGroupedSampler(
        _CellDataset(np.ones(20, dtype=bool)), batch_size=4, num_replicas=1,
        rank=0, seed=2)
    assert s._integer_lengths() is None
    # RuntimeError in torch 2.11, NotImplementedError (a subclass) in 2.15
    with pytest.raises(RuntimeError):
        list(s)


def test_megabatches_with_numpy_lengths(monkeypatch):
    # the corpus layout: int32 lengths, megabatches of 1000 batches
    rng = np.random.default_rng(2)
    lengths = rng.integers(0, 2817, 300_000).astype(np.int32)
    s = CustomDistributedLengthGroupedSampler(
        _CellDataset(lengths), batch_size=64, num_replicas=16, rank=5,
        seed=0)
    g = torch.Generator()
    g.manual_seed(0)
    expected = _reference_indices(lengths, 64, g, 1000)
    g.manual_seed(0)
    got = s._get_length_grouped_indices(generator=g, mega_batch_mult_max=1000)
    assert got == expected
    # the first batch holds the longest cell
    assert lengths[got[0]] == lengths.max()


def test_lengths_set_to_another_object_are_converted_again():
    # the integer array is made once per lengths object
    rng = np.random.default_rng(4)
    first = rng.integers(0, 50, 400).astype(np.int32)
    second = first[::-1].copy()
    s = CustomDistributedLengthGroupedSampler(
        _CellDataset(first), batch_size=4, num_replicas=2, rank=0, seed=3)
    assert list(s) == _reference_order(first, 4, 2, 0, 3, 0, False, 1000)
    s.lengths = second
    assert list(s) == _reference_order(second, 4, 2, 0, 3, 0, False, 1000)
    s.lengths = second.tolist()
    assert list(s) == _reference_order(second, 4, 2, 0, 3, 0, False, 1000)


def test_lengths_changed_in_place_are_sorted_as_they_are():
    # As in the Python sort, lengths changed in place between epochs are
    # sorted as they are then: a list is converted every epoch, a numpy
    # array is the array sorted
    rng = np.random.default_rng(5)
    for lengths in (rng.integers(0, 50, 400).tolist(),
                    rng.integers(0, 50, 400).astype(np.int32)):
        s = CustomDistributedLengthGroupedSampler(
            _CellDataset(lengths), batch_size=4, num_replicas=2, rank=0,
            seed=3)
        assert list(s) == _reference_order(lengths, 4, 2, 0, 3, 0, False,
                                           1000)
        lengths[17] = 1000
        s.set_epoch(1)
        order = list(s)
        assert order == _reference_order(lengths, 4, 2, 0, 3, 1, False, 1000)
        assert order[0] == 17          # the longest cell comes first


def test_lengths_whose_negation_overflows_are_sorted_in_python():
    # the numpy sort negates the lengths as int64
    lengths = np.array([5, np.iinfo(np.int64).min, 3, 7] * 25, dtype=np.int64)
    s = CustomDistributedLengthGroupedSampler(
        _CellDataset(lengths), batch_size=4, num_replicas=1, rank=0, seed=1)
    assert s._integer_lengths() is None
    assert list(s) == _reference_order(lengths, 4, 1, 0, 1, 0, False, 1000)
