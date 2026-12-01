import gc
import logging
import math
import time
from collections.abc import Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from .cell_datasets import CellBaseDataset


logger = logging.getLogger(__name__)


_GLOBAL_SEED = 0


class CustomDistributedLengthGroupedSampler(DistributedSampler):
    def __init__(self,
                 cell_dataset: Dataset,
                 batch_size: int,
                 num_replicas: int | None = None,
                 rank: int | None = None,
                 seed: int = 0,
                 drop_last: bool = False,
                 lengths: list[int] | None = None,
                 mega_batch_mult_max: int = 1000,
                 ):
        """
        Distributed Sampler that samples indices in a way that groups
        together features of the dataset of roughly the same length
        while keeping a bit of randomness.
        
        Adapted from Theodoris, C. V. et al. Transfer learning enables
        predictions in network biology. Nature 618, 616–624 (2023);
        https://huggingface.co/ctheodoris/Geneformer/blob/main/geneformer/pretrainer.py
        and
        https://huggingface.co/transformers/v4.4.2/_modules/transformers/trainer_pt_utils.html
        (28.09.2024).

        Parameters
        -----------
        cell_dataset:
            CellGraphDataset or CellNeighborhoodDataset.
        batch_size:
            Batch size for the dataloader and -sampler.
        num_replicas:
            Number of replicas of the distributed sampler.
        rank:
            Rank of the distributed sampler.
        seed:
            Seed for the distributed sampler.
        drop_last:
            If `True`, drop the last incomplete batch.
        lengths:
            List of lengths of the features in the dataset.
        """
        # Validate distributed package
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError(
                    "Requires distributed package to be available.")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError(
                    "Requires distributed package to be available.")
            rank = dist.get_rank()

        self.cell_dataset = cell_dataset
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.drop_last = drop_last

        if self.drop_last and len(self.cell_dataset) % self.num_replicas != 0:
            # Split to nearest available length that is evenly
            # divisible. This is to ensure each rank receives the same
            # amount of data when using this sampler. If the dataset
            # length is evenly divisible by # of replicas, then there is
            # no need to drop any data since the dataset will be split
            # equally.
            self.num_samples = math.ceil(
                (len(self.cell_dataset) - self.num_replicas
                ) / self.num_replicas)
        else:
            self.num_samples = math.ceil(
                len(self.cell_dataset) / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas
        self.seed = seed
        self.lengths = self.cell_dataset.n_nz_tokens
        self.mega_batch_mult_max = mega_batch_mult_max
        # A numpy array of lengths and its check (`_integer_lengths`)
        self._length_source = self._length_array = None

    def __iter__(self) -> Iterator:
        # Deterministically shuffle based on epoch and seed
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        indices = self._length_grouped_order(
            generator=g,
            mega_batch_mult_max=self.mega_batch_mult_max,
            lengths=self._epoch_lengths())

        if isinstance(indices, np.ndarray):
            # The same steps on the array: only this rank's indices become
            # Python ints (a list of all 96M cells of the corpus split costs
            # seconds to make, subsample and free)
            if not self.drop_last:
                indices = np.concatenate(
                    [indices, indices[:(self.total_size - len(indices))]])
            else:
                indices = indices[:self.total_size]
            assert len(indices) == self.total_size
            indices = indices[
                self.rank:self.total_size:self.num_replicas].tolist()
            assert len(indices) == self.num_samples
            return iter(indices)

        if not self.drop_last:
            # Add extra samples to make it evenly divisible
            indices += indices[:(self.total_size - len(indices))]
        else:
            # Remove tail of data to make it evenly divisible
            indices = indices[:self.total_size]
        assert len(indices) == self.total_size

        # Subsample
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def _epoch_lengths(self) -> np.ndarray | None:
        """
        The lengths to sort this epoch's rows by when they differ from
        `self.lengths`: under gene-panel subsampling, the rows' expected
        subsampled lengths (`CellBaseDataset.sampler_lengths`); `None`
        otherwise (`self.lengths` are sorted).
        """
        lengths_of = getattr(self.cell_dataset, 'sampler_lengths', None)
        lengths = lengths_of(self.epoch) if lengths_of is not None else None
        if lengths is None:
            return None
        dataset_epoch = getattr(self.cell_dataset, 'epoch', self.epoch)
        if dataset_epoch != self.epoch:
            raise RuntimeError(
                f'Gene-panel subsampling: the cell dataset is at epoch '
                f'{dataset_epoch}, the sampler at epoch {self.epoch}; call '
                'cell_dataset.set_epoch(epoch) with sampler.set_epoch(epoch), '
                "before the epoch's DataLoader iterator is made.")
        if self.rank == 0:
            total = int(np.asarray(self.lengths).sum(dtype=np.int64))
            kept = int(np.asarray(lengths).sum(dtype=np.int64))
            logger.info(
                f'Gene-panel subsampling, epoch {self.epoch}: the sampler '
                f'keys keep {kept / max(total, 1):.3f} of the read gene '
                'tokens.')
        return lengths

    def _get_length_grouped_indices(self,
                                    mega_batch_mult: int | None = None,
                                    generator: torch.Generator | None = None,
                                    mega_batch_mult_max: int = 1000,
                                    ) -> list[int]:
        """
        Return a list of indices so that each slice of `batch_size`
        consecutive indices correspond to elements of similar lengths.
        To do this, the indices are (1) randomly permuted, (2) grouped
        in mega-batches of size `mega_batch_mult * batch_size`, (3)
        sorted by length in each mega-batch. The result is the
        concatenation of all mega-batches, with the batch of
        `batch_size` containing the element of maximum length placed
        first, so that an OOM error would happen earlier rather than
        later.
        """
        indices = self._length_grouped_order(
            mega_batch_mult, generator, mega_batch_mult_max)
        if isinstance(indices, np.ndarray):
            indices = indices.tolist()
        return indices

    def _length_grouped_order(self,
                              mega_batch_mult: int | None = None,
                              generator: torch.Generator | None = None,
                              mega_batch_mult_max: int = 1000,
                              lengths: np.ndarray | None = None,
                              ) -> np.ndarray | list[int]:
        """
        `_get_length_grouped_indices`, as an int64 array for integer
        lengths (sorted with numpy, `_sorted_megabatches`), else as a list
        (sorted in Python). `lengths` (a 1-D integer array with one entry per
        row) replaces `self.lengths` as the sort keys of this order; the
        permutation and the megabatches are the same.
        """
        if lengths is not None:
            lengths = np.asarray(lengths)
            if (lengths.ndim != 1 or lengths.dtype.kind not in 'iu'
                    or len(lengths) != len(self.lengths)):
                raise ValueError(
                    'The sort keys of an epoch must be a 1-D integer array '
                    f'of {len(self.lengths)} entries, got dtype '
                    f'{lengths.dtype} and shape {lengths.shape}.')
        #t0 = time.perf_counter()

        if mega_batch_mult is None:
            # Default for mega_batch_mult: 1000 or the number to get 4
            # mega batches, whichever is smaller.
            mega_batch_mult = min(
                len(self.lengths) // (self.batch_size * 4),
                mega_batch_mult_max) # 1000
            # Just in case, for tiny datasets
            if mega_batch_mult == 0:
                mega_batch_mult = 1

        # We need to use torch for the random part as a distributed
        # sampler will set the random seed for torch.
        indices = torch.randperm(len(self.lengths), generator=generator)
        megabatch_size = mega_batch_mult * self.batch_size
        if lengths is None:
            lengths = self._integer_lengths()
        if lengths is not None and len(lengths):
            return _sorted_megabatches(indices.numpy(), lengths,
                                       megabatch_size)
        megabatches = [
            indices[i : i + megabatch_size].tolist()
            for i in range(0, len(self.lengths), megabatch_size)]
        megabatches = [
            list(sorted(
                megabatch, key=lambda i: self.lengths[i], reverse=True))
            for megabatch in megabatches]

        # The rest is to get the biggest batch first.
        # Since each megabatch is sorted by descending length, the
        # longest element is the first
        megabatch_maximums = [
            self.lengths[megabatch[0]] for megabatch in megabatches]
        max_idx = torch.argmax(torch.tensor(megabatch_maximums)).item()
        # Switch to put the longest element in first position
        megabatches[0][0], megabatches[max_idx][0] = (
            megabatches[max_idx][0],
            megabatches[0][0])
        
        indices = [item for sublist in megabatches for item in sublist]

        #t1 = time.perf_counter()
        #elapsed_ms = (t1 - t0) * 1000

        return indices

    def _integer_lengths(self) -> np.ndarray | None:
        """
        The lengths as a 1-D integer numpy array, or None if they are not
        integers whose negations are int64 (they are then sorted in Python).
        A numpy array of lengths (`self.lengths`, e.g. the layout lengths of
        a compact dataset) is checked once: the array sorted is that array,
        so changes made to it in place are seen. Other sequences (e.g. a
        list, which may be changed in place between epochs) are converted
        every epoch (seconds for a list of the 96M cells of the corpus
        split).
        """
        source = self.lengths
        if (self._length_source is not None
                and self._length_source[0] is source):
            return self._length_array
        try:
            lengths = np.asarray(source)
        except Exception:
            lengths = None
        int64 = np.iinfo(np.int64)
        if (lengths is None or lengths.ndim != 1
                or lengths.dtype.kind not in 'iu'
                or len(lengths) != len(source)
                or (lengths.size and not (
                    int(lengths.min()) > int64.min
                    and int(lengths.max()) <= int64.max))):
            lengths = None
        if isinstance(source, np.ndarray):
            self._length_source, self._length_array = (source,), lengths
        else:
            self._length_source = self._length_array = None
        return lengths


def _sorted_megabatches(perm: np.ndarray, lengths: np.ndarray,
                        megabatch_size: int) -> np.ndarray:
    """
    `_get_length_grouped_indices` of integer `lengths` with numpy, in the
    same order: the permutation `perm` cut into megabatches, each sorted by
    descending length with equal lengths in the order of the permutation
    (Python's `sorted(..., reverse=True)` is stable, as is an argsort of the
    negated lengths with kind='stable'), then the first element of the
    megabatch whose first element is the longest (the first such megabatch,
    as `torch.argmax`) swapped with the first element of all.
    """
    n = len(perm)
    order = np.empty(n, dtype=np.int64)
    for start in range(0, n, megabatch_size):
        megabatch = perm[start:start + megabatch_size]
        keys = -lengths[megabatch].astype(np.int64)
        if keys.min() >= -32768 and keys.max() <= 32767:
            keys = keys.astype(np.int16)  # sorted by a (stable) radix sort
        order[start:start + len(megabatch)] = megabatch[
            np.argsort(keys, kind='stable')]
    maximums = torch.from_numpy(lengths[order[::megabatch_size]].astype(
        np.int64))
    first = int(torch.argmax(maximums).item()) * megabatch_size
    order[0], order[first] = order[first], order[0]
    return order


def init_dataloader_and_sampler(cell_dataset: CellBaseDataset,
                                batch_size: int,
                                distributed: bool,
                                world_size: int,
                                rank: int,
                                mega_batch_mult_max: int,
                                seed: int = _GLOBAL_SEED,
                                shuffle: bool = False,
                                **dataloader_kwargs,
    ) -> tuple[torch.utils.data.DataLoader,
               torch.utils.data.distributed.DistributedSampler | None]:
    """
    Initialize dataloader and -sampler from a cell dataset.

    Parameters
    -----------
    cell_dataset:
        CellGraphDataset or CellNeighborhoodDataset.
    batch_size:
        Batch size for the dataloader and -sampler.
    distributed:
        If `True`, use distributed mode.
    world_size:
        Number of replicas of the distributed sampler.
    rank:
        Rank of the distributed sampler.
    seed:
        Seed of the sampler's shuffling (the training seed; defaults to the
        historical seed 0).
    shuffle:
        If `True` and not `distributed`, shuffle the data in every epoch (call
        the sampler's `set_epoch` before each epoch). Default `False` keeps the
        order of the dataset.
    dataloader_kwargs:
        Keyword arguments for the dataloader.

    Returns
    --------
    data_loader:
        Torch dataloader.
    dist_sampler (optional):
        Torch distributed sampler.
    """
    if distributed:
        dist_sampler = CustomDistributedLengthGroupedSampler(
            cell_dataset=cell_dataset,
            batch_size=batch_size,
            num_replicas=world_size,
            rank=rank,
            seed=seed,
            mega_batch_mult_max=mega_batch_mult_max)
    else:
        dist_sampler = DistributedSampler(
            dataset=cell_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
        )
        
    dataloader = DataLoader(cell_dataset,
                            batch_size=batch_size,
                            sampler=dist_sampler,
                            **dataloader_kwargs)
    logger.info('Dataloader and -sampler created.')

    return dataloader, dist_sampler