"""
Reading ahead of single-threaded passes over memory-mapped Arrow data.

``datasets.load_from_disk`` memory-maps the arrow files of a dataset: a pass
over its columns reads a page of a file when it first touches it. On a
network file system such as Lustre, a page that is not in the node's page
cache costs a synchronous read of tens of milliseconds, during which the pass
holds the GIL. A pass that reads a small region of every record batch (e.g.
the lengths stored at the end of each 1000-row record batch of a 112.6M-row
corpus: 115,488 regions 12 MB apart) then waits for one read after the other:
hours with a cold cache.

``Prefetcher`` reads the byte ranges of the buffers that a pass is about to
read from a pool of threads, a window of steps ahead of the pass. A thread
reads a range by copying it into its own scratch memory with
``ctypes.memmove``, a foreign call that releases the GIL while a page fault
blocks it, so the reads of many ranges overlap while the pass computes on
pages already read. (``madvise(MADV_WILLNEED)`` is a hint that does not wait
for the data, and ``os.pread`` would need the file offsets of the buffers.)
It only reads memory that the pass reads, so the pass's results do not
change, and its threads are joined when the pass ends (DataLoader workers
are forked later).

The number of threads is the ``threads`` argument of the passes, else the
environment variable ``TERRA_PREFETCH_THREADS``, else 64; 0 or 1 reads
nothing ahead, and a value that is not a number of threads raises. It is the
number of each process: every rank of a training job runs the passes with
its own threads (8 x 64 threads on a node of 8 ranks, reading the same pages
through the node's page cache). Datasets that are not memory-mapped from
files are not read ahead.
"""

from __future__ import annotations

import ctypes
import logging
import math
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

logger = logging.getLogger(__name__)

ENV_THREADS = 'TERRA_PREFETCH_THREADS'
DEFAULT_THREADS = 64
# Steps (e.g. groups of rows) read ahead of the step a pass computes
DEFAULT_WINDOW = 4
# Bytes a thread copies per call (its scratch memory)
_SCRATCH_BYTES = 1 << 16
_PAGE = mmap.PAGESIZE
_local = threading.local()


def prefetch_threads(threads: int | None = None) -> int:
    """
    Number of threads to read ahead with: `threads` if given, else the
    environment variable `TERRA_PREFETCH_THREADS`, else 64. 0 for 0 or 1
    (no reading ahead). Raises for a variable that is not a whole number of
    0 or more.
    """
    if threads is None:
        value = os.environ.get(ENV_THREADS, '').strip()
        if not value:
            return DEFAULT_THREADS
        try:
            threads = int(value)
        except ValueError:
            threads = -1
        if threads < 0:
            raise ValueError(
                f'{ENV_THREADS}={value!r} is not a number of threads: set it '
                'to 0 to read nothing ahead, or to the number of threads of '
                f'each process (default {DEFAULT_THREADS}).')
    threads = int(threads)
    if threads < 0:
        raise ValueError(f'Invalid number of prefetch threads: {threads}.')
    return threads if threads > 1 else 0


def memory_mapped(dataset) -> bool:
    """`True` if a Hugging Face dataset reads memory-mapped arrow files."""
    try:
        return bool(dataset.cache_files)
    except Exception:  # not a datasets.Dataset
        return False


def buffer_ranges(arrays, own_buffers_only: bool = False):
    """
    Byte ranges of the buffers of pyarrow `arrays` (e.g. the chunks of a
    column), from their metadata: no data is read.

    Parameters
    ----------
    arrays:
        Iterable of pyarrow arrays.
    own_buffers_only:
        Only the buffers of the arrays themselves (validity and offsets or
        data), not those of their children (e.g. the offsets of a list
        array, without its values).

    Returns
    ----------
    ranges, buffers:
        List of (address, size) of the non-empty buffers, and the buffers
        (to keep their memory alive while it is read).
    """
    ranges, buffers = [], []
    for array in arrays:
        bufs = array.buffers()
        if own_buffers_only:
            bufs = bufs[:array.type.num_buffers]
        for buf in bufs:
            if buf is not None and buf.size > 0 and buf.address:
                ranges.append((buf.address, buf.size))
                buffers.append(buf)
    return ranges, buffers


def coalesce(ranges) -> list[tuple[int, int]]:
    """
    Sorted, merged (address, size) ranges: ranges that overlap or lie less
    than a page apart become one. Each byte between two such ranges lies on
    a page that holds a byte of one of them (the gap is shorter than a
    page), so reading it reads only pages of the ranges.
    """
    merged = []
    for address, size in sorted(ranges):
        end = address + size
        if merged and address - merged[-1][1] < _PAGE:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([address, end])
    return [(lo, hi - lo) for lo, hi in merged]


def _read_range(scratch, address: int, size: int):
    """
    Read `size` bytes at `address` by copying them into `scratch`
    (`ctypes.memmove` releases the GIL while a page fault blocks it).
    """
    while size > 0:
        n = min(size, _SCRATCH_BYTES)
        ctypes.memmove(scratch, address, n)
        address += n
        size -= n


def _read_ranges(ranges, buffers):
    # `buffers` keeps the memory of the ranges alive until they are read
    scratch = getattr(_local, 'scratch', None)
    if scratch is None:
        scratch = _local.scratch = ctypes.create_string_buffer(_SCRATCH_BYTES)
    for address, size in ranges:
        _read_range(scratch, address, size)


class Prefetcher:
    """
    A pool of `threads` threads that read byte ranges ahead of a pass; a
    context manager. Leaving it drops the reads not started yet and joins
    the threads, also when the pass raises. With fewer than 2 threads it
    reads nothing.
    """

    def __init__(self, threads: int):
        self.threads = threads if threads > 1 else 0
        self._pool = None

    def __enter__(self):
        if self.threads:
            self._pool = ThreadPoolExecutor(
                max_workers=self.threads, thread_name_prefix='terra-prefetch')
        return self

    def __exit__(self, *exc_info):
        self._stop()
        return False

    def _stop(self):
        """Drop the reads not started, join the threads."""
        if self._pool is not None:
            pool, self._pool = self._pool, None
            pool.shutdown(wait=True, cancel_futures=True)

    @property
    def active(self) -> bool:
        return self._pool is not None

    def submit(self, ranges, buffers=()) -> list:
        """
        Start reading `ranges` ((address, size) pairs of the `buffers`); the
        returned handle is passed to `wait`. If a thread cannot be started
        (e.g. a limit on the number of processes), reading ahead stops with
        a warning and the pass reads the data itself.
        """
        if self._pool is None or not ranges:
            return []
        ranges = coalesce(ranges)
        n_tasks = min(len(ranges), self.threads)
        size = math.ceil(len(ranges) / n_tasks)
        handle = []
        try:
            for i in range(0, len(ranges), size):
                handle.append(self._pool.submit(
                    _read_ranges, ranges[i:i + size], buffers))
        except RuntimeError as error:  # "can't start new thread"
            logger.warning(f'Reading ahead stopped: {error}.')
            self._stop()
        return handle

    def wait(self, handle):
        """Wait until the ranges of `handle` are read; raises their errors."""
        for future in handle:
            if not future.cancelled():
                future.result()

    def read(self, ranges, buffers=()):
        """Read `ranges` and wait for them."""
        self.wait(self.submit(ranges, buffers))

    def steps(self, n_steps: int, ranges_of, window: int = DEFAULT_WINDOW):
        """
        Yield 0, ..., n_steps - 1. Before step k is yielded, the ranges of
        step k (`ranges_of(k)`, returning ranges and buffers as
        `buffer_ranges`) are read and those of the next `window` steps are
        being read.
        """
        if not self.active:
            yield from range(n_steps)
            return
        handles = {}
        submitted = 0
        for k in range(n_steps):
            while submitted < min(n_steps, k + 1 + window):
                handles[submitted] = self.submit(*ranges_of(submitted))
                submitted += 1
            self.wait(handles.pop(k))
            yield k


def dataset_threads(dataset, threads: int | None = None) -> int:
    """
    Threads to read a Hugging Face dataset ahead with (`prefetch_threads`):
    0 for a dataset that is not memory-mapped from files.
    """
    return prefetch_threads(threads) if memory_mapped(dataset) else 0


class TableRanges:
    """
    The chunks (record batches) of some columns of a pyarrow table by the
    rows they hold, and the byte ranges of their buffers, from the table's
    metadata.
    """

    def __init__(self, table, columns, own_buffers_only: bool = False):
        self.own_buffers_only = own_buffers_only
        self.schema = table.select(list(columns)).schema
        self._columns = []
        for name in columns:
            chunks = table.column(name).chunks
            bounds = np.zeros(len(chunks) + 1, dtype=np.int64)
            np.cumsum([len(c) for c in chunks], out=bounds[1:])
            self._columns.append((chunks, bounds))

    @property
    def n_chunks(self) -> int:
        """Chunks of the first column."""
        return len(self._columns[0][0]) if self._columns else 0

    def chunks_of_rows(self, start: int, stop: int, column: int = 0) -> range:
        """Chunks of a column that hold the rows [start, stop)."""
        bounds = self._columns[column][1]
        stop = min(stop, int(bounds[-1]))
        if stop <= start:
            return range(0)
        first = int(np.searchsorted(bounds, start, side='right')) - 1
        last = int(np.searchsorted(bounds, stop - 1, side='right')) - 1
        return range(first, last + 1)

    def rows(self, start: int, stop: int):
        """Ranges and buffers (`buffer_ranges`) of the rows [start, stop)."""
        ranges, buffers = [], []
        for i, (chunks, _) in enumerate(self._columns):
            r, b = buffer_ranges(
                [chunks[j] for j in self.chunks_of_rows(start, stop, i)],
                self.own_buffers_only)
            ranges += r
            buffers += b
        return ranges, buffers

    def chunks_holding(self, rows: np.ndarray, column: int = 0) -> np.ndarray:
        """Sorted indices of the chunks of a column that hold `rows`."""
        bounds = self._columns[column][1]
        rows = np.asarray(rows, dtype=np.int64)
        rows = rows[(rows >= 0) & (rows < bounds[-1])]
        return np.unique(np.searchsorted(bounds, rows, side='right') - 1)

    def chunk_ranges(self, column: int, chunk_indices):
        """Ranges and buffers of chunks of a column."""
        chunks = self._columns[column][0]
        return buffer_ranges([chunks[int(j)] for j in chunk_indices],
                             self.own_buffers_only)

    def take(self, rows):
        """
        The `rows` of the columns (in this order, which may repeat rows), as
        a table of one-row slices of their chunks (zero-copy; unlike slices
        of the table, a slice of a chunk does not walk the chunks before
        it).
        """
        import pyarrow as pa
        rows = np.asarray(rows, dtype=np.int64)
        arrays = []
        for (chunks, bounds), field in zip(self._columns, self.schema):
            if rows.size and (rows.min() < 0 or rows.max() >= bounds[-1]):
                raise IndexError(f'Rows outside [0, {int(bounds[-1])}).')
            which = np.searchsorted(bounds, rows, side='right') - 1
            local = rows - bounds[which]
            arrays.append(pa.chunked_array(
                [chunks[i].slice(j, 1)
                 for i, j in zip(which.tolist(), local.tolist())],
                type=field.type))
        return pa.Table.from_arrays(arrays, schema=self.schema)


def read_rows_ahead(table_ranges: TableRanges, rows, threads: int,
                    max_chunk_bytes: int = 1 << 22, step: int = 256):
    """
    Read the chunks (record batches) of the columns of `table_ranges` that
    hold `rows`, with `threads` threads, before a computation reads these
    rows (e.g. a few rows spread over the whole table, each in another
    record batch). Chunks whose buffers in a column exceed `max_chunk_bytes`
    are left to the computation.
    """
    if threads < 2 or len(rows) == 0:
        return
    per_column = [table_ranges.chunks_holding(rows, i)
                  for i in range(len(table_ranges.schema))]
    n_steps = math.ceil(max(len(c) for c in per_column) / step)

    def ranges_of(k):
        ranges, buffers = [], []
        for i, chunk_indices in enumerate(per_column):
            for j in chunk_indices[k * step:(k + 1) * step]:
                r, b = table_ranges.chunk_ranges(i, [j])
                if sum(size for _, size in r) <= max_chunk_bytes:
                    ranges += r
                    buffers += b
        return ranges, buffers

    with Prefetcher(threads) as prefetcher:
        for _ in prefetcher.steps(n_steps, ranges_of):
            pass


def read_dataset_rows_ahead(dataset, columns, positions,
                            threads: int | None = None):
    """
    `read_rows_ahead` for rows (`positions`) of a Hugging Face dataset, with
    or without an indices mapping (`dataset_threads` threads).
    """
    threads = dataset_threads(dataset, threads)
    positions = np.asarray(positions, dtype=np.int64)
    if not threads or positions.size == 0:
        return
    if positions.min() < 0 or positions.max() >= len(dataset):
        return  # left to the reader (which raises)
    table = dataset.data
    table = getattr(table, 'table', table)
    if any(column not in table.column_names for column in columns):
        return  # left to the reader (which raises)
    indices = getattr(dataset, '_indices', None)
    if indices is not None:
        import pyarrow as pa
        positions = np.asarray(indices.column(0).take(
            pa.array(positions)).to_numpy(), dtype=np.int64)
    read_rows_ahead(TableRanges(table, columns), positions, threads)


def read_groups(name: str, table, columns, group_rows: int,
                 selected: np.ndarray | None, threads: int, compute,
                 own_buffers_only: bool = False):
    """
    Call `compute(start, part)` on the groups of `group_rows` rows of a
    pyarrow `table` in order (`part`: the group's slice of `columns`),
    leaving out groups without `selected` rows (if given). The record
    batches of the next groups are read ahead with `threads` threads (of
    `columns`, only their own buffers with `own_buffers_only`, e.g. the
    offsets of a list column). Logs the pass (`PassLog`).
    """
    starts = np.arange(0, table.num_rows, group_rows, dtype=np.int64)
    if selected is not None and len(starts):
        holds = np.zeros(len(starts), dtype=bool)
        for i in range(0, len(selected), 1 << 24):
            holds[np.asarray(selected[i:i + (1 << 24)], dtype=np.int64)
                  // group_rows] = True
        starts = starts[holds]
    sizes = np.minimum(starts + group_rows, table.num_rows) - starts
    ranges = TableRanges(table, columns, own_buffers_only)
    batches = np.zeros(ranges.n_chunks, dtype=bool)
    for start in starts:
        chunks = ranges.chunks_of_rows(int(start), int(start) + group_rows)
        batches[chunks.start:chunks.stop] = True
    log = PassLog(name, int(sizes.sum()), int(batches.sum()), threads)
    part_table = table.select(columns)
    done = 0
    with Prefetcher(threads) as prefetcher:
        for k in prefetcher.steps(
                len(starts),
                lambda k: ranges.rows(int(starts[k]),
                                      int(starts[k]) + group_rows)):
            start = int(starts[k])
            compute(start, part_table.slice(start, group_rows))
            done += int(sizes[k])
            log.update(done)
    log.done()


class PassLog:
    """
    Log lines of a pass over the rows of a table: a first line (rows,
    record batches, prefetch threads), then a line after each further 10% of
    the rows and whenever a minute passed without one (rows done, elapsed
    time, estimated time left), and a last line with the total time. INFO
    for passes over at least `INFO_ROWS` rows, else DEBUG.
    """

    INFO_ROWS = 1_000_000

    def __init__(self, name: str, n_rows: int, n_batches: int, threads: int,
                 interval: float = 60.0, step: float = 0.1):
        self.name = name
        self.n_rows = max(int(n_rows), 1)
        self.interval = interval
        self.step = step
        self.level = (logging.INFO if n_rows >= self.INFO_ROWS
                      else logging.DEBUG)
        self.t0 = self._last = time.monotonic()
        self._next = step
        logger.log(self.level, f'{name}: {n_rows:,} rows in {n_batches:,} '
                   f'record batches, {threads or "no"} prefetch threads.')

    def update(self, done: int):
        now = time.monotonic()
        fraction = done / self.n_rows
        if fraction >= 1 or (now - self._last < self.interval
                             and fraction < self._next):
            return
        elapsed = now - self.t0
        left = elapsed * (1 - fraction) / max(fraction, 1e-9)
        logger.log(self.level, f'{self.name}: {fraction:.0%} ({done:,} rows), '
                   f'{elapsed:.0f} s, about {left:.0f} s left.')
        self._last = now
        self._next = (math.floor(fraction / self.step) + 1) * self.step

    def done(self):
        logger.log(self.level,
                   f'{self.name}: done in {time.monotonic() - self.t0:.1f} s.')
