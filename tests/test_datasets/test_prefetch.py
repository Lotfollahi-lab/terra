"""
Tests of the read-ahead of memory-mapped Arrow data (``terra.datasets.prefetch``),
which overlaps the reads of the pages that the start-up passes over a compact
corpus read (one small region per record batch, cold on a network file system).
It only reads; its threads are joined before a pass returns, also when it
raises, since DataLoader workers are forked later.
"""

import ctypes
import logging
import threading
import time

import numpy as np
import pyarrow as pa
import pytest

datasets = pytest.importorskip('datasets')

from terra.datasets import prefetch as P


def _prefetch_threads():
    return [t for t in threading.enumerate()
            if t.name.startswith('terra-prefetch')]


def _write_stream(path, table, max_chunksize):
    with pa.OSFile(str(path), 'wb') as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table, max_chunksize=max_chunksize)


@pytest.fixture
def mapped(tmp_path):
    """
    A memory-mapped dataset of 100 rows in record batches of 7 rows, each
    longer than a page (ranges less than a page apart are read as one).
    """
    n = 100
    ds = datasets.Dataset.from_dict({
        'cell_id': [f'0_b{i // 30}_{i}_' + 'x' * 3000 for i in range(n)],
        'lengths': [[i % 5, i % 3, 7] for i in range(n)],
        'n': list(range(n))})
    _write_stream(tmp_path / 'data.arrow', ds.data.table, 7)
    return datasets.Dataset.from_file(str(tmp_path / 'data.arrow'))


def test_prefetch_threads(monkeypatch):
    monkeypatch.delenv(P.ENV_THREADS, raising=False)
    assert P.prefetch_threads() == P.DEFAULT_THREADS == 64
    assert P.prefetch_threads(8) == 8
    assert P.prefetch_threads(1) == P.prefetch_threads(0) == 0
    monkeypatch.setenv(P.ENV_THREADS, '16')
    assert P.prefetch_threads() == 16
    assert P.prefetch_threads(4) == 4          # the argument wins
    for value, expected in (('0', 0), ('1', 0), (' 2 ', 2), ('', 64)):
        monkeypatch.setenv(P.ENV_THREADS, value)
        assert P.prefetch_threads() == expected
    # values that are not a number of threads raise, naming the variable
    for value in ('many', '-1', '64.0', '1e3'):
        monkeypatch.setenv(P.ENV_THREADS, value)
        with pytest.raises(ValueError, match=f"{P.ENV_THREADS}='{value}'"):
            P.prefetch_threads()
    with pytest.raises(ValueError):
        P.prefetch_threads(-1)


def test_memory_mapped(mapped):
    assert P.memory_mapped(mapped)
    assert P.memory_mapped(mapped.select([3, 1]))
    assert P.memory_mapped(mapped.with_format('torch'))
    in_memory = datasets.Dataset.from_dict({'n': [1, 2]})
    assert not P.memory_mapped(in_memory)
    assert not P.memory_mapped(in_memory.data.table)
    assert P.dataset_threads(in_memory, 8) == 0
    assert P.dataset_threads(mapped, 8) == 8


def test_coalesce():
    page = P._PAGE
    ranges = [(10 * page, 100), (10 * page + 50, 100),   # overlap
              (10 * page + 150 + page - 1, 10),           # < a page apart
              (20 * page, 8), (20 * page + page + 8, 8),  # a page apart
              (5 * page, 0)]
    assert P.coalesce(ranges) == [
        (5 * page, 0), (10 * page, 150 + page - 1 + 10),
        (20 * page, 8), (20 * page + page + 8, 8)]
    assert P.coalesce([]) == []


def test_buffer_ranges():
    lists = pa.array([[1, 2], None, [3]], type=pa.list_(pa.int16()))
    strings = pa.array(['a', 'bcd', None])
    ints = pa.array([1, 2, 3], type=pa.int32())
    for array, n_own, n_all in ((lists, 2, 3), (strings, 3, 3),
                                (ints, 1, 1)):
        ranges, buffers = P.buffer_ranges([array])
        assert len(ranges) == len(buffers) == n_all
        assert all((b.address, b.size) == r for r, b in zip(ranges, buffers))
        own, _ = P.buffer_ranges([array], own_buffers_only=True)
        assert len(own) == n_own
    # the offsets of a list array, not its values
    own, _ = P.buffer_ranges([lists], own_buffers_only=True)
    assert lists.buffers()[3].address not in {a for a, _ in own}


def test_read_range_reads_the_bytes():
    data = np.arange(P._SCRATCH_BYTES // 2 + 5, dtype=np.int32)
    scratch = ctypes.create_string_buffer(P._SCRATCH_BYTES)
    P._read_range(scratch, data.ctypes.data, data.nbytes)
    # the last piece copied is the end of the data
    tail = data.nbytes % P._SCRATCH_BYTES
    assert scratch.raw[:tail] == data.tobytes()[-tail:]


def _sleeping_reads(monkeypatch, seconds):
    """Replace the reads by sleeps (which release the GIL, as a read that
    waits in a page fault does) and record them."""
    calls, active, most = [], [0], [0]
    lock = threading.Lock()

    def read(scratch, address, size):
        with lock:
            active[0] += 1
            most[0] = max(most[0], active[0])
            calls.append((address, size, threading.current_thread().name))
        time.sleep(seconds)
        with lock:
            active[0] -= 1
    monkeypatch.setattr(P, '_read_range', read)
    return calls, most


def test_reads_overlap(monkeypatch):
    calls, most = _sleeping_reads(monkeypatch, 0.05)
    page = P._PAGE
    ranges = [(i * 4 * page, 100) for i in range(64)]
    t0 = time.perf_counter()
    with P.Prefetcher(16) as prefetcher:
        prefetcher.read(ranges)
    elapsed = time.perf_counter() - t0
    assert sorted(c[:2] for c in calls) == ranges
    assert all(c[2].startswith('terra-prefetch') for c in calls)
    # 64 reads of 50 ms in 16 threads: 4 rounds, not 64
    assert most[0] == 16
    assert elapsed < 1.5
    assert not _prefetch_threads()


def test_disabled_reads_nothing(monkeypatch):
    calls, _ = _sleeping_reads(monkeypatch, 0)
    for threads in (0, 1):
        with P.Prefetcher(threads) as prefetcher:
            assert not prefetcher.active
            prefetcher.read([(P._PAGE, 10)])
            assert list(prefetcher.steps(3, lambda k: 1 / 0)) == [0, 1, 2]
    assert calls == []


def test_steps_read_a_window_ahead(monkeypatch):
    calls, _ = _sleeping_reads(monkeypatch, 0.001)
    page = P._PAGE
    submitted = []

    def ranges_of(k):
        submitted.append(k)
        return [(k * 8 * page, 10)], []
    with P.Prefetcher(4) as prefetcher:
        for k in prefetcher.steps(10, ranges_of, window=3):
            # step k is read; the steps up to k + 3 are submitted
            assert (k * 8 * page, 10) in [c[:2] for c in calls]
            assert submitted == list(range(min(10, k + 4)))
    assert not _prefetch_threads()


def test_errors_of_the_threads_are_raised(monkeypatch):
    def fail(scratch, address, size):
        raise OSError('read failed')
    monkeypatch.setattr(P, '_read_range', fail)
    with pytest.raises(OSError, match='read failed'):
        with P.Prefetcher(4) as prefetcher:
            for _ in prefetcher.steps(5, lambda k: ([(P._PAGE * k, 1)], [])):
                pass
    assert not _prefetch_threads()


def test_threads_are_joined_when_the_pass_raises(monkeypatch):
    calls, _ = _sleeping_reads(monkeypatch, 0.02)
    with pytest.raises(KeyError):
        with P.Prefetcher(8) as prefetcher:
            for k in prefetcher.steps(
                    100, lambda k: ([(P._PAGE * 4 * k, 1)], [])):
                if k == 2:
                    raise KeyError('the pass failed')
    assert not _prefetch_threads()
    # the reads not started were dropped
    assert len(calls) < 100


def test_rows_ahead_read_their_record_batches(mapped, monkeypatch):
    real = P._read_range
    calls = []

    def read(scratch, address, size):
        calls.append((address, size))
        real(scratch, address, size)
    monkeypatch.setattr(P, '_read_range', read)
    table = mapped.data.table
    chunks = table.column('cell_id').chunks
    assert len(chunks) == 15

    def read_addresses():
        out = set()
        for address, size in calls:
            out.update(i for i, c in enumerate(chunks)
                       for b in c.buffers() if b is not None and b.size
                       and address <= b.address < address + size)
        return out
    # rows 3 and 50 of the dataset: record batches 0 and 7
    P.read_dataset_rows_ahead(mapped, ['cell_id'], [3, 50], threads=4)
    assert read_addresses() == {0, 7}
    # through an indices mapping: positions 0 and 1 are rows 99 and 8
    calls.clear()
    P.read_dataset_rows_ahead(mapped.select([99, 8, 20]), ['cell_id'],
                              [0, 1], threads=4)
    assert read_addresses() == {14, 1}
    # out-of-range positions and missing columns are left to the reader;
    # in-memory data and no threads read nothing
    calls.clear()
    P.read_dataset_rows_ahead(mapped, ['cell_id'], [3, 100], threads=4)
    P.read_dataset_rows_ahead(mapped, ['cell_id', 'missing'], [3], threads=4)
    P.read_dataset_rows_ahead(mapped, ['cell_id'], [3], threads=1)
    in_memory = datasets.Dataset.from_dict({'cell_id': ['a', 'b']})
    P.read_dataset_rows_ahead(in_memory, ['cell_id'], [0], threads=4)
    assert calls == []
    assert not _prefetch_threads()


def test_table_ranges(mapped):
    table = mapped.data.table
    ranges = P.TableRanges(table, ['lengths', 'n'])
    assert ranges.n_chunks == 15
    assert ranges.chunks_of_rows(0, 7) == range(0, 1)
    assert ranges.chunks_of_rows(6, 15) == range(0, 3)
    assert ranges.chunks_of_rows(98, 200) == range(14, 15)
    assert ranges.chunks_of_rows(5, 5) == range(0)
    r, b = ranges.rows(7, 14)
    chunk_lengths = table.column('lengths').chunk(1)
    chunk_n = table.column('n').chunk(1)
    assert set(r) == {(x.address, x.size)
                      for x in chunk_lengths.buffers() + chunk_n.buffers()
                      if x is not None and x.size}
    # the rows of a slice of the table
    sliced = P.TableRanges(table.slice(10, 20), ['n'])
    assert sliced.chunks_of_rows(0, 1) == range(0, 1)
    assert sliced.chunks_of_rows(0, 20) == range(0, 4)


def test_pass_log(monkeypatch, caplog):
    now = [100.0]
    monkeypatch.setattr(P.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(P.PassLog, 'INFO_ROWS', 1000)
    with caplog.at_level(logging.INFO, logger=P.__name__):
        log = P.PassLog('a pass', 1000, 12, 64)
        for done in range(10, 1001, 10):      # 1 s per 1%
            now[0] += 1
            log.update(done)
        log.done()
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0] == 'a pass: 1,000 rows in 12 record batches, 64 prefetch threads.'
    assert lines[-1] == 'a pass: done in 100.0 s.'
    # a line per 10% (each 10 s here), up to 90%
    assert len(lines) == 11
    assert lines[1] == 'a pass: 10% (100 rows), 10 s, about 90 s left.'
    caplog.clear()
    # slow: a line whenever a minute passed without one
    with caplog.at_level(logging.INFO, logger=P.__name__):
        log = P.PassLog('slow', 10_000, 5, 0)
        for done in range(1, 300):            # 10 s per row
            now[0] += 10
            log.update(done)
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0] == 'slow: 10,000 rows in 5 record batches, no prefetch threads.'
    assert len(lines) == 1 + 299 * 10 // 60
    # small passes log at DEBUG
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=P.__name__):
        log = P.PassLog('small', 999, 1, 64)
        log.update(999)
        log.done()
    assert not caplog.records


def test_table_ranges_take(mapped):
    # the rows as concatenated one-row slices of the table hold them
    table = mapped.data.table
    for columns in (['lengths', 'n'], ['cell_id']):
        ranges = P.TableRanges(table, columns)
        for rows in ([0], [99, 3, 3, 50, 6, 7], list(range(100))[::-1], []):
            got = ranges.take(rows)
            expected = pa.concat_tables(
                [table.select(columns).slice(r, 1) for r in rows]
            ) if rows else table.select(columns).slice(0, 0)
            assert got.schema == expected.schema
            assert got.combine_chunks().equals(expected.combine_chunks())
        with pytest.raises(IndexError):
            ranges.take([100])
    sliced = table.slice(10, 20)
    assert P.TableRanges(sliced, ['n']).take([0, 19]).column(
        'n').to_pylist() == [10, 29]


def test_threads_that_cannot_start_stop_reading_ahead(monkeypatch, caplog):
    # e.g. a limit on the number of processes: the pass reads the data itself
    calls, _ = _sleeping_reads(monkeypatch, 0.001)
    real_start = threading.Thread.start
    started = []

    def start(self):
        if self.name.startswith('terra-prefetch') and len(started) >= 2:
            raise RuntimeError("can't start new thread")
        started.append(self.name)
        real_start(self)
    monkeypatch.setattr(threading.Thread, 'start', start)
    steps = []
    with caplog.at_level(logging.WARNING, logger=P.__name__):
        with P.Prefetcher(8) as prefetcher:
            for k in prefetcher.steps(
                    6, lambda k: ([(P._PAGE * 4 * (8 * k + i), 1)
                                   for i in range(8)], [])):
                steps.append(k)
            assert not prefetcher.active
    assert steps == list(range(6))
    assert "Reading ahead stopped: can't start new thread." in caplog.text
    monkeypatch.undo()
    assert not _prefetch_threads()
