"""
Seurat v3 and analytic Pearson residual statistics of whole files, for the
tokenization of some of their cells.

The cell-graph tokenizer normalizes with 'seurat_v3' (gene means, and the
expected standard deviation of each gene from a LOESS fit of the genes' log
variances on their log means) and 'analytic_pearson_residuals' (gene sums,
total count and a clip at sqrt(number of cells)) using statistics of the file
it tokenizes. A file that holds only some cells of a section, e.g. a
mini-corpus file with a few index cells and their nearest neighbours, therefore
gives these cells other values (and gene ranks) than a tokenization of the
whole section, and the LOESS fit can fail on a few cells.

`compute_file_statistics` computes the statistics of a whole file as the
tokenizer computes them from it: the file is read as `_tokenize_adata` reads it
(`_canonical_X`, `filter_cells`; stored zeros, which the default tokenizer
keeps, do not change the statistics), the statistics are those of
`terra.preprocessors.normalizers.seurat_v3_statistics` and
`pearson_residual_statistics` (bit-identical to those the normalizations
compute, without densifying the counts). `write_file_statistics` saves them as
`<name>.npz` in a folder, and `write_file_statistics_record` then writes the
folder's record. A `CellGraphTokenizer` with `file_statistics_folder_path`
normalizes each file `<stem>.h5ad` it tokenizes with the statistics of
`<folder>/<stem>.npz` instead of statistics of its own cells, so that each cell
gets the values (and ranks) it gets in a tokenization of the file the
statistics were computed from (given the same neighbours and gene panel).

Statistics file `<name>.npz` (a numpy archive written without timestamps, so
equal statistics give byte-identical files; read with `allow_pickle=False`):
    format_version        int, FILE_STATISTICS_FORMAT_VERSION
    source_file           str, absolute path of the file they were computed from
    terra_version         str, `terra.__version__` of the code that computed them
    ensembl_id            str (n_vars,), adata.var['ensembl_id'] in file order
    n_obs, n_vars         int, cells that pass the filter, genes
    x_dtype               str, dtype of the counts (e.g. 'float32')
    seurat_gene_means     (n_vars,), dtype numpy computes the means in (e.g.
                          float32 for float32 counts)
    seurat_expected_std   float64 (n_vars,)
    seurat_n_obs          int
    seurat_loess_span     float (the four seurat_* arrays are absent when the
                          statistics were computed with seurat_loess_span=None)
    pearson_gene_sums     (n_vars,), dtype of the column sums of the counts
    pearson_sum_total     0-d, dtype of the gene sums
    pearson_n_obs         int
Folder record `terra_file_statistics.json` (FILE_STATISTICS_RECORD_FILE):
    {"format_version": 1,
     "terra_version": <terra.__version__ of the code that wrote the record>,
     "seurat_loess_span": <LOESS span of every file with Seurat statistics, or
                           null if none has them>,
     "n_files": <number of statistics files>,
     "files": {"<name>.npz": {"sha256", "source_file", "n_obs", "n_vars",
                              "x_dtype", "seurat_loess_span",
                              "terra_version"}},
     "metadata": <dict given by the caller, e.g. the code version>}
The tokenizer refuses a statistics file that is not in the record or whose
sha256 differs from it, and records the sha256 of the record with the
tokenized dataset (`file_statistics_record_sha256`).
"""

from __future__ import annotations

import collections
import hashlib
import io
import json
import logging
import os
import zipfile
from pathlib import Path

import anndata as ad
import numpy as np
from numpy.lib import format as npy_format

from ..preprocessors.filters import filter_cells
from ..preprocessors.normalizers import (SEURAT_V3_STATISTICS_BLOCK_BYTES,
                                         pearson_residual_statistics,
                                         seurat_v3_statistics)

logger = logging.getLogger(__name__)

FILE_STATISTICS_FORMAT_VERSION = 1
FILE_STATISTICS_RECORD_FILE = 'terra_file_statistics.json'
FILE_STATISTICS_SUFFIX = '.npz'

# Arrays of a statistics file (without the optional seurat_* arrays)
_REQUIRED_ARRAYS = ('format_version', 'source_file', 'terra_version',
                    'ensembl_id', 'n_obs', 'n_vars', 'x_dtype',
                    'pearson_gene_sums', 'pearson_sum_total', 'pearson_n_obs')
_SEURAT_ARRAYS = ('seurat_gene_means', 'seurat_expected_std', 'seurat_n_obs',
                  'seurat_loess_span')
# Fixed timestamp of the archive members (the earliest a zip file can hold)
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)


def _terra_version() -> str | None:
    try:
        from terra import __version__
    except ImportError:
        return None
    return __version__


def _sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_file_statistics(
        adata_file_path: Path | str,
        seurat_loess_span: float | None,
        block_bytes: int = SEURAT_V3_STATISTICS_BLOCK_BYTES,
        ) -> dict:
    """
    Seurat v3 and analytic Pearson residual statistics of the cells of an
    `.h5ad` file, as `CellGraphTokenizer._tokenize_adata` computes them from
    the file.

    The file is read as the tokenizer reads it (canonical sparse counts, cells
    with `adata.obs['filter_pass'] == 1` if the column exists); its layers,
    obsm, obsp and uns are not needed and dropped before the filter. The
    Seurat v3 gene means and variances are computed one block of columns at a
    time (`seurat_v3_statistics`), so a section of 1M cells x 5,000 genes
    needs little more memory than its counts and a CSC copy of them.

    Parameters
    ----------
    adata_file_path:
        Path to the `.h5ad` file (raw counts in X, `var['ensembl_id']`).
    seurat_loess_span:
        LOESS span of the Seurat v3 statistics (the tokenizer's
        `seurat_loess_span`), or `None` to compute only the Pearson residual
        statistics.
    block_bytes:
        Largest dense block of the Seurat v3 gene statistics, in bytes.

    Returns
    ----------
    statistics:
        Dict with 'format_version', 'source_file' (absolute path),
        'terra_version', 'ensembl_id' (str array), 'n_obs', 'n_vars',
        'x_dtype', 'seurat' (dict of `seurat_v3_statistics`, or `None`) and
        'pearson' (dict of `pearson_residual_statistics`).

    Raises
    ----------
    ValueError:
        If the Seurat v3 LOESS fit fails (the error names the file; there is
        no fallback), if no cell passes the filter or the file has no
        `var['ensembl_id']`.
    """
    # Imported here: cell_tokenizers imports this module
    from .cell_tokenizers import _canonical_X

    source_file = os.path.abspath(str(adata_file_path))
    adata = ad.read_h5ad(adata_file_path)
    if 'ensembl_id' not in adata.var.columns:
        raise ValueError(f"'{source_file}' has no adata.var['ensembl_id'].")
    # As _tokenize_adata: canonical counts, then the cell filter (on an
    # AnnData of the counts, cell and gene annotations only, so that the
    # filter copies no other elements)
    adata = ad.AnnData(X=adata.X, obs=adata.obs, var=adata.var)
    adata.X = _canonical_X(adata.X)
    adata = filter_cells(adata)
    x = adata.X
    n_obs, n_vars = (int(n) for n in x.shape)
    if n_obs == 0:
        raise ValueError(f"No cell of '{source_file}' passes the filter.")

    pearson = pearson_residual_statistics(x)
    seurat = None
    if seurat_loess_span is not None:
        try:
            seurat = seurat_v3_statistics(x, loess_span=seurat_loess_span,
                                          block_bytes=block_bytes)
        except ValueError as error:
            raise ValueError(
                f"The Seurat v3 LOESS fit (span {seurat_loess_span}) failed "
                f"on '{source_file}' ({n_obs} cells, {n_vars} genes): "
                f"{error}. No statistics were written for it (there is no "
                "fallback); Pearson residual statistics alone can be "
                "computed with seurat_loess_span=None.") from error
    logger.info(f"Computed the statistics of '{source_file}' ({n_obs} cells, "
                f"{n_vars} genes).")
    return {'format_version': FILE_STATISTICS_FORMAT_VERSION,
            'source_file': source_file,
            'terra_version': _terra_version(),
            'ensembl_id': adata.var['ensembl_id'].astype(str).to_numpy(),
            'n_obs': n_obs,
            'n_vars': n_vars,
            'x_dtype': str(x.dtype),
            'seurat': seurat,
            'pearson': pearson}


def _statistics_arrays(statistics: dict) -> dict:
    """The arrays of the statistics file of `statistics`."""
    n_vars = int(statistics['n_vars'])
    ensembl_id = np.asarray(statistics['ensembl_id']).astype(str)
    pearson = statistics['pearson']
    arrays = {
        'format_version': np.int64(FILE_STATISTICS_FORMAT_VERSION),
        'source_file': np.str_(statistics['source_file']),
        'terra_version': np.str_(statistics.get('terra_version') or ''),
        'ensembl_id': ensembl_id,
        'n_obs': np.int64(statistics['n_obs']),
        'n_vars': np.int64(n_vars),
        'x_dtype': np.str_(statistics['x_dtype']),
        'pearson_gene_sums': np.asarray(pearson['gene_sums']),
        'pearson_sum_total': np.asarray(pearson['sum_total']),
        'pearson_n_obs': np.int64(pearson['n_obs']),
    }
    seurat = statistics.get('seurat')
    if seurat is not None:
        arrays.update({
            'seurat_gene_means': np.asarray(seurat['gene_means']),
            'seurat_expected_std': np.asarray(seurat['expected_std']),
            'seurat_n_obs': np.int64(seurat['n_obs']),
            'seurat_loess_span': np.float64(seurat['loess_span']),
        })
    for key in ('ensembl_id', 'pearson_gene_sums', 'seurat_gene_means',
                'seurat_expected_std'):
        if key in arrays and arrays[key].shape != (n_vars,):
            raise ValueError(f"The statistics' {key} has shape "
                             f"{arrays[key].shape}, not ({n_vars},).")
    if arrays['pearson_sum_total'].shape != ():
        raise ValueError("The statistics' Pearson sum_total is not a scalar.")
    return arrays


def _write_npz(file_path: Path, arrays: dict):
    """A numpy archive of `arrays` without timestamps (deterministic bytes)."""
    with zipfile.ZipFile(file_path, mode='w', compression=zipfile.ZIP_STORED,
                         allowZip64=True) as archive:
        for key in sorted(arrays):
            info = zipfile.ZipInfo(f'{key}.npy', date_time=_ZIP_DATE_TIME)
            with archive.open(info, mode='w', force_zip64=True) as member:
                npy_format.write_array(member, np.asanyarray(arrays[key]),
                                       allow_pickle=False)


def _check_name(name: str):
    if (not name or name != Path(name).name or name.startswith('.')
            or name.endswith(FILE_STATISTICS_SUFFIX)):
        raise ValueError(
            f"Invalid statistics name {name!r}: give the stem of the file to "
            "be tokenized (no folder, no leading '.', no '.npz').")


def write_file_statistics(statistics: dict,
                          folder_path: Path | str,
                          name: str) -> Path:
    """
    Write `statistics` (`compute_file_statistics`) to
    `<folder_path>/<name>.npz` (atomically; the folder is created if needed).

    Parameters
    ----------
    statistics:
        Statistics of `compute_file_statistics`.
    folder_path:
        Statistics folder (the tokenizer's `file_statistics_folder_path`).
    name:
        Stem of the file whose cells are to be normalized with them, i.e. the
        file the tokenizer reads (e.g. 'section1' for 'section1.h5ad'), not
        necessarily that of the file they were computed from.

    Returns
    ----------
    file_path:
        Path of the written file.
    """
    _check_name(name)
    arrays = _statistics_arrays(statistics)
    folder_path = Path(folder_path)
    folder_path.mkdir(parents=True, exist_ok=True)
    file_path = folder_path / f'{name}{FILE_STATISTICS_SUFFIX}'
    temporary_file_path = folder_path / f'.{file_path.name}.tmp'
    _write_npz(temporary_file_path, arrays)
    os.replace(temporary_file_path, file_path)
    return file_path


def _read_statistics_bytes(data: bytes, label: str) -> dict:
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise ValueError(f"{label} is not a TERRA statistics file: "
                         f"{error}") from error
    missing = [key for key in _REQUIRED_ARRAYS if key not in arrays]
    if missing:
        raise ValueError(f"{label} is not a TERRA statistics file (missing "
                         f"{missing}).")
    version = int(arrays['format_version'])
    if version != FILE_STATISTICS_FORMAT_VERSION:
        raise ValueError(f"{label} has format version {version}; this TERRA "
                         f"reads version {FILE_STATISTICS_FORMAT_VERSION}.")
    seurat = None
    if any(key in arrays for key in _SEURAT_ARRAYS):
        missing = [key for key in _SEURAT_ARRAYS if key not in arrays]
        if missing:
            raise ValueError(f"{label} has incomplete Seurat v3 statistics "
                             f"(missing {missing}).")
        seurat = {'gene_means': arrays['seurat_gene_means'],
                  'expected_std': arrays['seurat_expected_std'],
                  'n_obs': int(arrays['seurat_n_obs']),
                  'loess_span': float(arrays['seurat_loess_span'])}
    pearson = {'gene_sums': arrays['pearson_gene_sums'],
               # A numpy scalar of the dtype of the gene sums, as np.sum
               # returns it
               'sum_total': arrays['pearson_sum_total'][()],
               'n_obs': int(arrays['pearson_n_obs'])}
    return {'format_version': version,
            'source_file': str(arrays['source_file']),
            'terra_version': str(arrays['terra_version']) or None,
            'ensembl_id': arrays['ensembl_id'],
            'n_obs': int(arrays['n_obs']),
            'n_vars': int(arrays['n_vars']),
            'x_dtype': str(arrays['x_dtype']),
            'seurat': seurat,
            'pearson': pearson}


def read_file_statistics(file_path: Path | str) -> dict:
    """The statistics of a statistics file (as `compute_file_statistics`)."""
    return _read_statistics_bytes(Path(file_path).read_bytes(),
                                  f"'{file_path}'")


def file_statistics_record_path(folder_path: Path | str) -> Path:
    """Path of the record of a statistics folder."""
    return Path(folder_path) / FILE_STATISTICS_RECORD_FILE


def _statistics_file_paths(folder_path: Path) -> list[Path]:
    return sorted(path for path in folder_path.iterdir()
                  if path.suffix == FILE_STATISTICS_SUFFIX
                  and not path.name.startswith('.') and path.is_file())


def write_file_statistics_record(folder_path: Path | str,
                                 names: list[str] | None = None,
                                 metadata: dict | None = None) -> Path:
    """
    Write the record of a statistics folder (`terra_file_statistics.json`,
    atomically), after all its statistics files have been written.

    Parameters
    ----------
    folder_path:
        Statistics folder.
    names:
        If given, the names (stems) the folder must hold statistics of,
        exactly: missing or other statistics files raise a ValueError.
    metadata:
        JSON-serializable dict recorded as 'metadata' (e.g. the code version
        or the inputs the statistics were computed for).

    Returns
    ----------
    record_path:
        Path of the record.

    Raises
    ----------
    ValueError:
        If the folder holds no statistics files, not those of `names`, or
        Seurat v3 statistics of different LOESS spans.
    """
    folder_path = Path(folder_path)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"No statistics folder '{folder_path}'.")
    file_paths = _statistics_file_paths(folder_path)
    found = {path.name for path in file_paths}
    if names is not None:
        expected = {f'{name}{FILE_STATISTICS_SUFFIX}' for name in names}
        missing, other = sorted(expected - found), sorted(found - expected)
        if missing or other:
            raise ValueError(
                f"'{folder_path}' does not hold exactly the statistics of the "
                f"given names: {len(missing)} missing (e.g. {missing[:5]}), "
                f"{len(other)} others (e.g. {other[:5]}).")
    if not file_paths:
        raise ValueError(f"'{folder_path}' holds no statistics files.")
    files = {}
    for file_path in file_paths:
        data = file_path.read_bytes()
        statistics = _read_statistics_bytes(data, f"'{file_path}'")
        seurat = statistics['seurat']
        files[file_path.name] = {
            'sha256': _sha256_of_bytes(data),
            'source_file': statistics['source_file'],
            'n_obs': statistics['n_obs'],
            'n_vars': statistics['n_vars'],
            'x_dtype': statistics['x_dtype'],
            'seurat_loess_span': (None if seurat is None
                                  else seurat['loess_span']),
            'terra_version': statistics['terra_version'],
        }
    spans = sorted({entry['seurat_loess_span'] for entry in files.values()
                    if entry['seurat_loess_span'] is not None})
    if len(spans) > 1:
        raise ValueError(f"'{folder_path}' holds Seurat v3 statistics of "
                         f"several LOESS spans {spans}.")
    record = {'format_version': FILE_STATISTICS_FORMAT_VERSION,
              'terra_version': _terra_version(),
              'seurat_loess_span': spans[0] if spans else None,
              'n_files': len(files),
              'files': files,
              'metadata': {} if metadata is None else metadata}
    record_path = file_statistics_record_path(folder_path)
    temporary_path = folder_path / f'.{record_path.name}.tmp'
    with open(temporary_path, 'w') as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write('\n')
    os.replace(temporary_path, record_path)
    logger.info(f"Wrote the record of {len(files)} statistics files to "
                f"'{record_path}'.")
    return record_path


def _read_record(folder_path: Path | str) -> tuple[dict, str]:
    """The record of a statistics folder and the sha256 of its file."""
    record_path = file_statistics_record_path(folder_path)
    if not record_path.is_file():
        raise FileNotFoundError(
            f"'{folder_path}' has no record of its statistics "
            f"({FILE_STATISTICS_RECORD_FILE}): write it with "
            "write_file_statistics_record once all statistics files are "
            "written.")
    data = record_path.read_bytes()
    record = json.loads(data)
    version = record.get('format_version')
    if version != FILE_STATISTICS_FORMAT_VERSION or 'files' not in record:
        raise ValueError(f"'{record_path}' is not a record of format version "
                         f"{FILE_STATISTICS_FORMAT_VERSION}.")
    return record, _sha256_of_bytes(data)


def read_file_statistics_record(folder_path: Path | str) -> dict:
    """The record of a statistics folder (`write_file_statistics_record`)."""
    return _read_record(folder_path)[0]


def load_file_statistics(folder_path: Path | str,
                         name: str,
                         record: dict) -> dict:
    """
    The statistics of `<folder_path>/<name>.npz`, checked against the
    folder's record: the file must be listed in `record` with its sha256.

    Raises
    ----------
    ValueError:
        If the record does not list the file or lists another sha256 (the
        file changed after the record was written).
    FileNotFoundError:
        If the file does not exist.
    """
    file_name = f'{name}{FILE_STATISTICS_SUFFIX}'
    file_path = Path(folder_path) / file_name
    entry = record['files'].get(file_name)
    if entry is None:
        raise ValueError(
            f"The record of '{folder_path}' ({FILE_STATISTICS_RECORD_FILE}) "
            f"has no statistics '{file_name}' for the file '{name}': compute "
            "them (or exclude the file) and rewrite the record.")
    if not file_path.is_file():
        raise FileNotFoundError(f"No statistics file '{file_path}' (listed in "
                                "the record).")
    data = file_path.read_bytes()
    if _sha256_of_bytes(data) != entry['sha256']:
        raise ValueError(
            f"'{file_path}' is not the file of the folder's record (another "
            "sha256): it changed after the record was written; rewrite the "
            "record.")
    return _read_statistics_bytes(data, f"'{file_path}'")


def check_file_statistics(statistics: dict,
                          ensembl_ids,
                          x_dtype,
                          seurat_loess_span: float | None = None,
                          require_seurat: bool = False,
                          require_pearson: bool = False,
                          label: str = 'the file'):
    """
    Raise unless `statistics` fit the counts they are applied to: the same
    genes in the same order (`ensembl_ids`, e.g. adata.var['ensembl_id']), the
    same dtype of the counts (`x_dtype`), and, with `require_seurat`, Seurat
    v3 statistics fitted with `seurat_loess_span`.
    """
    ensembl_ids = np.asarray(ensembl_ids).astype(str)
    recorded_ids = np.asarray(statistics['ensembl_id']).astype(str)
    if recorded_ids.shape != ensembl_ids.shape:
        raise ValueError(
            f"The statistics of {label} are of {recorded_ids.shape[0]} genes, "
            f"but it has {ensembl_ids.shape[0]} (adata.var['ensembl_id']).")
    different = np.flatnonzero(recorded_ids != ensembl_ids)
    if different.size:
        position = int(different[0])
        raise ValueError(
            f"The statistics of {label} are of other genes or another gene "
            f"order than adata.var['ensembl_id'] ({different.size} positions "
            f"differ, e.g. {position}: {str(recorded_ids[position])!r} in the "
            f"statistics, {str(ensembl_ids[position])!r} in the file).")
    if statistics['x_dtype'] != str(np.dtype(x_dtype)):
        raise ValueError(
            f"The statistics of {label} were computed from "
            f"{statistics['x_dtype']} counts, but its counts are "
            f"{np.dtype(x_dtype)}: the normalized values would not be those "
            "of the source file.")
    if require_seurat:
        seurat = statistics['seurat']
        if seurat is None:
            raise ValueError(
                f"The statistics of {label} have no Seurat v3 statistics "
                "(computed with seurat_loess_span=None).")
        if float(seurat['loess_span']) != float(seurat_loess_span):
            raise ValueError(
                f"The Seurat v3 statistics of {label} were fitted with LOESS "
                f"span {seurat['loess_span']}, not {seurat_loess_span} "
                "(seurat_loess_span).")
    if require_pearson and statistics['pearson'] is None:
        raise ValueError(f"The statistics of {label} have no Pearson residual "
                         "statistics.")


def duplicate_stems(file_paths) -> list[str]:
    """Stems shared by several of `file_paths` (their statistics names)."""
    counts = collections.Counter(Path(path).stem for path in file_paths)
    return sorted(stem for stem, count in counts.items() if count > 1)
