"""
Training genes: inference restricted to the genes of a model's training data.

A gene whose token never occurred in the training data has an untrained token
embedding. A model trained with this module's list (``train()`` writes it)
gives such genes no input at inference: they are left out, with a warning
that names them::

    1,234 of 5,001 genes in this dataset were not present in the model's
    training data and are excluded: ...

The training-gene list (``training_genes.json`` in a run or model folder,
format ``terra_training_genes_v1``) holds the vocabulary genes (Ensembl ids)
with a raw count > 0 in at least one training cell. ``train()`` derives it
from column ``n_nonzero_cells`` of the train-only norm factors
(terra-reproducibility ``compute_cohort_norm_factors.py``, whose ``.json``
record names the cells the statistics come from) and records its sha256 in
``params.yaml`` (``data.training_genes``). The list is a superset of the
genes whose token occurred in a model input: a gene ranked beyond the genes a
model reads in every cell that expresses it is listed too.

Restriction semantics: untrained genes are treated like genes outside the
vocabulary. They still count in every normalization (cell totals, read
depth), but they are not ranked and not tokenized:

- new data: the tokenizer leaves them out at its vocabulary column selection
  (``CellBaseTokenizer(restrict_to_genes=...)``), so ranking and the genes
  each segment holds use the training genes only;
- tokenized data (e.g. held-out corpus batches): the cell datasets drop them
  from each stored segment, and the remaining stored genes move up
  (``terra.datasets.gene_filter``). For the corpus settings (shifted-log
  values, stable rank ties with a per-gene tie-break) this equals the
  tokenization with the training genes only, except in read segments whose
  stored segment was full and kept fewer genes than the model reads: there the
  input is a prefix of it (the training genes ranked beyond the stored ones
  are missing). The scan of the dataset counts these segments.

Defaults: ``training_genes='auto'`` restricts when the model (or run) folder
has ``training_genes.json``; models without it (e.g. the released
TERRA-96M / TERRA-112M) use all genes unless a list file is passed
explicitly; ``None`` turns the restriction off. Outputs record the
restriction (``adata.uns['terra_training_genes']``, see
``GeneExclusionReport``).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import logging
import os
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .gene_panels import (file_sha256, gene_list_sha256,
                          token_dictionary_content_sha256,
                          vocabulary_gene_ids)

logger = logging.getLogger(__name__)

TRAINING_GENES_FILE = 'training_genes.json'
TRAINING_GENES_FORMAT = 'terra_training_genes_v1'
REPORT_FORMAT = 'terra_training_genes_report_v1'
# Key of the record in `adata.uns`
UNS_KEY = 'terra_training_genes'
DEFINITION = ('Vocabulary genes (Ensembl IDs) with a raw count > 0 in at '
              'least one training cell.')
GENES_HASH = "sha256 of '\\n'.join(sorted unique gene ids) encoded as UTF-8"
# Column of the norm factor file that counts the training cells expressing a
# gene, and the terra-reproducibility commit from which it is correct (the
# same commit added the .json record next to the file)
NORM_FACTOR_COLUMN = 'n_nonzero_cells'
NORM_FACTOR_FIX_COMMIT = '19bf480e'
# Excluded genes shown in a warning
N_SHOWN = 10
WARNING_PREFIX = ("genes in this dataset were not present in the model's "
                  "training data and are excluded")


class TrainingGenesUnavailable(ValueError):
    """A training-gene list cannot be derived (the message says why)."""


def _terra_version() -> str:
    try:
        from terra import __version__
        return str(__version__)
    except ImportError:  # pragma: no cover
        return ''


def genes_sha256(genes) -> str:
    """
    sha256 of a gene list: of its sorted unique ids joined by newlines (the
    gene hash of the gene panel registry, ``gene_list_sha256``). It does not
    depend on the order of the genes or on duplicates.
    """
    return gene_list_sha256(sorted({str(gene) for gene in genes}))


# --------------------------------------------------------------------------
# A training-gene list
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingGenes:
    """
    A training-gene list, read from a file (`read_training_genes`) or
    resolved for a model (`resolve_training_genes`).

    Attributes
    ----------
    genes:
        The genes (Ensembl ids).
    sha256:
        `genes_sha256` of the genes (the identity of the list).
    path:
        The file it was read from ('' if none).
    source:
        How it was found: 'model_folder' (the model or run folder's
        ``training_genes.json``), 'model_config_path' (the path the model
        config records) or 'explicit' (a file passed by the caller).
    record:
        The content of a ``terra_training_genes_v1`` file ({} for a text
        list).
    """
    genes: frozenset
    sha256: str
    path: str = ''
    source: str = 'explicit'
    record: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def n_genes(self) -> int:
        return len(self.genes)

    def sorted_genes(self) -> list[str]:
        return sorted(self.genes)

    def untrained_token_lut(self, token_dict: dict) -> np.ndarray:
        """
        Lookup table over the token ids of `token_dict`: `True` for the
        vocabulary genes (keys containing 'ENS') that are not in the list.
        Padding (id 0) and the other tokens are `False`.
        """
        ids = [int(value) for value in token_dict.values()]
        lut = np.zeros(max(ids + [0]) + 1, dtype=bool)
        for key, token in token_dict.items():
            if 'ENS' in str(key) and key not in self.genes:
                lut[int(token)] = True
        lut[0] = False
        return lut


LIST_FORMATS = (f"a '{TRAINING_GENES_FORMAT}' JSON file (e.g. a run folder's "
                f"{TRAINING_GENES_FILE}) or a text file with one Ensembl id "
                "per line")


def _genes_of_text(path: Path) -> list[str]:
    genes = []
    for number, line in enumerate(
            path.read_text(encoding='utf-8').splitlines(), start=1):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        if any(char.isspace() or char in ',;' for char in line):
            # e.g. a CSV or TSV such as a norm factor file
            raise ValueError(
                f"'{path}' is not a training-gene list: line {number} "
                f"({line[:60]!r}) holds more than one field. A training-gene "
                f"list is {LIST_FORMATS}.")
        genes.append(line)
    return genes


def read_training_genes(path: Path | str,
                        source: str = 'explicit') -> TrainingGenes:
    """
    Read a training-gene list: a ``terra_training_genes_v1`` JSON file (e.g.
    a run folder's ``training_genes.json``), or a text file with one Ensembl
    id per line (blank lines and ``#`` comments are ignored).

    Raises
    ----------
    FileNotFoundError:
        If the file does not exist.
    ValueError:
        For an unknown format (e.g. a CSV or TSV: a text line with more than
        one field), a JSON file whose genes do not have its recorded
        ``genes_sha256`` (an edited list), or an empty list.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No training-gene list '{path}'.")
    text = path.read_text(encoding='utf-8')
    record = {}
    if path.suffix.lower() == '.json' or text.lstrip().startswith('{'):
        try:
            record = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"'{path}' is not a training-gene list ({error}).") from error
        if (not isinstance(record, dict)
                or record.get('format') != TRAINING_GENES_FORMAT):
            raise ValueError(
                f"'{path}' is not a training-gene list: format "
                f"{record.get('format') if isinstance(record, dict) else None!r},"
                f" expected '{TRAINING_GENES_FORMAT}'.")
        genes = record.get('genes')
        if not isinstance(genes, list) or not all(
                isinstance(gene, str) for gene in genes):
            raise ValueError(f"'{path}': 'genes' is not a list of gene ids.")
        sha256 = genes_sha256(genes)
        if record.get('genes_sha256') != sha256:
            raise ValueError(
                f"'{path}': its genes have sha256 {sha256[:12]}, but the file "
                f"records {str(record.get('genes_sha256'))[:12]} (the list was "
                "edited). Write lists with write_training_genes.")
    else:
        genes = _genes_of_text(path)
        sha256 = genes_sha256(genes)
    if not genes:
        raise ValueError(f"The training-gene list '{path}' is empty.")
    return TrainingGenes(genes=frozenset(genes), sha256=sha256,
                         path=str(path), source=source, record=record)


def check_training_genes(training_genes: TrainingGenes, vocabulary) -> None:
    """
    Raise when a training-gene list holds no gene of a model's vocabulary
    (e.g. a file of another model or format): inference would leave out
    every gene. Entries outside the vocabulary are otherwise ignored.

    Parameters
    ----------
    training_genes:
        The list.
    vocabulary:
        The model's vocabulary genes (``vocabulary_gene_ids(token_dict)``).
    """
    inside = training_genes.genes & frozenset(vocabulary)
    if not inside:
        shown = sorted(training_genes.genes)[:3]
        raise ValueError(
            f"The training-gene list '{training_genes.path}' "
            f"({training_genes.n_genes:,} entries, e.g. {shown}) holds no "
            "gene of the model's vocabulary: it would leave out every gene. "
            f"A training-gene list is {LIST_FORMATS}, of the model's genes.")
    outside = training_genes.n_genes - len(inside)
    if outside:
        logger.info(
            f"Training genes: {outside:,} of the {training_genes.n_genes:,} "
            f"entries of '{training_genes.path}' are not in the model's "
            'vocabulary (ignored).')


def _without_none(value):
    """`value` without None entries (recursively), as YAML/uns records."""
    if isinstance(value, dict):
        return {k: _without_none(v) for k, v in value.items()
                if v is not None}
    if isinstance(value, (list, tuple)):
        return [_without_none(v) for v in value if v is not None]
    return value


def write_training_genes(path: Path | str,
                         genes,
                         source: dict,
                         token_dict: dict | None = None,
                         created_by: str | None = None,
                         overwrite: bool = False) -> dict:
    """
    Write a training-gene list (``terra_training_genes_v1``) atomically (a
    temporary file is renamed).

    Parameters
    ----------
    path:
        The file (e.g. ``<run folder>/training_genes.json``).
    genes:
        The genes (sorted and made unique).
    source:
        Where the list comes from ('method': 'norm_factors' or 'explicit',
        and its details, see `derive_training_genes`).
    token_dict:
        The model's token dictionary (its content sha256 is recorded).
    created_by:
        Recorded as 'created_by' (default: the TERRA version).
    overwrite:
        Replace an existing file.

    Returns
    ----------
    content:
        The written content.

    Raises
    ----------
    FileExistsError:
        If `path` exists and `overwrite` is not set.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"'{path}' exists; pass overwrite=True to replace it.")
    genes = sorted({str(gene) for gene in genes})
    if not genes:
        raise ValueError('A training-gene list needs at least one gene.')
    content = {
        'format': TRAINING_GENES_FORMAT,
        'definition': DEFINITION,
        'genes': genes,
        'n_genes': len(genes),
        'genes_sha256': genes_sha256(genes),
        'genes_hash': GENES_HASH,
        'source': _without_none(dict(source)),
        'token_dictionary_sha256': (
            token_dictionary_content_sha256(token_dict)
            if token_dict is not None else None),
        'created': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'created_by': created_by or f'terra {_terra_version()}',
    }
    content = _without_none(content)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(content, f, indent=1)
        f.write('\n')
    os.replace(tmp, path)
    return content


# --------------------------------------------------------------------------
# Deriving the list from the train-only norm factors
# --------------------------------------------------------------------------

def _read_norm_factor_columns(path: Path, columns: list[str]) -> dict:
    """
    The columns `columns` (those present) of a norm factor CSV, first row of
    each gene (as the tokenizer reads the file).
    """
    import pandas as pd
    header = pd.read_csv(path, nrows=0).columns
    present = [c for c in columns if c in header]
    if 'gene_id' not in present:
        return {}
    frame = pd.read_csv(path, usecols=present).drop_duplicates('gene_id')
    return {c: frame[c].to_numpy() for c in present}


def derive_training_genes(norm_factor_file_path: Path | str,
                          vocabulary,
                          heldout_batch_ids=(),
                          n_training_rows: int | None = None,
                          column: str = NORM_FACTOR_COLUMN,
                          require_record: bool = True,
                          ) -> tuple[list[str], dict]:
    """
    The training genes from a norm factor file: the vocabulary genes with
    `column` > 0, i.e. with a raw count > 0 in at least one cell the file's
    statistics come from.

    Parameters
    ----------
    norm_factor_file_path:
        The norm factor CSV (``<prefix>_norm_factors.csv`` of
        ``compute_cohort_norm_factors.py``), with its record
        ``<prefix>_norm_factors.json`` next to it.
    vocabulary:
        The vocabulary genes (``vocabulary_gene_ids(token_dict)``).
    heldout_batch_ids:
        Batches the model did not train on (``data.val_batch_ids`` and
        ``data.test_batch_ids``): the record must have excluded exactly them
        (a held-out batch counted in the norm factors would add its genes,
        and an excluded batch the model trains on would leave its genes
        out).
    n_training_rows:
        Number of training rows (cells), compared with the record's number
        of cells; `None` if unknown (e.g. epoch splits).
    column:
        'n_nonzero_cells' (default; correct in files with a record), or
        'n_cells' for files without one (written before
        terra-reproducibility 19bf480e, whose 'n_nonzero_cells' overstates
        the genes expressed; 'n_cells' > 0 also means expressed there).
    require_record:
        Require the record (default).

    Returns
    ----------
    genes:
        The training genes (sorted).
    source:
        Details for the list file (method, file paths and sha256s, column,
        numbers of cells, rows and genes, notes).

    Raises
    ----------
    TrainingGenesUnavailable:
        If the file or its record does not allow a list for this model
        (the message says why).
    """
    path = Path(norm_factor_file_path)
    if not path.is_file():
        raise TrainingGenesUnavailable(
            f"the norm factor file '{path}' does not exist")
    record_path = path.with_suffix('.json')
    record = None
    if record_path.is_file():
        with open(record_path, encoding='utf-8') as f:
            record = json.load(f)
    elif require_record:
        raise TrainingGenesUnavailable(
            f"the norm factor file '{path}' has no record "
            f"'{record_path.name}' next to it: files written before "
            f"terra-reproducibility {NORM_FACTOR_FIX_COMMIT} (2026-11-20) "
            f"have none, and their '{NORM_FACTOR_COLUMN}' column overstates "
            "the genes expressed in training")
    notes = []

    heldout = sorted({str(b) for b in heldout_batch_ids or ()})
    excluded = sorted(str(b) for b in (record or {}).get(
        'excluded_batch_ids', []) or [])
    if record is not None:
        missing = sorted(set(heldout) - set(excluded))
        if missing:
            raise TrainingGenesUnavailable(
                f"the norm factors '{path}' include cells of {len(missing)} "
                f"batches the model did not train on (e.g. {missing[:5]}): "
                "their genes would count as trained")
        # The other direction: batches the norm factors leave out but the
        # model trains on (e.g. a run on all cells with train-only norm
        # factors), whose genes would be missing from the list
        extra = sorted(set(excluded) - set(heldout))
        if extra:
            raise TrainingGenesUnavailable(
                f"the norm factors '{path}' leave out {len(extra)} batches "
                "that the model does not hold out (data.val_batch_ids / "
                f"data.test_batch_ids; e.g. {extra[:5]}): it may train on "
                "them, and genes expressed only there would be missing from "
                "the list. List them as held out if the run's split leaves "
                "them out (e.g. a precomputed split), or use norm factors of "
                "the run's training cells or an explicit list")
    elif heldout:
        raise TrainingGenesUnavailable(
            f"the norm factors '{path}' have no record of the batches they "
            f"leave out, so they may include the {len(heldout)} batches the "
            "model did not train on")
    n_cells = (record or {}).get('n_cells')
    if record is not None and n_training_rows is not None and n_cells is not None:
        if int(n_training_rows) > int(n_cells):
            raise TrainingGenesUnavailable(
                f"the model trains on {int(n_training_rows):,} rows, more than "
                f"the {int(n_cells):,} cells of the norm factors '{path}': "
                "genes expressed only in the other rows would be missing "
                "(e.g. a run on all cells with train-only norm factors)")
        if int(n_training_rows) < int(n_cells):
            notes.append(
                f'The model trains on {int(n_training_rows):,} of the '
                f'{int(n_cells):,} cells of the norm factors (e.g. a '
                'subsampled split), so the list may hold genes it never '
                'saw.')
    elif n_training_rows is None and n_cells is not None:
        notes.append(
            f'The number of training rows was not compared with the '
            f'{int(n_cells):,} cells of the norm factors (it was not given, '
            'e.g. epoch splits); the list covers the cells of the norm '
            'factors.')
    if record is None:
        notes.append(f"No record of the norm factors; column '{column}' "
                     'covers every cell of the file.')

    columns = _read_norm_factor_columns(
        path, ['gene_id', column, 'n_probing_cells', 'tie_break_mean'])
    if 'gene_id' not in columns or column not in columns:
        raise TrainingGenesUnavailable(
            f"the norm factor file '{path}' has no column(s) "
            f"{sorted({'gene_id', column} - set(columns))}")
    gene_ids = np.asarray(columns['gene_id']).astype(str)
    counts = np.asarray(columns[column], dtype=np.float64)
    expressed = np.nan_to_num(counts, nan=0.0) > 0
    # The columns must agree: an expressed gene is probed, and it has a
    # tie-break key (the record's fill marks genes never detected)
    if 'n_probing_cells' in columns:
        probed = np.nan_to_num(np.asarray(
            columns['n_probing_cells'], dtype=np.float64), nan=0.0) > 0
        if (expressed & ~probed).any():
            raise TrainingGenesUnavailable(
                f"inconsistent norm factor file '{path}': "
                f"{int((expressed & ~probed).sum())} genes with "
                f"{column} > 0 are probed by no cell")
    else:
        probed = None
    fill = (record or {}).get('tie_break_mean_fill')
    if column == NORM_FACTOR_COLUMN and fill is not None and (
            'tie_break_mean' in columns):
        tie = np.asarray(columns['tie_break_mean'], dtype=np.float64)
        if (expressed != (tie != float(fill))).any():
            raise TrainingGenesUnavailable(
                f"inconsistent norm factor file '{path}': "
                f"{int((expressed != (tie != float(fill))).sum())} genes "
                f"whose {column} and tie_break_mean disagree on whether they "
                "were detected in training")
    in_vocabulary = np.array([gene in vocabulary for gene in gene_ids],
                             dtype=bool)
    genes = sorted(set(gene_ids[expressed & in_vocabulary].tolist()))
    if not genes:
        raise TrainingGenesUnavailable(
            f"no vocabulary gene has {column} > 0 in '{path}'")
    source = {
        'method': 'norm_factors',
        'norm_factor_file_path': str(path.resolve()),
        'norm_factor_sha256': file_sha256(path),
        'norm_factor_record_path': (str(record_path.resolve())
                                    if record is not None else None),
        'norm_factor_record_sha256': (file_sha256(record_path)
                                      if record is not None else None),
        'column': column,
        'n_training_cells': int(n_cells) if n_cells is not None else None,
        'n_training_rows': (int(n_training_rows)
                            if n_training_rows is not None else None),
        'excluded_batch_ids': excluded if record is not None else None,
        'n_vocabulary_genes': len(vocabulary),
        'n_vocabulary_genes_probed': (
            int(len(set(gene_ids[probed & in_vocabulary].tolist())))
            if probed is not None else None),
        'notes': notes,
    }
    return genes, _without_none(source)


def _heldout_batch_ids(data_config: dict) -> list[str]:
    return sorted({str(b) for key in ('val_batch_ids', 'test_batch_ids')
                   for b in (data_config.get(key) or [])})


MAKE_LIST_TOOL = ('terra-reproducibility '
                  'analysis/data_preparation/make_training_gene_list.py')


def _run_folder_record(run_folder: Path | str) -> dict:
    """
    ``data.training_genes`` of the run folder's ``params.yaml`` (written
    when the run started; {} without one).
    """
    import yaml
    path = Path(run_folder) / 'params.yaml'
    if not path.is_file():
        return {}
    try:
        with open(path, encoding='utf-8') as f:
            params = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}
    record = (params.get('data') or {}).get('training_genes')
    return record if isinstance(record, dict) else {}


def write_run_training_genes(data_config: dict,
                             token_dict: dict,
                             train_dataset,
                             run_folder: Path | str,
                             write: bool = True,
                             resumed: bool = False) -> dict:
    """
    The training-gene list of a training run: written into the run folder
    (``training_genes.json``) by ``train()``, which records the returned dict
    as ``data.training_genes`` in ``params.yaml``.

    The list is the explicit `data.training_genes_file_path` (a JSON or text
    list) if set, else derived from `data.norm_factor_file_path`
    (`derive_training_genes`) unless `data.derive_training_genes` is false.
    A list that cannot be derived is not a failure: training continues with
    a warning, and inference then uses all genes.

    Lists are written for runs that start from scratch. A run that resumes
    or starts from a checkpoint (`resumed`) keeps the list its folder holds,
    with a warning if the configured list differs; without one, it keeps the
    record its params.yaml holds ('unavailable', 'disabled' or
    'not_written', with the reason), and a run started before training-gene
    lists (no record) gets none (status 'not_written'): its checkpoints may
    have trained on other data, and a list written now would change how its
    earlier epochs and its later ones are evaluated. ``make_training_gene_list.py`` of terra-reproducibility
    adds a list to such a run folder when asked. An explicit
    `data.training_genes_file_path` is written also then. A run that starts
    from scratch in a folder that holds another list raises.

    Parameters
    ----------
    data_config:
        The model config's `data` section.
    token_dict:
        The model's token dictionary.
    train_dataset:
        The training dataset (its length is the number of training rows), or
        a list of epoch splits.
    run_folder:
        The run folder.
    write:
        Write the file (rank 0); other ranks only check.
    resumed:
        The run resumes or starts from a checkpoint
        (`state.load_checkpoint`, or a preemption resume).

    Returns
    ----------
    record:
        {'status': 'written', 'file', 'path', 'sha256', 'n_genes', 'source',
        ...}, {'status': 'unavailable', 'reason'}, {'status': 'not_written',
        'reason'} or {'status': 'disabled'}.

    Raises
    ----------
    ValueError:
        For an explicit list that cannot be read or holds no vocabulary
        gene, for a run started from scratch in a folder holding another
        list, and for a resumed run whose params.yaml records a list that
        its folder no longer holds and that cannot be derived again.
    """
    run_path = Path(run_folder) / TRAINING_GENES_FILE
    existing = read_training_genes(run_path, source='model_folder') if (
        run_path.is_file()) else None
    vocabulary = vocabulary_gene_ids(token_dict)
    explicit = data_config.get('training_genes_file_path')
    norm_factor_file_path = data_config.get('norm_factor_file_path')
    disabled = data_config.get('derive_training_genes', True) is False
    # A resumed run whose folder lost the list its params.yaml records: the
    # list is derived again and must be that list
    restore_sha256 = None
    if existing is None and resumed and not explicit:
        previous = _run_folder_record(run_folder)
        if previous.get('status') == 'written' and previous.get('sha256'):
            restore_sha256 = str(previous['sha256'])
        elif disabled:
            logger.info('Training genes: not derived '
                        '(data.derive_training_genes: false).')
            return {'status': 'disabled'}
        elif previous.get('status') in ('unavailable', 'disabled',
                                        'not_written'):
            # The run started without a list (its params.yaml says why):
            # it keeps that record
            logger.info(
                'Training genes: the resumed run keeps its record '
                f"({previous['status']}: {previous.get('reason', '')}).")
            return dict(previous)
        else:
            reason = (
                'the run resumes or starts from a checkpoint '
                '(state.load_checkpoint) and its folder holds no '
                f'{TRAINING_GENES_FILE} (e.g. a run started before '
                'training-gene lists): train() writes lists only for runs it '
                'starts from scratch, as a list written now would change how '
                'the run is evaluated from this epoch on. Add one with '
                f'{MAKE_LIST_TOOL} if wanted; until then inference uses all '
                'genes')
            if write:
                warnings.warn(f'No training-gene list: {reason}.',
                              UserWarning, stacklevel=2)
            return {'status': 'not_written', 'reason': reason}

    genes = source = None
    if explicit:
        listed = read_training_genes(explicit)
        outside = sorted(listed.genes - vocabulary)
        if len(outside) == listed.n_genes:
            raise ValueError(
                f"The training-gene list '{explicit}' holds no gene of the "
                "model's vocabulary.")
        if outside:
            warnings.warn(
                f"{len(outside)} genes of the training-gene list "
                f"'{explicit}' are not in the model's vocabulary (e.g. "
                f"{outside[:5]}); they are left out.", UserWarning,
                stacklevel=2)
        genes = sorted(listed.genes & vocabulary)
        source = {'method': 'explicit', 'file_path': str(Path(explicit)
                                                         .resolve()),
                  'file_sha256': listed.sha256}
    elif disabled:
        if restore_sha256:
            raise ValueError(
                "The run folder's params.yaml records the training-gene list "
                f"{restore_sha256[:12]}, but the folder has no "
                f"{TRAINING_GENES_FILE} and data.derive_training_genes is "
                'false. Restore the file (e.g. from a copy of the model '
                'folder).')
        if existing is not None:
            if resumed:
                warnings.warn(
                    'Training genes: data.derive_training_genes is false, but '
                    f"the run folder holds '{run_path}' "
                    f'({existing.n_genes:,} genes), which the resumed run '
                    'keeps.', UserWarning, stacklevel=2)
                return _written_record(existing, run_path,
                                       existing.record.get('source') or {})
            raise ValueError(
                f"The run folder holds '{run_path}', but "
                "data.derive_training_genes is false: a run never changes its "
                "training-gene list. Remove the setting to resume, or train "
                "into a new folder.")
        logger.info('Training genes: not derived '
                    '(data.derive_training_genes: false).')
        return {'status': 'disabled'}
    elif not norm_factor_file_path:
        reason = ('no norm factor file (data.norm_factor_file_path) to '
                  'derive the training genes from')
    else:
        n_rows = (None if isinstance(train_dataset, list)
                  else len(train_dataset))
        try:
            genes, source = derive_training_genes(
                norm_factor_file_path, vocabulary,
                heldout_batch_ids=_heldout_batch_ids(data_config),
                n_training_rows=n_rows)
        except TrainingGenesUnavailable as error:
            reason = str(error)
        else:
            for note in source.get('notes', []):
                warnings.warn(f'Training genes: {note}', UserWarning,
                              stacklevel=2)

    if genes is None:
        if existing is not None:
            # A resumed run keeps the list written when it started
            warnings.warn(
                f'Training genes: {reason}; the run folder keeps its list '
                f"'{run_path}' ({existing.n_genes:,} genes).", UserWarning,
                stacklevel=2)
            return _written_record(existing, run_path,
                                   existing.record.get('source') or {})
        if restore_sha256:
            raise ValueError(
                "The run folder's params.yaml records the training-gene list "
                f"{restore_sha256[:12]}, but the folder has no "
                f"{TRAINING_GENES_FILE}, and it cannot be derived again "
                f"({reason}). Restore the file (e.g. from a copy of the model "
                'folder).')
        if norm_factor_file_path or explicit:
            warnings.warn(
                f'No training-gene list: {reason}. The model will use all '
                'genes at inference.', UserWarning, stacklevel=2)
        else:
            logger.info(f'No training-gene list: {reason}.')
        return {'status': 'unavailable', 'reason': reason}

    sha256 = genes_sha256(genes)
    if restore_sha256 and sha256 != restore_sha256:
        raise ValueError(
            "The run folder's params.yaml records the training-gene list "
            f"{restore_sha256[:12]}, but the folder has no "
            f"{TRAINING_GENES_FILE}, and the list derived now has sha256 "
            f'{sha256[:12]}. Restore the file (e.g. from a copy of the model '
            'folder).')
    if existing is not None:
        if existing.sha256 != sha256:
            if resumed:
                # The list the folder holds (written when the run started,
                # or added later) is kept: training does not read it
                warnings.warn(
                    f"Training genes: the run folder's '{run_path}' "
                    f'({existing.n_genes:,} genes, sha256 '
                    f'{existing.sha256[:12]}) is kept; the configured list '
                    f'has {len(genes):,} genes (sha256 {sha256[:12]}). A run '
                    'never changes its training-gene list.', UserWarning,
                    stacklevel=2)
                return _written_record(existing, run_path,
                                       existing.record.get('source') or {})
            raise ValueError(
                f"The run folder holds the training-gene list '{run_path}' "
                f"({existing.n_genes:,} genes, sha256 {existing.sha256[:12]}),"
                f" but this run's list has {len(genes):,} genes (sha256 "
                f"{sha256[:12]}): a run never changes its training-gene list. "
                "Resume with the configuration it started with, or train "
                "into a new folder.")
        content = existing.record
        logger.info(f"Training genes: the run folder's '{run_path}' "
                    f'({existing.n_genes:,} genes) is kept.')
    elif write:
        content = write_training_genes(
            run_path, genes, source, token_dict=token_dict,
            created_by=f'terra {_terra_version()} train()')
        n_cells = source.get('n_training_cells')
        if source['method'] == 'norm_factors':
            origin = ('expressed in >= 1 '
                      + (f'of {n_cells:,} ' if n_cells is not None else '')
                      + 'training cells; '
                      + str(source.get('norm_factor_file_path')))
        else:
            origin = f"explicit list {source.get('file_path')}"
        logger.info(
            f'Training genes: {len(genes):,} of {len(vocabulary):,} '
            f'vocabulary genes ({origin}) -> {run_path}.')
        if resumed and explicit:
            warnings.warn(
                f"Training genes: the explicit list '{explicit}' is written "
                f'into the folder of a resumed run ({run_path}): inference '
                'uses it from now on, also for the epochs trained before.',
                UserWarning, stacklevel=2)
    else:
        content = {'source': source}
    return _written_record(
        TrainingGenes(genes=frozenset(genes), sha256=sha256,
                      path=str(run_path), source='model_folder'),
        run_path, content.get('source') or source)


def _written_record(listed: TrainingGenes, run_path: Path,
                    source: dict) -> dict:
    record = {
        'status': 'written',
        'file': TRAINING_GENES_FILE,
        'path': str(Path(run_path).resolve()),
        'sha256': listed.sha256,
        'n_genes': listed.n_genes,
        'source': source.get('method', 'unknown'),
    }
    for key in ('norm_factor_file_path', 'file_path'):
        if source.get(key):
            record[key if key != 'file_path' else 'list_file_path'] = (
                source[key])
    return record


# --------------------------------------------------------------------------
# The list a model is run with
# --------------------------------------------------------------------------

def _config_record(model_config: dict | None) -> dict:
    record = ((model_config or {}).get('data') or {}).get('training_genes')
    return record if isinstance(record, dict) else {}


def model_has_training_genes(model_folder_path: Path | str | None,
                             model_config: dict | None) -> bool:
    """
    Whether a model has a training-gene list: its folder holds
    ``training_genes.json``, or its config records one. Outputs record a
    list that was not applied only for such models, so the outputs of models
    without a list do not change.
    """
    if (model_folder_path is not None
            and (Path(model_folder_path) / TRAINING_GENES_FILE).is_file()):
        return True
    return _config_record(model_config).get('status') == 'written'


def resolve_training_genes(training_genes,
                           model_folder_path: Path | str | None,
                           model_config: dict | None,
                           ) -> tuple[TrainingGenes | None, str]:
    """
    The training-gene list to run a model with.

    Parameters
    ----------
    training_genes:
        'auto': the model folder's ``training_genes.json`` (for a model
        trained with a list), else the path its config records
        (``data.training_genes``), else none. A path: that list (a JSON or
        text list; it overrides the model's). A `TrainingGenes`: itself.
        `None`: none (all genes).
    model_folder_path:
        The model folder (or training run folder).
    model_config:
        The model config (``model_config.yaml`` / ``params.yaml``).

    Returns
    ----------
    training_genes:
        The list, or `None` for all genes.
    reason:
        Why no list applies ('' with a list).

    Raises
    ----------
    ValueError:
        If the model folder's list differs from the one the config records,
        or the config records a list that neither the folder nor the
        recorded path has.
    """
    if training_genes is None:
        return None, 'training_genes=None: all genes are used'
    if isinstance(training_genes, TrainingGenes):
        return training_genes, ''
    record = _config_record(model_config)
    recorded_sha = (record.get('sha256')
                    if record.get('status') == 'written' else None)
    folder_file = (Path(model_folder_path) / TRAINING_GENES_FILE
                   if model_folder_path is not None else None)
    if isinstance(training_genes, str) and training_genes == 'auto':
        if folder_file is not None and folder_file.is_file():
            listed = read_training_genes(folder_file, source='model_folder')
            if recorded_sha and recorded_sha != listed.sha256:
                raise ValueError(
                    f"The model folder's '{folder_file}' (sha256 "
                    f"{listed.sha256[:12]}) is not the training-gene list the "
                    f"model was trained with ({recorded_sha[:12]}). Copy the "
                    f"training run's {TRAINING_GENES_FILE}, or pass "
                    "training_genes=None (all genes) or a list file.")
            status = record.get('status')
            if status in ('unavailable', 'disabled'):
                # e.g. added with make_training_gene_list.py --force
                warnings.warn(
                    f"The model folder holds '{folder_file}' "
                    f'({listed.n_genes:,} genes), but the model config '
                    'records that training wrote no training-gene list '
                    f"({status}: {record.get('reason') or status}); the "
                    "folder's list is applied. Pass training_genes=None to "
                    'use all genes.', UserWarning, stacklevel=2)
            elif not recorded_sha:
                logger.info(
                    f"Training genes: '{folder_file}' ({listed.n_genes:,} "
                    'genes); the model config records no list to check it '
                    'against (e.g. a list added to the run folder later).')
            return listed, ''
        if recorded_sha:
            recorded_path = record.get('path')
            if recorded_path and Path(recorded_path).is_file():
                listed = read_training_genes(recorded_path,
                                             source='model_config_path')
                if listed.sha256 != recorded_sha:
                    raise ValueError(
                        f"The training-gene list '{recorded_path}' (sha256 "
                        f"{listed.sha256[:12]}) is not the one the model was "
                        f"trained with ({recorded_sha[:12]}).")
                return listed, ''
            raise ValueError(
                'The model was trained with a training-gene list (sha256 '
                f"{recorded_sha[:12]}, data.training_genes), but the model "
                f"folder '{model_folder_path}' has no {TRAINING_GENES_FILE} "
                f"and the recorded path '{recorded_path}' does not exist. "
                f"Copy {TRAINING_GENES_FILE} from the training run folder "
                'into the model folder, or pass training_genes=None (all '
                'genes) or a list file.')
        if record.get('status') in ('unavailable', 'disabled',
                                    'not_written'):
            detail = record.get('reason') or record['status']
            return None, (f'the model was trained without a training-gene '
                          f'list ({detail}): all genes are used')
        return None, (f'the model folder has no {TRAINING_GENES_FILE} (e.g. '
                      'a released model or a run trained before training-'
                      'gene lists): all genes are used')
    if isinstance(training_genes, (str, os.PathLike)):
        listed = read_training_genes(training_genes, source='explicit')
        if recorded_sha and recorded_sha != listed.sha256:
            logger.info(
                f"Training genes: '{training_genes}' overrides the model's "
                f'list ({recorded_sha[:12]}).')
        return listed, ''
    raise TypeError(
        "training_genes must be 'auto', None, a path or TrainingGenes, got "
        f'{training_genes!r}.')


# --------------------------------------------------------------------------
# Report of the genes left out
# --------------------------------------------------------------------------

@dataclass
class GeneExclusionReport:
    """
    The genes of a dataset that a training-gene list leaves out, and how the
    restriction was applied.

    `to_uns` gives the record kept as ``adata.uns['terra_training_genes']``
    (h5ad-writable: no `None` values).

    Attributes
    ----------
    applied:
        Whether a training-gene list was applied.
    reason:
        Why not ('' when applied).
    stage:
        'tokenizer' (new data, left out at tokenization) or 'dataset'
        (tokenized data, dropped from the stored segments).
    list_source, list_path, list_sha256, n_training_genes:
        The list (`TrainingGenes`).
    gene_set:
        What the dataset's genes are: the vocabulary genes of the AnnData
        (tokenizer stage), or the genes stored for its cells (dataset
        stage, at most a segment's genes per cell).
    n_dataset_genes:
        Number of genes of the dataset (M).
    excluded_genes, excluded_genes_n_cells, excluded_gene_names:
        The left-out genes of the dataset, sorted by their number of cells
        (descending), then id; their numbers of cells expressing them and
        their names ('' if unknown).
    excluded_genes_file:
        The side file with the full list ('' if none).
    segments:
        Dataset stage: the read layout (window, seq_len_cell) and the counts
        of the scan (`terra.datasets.gene_filter.scan_dataset`): rows, read
        segments, changed ones, short ones (fewer genes than a tokenization
        with the training genes only could give), and the mean genes per
        read window before and after.
    """
    applied: bool
    reason: str = ''
    stage: str = ''
    list_source: str = ''
    list_path: str = ''
    list_sha256: str = ''
    n_training_genes: int = 0
    gene_set: str = ''
    n_dataset_genes: int = 0
    excluded_genes: tuple = ()
    excluded_genes_n_cells: tuple = ()
    excluded_gene_names: tuple = ()
    excluded_genes_file: str = ''
    segments: dict = field(default_factory=dict)

    @property
    def n_excluded_genes(self) -> int:
        return len(self.excluded_genes)

    @classmethod
    def not_applied(cls, reason: str, stage: str = '') -> 'GeneExclusionReport':
        return cls(applied=False, reason=str(reason), stage=stage)

    @classmethod
    def _of_list(cls, training_genes: TrainingGenes, **kwargs):
        return cls(applied=True, list_source=training_genes.source,
                   list_path=training_genes.path,
                   list_sha256=training_genes.sha256,
                   n_training_genes=training_genes.n_genes, **kwargs)

    @classmethod
    def from_adata(cls, adata, training_genes: TrainingGenes,
                   vocabulary) -> 'GeneExclusionReport':
        """
        Report of an AnnData (tokenizer stage): M is the number of distinct
        vocabulary genes of ``adata.var['ensembl_id']``, and a left-out
        gene's number of cells counts the cells with a count > 0.
        """
        ids = np.asarray(adata.var['ensembl_id'] if 'ensembl_id' in adata.var
                         else adata.var_names, dtype=object)
        names = np.asarray(adata.var_names, dtype=object)
        columns = {}
        for j, gene in enumerate(ids):
            if isinstance(gene, str) and gene in vocabulary:
                columns.setdefault(gene, []).append(j)
        excluded = [gene for gene in columns if gene not in training_genes.genes]
        n_cells = _expressing_cells(adata.X, [columns[g] for g in excluded])
        gene_names = [str(names[columns[g][0]])
                      if str(names[columns[g][0]]) != g else ''
                      for g in excluded]
        return cls._of_list(
            training_genes, stage='tokenizer',
            gene_set='vocabulary genes of the AnnData',
            n_dataset_genes=len(columns),
            **_sorted_exclusions(excluded, n_cells, gene_names))

    @classmethod
    def from_scan(cls, scan: dict, training_genes: TrainingGenes,
                  token_dict: dict) -> 'GeneExclusionReport':
        """
        Report of a tokenized dataset (dataset stage) from its scan
        (`terra.datasets.gene_filter.scan_dataset`).
        """
        reverse = {int(token): str(key) for key, token in token_dict.items()}
        excluded = [reverse.get(int(t), str(int(t)))
                    for t in scan['excluded_tokens']]
        segments = {key: scan[key] for key in (
            'window', 'seq_len_cell', 'n_rows', 'n_read_segments',
            'n_read_segments_changed', 'n_read_segments_short',
            'mean_genes_per_read_window_before',
            'mean_genes_per_read_window_after', 'n_rows_cell_emptied',
            'n_rows_all_emptied') if key in scan}
        return cls._of_list(
            training_genes, stage='dataset',
            gene_set='genes stored for the cells (index-cell segments)',
            n_dataset_genes=int(len(scan['dataset_tokens'])),
            segments=segments,
            **_sorted_exclusions(excluded,
                                 [int(n) for n in scan['excluded_n_cells']],
                                 [''] * len(excluded)))

    def warning_message(self, full_list: str) -> str:
        """
        The warning: "<N> of <M> genes in this dataset were not present in
        the model's training data and are excluded: ...", with the first
        genes and where the full list is.
        """
        shown = []
        for gene, n, name in list(zip(self.excluded_genes,
                                      self.excluded_genes_n_cells,
                                      self.excluded_gene_names))[:N_SHOWN]:
            label = f'{name}, ' if name else ''
            shown.append(f'{gene} ({label}{int(n):,} cells)')
        message = (f'{self.n_excluded_genes:,} of {self.n_dataset_genes:,} '
                   f'{WARNING_PREFIX}: ' + ', '.join(shown))
        rest = self.n_excluded_genes - len(shown)
        if rest > 0:
            message += f' and {rest:,} more'
        message += f' (full list: {full_list}).'
        short = int(self.segments.get('n_read_segments_short', 0))
        if short:
            message += (
                f" In {short:,} of {int(self.segments['n_read_segments']):,} "
                'read segments the stored genes held fewer than '
                f"{int(self.segments['seq_len_cell'])} training genes; there "
                'the input holds fewer genes than a tokenization with the '
                'training genes only.')
        emptied = int(self.segments.get('n_rows_cell_emptied', 0))
        if emptied:
            message += (
                f" {emptied:,} of {int(self.segments.get('n_rows', 0)):,} "
                'cells keep no gene in their own segment (all the genes '
                'stored for them are excluded), so their cell embeddings are '
                'empty')
            all_emptied = int(self.segments.get('n_rows_all_emptied', 0))
            if all_emptied:
                message += (
                    f'; {all_emptied:,} keep no gene in any segment the model '
                    'reads, so all their embeddings are zero')
            message += '.'
        return message

    def check_genes_left(self) -> None:
        """
        Raise when the list leaves out every gene of the dataset: the model
        would be given no gene (e.g. a list of another model, or of another
        gene id type).
        """
        if (self.applied and self.n_dataset_genes
                and self.n_excluded_genes >= self.n_dataset_genes):
            raise ValueError(
                f'The training-gene list {self.list_path!r} '
                f'({self.n_training_genes:,} genes) leaves out all '
                f'{self.n_dataset_genes:,} genes of this dataset, so the model '
                'would be given no gene. Check that the list belongs to this '
                'model, or pass training_genes=None (all genes).')

    def warn(self, full_list: str, stacklevel: int = 3) -> None:
        """Warn (UserWarning) and log the full list at INFO, if N > 0."""
        if not self.applied:
            return
        logger.info(f'Training genes ({self.stage} stage): '
                    f'{self.n_excluded_genes:,} of {self.n_dataset_genes:,} '
                    f'genes left out: {list(self.excluded_genes)}; '
                    f'{self.segments or ""}')
        if self.n_excluded_genes:
            warnings.warn(self.warning_message(full_list), UserWarning,
                          stacklevel=stacklevel)

    def to_uns(self) -> dict:
        """The record for ``adata.uns['terra_training_genes']``."""
        record = {
            'format': REPORT_FORMAT,
            'applied': bool(self.applied),
            'reason': str(self.reason),
            'stage': str(self.stage),
            'list_source': str(self.list_source),
            'list_path': str(self.list_path),
            'list_sha256': str(self.list_sha256),
            'n_training_genes': int(self.n_training_genes),
            'gene_set': str(self.gene_set),
            'n_dataset_genes': int(self.n_dataset_genes),
            'n_excluded_genes': int(self.n_excluded_genes),
            'excluded_genes': np.array(list(self.excluded_genes),
                                       dtype=object),
            'excluded_genes_n_cells': np.array(
                list(self.excluded_genes_n_cells), dtype=np.int64),
            'excluded_genes_file': str(self.excluded_genes_file),
            'terra_version': _terra_version(),
        }
        for key, value in self.segments.items():
            record[key] = (float(value) if isinstance(value, float)
                           else int(value))
        return record

    def to_dict(self) -> dict:
        """The report as JSON-writable values."""
        record = self.to_uns()
        record['excluded_genes'] = list(self.excluded_genes)
        record['excluded_genes_n_cells'] = [
            int(n) for n in self.excluded_genes_n_cells]
        record['excluded_gene_names'] = list(self.excluded_gene_names)
        return record

    def write_tsv(self, path: Path | str) -> None:
        """The left-out genes (ensembl_id, gene_name, n_cells) as TSV."""
        path = Path(path)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter='\t', lineterminator='\n')
            writer.writerow(['ensembl_id', 'gene_name', 'n_cells'])
            for gene, name, n in zip(self.excluded_genes,
                                     self.excluded_gene_names,
                                     self.excluded_genes_n_cells):
                writer.writerow([gene, name, int(n)])
        self.excluded_genes_file = str(path)

    def write_json(self, path: Path | str) -> None:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=1)
            f.write('\n')


def _expressing_cells(X, column_groups: list[list[int]]) -> list[int]:
    """Number of cells with a count > 0 in any column of each group."""
    import scipy.sparse as sp
    if not column_groups:
        return []
    flat = sorted({j for group in column_groups for j in group})
    position = {j: i for i, j in enumerate(flat)}
    sub = X[:, flat]
    if sp.issparse(sub):
        positive = (sp.csc_matrix(sub) > 0)
        per_column = np.asarray(positive.sum(axis=0)).ravel()
    else:
        positive = np.asarray(sub) > 0
        per_column = positive.sum(axis=0)
    counts = []
    for group in column_groups:
        if len(group) == 1:
            counts.append(int(per_column[position[group[0]]]))
        else:
            cols = [position[j] for j in group]
            any_positive = positive[:, cols]
            any_positive = (np.asarray(any_positive.sum(axis=1)).ravel() > 0
                            if sp.issparse(any_positive)
                            else any_positive.any(axis=1))
            counts.append(int(np.count_nonzero(any_positive)))
    return counts


def _sorted_exclusions(genes, n_cells, names) -> dict:
    order = sorted(range(len(genes)), key=lambda i: (-int(n_cells[i]),
                                                     genes[i]))
    return dict(
        excluded_genes=tuple(genes[i] for i in order),
        excluded_genes_n_cells=tuple(int(n_cells[i]) for i in order),
        excluded_gene_names=tuple(names[i] for i in order))


def excluded_training_genes(adata,
                            model_folder_path: Path | str,
                            training_genes='auto',
                            ) -> GeneExclusionReport:
    """
    The genes of `adata` (``var['ensembl_id']``, e.g. a harmonized AnnData)
    that the model's training-gene list leaves out when it is tokenized for
    the model (``tokenize_adata``), with their numbers of cells.

    Parameters
    ----------
    adata:
        The AnnData.
    model_folder_path:
        The model folder (``model_config.yaml``, ``token_dictionary.pkl``).
    training_genes:
        As for ``tokenize_adata``.

    Returns
    ----------
    report:
        `GeneExclusionReport` (``report.excluded_genes``,
        ``report.write_tsv(path)``); ``report.applied`` is `False` when no
        list applies.
    """
    import pickle

    import yaml
    with open(Path(model_folder_path) / 'model_config.yaml') as f:
        model_config = yaml.safe_load(f)
    listed, reason = resolve_training_genes(training_genes,
                                            model_folder_path, model_config)
    if listed is None:
        return GeneExclusionReport.not_applied(reason, stage='tokenizer')
    with open(Path(model_folder_path) / 'token_dictionary.pkl', 'rb') as f:
        token_dict = pickle.load(f)
    vocabulary = vocabulary_gene_ids(token_dict)
    check_training_genes(listed, vocabulary)
    return GeneExclusionReport.from_adata(adata, listed, vocabulary)
