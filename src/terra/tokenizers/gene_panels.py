"""
Gene panel registry: the gene_panel metatoken keyed by panel identity.

Without a registry, the tokenizers give an AnnData the value of the token
``spv_gene_panel<N>``, where N is its number of var rows (the legacy size
rule, which is kept bit for bit): panels with the same number of genes share
a value, and sizes missing from the token dictionary give 0 (padding).

A gene panel registry (format ``terra_gene_panel_registry_v1``, a JSON file,
by convention next to the token dictionary) lists the panels of a corpus:

- the gene set of a batch is the set of its genes that the tokenizer can
  tokenize: the vocabulary genes of ``adata.var['ensembl_id']``
  (``tokenizable_gene_ids``);
- equal gene sets are one panel, and gene sets are merged into one panel when
  their Jaccard index reaches a threshold (0.99 by default) with complete
  linkage: every pair of member sets of a panel reaches it;
- panel ``i`` gets the value ``base + i`` with ``base`` one after the largest
  value of the ``spv_`` block of the token dictionary, so panel values never
  collide with the values of the other metatokens or with the legacy panel
  values; a model with ``data.nz_spc`` needs ``data.n_special_values`` of at
  least the registry's ``value_scheme.min_n_special_values``.

The registry is opt-in (``data.gene_panel_registry_path`` of a model config,
``gene_panel_registry_path`` of the tokenizers):

- tokenizing with a registry stores the value of the panel that the gene set
  matches (exactly, else the member set with the best Jaccard index reaching
  the threshold; else 0 and an ``UnknownGenePanelWarning``);
- a corpus tokenized with the legacy rule is read with the registry's values:
  the cell datasets replace the stored value through the row's batch value
  (``terra.datasets.special_values.GenePanelLookup``);
- ``train()`` copies the registry into the run folder and records its path,
  its sha256 and the ids of the panels of its training rows in
  ``params.yaml``; inference uses the model folder's copy, and cells whose
  panel is unknown or one the model was not trained on get all their
  metatokens padded (the state training gives metatokens when it pads them).

``build_registry`` builds a registry from the gene sets of a corpus' batches
(terra-reproducibility ``analysis/data_preparation/build_gene_panel_registry.py``
reads them from the silver files).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..datasets.special_values import (RANK_REGISTRY_MESSAGE, GenePanelLookup,
                                       min_n_special_values, spv_layout)

logger = logging.getLogger(__name__)

REGISTRY_FORMAT = 'terra_gene_panel_registry_v1'
# Name of the registry's copy in run and model folders
REGISTRY_FILE_NAME = 'gene_panel_registry.json'
DEFAULT_JACCARD_THRESHOLD = '0.99'
# Pairs below the threshold by at most this much are reported (near misses)
NEAR_MISS_MARGIN = Fraction(5, 100)
VALUE_SCHEME_NAME = 'after_spv_block'
GENE_IDENTITY = {
    'definition': (
        "sorted unique adata.var['ensembl_id'] values that are vocabulary "
        "genes of the token dictionary (keys containing 'ENS'), as "
        "CellBaseTokenizer selects them"),
    'hash': "sha256 of '\\n'.join(sorted gene ids) encoded as UTF-8",
}
# Special-token correction mechanisms that read metadata labels (train.py)
CORRECTION_MECHANISMS = ('adaln', 'adv_classifier', 'distribution_alignment',
                         'cycle_consistency', 'special_token_moe')
LEGACY_RULE = (
    "the legacy size rule: panels with the same number of genes share a "
    "value, and sizes missing from the token dictionary become 0 (padding)")


class LegacyGenePanelWarning(UserWarning):
    """The gene_panel metatoken follows the legacy size rule (no registry)."""


class UnknownGenePanelWarning(UserWarning):
    """The gene panel of the data matches no panel of the registry."""


# --------------------------------------------------------------------------
# Gene sets, hashes and the legacy value
# --------------------------------------------------------------------------

def vocabulary_gene_ids(token_dict: dict) -> frozenset:
    """
    The genes of a token dictionary: its keys containing 'ENS', the genes the
    tokenizers tokenize (``CellBaseTokenizer.coding_miRNA_ids``).
    """
    return frozenset(key for key in token_dict if 'ENS' in str(key))


def tokenizable_gene_ids(ensembl_ids, vocabulary) -> tuple[str, ...]:
    """
    Sorted unique Ensembl ids of `ensembl_ids` (e.g. ``adata.var
    ['ensembl_id']``) that are vocabulary genes: the genes of the columns that
    the tokenizers tokenize. Values that are not strings (e.g. NaN) never are.
    """
    return tuple(sorted({gene for gene in ensembl_ids
                         if isinstance(gene, str) and gene in vocabulary}))


def gene_list_sha256(genes) -> str:
    """sha256 of the gene ids (sorted, unique) joined by newlines."""
    return hashlib.sha256('\n'.join(genes).encode('utf-8')).hexdigest()


def token_dictionary_content_sha256(token_dict: dict) -> str:
    """
    sha256 of the content of a token dictionary: lines ``f'{key}\\t{id}\\n'``
    sorted by (id, key), so that the dictionary pickled again gives the same
    hash.
    """
    digest = hashlib.sha256()
    for token_id, key in sorted((int(token_id), str(key))
                                for key, token_id in token_dict.items()):
        digest.update(f'{key}\t{token_id}\n'.encode('utf-8'))
    return digest.hexdigest()


def file_sha256(path: Path | str) -> str:
    """sha256 of the bytes of a file."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def legacy_gene_panel_value(n_var_rows: int, token_dict: dict,
                            layout=None) -> int:
    """
    The gene_panel value that the tokenizers store without a registry for an
    AnnData with `n_var_rows` var rows (0 if the token dictionary has no
    ``spv_gene_panel<n_var_rows>``).
    """
    layout = layout or spv_layout(token_dict)
    return (int(token_dict.get(f'spv_gene_panel{int(n_var_rows)}',
                               layout.subtract)) - layout.subtract)


def parse_threshold(threshold) -> Fraction:
    """A Jaccard threshold as an exact fraction ('0.99' -> 99/100)."""
    fraction = Fraction(str(threshold))
    if not 0 < fraction <= 1:
        raise ValueError(
            f'A Jaccard threshold must be in (0, 1], got {threshold!r}.')
    return fraction


def jaccard_counts(a: frozenset, b: frozenset) -> tuple[int, int]:
    """Intersection and union sizes of two gene sets."""
    intersection = len(a & b)
    return intersection, len(a) + len(b) - intersection


def reaches(intersection: int, union: int, threshold: Fraction) -> bool:
    """Whether the Jaccard index intersection / union reaches `threshold`."""
    return (union > 0 and intersection * threshold.denominator
            >= threshold.numerator * union)


# --------------------------------------------------------------------------
# Building a registry
# --------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class BatchGenes:
    """
    The gene set of one tokenized file (a batch of a corpus).

    Attributes
    ----------
    batch_key:
        ``f"{adata.uns['dataset_id']}_{adata.uns['batch']}"``, the key of the
        batch token ``spv_<batch_key>``.
    gene_ids:
        Tokenizable genes (`tokenizable_gene_ids`; sorted and made unique).
    n_var_rows:
        Number of var rows, which the legacy size rule reads.
    n_cells, dataset, file, assay, tissue, n_duplicate_ids:
        Reported in the registry and its report.
    """
    batch_key: str
    gene_ids: tuple
    n_var_rows: int
    n_cells: int = 0
    dataset: str | None = None
    file: str | None = None
    assay: str | None = None
    tissue: str | None = None
    n_duplicate_ids: int = 0

    def __post_init__(self):
        object.__setattr__(self, 'gene_ids', tuple(sorted(set(self.gene_ids))))


def repeated_batch_keys(batches) -> dict:
    """Batch keys of more than one file: ``{key: [BatchGenes, ...]}``."""
    by_key = defaultdict(list)
    for batch in batches:
        by_key[batch.batch_key].append(batch)
    return {key: sorted(files, key=lambda b: str(b.file))
            for key, files in sorted(by_key.items()) if len(files) > 1}


def batch_key_conflicts(batches) -> dict:
    """
    Batch keys whose files have different gene sets. The cell datasets find a
    row's panel by its batch value, so such files cannot be told apart.
    """
    return {key: files for key, files in repeated_batch_keys(batches).items()
            if len({b.gene_ids for b in files}) > 1}


@dataclass
class RegistryBuild:
    """
    Result of `build_registry`.

    Attributes
    ----------
    registry:
        The registry (JSON-serializable dict).
    merges:
        The merges, in the order made: the member sets of the pair that
        merged two panels (sha256, sizes), its intersection and union, and
        the smallest intersection / union inside the merged panel.
    near_misses:
        Pairs of member sets of different panels whose Jaccard index is below
        the threshold by at most 0.05.
    blocked:
        Pairs that reach the threshold but were not merged (complete
        linkage), with a pair of their panels' member sets below it.
    pairs:
        Every pair of member sets whose Jaccard index is at least the
        threshold minus 0.05.
    legacy_audit:
        The legacy size rule's values: per batch key the files with their
        legacy key and value, panel and status ('ok', 'padding',
        'collision', 'split'); 'collisions' (legacy value: panels sharing
        it), 'padded' (batch keys with value 0), 'splits' (panel: its legacy
        values).
    repeated_batch_keys:
        Batch keys of more than one file (with equal gene sets): the files.
    """
    registry: dict
    merges: list
    near_misses: list
    blocked: list
    pairs: list
    legacy_audit: dict
    repeated_batch_keys: dict


def _terra_version() -> str | None:
    try:
        from terra import __version__
    except ImportError:
        return None
    return __version__


def build_registry(batches,
                   token_dict: dict,
                   *,
                   cohort: str,
                   jaccard_threshold=DEFAULT_JACCARD_THRESHOLD,
                   linkage: str = 'complete',
                   token_dictionary_file_path: Path | str | None = None,
                   provenance: dict | None = None,
                   ) -> RegistryBuild:
    """
    Build the gene panel registry of a corpus.

    Parameters
    ----------
    batches:
        `BatchGenes` of every tokenized file of the corpus.
    token_dict:
        The token dictionary of the corpus.
    cohort:
        Name of the corpus (recorded).
    jaccard_threshold:
        Gene sets are merged when their Jaccard index reaches it (compared
        exactly, as a decimal: '0.99' merges 99/100, not 98/100).
    linkage:
        'complete' (every pair of member sets of a panel reaches the
        threshold) or 'single' (merges chain; for comparison only).
    token_dictionary_file_path:
        Recorded with the file's sha256.
    provenance:
        Recorded (e.g. script, commit, inputs); 'created_utc' is added.

    Returns
    ----------
    build:
        `RegistryBuild` with the registry and what the report needs.

    Raises
    ----------
    ValueError:
        For a batch without vocabulary genes, genes outside the vocabulary,
        or a batch key whose files have different gene sets.
    """
    if linkage not in ('complete', 'single'):
        raise ValueError(f"linkage must be 'complete' or 'single', got "
                         f"{linkage!r}.")
    threshold = parse_threshold(jaccard_threshold)
    layout = spv_layout(token_dict)
    vocabulary = vocabulary_gene_ids(token_dict)
    batches = list(batches)
    if not batches:
        raise ValueError('No batches to build a gene panel registry from.')
    for batch in batches:
        if not batch.gene_ids:
            raise ValueError(
                f"The batch {batch.batch_key} ({batch.file}) has no gene of "
                "the token dictionary's vocabulary.")
        outside = [gene for gene in batch.gene_ids if gene not in vocabulary]
        if outside:
            raise ValueError(
                f"The batch {batch.batch_key} ({batch.file}) lists "
                f"{len(outside)} genes outside the vocabulary (e.g. "
                f"{outside[:3]}); give its tokenizable_gene_ids.")
    conflicts = batch_key_conflicts(batches)
    if conflicts:
        raise ValueError(
            'These batch keys belong to files with different gene sets, which '
            'the cell datasets cannot tell apart (one panel per batch key): '
            + '; '.join(f"{key}: {', '.join(str(b.file) for b in files)}"
                        for key, files in conflicts.items()))

    # One member set per distinct gene set
    by_sha = {}
    for batch in batches:
        sha = gene_list_sha256(batch.gene_ids)
        member = by_sha.setdefault(sha, {
            'sha256': sha, 'genes': batch.gene_ids,
            'set': frozenset(batch.gene_ids), 'batches': set(),
            'n_var_rows': set(), 'legacy_values': set(), 'n_cells': 0,
            'datasets': set(), 'assays': set(), 'tissues': set()})
        member['batches'].add(batch.batch_key)
        member['n_var_rows'].add(int(batch.n_var_rows))
        member['legacy_values'].add(
            legacy_gene_panel_value(batch.n_var_rows, token_dict, layout))
        member['n_cells'] += int(batch.n_cells)
        for field_name, key in (('dataset', 'datasets'), ('assay', 'assays'),
                                ('tissue', 'tissues')):
            value = getattr(batch, field_name)
            if value is not None:
                member[key].add(str(value))
    shas = sorted(by_sha)
    members = [by_sha[sha] for sha in shas]
    member_of_sha = {sha: index for index, sha in enumerate(shas)}
    n_members = len(members)

    # Pairs with a Jaccard index of at least threshold - margin (pairs whose
    # sizes alone keep them below it are skipped)
    low = max(threshold - NEAR_MISS_MARGIN, Fraction(0))
    pair_counts = {}
    for i in range(n_members):
        for j in range(i + 1, n_members):
            a, b = members[i]['set'], members[j]['set']
            small, large = sorted((len(a), len(b)))
            if small * low.denominator < low.numerator * large:
                continue
            intersection, union = jaccard_counts(a, b)
            if union and Fraction(intersection, union) >= low:
                pair_counts[(i, j)] = (intersection, union)

    def counts_of(i, j):
        pair = (min(i, j), max(i, j))
        if pair in pair_counts:
            return pair_counts[pair]
        return jaccard_counts(members[i]['set'], members[j]['set'])

    def is_candidate(i, j):
        return reaches(*counts_of(i, j), threshold)

    candidates = sorted(
        (pair for pair, counts in pair_counts.items()
         if reaches(*counts, threshold)),
        key=lambda pair: (-Fraction(*pair_counts[pair]), shas[pair[0]],
                          shas[pair[1]]))
    cluster_of = list(range(n_members))
    clusters = {i: [i] for i in range(n_members)}
    merge_events, blocked_events = [], []
    for i, j in candidates:
        ci, cj = cluster_of[i], cluster_of[j]
        if ci == cj:
            continue
        if linkage == 'complete':
            blocker = next(((x, y) for x in clusters[ci] for y in clusters[cj]
                            if not is_candidate(x, y)), None)
            if blocker is not None:
                blocked_events.append(((i, j), blocker))
                continue
        keep, drop = min(ci, cj), max(ci, cj)
        for x in clusters[drop]:
            cluster_of[x] = keep
        clusters[keep] = sorted(clusters[keep] + clusters.pop(drop))
        smallest = min(
            (counts_of(x, y) for n, x in enumerate(clusters[keep])
             for y in clusters[keep][n + 1:]),
            key=lambda counts: Fraction(*counts))
        merge_events.append(((i, j), smallest))

    # Panels: the canonical member set of a cluster has the most batches,
    # then cells, then genes, then the smallest sha256
    def canonical_order(index):
        member = members[index]
        return (-len(member['batches']), -member['n_cells'],
                -len(member['genes']), member['sha256'])

    groups = []
    for indices in clusters.values():
        canonical = min(indices, key=canonical_order)
        others = sorted((x for x in indices if x != canonical),
                        key=lambda x: shas[x])
        groups.append([canonical] + others)
    groups.sort(key=lambda group: (-len(members[group[0]]['genes']),
                                   shas[group[0]]))
    base = layout.value_max + 1
    panels, panel_of_member = [], {}
    for position, group in enumerate(groups):
        canonical = members[group[0]]
        panel_id = 'gp-' + canonical['sha256'][:12]
        if any(panel['id'] == panel_id for panel in panels):
            raise ValueError(f'Two panels have the id {panel_id}.')
        member_sets = []
        for index in group:
            member = members[index]
            panel_of_member[index] = panel_id
            intersection, union = jaccard_counts(member['set'],
                                                 canonical['set'])
            member_sets.append({
                'sha256': member['sha256'],
                'n_genes': len(member['genes']),
                'intersection': intersection,
                'union': union,
                'added': sorted(member['set'] - canonical['set']),
                'removed': sorted(canonical['set'] - member['set']),
                'batches': sorted(member['batches']),
                'n_var_rows': sorted(member['n_var_rows']),
                'legacy_values': sorted(member['legacy_values']),
                'n_cells': member['n_cells'],
            })
        panels.append({
            'id': panel_id,
            'value': base + position,
            'n_genes': len(canonical['genes']),
            'sha256': canonical['sha256'],
            'genes': list(canonical['genes']),
            'batches': sorted(set().union(
                *(members[index]['batches'] for index in group))),
            'member_sets': member_sets,
            'n_cells': sum(members[index]['n_cells'] for index in group),
            'datasets': sorted(set().union(
                *(members[index]['datasets'] for index in group))),
            'assays': sorted(set().union(
                *(members[index]['assays'] for index in group))),
            'tissues': sorted(set().union(
                *(members[index]['tissues'] for index in group))),
        })
    n_panels = len(panels)
    max_value = base + n_panels - 1

    merges = [{
        'panel': panel_of_member[i],
        'member_sets': [shas[i], shas[j]],
        'pair': dict(zip(('intersection', 'union'), counts_of(i, j))),
        'min_intersection_over_union': list(smallest),
    } for (i, j), smallest in merge_events]

    def pair_entry(i, j):
        intersection, union = counts_of(i, j)
        return {'member_sets': [shas[i], shas[j]],
                'panels': [panel_of_member[i], panel_of_member[j]],
                'n_genes': [len(members[i]['genes']),
                            len(members[j]['genes'])],
                'intersection': intersection, 'union': union}

    merged_pairs = {pair for pair, _ in merge_events}
    blocked = []
    blocked_by = {}
    for (i, j), (x, y) in blocked_events:
        if panel_of_member[i] == panel_of_member[j]:
            continue   # merged later through another pair
        entry = pair_entry(i, j)
        entry['blocking_pair'] = pair_entry(x, y)
        blocked.append(entry)
        blocked_by[(i, j)] = entry['blocking_pair']
    pairs, near_misses = [], []
    for (i, j) in sorted(pair_counts, key=lambda pair: (
            -Fraction(*pair_counts[pair]), shas[pair[0]], shas[pair[1]])):
        entry = pair_entry(i, j)
        same = panel_of_member[i] == panel_of_member[j]
        if (i, j) in merged_pairs:
            reason = 'merged'
        elif same:
            reason = 'same panel'
        elif (i, j) in blocked_by:
            reason = 'blocked by complete linkage'
        elif is_candidate(i, j):
            reason = 'not merged'
        else:
            reason = 'below threshold'
            near_misses.append(entry)
        pairs.append({**entry, 'merged': same, 'reason': reason})

    # The legacy size rule's values, per file
    legacy_files = defaultdict(list)
    panels_of_legacy, legacy_of_panel = defaultdict(set), defaultdict(set)
    for batch in sorted(batches, key=lambda b: (b.batch_key, str(b.file))):
        value = legacy_gene_panel_value(batch.n_var_rows, token_dict, layout)
        panel_id = panel_of_member[
            member_of_sha[gene_list_sha256(batch.gene_ids)]]
        legacy_files[batch.batch_key].append({
            'file': batch.file, 'n_var_rows': int(batch.n_var_rows),
            'legacy_key': f'spv_gene_panel{int(batch.n_var_rows)}',
            'legacy_value': value, 'panel_id': panel_id})
        legacy_of_panel[panel_id].add(value)
        if value:
            panels_of_legacy[value].add(panel_id)
    collisions = {value: sorted(ids) for value, ids
                  in sorted(panels_of_legacy.items()) if len(ids) > 1}
    splits = {panel_id: sorted(values) for panel_id, values
              in sorted(legacy_of_panel.items()) if len(values) > 1}
    for files in legacy_files.values():
        for entry in files:
            status = []
            if entry['legacy_value'] == 0:
                status.append('padding')
            elif entry['legacy_value'] in collisions:
                status.append('collision')
            if entry['panel_id'] in splits:
                status.append('split')
            entry['status'] = '+'.join(status) or 'ok'
    legacy_audit = {
        'batches': dict(sorted(legacy_files.items())),
        'collisions': collisions,
        'padded': sorted(key for key, files in legacy_files.items()
                         if any(f['legacy_value'] == 0 for f in files)),
        'splits': splits,
    }

    token_dictionary_file_path = (
        None if token_dictionary_file_path is None
        else str(token_dictionary_file_path))
    provenance = dict(provenance or {})
    provenance = {
        'created_utc': provenance.pop(
            'created_utc', datetime.now(timezone.utc).strftime(
                '%Y-%m-%dT%H:%M:%SZ')),
        **provenance}
    provenance.setdefault('terra_version', _terra_version())
    registry = {
        'format': REGISTRY_FORMAT,
        'cohort': cohort,
        'gene_identity': dict(GENE_IDENTITY),
        'merge': {'jaccard_threshold': str(jaccard_threshold),
                  'linkage': linkage},
        'token_dictionary': {
            'file_path': token_dictionary_file_path,
            'file_sha256': (
                file_sha256(token_dictionary_file_path)
                if token_dictionary_file_path
                and os.path.isfile(token_dictionary_file_path) else None),
            'content_sha256': token_dictionary_content_sha256(token_dict),
            'vocab_size': len(token_dict),
            'n_vocabulary_genes': len(vocabulary),
        },
        'value_scheme': {
            'name': VALUE_SCHEME_NAME,
            'spv_idx_subtract': layout.subtract,
            'n_cls_tokens': layout.n_cls,
            'spv_value_min': layout.value_min,
            'spv_value_max': layout.value_max,
            'base': base,
            'n_panels': n_panels,
            'max_value': max_value,
            'min_special_value_table_rows': max_value + 1,
            'min_n_special_values': min_n_special_values(max_value),
        },
        'panels': panels,
        'merges': merges,
        'provenance': provenance,
    }
    return RegistryBuild(
        registry=registry, merges=merges, near_misses=near_misses,
        blocked=blocked, pairs=pairs, legacy_audit=legacy_audit,
        repeated_batch_keys={
            key: [str(b.file) for b in files]
            for key, files in repeated_batch_keys(batches).items()})


def write_registry(registry: dict, path: Path | str,
                   overwrite: bool = False) -> None:
    """
    Write a registry as JSON, atomically (a temporary file is renamed).

    Raises
    ----------
    FileExistsError:
        If `path` exists and `overwrite` is not set.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"'{path}' exists; pass overwrite=True to replace it.")
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(registry, f, indent=1)
        f.write('\n')
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# Reading a registry
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PanelMatch:
    """
    The panel a gene set matches (`GenePanelRegistry.match`).

    Attributes
    ----------
    panel_id, value:
        The matched panel and its value; `None` and 0 (padding) if none.
    exact:
        The gene set is a member set of the panel.
    jaccard:
        Jaccard index with the matched member set (`None` without a match).
    closest_panel_id, closest_jaccard:
        The panel of the member set with the best Jaccard index, and the
        index (also without a match).
    n_genes:
        Number of tokenizable genes of the data.
    intersection, union:
        Sizes for the closest member set.
    """
    panel_id: str | None
    value: int
    exact: bool
    jaccard: float | None
    closest_panel_id: str | None
    closest_jaccard: float | None
    n_genes: int
    intersection: int | None = None
    union: int | None = None

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def _invalid(path, message):
    return ValueError(f"Invalid gene panel registry '{path}': {message}")


class GenePanelRegistry:
    """
    A gene panel registry (`terra_gene_panel_registry_v1`) checked against
    the token dictionary it is used with.

    Use `GenePanelRegistry.load(path, token_dict)`.

    Attributes
    ----------
    data:
        The registry (as in the file).
    path, sha256:
        The file and the sha256 of its bytes (what models record).
    threshold:
        Jaccard threshold as given in the registry (a decimal string).
    base, n_panels, max_value, min_n_special_values:
        Panel values ``base .. max_value``, and the smallest
        `data.n_special_values` of a model with `nz_spc` that holds them.
    panels, panel_ids:
        The panels in value order, and their ids.
    """

    def __init__(self, data: dict, token_dict: dict,
                 path: str | None = None, sha256: str | None = None,
                 raw: bytes | None = None):
        self.data = data
        self.path = path
        self.sha256 = sha256
        # The bytes of the file (copied into run folders unchanged)
        self.raw = raw
        self._validate(token_dict)
        self.cohort = data.get('cohort')
        self.threshold = str(data['merge']['jaccard_threshold'])
        self.threshold_fraction = parse_threshold(self.threshold)
        scheme = data['value_scheme']
        self.base = int(scheme['base'])
        self.n_panels = len(data['panels'])
        self.max_value = self.base + self.n_panels - 1
        self.min_n_special_values = min_n_special_values(self.max_value)
        self.panels = data['panels']
        self.panel_ids = [panel['id'] for panel in self.panels]
        self._vocabulary = vocabulary_gene_ids(token_dict)
        self._content_sha256 = data['token_dictionary']['content_sha256']
        self._by_sha = {}
        self._member_sets = []
        for index, panel in enumerate(self.panels):
            genes = frozenset(panel['genes'])
            for member in panel['member_sets']:
                member_genes = ((genes | frozenset(member['added']))
                                - frozenset(member['removed']))
                self._by_sha[member['sha256']] = index
                self._member_sets.append(
                    (member_genes, member['sha256'], index))

    @classmethod
    def load(cls, path: Path | str, token_dict: dict) -> 'GenePanelRegistry':
        """
        Read a registry file and check it against `token_dict`.

        Raises
        ----------
        ValueError:
            Naming the failing field: format, token dictionary, value scheme,
            panel values and ids, member gene lists, batch keys.
        """
        raw = Path(path).read_bytes()
        try:
            data = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise _invalid(path, f'not a JSON file ({error}).') from error
        return cls(data, token_dict, path=str(path),
                   sha256=hashlib.sha256(raw).hexdigest(), raw=raw)

    def write_copy(self, path: Path | str) -> None:
        """
        Write the bytes of the loaded file to `path` (atomically: a temporary
        file is renamed), so the copy has the registry's sha256.
        """
        if self.raw is None:
            raise ValueError('Only a registry loaded from a file is copied.')
        path = Path(path)
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_bytes(self.raw)
        os.replace(tmp, path)

    def _validate(self, token_dict: dict) -> None:
        data, path = self.data, self.path
        if not isinstance(data, dict) or data.get('format') != REGISTRY_FORMAT:
            raise _invalid(path, f"format is not {REGISTRY_FORMAT!r}.")
        for key in ('merge', 'token_dictionary', 'value_scheme', 'panels'):
            if key not in data:
                raise _invalid(path, f"no '{key}'.")
        content_sha256 = token_dictionary_content_sha256(token_dict)
        if data['token_dictionary'].get('content_sha256') != content_sha256:
            raise _invalid(
                path, 'token_dictionary.content_sha256: the registry was '
                'built for another token dictionary.')
        layout = spv_layout(token_dict)
        scheme = data['value_scheme']
        expected = {'name': VALUE_SCHEME_NAME,
                    'spv_idx_subtract': layout.subtract,
                    'n_cls_tokens': layout.n_cls,
                    'spv_value_min': layout.value_min,
                    'spv_value_max': layout.value_max,
                    'base': layout.value_max + 1}
        for key, value in expected.items():
            if scheme.get(key) != value:
                raise _invalid(
                    path, f'value_scheme.{key} is {scheme.get(key)!r}, the '
                    f'token dictionary gives {value!r}.')
        panels = data['panels']
        values = [panel.get('value') for panel in panels]
        if values != list(range(expected['base'],
                                expected['base'] + len(panels))):
            raise _invalid(path, 'panel values are not base, base + 1, ... '
                           'in panel order.')
        if scheme.get('n_panels') != len(panels):
            raise _invalid(path, 'value_scheme.n_panels is not the number of '
                           'panels.')
        if scheme.get('max_value') != expected['base'] + len(panels) - 1:
            raise _invalid(path, 'value_scheme.max_value does not follow '
                           'from the panels.')
        ids = [panel.get('id') for panel in panels]
        if len(set(ids)) != len(ids):
            raise _invalid(path, 'panel ids are not unique.')
        owner = {}
        for panel in panels:
            genes = panel.get('genes') or []
            if (list(genes) != sorted(set(genes))
                    or gene_list_sha256(genes) != panel.get('sha256')
                    or len(genes) != panel.get('n_genes')):
                raise _invalid(path, f"panel {panel.get('id')}: genes do not "
                               'have the recorded sha256 / n_genes.')
            members = panel.get('member_sets') or []
            if not members or members[0].get('sha256') != panel['sha256']:
                raise _invalid(path, f"panel {panel['id']}: the first member "
                               'set is not the panel gene list.')
            gene_set = frozenset(genes)
            batches = set()
            for member in members:
                member_genes = sorted(
                    (gene_set | frozenset(member.get('added', [])))
                    - frozenset(member.get('removed', [])))
                if (gene_list_sha256(member_genes) != member.get('sha256')
                        or len(member_genes) != member.get('n_genes')):
                    raise _invalid(
                        path, f"panel {panel['id']}: member set "
                        f"{str(member.get('sha256'))[:12]} does not have the "
                        'recorded sha256 / n_genes.')
                for key in member.get('batches', []):
                    if key in owner:
                        raise _invalid(
                            path, f'batch {key} is in two member sets '
                            f"({owner[key]}, {panel['id']}).")
                    owner[key] = panel['id']
                    batches.add(key)
            if sorted(batches) != list(panel.get('batches', [])):
                raise _invalid(path, f"panel {panel['id']}: batches are not "
                               'the batches of its member sets.')

    def panel_value(self, panel_id: str) -> int:
        """The value of a panel."""
        return self.panels[self.panel_ids.index(panel_id)]['value']

    def match(self, gene_ids, min_jaccard=None) -> PanelMatch:
        """
        The panel of a gene set (e.g. ``adata.var['ensembl_id']``): its
        tokenizable genes equal a member set (exact), or the member set with
        the best Jaccard index reaches the threshold (ties: the lower panel
        value); otherwise value 0 with an `UnknownGenePanelWarning` naming
        the closest panel.

        Parameters
        ----------
        gene_ids:
            Ensembl ids; genes outside the vocabulary are ignored.
        min_jaccard:
            Threshold instead of the registry's.
        """
        threshold = (self.threshold_fraction if min_jaccard is None
                     else parse_threshold(min_jaccard))
        genes = tokenizable_gene_ids(gene_ids, self._vocabulary)
        n_genes = len(genes)
        if n_genes == 0:
            warnings.warn(UnknownGenePanelWarning(
                'The data has no gene of the vocabulary, so it has no gene '
                "panel; its gene_panel value is 0 (padding), and a model "
                "trained with a gene panel registry pads all its metatokens "
                "when it keeps them (keep_special_tokens=True)."),
                stacklevel=2)
            return PanelMatch(None, 0, False, None, None, None, 0)
        index = self._by_sha.get(gene_list_sha256(genes))
        if index is not None:
            panel = self.panels[index]
            return PanelMatch(panel['id'], panel['value'], True, 1.0,
                              panel['id'], 1.0, n_genes, n_genes, n_genes)
        gene_set = frozenset(genes)
        best = None
        for member_genes, _, index in self._member_sets:
            intersection = len(gene_set & member_genes)
            union = n_genes + len(member_genes) - intersection
            rank = (Fraction(intersection, union),
                    -self.panels[index]['value'])
            if best is None or rank > best[0]:
                best = (rank, index, intersection, union)
        (jaccard, _), index, intersection, union = best
        panel = self.panels[index]
        if reaches(intersection, union, threshold):
            logger.info(
                f"Gene panel: {n_genes} vocabulary genes match panel "
                f"{panel['id']} (value {panel['value']}) with Jaccard "
                f"{float(jaccard):.4f} ({intersection} / {union}).")
            return PanelMatch(panel['id'], panel['value'], False,
                              float(jaccard), panel['id'], float(jaccard),
                              n_genes, intersection, union)
        warnings.warn(UnknownGenePanelWarning(
            f"The gene panel of this data ({n_genes} vocabulary genes) is not "
            f"in the gene panel registry '{self.path}': the closest panel is "
            f"{panel['id']} ({panel['n_genes']} genes, Jaccard "
            f"{float(jaccard):.3f} < {float(threshold):g}). Its gene_panel "
            "value is 0 (padding), and a model trained with a gene panel "
            "registry pads all its metatokens when it keeps them "
            "(keep_special_tokens=True), also when the data's batch has a "
            "panel in the registry."), stacklevel=2)
        return PanelMatch(None, 0, False, None, panel['id'], float(jaccard),
                          n_genes, intersection, union)

    def lookup(self, token_dict: dict, on_unknown: str = 'raise',
               trained_panel_ids=None, labels_read_by=()) -> GenePanelLookup:
        """
        The load-time lookup (`GenePanelLookup`) of the cell datasets: panel
        value per batch value (``id of spv_<batch key> - spv_idx_subtract``).

        Parameters
        ----------
        token_dict:
            The token dictionary of the data (that of the registry).
        on_unknown:
            'raise' (training) or 'pad' (inference): rows of batches without
            a panel.
        trained_panel_ids:
            Ids of the panels the model was trained on (`None`: all).
        labels_read_by:
            Correction mechanisms that read `gene_panel_value` as a label.
        """
        if token_dictionary_content_sha256(token_dict) != self._content_sha256:
            raise ValueError(
                f"The gene panel registry '{self.path}' was built for another "
                "token dictionary.")
        layout = spv_layout(token_dict)
        entries = {}
        for panel in self.panels:
            for key in panel['batches']:
                token_id = token_dict.get(f'spv_{key}')
                if token_id is None:
                    logger.debug(f"Gene panel registry: no token spv_{key}.")
                    continue
                batch_value = int(token_id) - layout.subtract
                if (batch_value in entries
                        and entries[batch_value][0] != panel['value']):
                    raise ValueError(
                        f'The batch tokens spv_{key} and '
                        f'spv_{entries[batch_value][1]} share the id '
                        f'{token_id} but are in different gene panels.')
                entries[batch_value] = (panel['value'], key)
        lut = np.full(max(entries) + 1 if entries else 0, -1, dtype=np.int64)
        for batch_value, (value, _) in entries.items():
            lut[batch_value] = value
        trained = None
        if trained_panel_ids is not None:
            trained_panel_ids = set(trained_panel_ids)
            unknown = sorted(trained_panel_ids - set(self.panel_ids))
            if unknown:
                raise ValueError(
                    f"The training panels {unknown} are not panels of the "
                    f"gene panel registry '{self.path}'.")
            trained = [panel_id in trained_panel_ids
                       for panel_id in self.panel_ids]
        spv_names = {int(token_id) - layout.subtract: str(key)[len('spv_'):]
                     for key, token_id in token_dict.items()
                     if str(key).startswith('spv_')}
        return GenePanelLookup(
            lut, base=self.base, n_panels=self.n_panels,
            panel_ids=self.panel_ids, trained=trained, on_unknown=on_unknown,
            labels_read_by=labels_read_by, registry_sha256=self.sha256,
            batch_keys={batch_value: key
                        for batch_value, (_, key) in entries.items()},
            spv_names=spv_names)


# --------------------------------------------------------------------------
# Model configs
# --------------------------------------------------------------------------

def gene_panel_label_readers(config: dict) -> list[tuple[str, int, int]]:
    """
    ``(mechanism, n_classes, offset)`` of every key `gene_panel_value` of an
    enabled special-token correction mechanism of a model config (keys
    resolved as in ``train()``: the mechanism's own, else the shared ones of
    ``special_token_correction`` / ``batch_correction``).
    """
    from terra.models.batch_labels import resolve_label_spec
    correction = (config.get('special_token_correction')
                  or config.get('batch_correction') or {})
    if not isinstance(correction, dict):
        return []
    shared = resolve_label_spec(correction)
    if not shared['keys'] and correction.get('batch_label_key') is not None:
        shared = {'keys': [correction['batch_label_key']],
                  'n_classes': [int(correction.get('n_batches') or 0)],
                  'offsets': [int(correction.get('batch_label_offset', 0))]}
    readers = []
    for name in CORRECTION_MECHANISMS:
        block = correction.get(name)
        if name == 'special_token_moe' and block is None:
            block = correction.get('protocol_moe')
        if not (isinstance(block, dict) and block.get('enabled', False)):
            continue
        spec = resolve_label_spec(block, shared=shared)
        for key, n_classes, offset in zip(spec['keys'], spec['n_classes'],
                                          spec['offsets']):
            if key == 'gene_panel_value':
                readers.append((name, int(n_classes), int(offset)))
    return readers


def gene_panel_used(config: dict) -> bool:
    """
    Whether a model reads the gene panel: 'gene_panel' is one of its
    metatokens, or a correction mechanism reads `gene_panel_value`.
    """
    special_tokens = (config.get('meta') or {}).get('special_tokens') or []
    return 'gene_panel' in special_tokens or bool(
        gene_panel_label_readers(config))


def legacy_gene_panel_warning(subject: str, remedy: str) -> None:
    """Issue a `LegacyGenePanelWarning`."""
    warnings.warn(LegacyGenePanelWarning(
        f'{subject} without a gene panel registry, so its values follow '
        f'{LEGACY_RULE} (round-4 A-1). {remedy}'), stacklevel=3)


def resolve_model_registry(model_config: dict,
                           model_folder_path: Path | str | None,
                           token_dict: dict) -> GenePanelRegistry | None:
    """
    The gene panel registry a model was trained with: the copy in its model
    (or run) folder, else the path its config records, which must have the
    recorded sha256. `None` for a model whose config records no registry
    (`data.gene_panel_registry_sha256`), with a warning if the folder holds
    a registry file anyway (e.g. left from an earlier upload).

    Raises
    ----------
    ValueError:
        If the config records a registry that neither the folder nor the
        recorded path has, or a file with another sha256.
    """
    data = model_config.get('data') or {}
    recorded = data.get('gene_panel_registry_sha256')
    bundled = (Path(model_folder_path) / REGISTRY_FILE_NAME
               if model_folder_path is not None else None)
    if not recorded:
        if bundled is not None and bundled.is_file():
            warnings.warn(
                f"The model folder '{model_folder_path}' has a "
                f"{REGISTRY_FILE_NAME}, but the model config records no gene "
                "panel registry (data.gene_panel_registry_sha256): the file "
                "is ignored.", UserWarning, stacklevel=2)
        return None
    configured = data.get('gene_panel_registry_path')
    for path in (bundled, configured):
        if path is None or not Path(path).is_file():
            continue
        registry = GenePanelRegistry.load(path, token_dict)
        if registry.sha256 != recorded:
            raise ValueError(
                f"The gene panel registry '{path}' has sha256 "
                f"{registry.sha256[:12]}, but the model was trained with "
                f"{recorded[:12]}. Use the training run's "
                f"{REGISTRY_FILE_NAME}.")
        return registry
    raise ValueError(
        f"The model was trained with gene panel registry {recorded[:12]} "
        f"(data.gene_panel_registry_path '{configured}'), but neither the "
        "model folder nor that path has it. Copy the training run's "
        f"{REGISTRY_FILE_NAME} into the model folder.")


def model_lookup(model_config: dict,
                 model_folder_path: Path | str | None,
                 token_dict: dict,
                 pad_special_tokens: bool = False,
                 ) -> GenePanelLookup | None:
    """
    The gene panel lookup of a trained model at inference (`None` unless the
    model reads the gene panel and recorded a registry).

    Rows of batches without a panel, and rows whose panel is not among the
    model's training panels (`data.gene_panel_training_panel_ids`), get 0
    (padding), and the cell datasets pad all metatokens of these rows, with a
    warning. A model that reads the gene panel without a registry gets a
    `LegacyGenePanelWarning`.

    Parameters
    ----------
    model_config:
        The model config (`model_config.yaml` of a model folder, or
        `params.yaml` of a run folder).
    model_folder_path:
        The model (or run) folder, which holds the registry's copy.
    token_dict:
        The model's token dictionary.
    pad_special_tokens:
        Whether the metatokens are padded at this inference: the gene panel
        is then read only by correction mechanisms that read
        `gene_panel_value`, and without them no lookup is needed (`None`).

    Raises
    ----------
    ValueError:
        For a rank model, and as `resolve_model_registry`.
    """
    if not gene_panel_used(model_config):
        return None
    if pad_special_tokens and not gene_panel_label_readers(model_config):
        return None
    registry = resolve_model_registry(model_config, model_folder_path,
                                      token_dict)
    if registry is None:
        legacy_gene_panel_warning(
            'The model reads the gene_panel metatoken',
            'Its training config recorded no data.gene_panel_registry_path.')
        return None
    if model_config['meta'].get('gt_type') == 'rank':
        raise ValueError(RANK_REGISTRY_MESSAGE)
    trained = model_config['data'].get('gene_panel_training_panel_ids')
    if trained is None:
        warnings.warn(
            'The model config records a gene panel registry but not the '
            'panels of its training rows (data.gene_panel_training_panel_ids), '
            'so every panel of the registry counts as trained.',
            UserWarning, stacklevel=2)
    lookup = registry.lookup(
        token_dict, on_unknown='pad', trained_panel_ids=trained,
        labels_read_by=[name for name, _, _ in
                        gene_panel_label_readers(model_config)])
    # Named in the warning about rows whose metatokens are all padded
    lookup.special_token_pad_ratio = float(
        (model_config.get('mask') or {}).get('special_token_pad_ratio')
        or 0.0)
    return lookup


def gene_panel_record(match: PanelMatch,
                      registry: GenePanelRegistry,
                      model_config: dict,
                      token_dict: dict,
                      batch_value: int = 0,
                      ) -> dict:
    """
    Record of the gene panel of data embedded with their metatokens (e.g.
    ``adata.uns['terra_gene_panel']`` of
    ``harmonize_tokenize_embed_pipeline``): the registry, the panel the
    data's genes matched when they were tokenized, and the value the model
    was fed (0: no panel the model was trained on, so all metatokens were
    padded).

    Parameters
    ----------
    match:
        The tokenizer's match (`CellBaseTokenizer.last_gene_panel_match`).
    registry:
        The model's registry.
    model_config:
        The model config (for `data.gene_panel_training_panel_ids`).
    token_dict:
        The model's token dictionary.
    batch_value:
        The stored batch value of the data (0 without a batch metatoken).

    Returns
    ----------
    record:
        'registry_sha256', 'panel_id' ('' without a match), 'value' (stored
        at tokenization), 'exact', 'jaccard' (NaN without a match),
        'closest_panel_id', 'closest_jaccard', 'n_genes',
        'seen_in_training' (the matched panel is one of the model's training
        panels), 'value_fed' and 'metatokens_padded'. Only strings, numbers
        and booleans, so that the AnnData can be written to h5ad.
    """
    trained = (model_config.get('data') or {}).get(
        'gene_panel_training_panel_ids')
    # The data were tokenized with the registry: a value 0 (no matching
    # panel) is fed as 0, whatever panel the data's batch has
    lookup = registry.lookup(token_dict, on_unknown='pad',
                             trained_panel_ids=trained).with_stored(
                                 'registry')
    fed = lookup.final_value(int(match.value), int(batch_value))
    return {
        'registry_sha256': str(registry.sha256),
        'panel_id': match.panel_id or '',
        'value': int(match.value),
        'exact': bool(match.exact),
        'jaccard': (float('nan') if match.jaccard is None
                    else float(match.jaccard)),
        'closest_panel_id': match.closest_panel_id or '',
        'closest_jaccard': (float('nan') if match.closest_jaccard is None
                            else float(match.closest_jaccard)),
        'n_genes': int(match.n_genes),
        'seen_in_training': bool(
            match.panel_id is not None
            and (trained is None or match.panel_id in trained)),
        'value_fed': int(fed),
        'metatokens_padded': bool(fed == 0),
    }
