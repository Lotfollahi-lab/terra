"""
Shared fixture of the gene panel registry tests (``panel_corpus``): a token
dictionary in the layout of the corpus dictionary, silver files of batches
whose gene sets exercise the panel grouping and the legacy size rule, the
registry built from them, and cell-graph tokenizations of the files with the
corpus settings, without (legacy, two parts concatenated and saved in three
shards, as the corpus) and with the registry.

| batch(es)        | gene set                          | size | purpose |
|------------------|-----------------------------------|------|---------|
| 7_b0, 7_b1       | A = g0..g99                       | 100  | one panel in two batches |
| 8_b0             | B = g200..g299                    | 100  | equal size as A (legacy collision) |
| 9_b0             | A+ = A + g950                     | 101  | J(A, A+) = 100/101: merged into A; size 101 not in the dictionary (legacy 0) |
| 10_b0            | C = g100..g198                    | 99   | |
| 11_b0            | C' = g100..g197 + g199            | 99   | J(C, C') = 98/100: separate panels (near miss) |
| 12_b0, 12_b1     | E1 = g500..g598, E2 = g500..g599  | 99, 100 | J = 99/100 = 0.99: merged (inclusive) |
| 13_b0..13_b2     | X = g600..g699, Y = X + g900, Z = Y + g901 | 100..102 | chain: {Y, Z} merged, X blocked by J(X, Z) = 100/102 |
| 14_b0, 14_b1     | D = g300..g349 (14_b1 + 5 rows outside the vocabulary) | 50, 55 rows | one panel, two legacy values |

Expected panels at 0.99 (complete linkage): {A, A+}, {B}, {C}, {C'}, {E1, E2},
{Y, Z}, {X}, {D}.
"""

import pickle
import shutil

import numpy as np
import pytest

N_VOCAB_GENES = 1000
N_CLS = 100
SEQ = 4
N_NEIGHS = 2
MODEL_INPUT_SIZE = SEQ * (N_NEIGHS + 1)


def gene(i: int) -> str:
    return f'ENSG{i:011d}'


A = list(range(0, 100))
B = list(range(200, 300))
C = list(range(100, 199))
C_PRIME = list(range(100, 198)) + [199]
E1 = list(range(500, 599))
E2 = list(range(500, 600))
X = list(range(600, 700))
Y = X + [900]
Z = Y + [901]
D = list(range(300, 350))
# Ensembl-like ids outside the vocabulary
OUTSIDE = [f'ENSG9{i:010d}' for i in range(5)]

# batch key -> (part, dataset id, batch, gene ids, ids outside the vocabulary)
PANEL_FILES = {
    '7_b0': (1, '7', 'b0', A, []),
    '7_b1': (1, '7', 'b1', A, []),
    '8_b0': (1, '8', 'b0', B, []),
    '9_b0': (1, '9', 'b0', A + [950], []),
    '10_b0': (1, '10', 'b0', C, []),
    '11_b0': (2, '11', 'b0', C_PRIME, []),
    '12_b0': (2, '12', 'b0', E1, []),
    '12_b1': (2, '12', 'b1', E2, []),
    '13_b0': (2, '13', 'b0', X, []),
    '13_b1': (2, '13', 'b1', Y, []),
    '13_b2': (2, '13', 'b2', Z, []),
    '14_b0': (2, '14', 'b0', D, []),
    '14_b1': (2, '14', 'b1', D, OUTSIDE),
}
# Expected panels (batch keys) at 0.99 with complete linkage
EXPECTED_PANELS = [
    {'7_b0', '7_b1', '9_b0'}, {'8_b0'}, {'10_b0'}, {'11_b0'},
    {'12_b0', '12_b1'}, {'13_b1', '13_b2'}, {'13_b0'}, {'14_b0', '14_b1'}]
# Held out in the F-9 tests: the only batch of panel B, and one of panel A
HELDOUT = ('8_b0', '7_b1')
# Settings of the corpus tokenization (compact and padded storage)
CORPUS_SETTINGS = dict(
    rank_cell_norm_method=None, rank_gene_norm_method=None,
    rank_count_norm_method=None, count_cell_norm_method=None,
    count_gene_norm_method=None, count_count_norm_method='shifted_log',
    stable_rank_ties=True, rank_tie_break_norm_factor='tie_break_mean',
    pad_empty_neighbors=True, eliminate_stored_zeros=True,
    model_input_size=MODEL_INPUT_SIZE, n_neighs=N_NEIGHS,
    include_special_tokens=True, special_tokens=None)


def panel_token_dict(repeated_batch_key: bool = False) -> dict:
    """
    Token dictionary in the layout of build_token_dictionary.py: <pad>,
    <mask>, 100 CLS tokens, 5 spt_ tokens, the genes, the spv_ blocks
    (species, tissue, assay, gene_panel<N> of the file sizes except 101, one
    batch key per file), then 1000 dummy_ tokens. With `repeated_batch_key`,
    the batch block has a key twice, as build_token_dictionary.py writes a
    repeated batch key (the key keeps the id of its last file, and the dummy_
    block starts at len(token_dict)).
    """
    token_dict = {'<pad>': 0, '<mask>': 1}
    for i in range(N_CLS):
        token_dict[f'<cls_{i}>'] = len(token_dict)
    for key in ('spt_species', 'spt_tissue', 'spt_assay', 'spt_gene_panel',
                'spt_batch'):
        token_dict[key] = len(token_dict)
    for i in range(N_VOCAB_GENES):
        token_dict[gene(i)] = len(token_dict)
    for key in ('spv_homo_sapiens', 'spv_skin', 'spv_xenium'):
        token_dict[key] = len(token_dict)
    sizes = sorted({len(genes) + len(outside) for (_, _, _, genes, outside)
                    in PANEL_FILES.values()} - {101})
    for size in sizes:
        token_dict[f'spv_gene_panel{size}'] = len(token_dict)
    batch_keys = list(PANEL_FILES)
    if repeated_batch_key:
        batch_keys = batch_keys[:3] + [batch_keys[0]] + batch_keys[3:]
    current = len(token_dict)
    for position, key in enumerate(batch_keys):
        token_dict[f'spv_{key}'] = current + position
    for i in range(1000):
        token_dict[f'dummy_{i}'] = len(token_dict)
    return token_dict


def panel_batch_genes(exclude=()):
    """`BatchGenes` of the files (as the registry builder reads them)."""
    from terra.tokenizers.gene_panels import (BatchGenes, tokenizable_gene_ids,
                                              vocabulary_gene_ids)
    vocabulary = vocabulary_gene_ids(panel_token_dict())
    out = []
    for key, (_, dataset_id, _, genes, outside) in PANEL_FILES.items():
        if key in exclude:
            continue
        ids = [gene(i) for i in genes] + outside
        out.append(BatchGenes(
            batch_key=key, gene_ids=tokenizable_gene_ids(ids, vocabulary),
            n_var_rows=len(ids), n_cells=n_cells_of(key),
            dataset=f'ds{dataset_id}', file=f'{key}.h5ad', assay='xenium',
            tissue='skin'))
    return out


def n_cells_of(batch_key: str) -> int:
    return 24 + 3 * (list(PANEL_FILES).index(batch_key) % 5)


def panel_adata(batch_key: str, genes=None, outside=None, seed=None):
    """AnnData of a file (raw counts; every cell expresses a gene)."""
    import anndata as ad
    import scipy.sparse as sp
    _, dataset_id, batch, file_genes, file_outside = PANEL_FILES[batch_key]
    ids = ([gene(i) for i in (file_genes if genes is None else genes)]
           + (file_outside if outside is None else outside))
    index = list(PANEL_FILES).index(batch_key)
    rng = np.random.default_rng(index if seed is None else seed)
    n_cells = n_cells_of(batch_key)
    counts = rng.poisson(0.3, (n_cells, len(ids)))
    counts[np.arange(n_cells), rng.integers(0, len(ids), n_cells)] += 1
    adata = ad.AnnData(X=sp.csr_matrix(counts.astype(np.float32)))
    adata.var['ensembl_id'] = ids
    adata.var_names = [f'gene{i}' for i in range(len(ids))]
    adata.obs['cell_id'] = [f'{batch_key}_{c}' for c in range(n_cells)]
    adata.obs_names = adata.obs['cell_id'].tolist()
    adata.obsm['spatial'] = rng.uniform(0, 100, (n_cells, 2))
    adata.uns.update(dataset_id=dataset_id, batch=batch, assay='xenium',
                     species='homo_sapiens', tissue='skin')
    return adata


class PanelCorpus:
    """Lazily built artifacts of the gene panel fixture."""

    files = PANEL_FILES
    expected_panels = EXPECTED_PANELS
    heldout = HELDOUT
    settings = CORPUS_SETTINGS
    seq = SEQ
    n_neighs = N_NEIGHS
    model_input_size = MODEL_INPUT_SIZE

    def __init__(self, root):
        self.root = root
        self.token_dict = panel_token_dict()
        self.token_dictionary_path = root / 'token_dictionary.pkl'
        with open(self.token_dictionary_path, 'wb') as f:
            pickle.dump(self.token_dict, f)
        import pandas as pd
        rng = np.random.default_rng(0)
        pd.DataFrame({'gene_id': [gene(i) for i in range(N_VOCAB_GENES)],
                      'tie_break_mean': rng.uniform(0.1, 2, N_VOCAB_GENES)}
                     ).to_csv(root / 'norm_factors.csv', index=False)
        self.norm_factor_path = root / 'norm_factors.csv'
        self.silver = root / 'silver'
        for key, (part, dataset_id, _, _, _) in PANEL_FILES.items():
            folder = self.silver / f'part{part}' / dataset_id
            folder.mkdir(parents=True, exist_ok=True)
            panel_adata(key).write_h5ad(folder / f'{key}.h5ad')
        self._registries = {}
        self._corpora = {}

    @staticmethod
    def adata(batch_key, **kwargs):
        return panel_adata(batch_key, **kwargs)

    @staticmethod
    def make_token_dict(repeated_batch_key=False):
        return panel_token_dict(repeated_batch_key)

    @staticmethod
    def batch_genes(exclude=()):
        return panel_batch_genes(exclude)

    def batch_value(self, batch_key: str) -> int:
        from terra.datasets.special_values import spv_layout
        return (self.token_dict[f'spv_{batch_key}']
                - spv_layout(self.token_dict).subtract)

    def tokenizer_kwargs(self, **kwargs):
        return {**CORPUS_SETTINGS,
                'norm_factor_file_path': str(self.norm_factor_path),
                'token_dictionary_file_path': self.token_dictionary_path,
                **kwargs}

    def build(self, exclude=(), **kwargs):
        """`build_registry` on the files (without the batches `exclude`)."""
        from terra.tokenizers.gene_panels import build_registry
        return build_registry(
            panel_batch_genes(exclude), self.token_dict, cohort='panels',
            token_dictionary_file_path=self.token_dictionary_path,
            provenance={'created_utc': '2026-11-30T00:00:00Z'}, **kwargs)

    def registry_path(self, exclude=(), **kwargs):
        """The registry file (cached per arguments)."""
        from terra.tokenizers.gene_panels import write_registry
        key = (tuple(sorted(exclude)), tuple(sorted(kwargs.items())))
        if key not in self._registries:
            path = self.root / f'registry_{len(self._registries)}.json'
            write_registry(self.build(exclude, **kwargs).registry, path)
            self._registries[key] = path
        return self._registries[key]

    def registry(self, exclude=(), **kwargs):
        from terra.tokenizers.gene_panels import GenePanelRegistry
        return GenePanelRegistry.load(self.registry_path(exclude, **kwargs),
                                      self.token_dict)

    def _tokenize(self, input_folder, name, **kwargs):
        from datasets import load_from_disk
        from terra.tokenizers import CellGraphTokenizer
        tokenizer = CellGraphTokenizer(**self.tokenizer_kwargs(**kwargs))
        tokenizer.tokenize_data(input_folder, self.root, name,
                                use_generator=False,
                                cache_directory_path=str(self.root / 'cache'
                                                         / name))
        return self.root / f'{name}.dataset'

    def legacy_corpus(self, fmt: str):
        """
        Path of the corpus tokenized without a registry: the two parts
        tokenized separately, concatenated and saved in 3 shards, with the
        record of a part.
        """
        key = ('legacy', fmt)
        if key not in self._corpora:
            import datasets
            from terra.tokenizers.params import TOKENIZER_PARAMS_FILE
            parts = [self._tokenize(self.silver / f'part{part}',
                                    f'legacy_{fmt}_part{part}',
                                    storage_format=fmt)
                     for part in (1, 2)]
            path = self.root / f'legacy_{fmt}.dataset'
            datasets.concatenate_datasets(
                [datasets.load_from_disk(str(p)) for p in parts]
            ).save_to_disk(str(path), num_shards=3)
            shutil.copy(parts[0] / TOKENIZER_PARAMS_FILE,
                        path / TOKENIZER_PARAMS_FILE)
            self._corpora[key] = path
        return self._corpora[key]

    def registry_corpus(self, fmt: str):
        """Path of the files tokenized with the registry (same row order)."""
        key = ('registry', fmt)
        if key not in self._corpora:
            self._corpora[key] = self._tokenize(
                self.silver, f'registry_{fmt}', storage_format=fmt,
                gene_panel_registry_path=self.registry_path())
        return self._corpora[key]


@pytest.fixture(scope='session')
def panel_corpus(tmp_path_factory):
    """The gene panel fixture (see the module docstring)."""
    return PanelCorpus(tmp_path_factory.mktemp('panel_corpus'))
