# User Guide

## Overview

TERRA is a self-supervised foundation model for spatial transcriptomics based on a
**Joint-Embedding Predictive Architecture (JEPA)**. A context-aware tokenization
serializes each cell together with its spatial neighbors into a sequence of **gene
tokens** — cells ordered by distance from the index cell, genes ranked by abundance
within each cell — which preserves gene identity and works across heterogeneous
gene panels. During pretraining some of these tokens are masked, and the model
predicts their *latent representations* rather than reconstructing raw counts,
inferring the masked molecular and spatial context of neighboring cells. Averaging
the resulting gene-token embeddings then yields representations at three scales:
genes, cells, and neighborhoods.

TERRA is pretrained on **HST-Corpus-112M**, a corpus of more than 100 million
cells at single-cell resolution spanning human spatial-transcriptomics datasets.
The pretrained embeddings
transfer to a range of downstream tasks without task-specific retraining.

## The inference pipeline

The user-facing API is exposed at the top level of `terra` (its implementation
lives in `terra.inference`). The typical workflow has three stages, exposed both
as a single convenience function and as individual steps:

1. **Harmonize** — map gene names to Ensembl IDs and apply quality control so the
   input matches the gene vocabulary the model was trained on
   (`harmonize_adata`).
2. **Tokenize** — build the per-cell neighborhood token sequences against a
   trained model's tokenizer (`tokenize_adata`).
3. **Embed** — run the model to retrieve cell- and neighborhood-level embeddings
   (`embed_dataset`).

The convenience wrapper `harmonize_tokenize_embed_pipeline` runs all three:

```python
from terra import download_pretrained, harmonize_tokenize_embed_pipeline

model_dir = download_pretrained("Lotfollahi-lab/TERRA-96M")

adata = harmonize_tokenize_embed_pipeline(
    adata=adata,                       # raw counts in adata.X
    sample_key="sample",
    batch_key="batch",
    model_folder_path=model_dir,
    cache_directory_path="./terra_cache",
    min_genes_per_cell=1,              # remove cells without any expressed gene
)
```

The resulting cell- and neighborhood-level embeddings are stored in
`adata.obsm`. See the {doc}`tutorials` for the step-by-step version and downstream
analyses, and the {doc}`api` for the full reference.

### Running the steps individually

The wrapper is equivalent to calling the three steps yourself, which is useful
when you want to inspect or cache an intermediate result — the harmonized
`AnnData` or the tokenized `dataset`. The gene-reference files the harmonizer
needs live inside the downloaded bundle:

```python
import os

from terra import (download_pretrained, harmonize_adata, tokenize_adata,
                   embed_dataset)

model_dir = download_pretrained("Lotfollahi-lab/TERRA-96M")

# 1. Harmonize: map gene symbols -> Ensembl IDs and apply QC, using the bundle's
#    gene-reference files, as the pipeline call above does: cells without any
#    expressed gene are removed (their embeddings would be empty; the
#    pipeline's default min_genes_per_cell=0 keeps them, which reproduces
#    earlier results), all genes are kept.
adata = harmonize_adata(
    adata,                              # raw counts in adata.X
    gene_mapping_dict_file_path=os.path.join(model_dir, "ensembl_dictionary.pkl"),
    gene_occurrence_count_file_path=os.path.join(model_dir, "gene_count_dictionary.pkl"),
    min_genes_per_cell=1,
    min_cells_per_gene=0,
)

# 2. Tokenize: build the per-cell neighborhood token sequences.
dataset = tokenize_adata(
    adata=adata,
    model_folder_path=model_dir,
    cache_directory_path="./terra_cache",
)

# 3. Embed: cell- and neighborhood-level embeddings.
embeddings = embed_dataset(dataset=dataset, model_folder_path=model_dir)
for key, values in embeddings.items():   # cell_emb, neighborhood_emb, spatial_cell_emb
    adata.obsm[key] = values
```

The tokenized `dataset` is also what the downstream functions
(`get_average_gene_embed`, `get_spatial_score`, `perturb_dataset`, …) consume, so
you can persist it with `dataset.save_to_disk(...)` and reload it later. For
multi-sample data, tokenize each sample separately and concatenate the resulting
datasets — this is exactly what the pipeline's `sample_key` does, and it keeps
spatial neighborhoods from crossing sample boundaries; harmonizing and tokenizing
the whole object at once treats it as a single sample.

:::{note}
TERRA reports progress through the standard `logging` module rather than
printing to stdout. To see progress messages (for example in a notebook), enable
logging once:

```python
import logging
logging.basicConfig(level="INFO")
```

The command-line entry points (`terra-hub`, `terra.training`, `terra.inference`)
configure this for you automatically.
:::

## Pretrained models

Pretrained TERRA models are distributed on the
[Hugging Face Hub](https://huggingface.co/Lotfollahi-lab). Each model is a
self-contained *bundle* — the checkpoint, model config, token dictionary, and the
gene-reference files needed to reproduce the model's training-time harmonization
(`ensembl_dictionary.pkl`, `gene_count_dictionary.pkl`).

| Model | Training data |
| --- | --- |
| `TERRA-96M` | A 96M-cell subset of HST-Corpus-112M; the remaining cells are held out for benchmarking and downstream analyses. |
| `TERRA-112M` | The full HST-Corpus-112M. |

Download a bundle with `download_pretrained`; the returned folder is what you pass
as `model_folder_path`:

```python
from terra import download_pretrained

model_dir = download_pretrained("Lotfollahi-lab/TERRA-96M")          # latest
model_dir = download_pretrained("Lotfollahi-lab/TERRA-96M", revision="v1.0")  # pin a tag/commit
```

Because the gene-reference files are part of the bundle, harmonization at
inference time reproduces the tokenization the model was trained with — no
external file paths are required. Bundles uploaded before June 2026 (such as
the current `v1.0` revisions) name the gene mapping `ensembl_dic.pkl`, which
TERRA also reads, and have no `gene_count_dictionary.pkl`: with them the
pipeline warns and skips the pretraining-occurrence filter unless you pass
`gene_occurrence_count_file_path`. Their weights, config and token dictionary
are the same as on `main`.

### GPU and CPU results

On a GPU, TERRA runs the model under bf16 autocast, as in training; on a CPU
it computes in float32. Embeddings therefore differ slightly between the two.
For models with coordinate position encodings, such as TERRA-96M, the
difference is larger (a few percent for neighborhood embeddings in our
tests), because on a GPU the phases of the encoding are computed in bf16, as
they were during training. Use a GPU to reproduce published TERRA-96M
embeddings. Models trained with `meta.fp32_position_encoding: true` compute
these phases in float32 on every device.

Inference computes the cell-only context on the special tokens and the index
cell alone, which makes embedding 1.5-1.7x faster. On a GPU the embeddings are
bit-identical to those of the full-length computation used before; on a CPU
they can differ by rounding (up to about 2e-7). To reproduce the previous
computation exactly, set
`terra.models.gene_transformers.GeneTransformerBaseEncoder.layer_emb_shortcuts
= False` before embedding.

### Gene panel metatoken

Models can read metatokens (`meta.special_tokens`) such as the assay or the
gene panel of the data. Without a *gene panel registry*, the gene panel
metatoken is keyed by the number of genes of a dataset: different panels of
the same size share a value, and sizes missing from the token dictionary are
padded. A registry (`terra.tokenizers.gene_panels`, a JSON file built from the
corpus with terra-reproducibility's `build_gene_panel_registry.py`) keys it by
the panel itself: datasets with the same tokenizable genes are one panel, and
panels whose gene sets overlap almost completely (Jaccard index of at least
0.99) are merged.

- Training opts in with `data.gene_panel_registry_path`. The run folder gets a
  copy (`gene_panel_registry.json`), and `params.yaml` records its sha256 and
  the panels of the training data. A corpus tokenized without the registry is
  read with the registry's values, without re-tokenizing it. A model with
  `data.nz_spc` needs `data.n_special_values` of at least the registry's
  `value_scheme.min_n_special_values`; training checks every metatoken value
  against the model's table before it starts.
- At inference (`keep_special_tokens=True`), the registry comes from the model
  folder. New data get the panel their genes match (in
  `harmonize_tokenize_embed_pipeline`, the genes before harmonization filters
  them; the match is recorded in `adata.uns['terra_gene_panel']`). Cells whose
  panel is unknown (also when their batch has a panel in the registry), or one
  the model was not trained on, get all their metatokens padded, with a
  warning: this is how training presents padded metatokens
  (`mask.special_token_pad_ratio` > 0), whereas an unknown panel next to kept
  metatokens never occurs in training; for a model trained with ratio 0 these
  cells are out of its training distribution, as with padded metatokens. A
  dataset tokenized with a registry records it (in its dataset info, which
  `save_to_disk` keeps), and a model trained with another registry refuses
  it.
- Models trained without a registry, such as TERRA-96M and TERRA-112M, are run
  as before.

### Training genes

A gene that never occurs in the training data has an untrained token
embedding. `train()` therefore writes the run's *training-gene list*
(`training_genes.json`): the vocabulary genes with a count above 0 in at least
one training cell, taken from column `n_nonzero_cells` of the train-only norm
factors (`data.norm_factor_file_path`, written with a `.json` record by
terra-reproducibility's `compute_cohort_norm_factors.py`), or the list in
`data.training_genes_file_path`. `params.yaml` records it under
`data.training_genes`; when no list can be derived (e.g. norm factors without
a record, or norm factors that do not leave out exactly the run's held-out
batches), training continues with a warning and the record says why. Lists
are written for runs started from scratch: a run that resumes or starts from
a checkpoint keeps the list of its folder, and a run folder without one (e.g.
of a run started before training-gene lists) gets none (status
`not_written`), so its evaluations do not change from one epoch to the next;
terra-reproducibility's `make_training_gene_list.py` adds a list to such a
folder when asked.

At inference the list comes from the model folder (`training_genes='auto'`,
the default of `tokenize_adata`, `embed_dataset`, the gene embedding
functions, `infer` and `harmonize_tokenize_embed_pipeline`). Genes outside it
are left out, with a warning such as "20 of 5,001 genes in this dataset were
not present in the model's training data and are excluded":

- new data: at tokenization, after normalization, as genes outside the
  vocabulary, so the ranking and the genes of each segment come from the
  training genes;
- tokenized data (e.g. held-out corpus batches): each stored segment loses the
  genes and is refilled from its stored genes. For the corpus settings this
  equals tokenizing with the training genes only, except where a stored
  segment was full and kept fewer genes than the model reads (counted in the
  record as short segments). On a precomputed evaluation split
  (`data.precomputed_test_split`), the split selects the rows and the list
  leaves genes out of them; the split's lengths list
  (`data.precomputed_test_n_nonzero_tokens`) holds the lengths of the stored
  rows and serves evaluations with and without a list.

`adata.uns['terra_training_genes']` records the list and the left-out genes;
the pipeline also writes them next to the harmonized data and into the saved
dataset folder, and `embed_dataset(..., return_training_genes_report=True)`
returns the record (the gene embedding functions only warn). The record and
the warning also count the cells that keep no gene (their cell embeddings are
empty). Models without a list, such as TERRA-96M and TERRA-112M, are run with
all genes unless a list file is passed (`training_genes=<path>`: a
`training_genes.json` or a text file with one Ensembl ID per line; a list
without a gene of the model, or one that leaves out every gene of the data,
is refused); `training_genes=None` turns a model's list off.

### Gene-panel subsampling in pretraining

Pretraining can show the model the same cells with different gene panels.
With `data.panel_subsample: true`, each training row (a cell and its
neighbours) is read, with probability `panel_subsample_prob`, with a random
subset of its genes, so that the model does not rely on the exact gene sets
of the training sections and smaller panels of familiar tissues are in its
training distribution. The option is off by default, and training without it
is unchanged.

```yaml
data:
  panel_subsample: true
  panel_subsample_prob: 0.5            # share of the rows subsampled per epoch
  panel_subsample_min_ratio: 0.25      # keep ratio r ~ U(min_ratio, max_ratio)
  panel_subsample_max_ratio: 1.0
  panel_subsample_min_index_genes: 10  # floor for the index cell
```

- **Rule.** A subsampled row draws a keep ratio r and keeps each gene with
  probability r. The decision is made per gene, so the cell and its
  neighbours lose the same genes, as the cells of a section share their
  panel. Each stored segment loses the dropped genes and is refilled from its
  stored genes before the model's layout cut. For the corpus settings this is
  the input of a tokenization with the kept genes only, except for cells with
  more genes than a stored segment holds (5K-panel cells with more than 512
  genes): their segments can keep fewer genes than such a tokenization would
  read, with the same genes, order and values.
- **Floor.** The index cell keeps at least min(`panel_subsample_min_index_genes`,
  its genes) genes: the row's threshold is raised just enough, so the row
  stays a random sub-panel. Without it, an emptied index cell stops training
  on a NaN loss in batches reduced to the index cells (`mask.sample_segments`).
- **Randomness.** The draws are a hash of the run's `seed`, the epoch, the
  row's position in the training split and the gene. They do not depend on
  the DataLoader workers, ranks or order, differ from epoch to epoch and are
  repeated by a resumed run. `params.yaml` records the keys and the version
  of the draws (`panel_subsample_rng`); a run resumed with other keys, or with
  the option switched on or off, is refused. A `params.yaml` with the keys but
  without `panel_subsample_rng` was written by a TERRA without the option,
  which trained without it: such a run resumes only with the option off.
- **Sampler.** The length-grouped sampler sorts each epoch by the expected
  subsampled lengths, so that the trimmed masks of a batch keep most gene
  tokens.
- **Not supported with** the `gene_panel` metatoken or a correction mechanism
  reading `gene_panel_value` (a subsampled row would carry the value of its
  full panel), normalizations by sums over a cell's genes (for models that
  read values: `count_cell_norm_method` `read_depth` or
  `gene_corrected_read_depth`, `count_count_norm_method` `pflog1ppf` or
  `analytic_pearson_residuals`; for all models: `rank_count_norm_method`
  `analytic_pearson_residuals`), `data.sampling_strategy`, the `cell_neigh`
  tokenizer and persistent DataLoader workers. Subsampling keeps the stored
  values and order of the kept genes, which equal those of a smaller panel
  only when they do not depend on the cell's other genes, as with
  `shifted_log` values; under such normalizations every kept value or gene
  order would carry the full panel. The keys are read from `data:` only and
  refused elsewhere.
- **Scope and cost.** Training rows only: inference, embedding, fine-tuning
  and evaluation always read full panels, so evaluations stay comparable
  across models. Loading costs about 10-20% more CPU time per item; GPU
  memory does not grow, and GPU time stays about the same. wandb logs
  `panel_subsample/*` statistics (the share of rows subsampled, keep
  fractions, the floor, genes read and the token use of the masks).
- **Limits.** Random sub-panels expose the model to smaller panels. They do
  not reproduce the lower per-gene sensitivity of large panels, genes that a
  panel lacks or curated marker panels, and they add no explicit invariance
  between panels; judge the option on real panel changes, not only on random
  gene subsets.

## In-silico perturbation

`perturb_dataset` edits the gene tokens of a tokenized `dataset`; re-embedding the
result with `embed_dataset` shows how the perturbation moves cells in latent
space. Each edit is one row of a small `perturb_df`:

| Column | Meaning |
| --- | --- |
| `perturbed_cell_id` | the cell to edit, or `"all"` for every cell |
| `perturbed_ensembl_id` | the gene to edit (Ensembl ID), or `"all"` for the whole panel |
| `perturbation_target` | `"cell"` or `"neighborhood"` (see below) |
| `perturbation_type` | `"knockout"` or `"foldchange"` (see below) |
| `foldchange` | the multiplier for `foldchange` rows (use `np.nan` for knockout) |

**Perturbation type** — *what* happens to the targeted expression:

- `knockout` sets it to zero (simulates removing the gene).
- `foldchange` multiplies it by `foldchange` (e.g. `0.5` to halve, `2.0` to double).
  For models with log-normalized expression (`shifted_log`, e.g. TERRA-112M and
  TERRA-96M) the counts are multiplied, i.e. a value `v` becomes
  `log1p(expm1(v) * foldchange)`.

**Perturbation target** — *where* the edit is applied. Each cell is tokenized
together with its spatial neighbors, so a sequence has two parts:

- `cell` edits the cell's own gene tokens (its intrinsic expression).
- `neighborhood` edits the tokens contributed by the cell's spatial neighbors
  (its microenvironment), leaving the cell itself untouched.

**Scope** — `perturbed_cell_id` and `perturbed_ensembl_id` each accept a specific
value or `"all"` (every cell / the whole panel). Multiple rows are applied
together, so you can combine edits in a single run.

```python
import numpy as np
import pandas as pd
from terra import perturb_dataset, embed_dataset

# Halve all genes and knock out one gene, for every cell, applied to the cell
# itself. Add `perturbation_target="neighborhood"` rows to perturb the context.
perturb_df = pd.DataFrame([
    {"perturbed_cell_id": "all", "perturbed_ensembl_id": "all",
     "perturbation_target": "cell", "perturbation_type": "foldchange", "foldchange": 0.5},
    {"perturbed_cell_id": "all", "perturbed_ensembl_id": "ENSG00000136997",  # a gene from your panel
     "perturbation_target": "cell", "perturbation_type": "knockout", "foldchange": np.nan},
])

perturbed = perturb_dataset(dataset, perturb_df, model_folder_path=model_dir)
emb = embed_dataset(perturbed, model_folder_path=model_dir)
# Compare emb["cell_emb"] / emb["neighborhood_emb"] against the unperturbed run.
```

Pass `return_only_perturbed_cells=True` to get back just the edited cells. See
the {doc}`tutorials` (downstream analysis) for a worked before/after comparison.

## Citation

If you use TERRA in your research, please cite the manuscript (in preparation). A
BibTeX entry and DOI will be added on publication.
