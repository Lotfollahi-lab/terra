# API

The main user-facing API is exposed at the top level of the `terra` package. The
typical workflow is to harmonize an `AnnData`, tokenize it against a trained
model, and embed it:

```python
from terra import download_pretrained, harmonize_tokenize_embed_pipeline
```

## Inference

```{eval-rst}
.. currentmodule:: terra

.. autosummary::
    :toctree: generated

    harmonize_tokenize_embed_pipeline
    harmonize_adata
    tokenize_adata
    embed_dataset
    gene_embed_dataset
    infer
    get_gene_embed
    get_average_gene_embed
    perturb_dataset
    get_emd_distance
    get_spatial_score
```

## Supervised Finetuning

Adapt a pretrained model to a classification task via selective weight
unfreezing, with LoRA available as an alternative. See the
{doc}`supervised finetuning tutorial <notebooks/supervised_finetuning>`.

```{eval-rst}
.. currentmodule:: terra.training.finetune

.. autosummary::
    :toctree: generated

    finetune
```

```{eval-rst}
.. currentmodule:: terra.utils.nested_stratified_group_split

.. autosummary::
    :toctree: generated

    filter_dataset_by_cell_ids
```

## In-silico perturbation scoring

Quantify a perturbation's effect on the embeddings — per cell, or summarized
across cell populations (niches / cell types). These live in `terra.inference`
and require the optional `perturb` extra (`pip install "terra-st[perturb]"`).

```{eval-rst}
.. currentmodule:: terra.inference

.. autosummary::
    :toctree: generated

    infer_token_distance
    summarize_w1_by_label
    summarize_w2_by_label
    summarize_energy_by_label
    summarize_mmd_by_label
    summarize_cosine_sim_by_label
```

## Hugging Face Hub

```{eval-rst}
.. currentmodule:: terra

.. autosummary::
    :toctree: generated

    download_pretrained
    push_model_to_hub
```

## Data

Convenience reader used by the tutorials to load public 10x Genomics Xenium
samples.

```{eval-rst}
.. currentmodule:: terra.datasets

.. autosummary::
    :toctree: generated

    read_xenium_10x
```

Cell-graph datasets tokenized with `storage_format='compact'` store their
rows without padding; every reader detects them and pads the rows back, so
the model inputs equal those of the padded format.

```{eval-rst}
.. currentmodule:: terra.datasets

.. autosummary::
    :toctree: generated

    is_compact
    to_padded
    layout_n_nonzero_tokens
```

Gene panel registries key the gene_panel metatoken by panel identity (see
the user guide); training reads one with `data.gene_panel_registry_path`, and
inference uses the copy in the model folder. A tokenized dataset records the
registry of its stored values (`dataset_gene_panel_registry`).

```{eval-rst}
.. currentmodule:: terra.tokenizers.gene_panels

.. autosummary::
    :toctree: generated

    GenePanelRegistry
    build_registry
    write_registry
```

```{eval-rst}
.. currentmodule:: terra.datasets.special_values

.. autosummary::
    :toctree: generated

    dataset_gene_panel_registry
    GenePanelLookup
```

Training-gene lists restrict inference to the genes of a model's training
data (see the user guide); `train()` writes the list into the run folder, and
the inference entry points read it from the model folder
(`training_genes='auto'`).

```{eval-rst}
.. currentmodule:: terra.tokenizers.training_genes

.. autosummary::
    :toctree: generated

    TrainingGenes
    read_training_genes
    write_training_genes
    derive_training_genes
    resolve_training_genes
    excluded_training_genes
    GeneExclusionReport
```

Gene-panel subsampling is a pretraining option (`data.panel_subsample`, see
the user guide): `train()` builds the subsampler from the model config and
gives it to the training cell datasets only, so inference reads full panels.

```{eval-rst}
.. currentmodule:: terra.datasets.panel_subsampling

.. autosummary::
    :toctree: generated

    PanelSubsampler
    panel_subsampler_from_config
```
