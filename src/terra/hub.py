"""Hugging Face Hub integration for TERRA models.

Publish and download TERRA model *bundles* -- the self-contained folder that the
inference pipeline (``terra.embed_dataset`` /
``harmonize_tokenize_embed_pipeline``) reads via ``model_folder_path``:

    model_checkpoint.pt       target-encoder weights (inference)
    model_config.yaml         model / tokenization config
    token_dictionary.pkl      gene-token vocabulary
    ensembl_dictionary.pkl    gene-name -> Ensembl-ID mapping (harmonization)
    gene_count_dictionary.pkl gene occurrence counts (rare-gene filtering)
    norm_factors.csv          (optional) frozen gene-level norm factors
    pf_targets.csv            (optional) frozen PFlog1pPF targets
    gene_panel_registry.json  (optional) gene panel registry of models that
                              read the gene_panel metatoken with one
    training_genes.json       (optional) genes of the training data; inference
                              leaves the other genes out by default

Model family layout on the Hub: one repo per named model
(``Lotfollahi-lab/TERRA-96M``, ``Lotfollahi-lab/TERRA-<next>``, ...), and git
tags (``revision=``) for versions of the *same* model -- tag the manuscript
checkpoint (e.g. ``v1.0``) so it can be cited as an immutable revision.

Requires the optional ``huggingface_hub`` dependency::

    pip install "terra-st[hub]"

Examples
--------
Upload a trained model bundle (maintainer)::

    python -m terra.hub upload \\
        --folder /path/to/artifacts/models/<timestamp> \\
        --repo-id Lotfollahi-lab/TERRA-96M \\
        --corpus HST-Corpus-112M --tag v1.0

Download a published model and run inference (user)::

    from terra import download_pretrained, harmonize_tokenize_embed_pipeline

    d = download_pretrained("Lotfollahi-lab/TERRA-96M", revision="v1.0")
    adata = harmonize_tokenize_embed_pipeline(
        adata=adata, model_folder_path=d, ...)  # gene refs auto-resolved from d
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Files that make up a self-contained TERRA inference bundle. Optional files
# that are absent for a given model are simply skipped on upload.
#
# These are also the only files an upload deletes from the Hub repo (pruning):
# those, except ``README.md``, that the uploaded folder does not have, so that
# a renamed/removed bundle file (e.g. a pre-rename ``ensembl_dic.pkl``) or an
# optional file of an earlier model (e.g. its ``norm_factors.csv``, which
# inference would read) does not linger. Keep the earlier name of a renamed
# bundle file here, so that it is pruned too.
BUNDLE_FILES = (
    "model_checkpoint.pt",
    "model_config.yaml",
    "token_dictionary.pkl",
    "ensembl_dictionary.pkl",
    # Name of the gene mapping in bundles published before June 2026 (e.g. the
    # Hugging Face 'v1.0' revisions), which inference also reads
    # (terra.inference.embed.BUNDLE_GENE_MAPPING_FILE_NAMES)
    "ensembl_dic.pkl",
    "gene_count_dictionary.pkl",
    "norm_factors.csv",
    "pf_targets.csv",
    "gene_panel_registry.json",
    "training_genes.json",
    "README.md",
)

# Bundle files that every inference entry point reads. With pruning, a folder
# without them is refused: uploading it would delete the published model.
REQUIRED_BUNDLE_FILES = ("model_checkpoint.pt", "model_config.yaml",
                         "token_dictionary.pkl")

DEFAULT_LICENSE = "cc-by-nc-4.0"


def _require_hub():
    """Import ``huggingface_hub`` lazily with an actionable error if missing."""
    try:
        import huggingface_hub
    except ModuleNotFoundError as e:  # pragma: no cover - trivial guard
        raise ModuleNotFoundError(
            "terra.hub requires 'huggingface_hub'. Install it with "
            '`pip install "terra-st[hub]"` (or `pip install huggingface_hub`).'
        ) from e
    return huggingface_hub


def build_model_card(repo_id: str,
                     corpus: str | None = None,
                     license: str = DEFAULT_LICENSE,
                     training_data: str | None = None,
                     paper_url: str | None = None) -> str:
    """Return a Markdown model card (with YAML front matter) for a TERRA repo.

    ``training_data`` is a free-text description of what the model was trained on
    (falls back to a one-liner from ``corpus``); ``paper_url`` is the manuscript
    reference shown in the Citation section.
    """
    name = repo_id.split("/")[-1]
    if training_data:
        train_block = f"## Training data\n{training_data}\n\n"
    elif corpus:
        train_block = f"## Training data\nTrained on **{corpus}**.\n\n"
    else:
        train_block = ""
    paper_ref = paper_url or "<add paper / bioRxiv reference>"
    header = f"""---
license: {license}
library_name: terra-st
tags:
- spatial-transcriptomics
- foundation-model
- jepa
- single-cell
pipeline_tag: feature-extraction
---
# {name}

JEPA-based spatial-transcriptomics foundation model (TERRA).
Code & docs: https://github.com/Lotfollahi-lab/terra

{train_block}## Files
- `model_checkpoint.pt` — target-encoder weights (inference)
- `model_config.yaml` — model / tokenization config
- `token_dictionary.pkl` — gene-token vocabulary
- `ensembl_dictionary.pkl` — gene-name to Ensembl-ID mapping (harmonization)
- `gene_count_dictionary.pkl` — gene occurrence counts (rare-gene filtering)
- `gene_panel_registry.json` (if present) — gene panel registry of the
  gene_panel metatoken
- `training_genes.json` (if present) — the genes of the training data;
  inference leaves the other genes out by default

## Usage
"""
    # Kept as a plain string (not an f-string) so the ``{d}`` in the snippet is
    # literal; the repo id is substituted explicitly.
    usage = '''```python
from terra import download_pretrained, harmonize_tokenize_embed_pipeline

d = download_pretrained("__REPO_ID__")
adata = harmonize_tokenize_embed_pipeline(
    adata=adata,
    model_folder_path=d,            # gene-reference files auto-resolved from here
    # ... sample_key / batch_key / etc.
)
```

## Citation
__PAPER_REF__
'''
    card = header + usage.replace("__REPO_ID__", repo_id)
    return card.replace("__PAPER_REF__", paper_ref)


def push_model_to_hub(model_folder: str | Path,
                      repo_id: str,
                      *,
                      corpus: str | None = None,
                      private: bool = True,
                      tag: str | None = None,
                      license: str = DEFAULT_LICENSE,
                      training_data: str | None = None,
                      paper_url: str | None = None,
                      model_card: str | None = None,
                      commit_message: str | None = None,
                      prune_stale: bool = True,
                      token: str | None = None) -> str:
    """Create (if needed) a Hugging Face model repo and upload a TERRA model bundle.

    Only the standard bundle files present in ``model_folder`` are uploaded
    (training cruft like optimizer state / logs / intermediate epochs is
    skipped). A model card is generated unless ``model_card`` is provided; a
    ``README.md`` in ``model_folder`` is not uploaded (pass its text as
    ``model_card`` to use it). If ``tag`` is given, an immutable git tag is
    created on the uploaded revision -- use it to pin the manuscript checkpoint
    (e.g. ``v1.0``). A tag that already exists on the repo is never moved: the
    upload is refused before anything is uploaded, so pick a new tag (e.g.
    ``v1.0.1``) for a new revision of the bundle.

    When ``prune_stale`` is set (default), the bundle files (``BUNDLE_FILES``)
    at the root of the Hub repo that ``model_folder`` does not have are deleted
    in the same commit, with a warning that names them -- so renamed/removed
    bundle files (e.g. a pre-rename ``ensembl_dic.pkl``) and optional files of
    an earlier model (e.g. its ``norm_factors.csv``,
    ``gene_panel_registry.json`` or ``training_genes.json``) don't linger.
    Nothing else in the repo is deleted (e.g. other files, files in
    subfolders, ``.gitattributes``); ``README.md`` is replaced by the model
    card. As it would delete the published model, a folder without
    ``model_checkpoint.pt``, ``model_config.yaml`` or ``token_dictionary.pkl``
    is refused, before anything is uploaded, unless ``prune_stale`` is off.

    Returns
    -------
    url : str
        URL of the uploaded model repository.
    """
    hub = _require_hub()
    model_folder = Path(model_folder)
    if not model_folder.is_dir():
        raise NotADirectoryError(f"{model_folder} is not a directory.")
    missing = [f for f in REQUIRED_BUNDLE_FILES
               if not (model_folder / f).is_file()]
    if prune_stale and missing:
        raise FileNotFoundError(
            f"{model_folder} is not a TERRA model bundle (no "
            f"{', '.join(missing)}): uploading it would delete these files "
            f"from {repo_id}. Pass prune_stale=False (--no-prune) to upload "
            "only the bundle files it has.")

    api = hub.HfApi(token=token)
    if tag:
        # Check before uploading anything: an existing tag would keep pointing
        # at its old revision while the new files land on main
        existing = _tag_commit(api, repo_id, tag)
        if existing is not None:
            raise ValueError(
                f"Tag '{tag}' already exists on {repo_id} (commit "
                f"{existing[:10]}). Tags pin immutable revisions, so it is not "
                "moved; upload with a new tag (e.g. a patch version), or delete "
                "the old tag on the Hub first if it must point to the new "
                "files.")
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)

    if (model_folder / "README.md").is_file():
        logger.warning(
            f"{model_folder / 'README.md'} is not uploaded: the model card is "
            + ("the given model_card." if model_card is not None
               else "generated (pass the file's text as model_card to use it)."))
    stale = _stale_bundle_files(api, repo_id, model_folder) if prune_stale else []
    if stale:
        logger.warning(
            f"Deleting from {repo_id} the bundle files that {model_folder} "
            f"does not have: {', '.join(stale)} (prune_stale=False / "
            "--no-prune keeps them).")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(model_folder),
        allow_patterns=[f for f in BUNDLE_FILES if f != "README.md"],
        # Exact file names (they have no wildcards): huggingface_hub matches
        # delete_patterns against every file in the repo, and its '*' also
        # matches '/', so a pattern like '*.pt' deletes files in subfolders too
        delete_patterns=stale or None,
        commit_message=commit_message or f"Upload TERRA bundle ({repo_id})",
    )

    # The model card is uploaded last, so that nothing overwrites it
    card = (model_card if model_card is not None
            else build_model_card(repo_id, corpus=corpus, license=license,
                                  training_data=training_data, paper_url=paper_url))
    commit = api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add/update model card",
    )

    if tag:
        # Tag exactly the revision uploaded here
        api.create_tag(repo_id, tag=tag, repo_type="model",
                       revision=getattr(commit, "oid", None))

    url = f"https://huggingface.co/{repo_id}"
    logger.info(f"Uploaded {model_folder} -> {url}" + (f"  (tag: {tag})" if tag else ""))
    return url


def _tag_commit(api, repo_id: str, tag: str) -> str | None:
    """Commit a tag of a model repo points to; `None` if the tag or the repo
    does not exist."""
    try:
        from huggingface_hub.errors import RepositoryNotFoundError
    except ImportError:  # huggingface_hub < 0.23
        from huggingface_hub.utils import RepositoryNotFoundError
    try:
        refs = api.list_repo_refs(repo_id, repo_type="model")
    except RepositoryNotFoundError:
        return None
    for ref in refs.tags:
        if ref.name == tag:
            return ref.target_commit
    return None


def _stale_bundle_files(api, repo_id: str, model_folder: Path) -> list[str]:
    """Bundle files of a Hub model repo that an upload of `model_folder` deletes.

    The files of `BUNDLE_FILES` (``README.md`` aside) at the root of the repo
    that the folder does not have.
    """
    remote = set(api.list_repo_files(repo_id, repo_type="model"))
    return [name for name in BUNDLE_FILES
            if name != "README.md" and name in remote
            and not (model_folder / name).is_file()]


def download_pretrained(repo_id: str,
                        *,
                        revision: str | None = None,
                        cache_dir: str | None = None,
                        local_dir: str | None = None,
                        token: str | None = None) -> str:
    """Download a published TERRA model bundle.

    ``revision`` pins a git tag/branch/commit (e.g. the manuscript ``v1.0``);
    omit it for the latest ``main``. By default the bundle is stored in the
    Hugging Face cache. Pass ``local_dir`` to download the files directly into
    that folder (created if needed, and returned as-is); pass ``cache_dir`` to
    use a custom Hugging Face cache root instead.

    Returns
    -------
    path : str
        Local folder path to the downloaded bundle, to pass as
        ``model_folder_path`` to the inference pipeline.
    """
    hub = _require_hub()
    return hub.snapshot_download(
        repo_id,
        repo_type="model",
        revision=revision,
        cache_dir=cache_dir,
        local_dir=local_dir,
        token=token,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI: ``python -m terra.hub {upload,download} ...`` (or ``terra-hub``)."""
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(
        description="Publish/download TERRA models on the Hugging Face Hub.")
    sub = p.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("upload", help="Upload a TERRA model bundle folder.")
    up.add_argument("--folder", required=True,
                    help="Path to the model bundle folder.")
    up.add_argument("--repo-id", required=True,
                    help="e.g. Lotfollahi-lab/TERRA-96M")
    up.add_argument("--corpus", default=None,
                    help="Training corpus for the model card, e.g. HST-Corpus-112M")
    up.add_argument("--training-data", default=None,
                    help="Free-text training-data description for the model card.")
    up.add_argument("--paper-url", default=None,
                    help="Manuscript/preprint reference for the Citation section.")
    up.add_argument("--tag", default=None,
                    help="Immutable git tag to create, e.g. v1.0 (refused if "
                         "the tag already exists).")
    up.add_argument("--model-card", default=None,
                    help="Markdown file to upload as the model card instead "
                         "of the generated one.")
    up.add_argument("--license", default=DEFAULT_LICENSE)
    up.add_argument("--public", action="store_true",
                    help="Make the repo public (default: private).")
    up.add_argument("--no-prune", action="store_true",
                    help="Keep the bundle files on the Hub that the local "
                         "folder does not have (default: delete them; nothing "
                         "else in the repo is deleted).")
    up.add_argument("--token", default=None,
                    help="Hugging Face write token (else cached login / HF_TOKEN env).")

    dl = sub.add_parser("download", help="Download a TERRA model bundle.")
    dl.add_argument("--repo-id", required=True)
    dl.add_argument("--revision", default=None, help="git tag/branch/commit.")
    dl.add_argument("--token", default=None)

    args = p.parse_args(argv)
    if args.cmd == "upload":
        push_model_to_hub(
            args.folder, args.repo_id, corpus=args.corpus,
            private=not args.public, tag=args.tag, license=args.license,
            training_data=args.training_data, paper_url=args.paper_url,
            model_card=(Path(args.model_card).read_text()
                        if args.model_card else None),
            prune_stale=not args.no_prune, token=args.token)
    elif args.cmd == "download":
        print(download_pretrained(
            args.repo_id, revision=args.revision, token=args.token))


if __name__ == "__main__":
    main()
