"""push_model_to_hub with a recording stand-in for huggingface_hub.HfApi (no
network): the model card is never overwritten by a README.md of the bundle
folder, an existing tag is neither moved nor silently kept, and an upload
deletes only the bundle files that the folder lacks."""
import fnmatch
import logging
import types

import pytest

import terra.hub as hub

BUNDLE = ['model_checkpoint.pt', 'model_config.yaml', 'token_dictionary.pkl',
          'ensembl_dictionary.pkl', 'gene_count_dictionary.pkl']


class FakeApi:
    """Records the calls; the repo has the given tags and files."""

    def __init__(self, tags=None, exists=True, files=()):
        self.tags = dict(tags or {})
        self.exists = exists
        self.files = set(files)
        self.deleted = []
        self.calls = []

    def list_repo_refs(self, repo_id, repo_type=None):
        if not self.exists:
            from huggingface_hub.errors import RepositoryNotFoundError
            # (its constructor needs an HTTP response)
            raise RepositoryNotFoundError.__new__(RepositoryNotFoundError)
        return types.SimpleNamespace(tags=[
            types.SimpleNamespace(name=name, target_commit=commit)
            for name, commit in self.tags.items()])

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(('create_repo', repo_id))

    def list_repo_files(self, repo_id, repo_type=None):
        return sorted(self.files)

    def upload_folder(self, folder_path, allow_patterns, delete_patterns=None,
                      **kwargs):
        import os
        files = sorted(f for f in os.listdir(folder_path)
                       if any(fnmatch.fnmatch(f, p) for p in allow_patterns))
        self.calls.append(('upload_folder', files))
        if delete_patterns is not None:
            # As huggingface_hub: the files of the repo (at any depth) that
            # match a pattern, except .gitattributes and the uploaded files
            from huggingface_hub.utils import filter_repo_objects
            self.deleted = sorted(
                f for f in filter_repo_objects(sorted(self.files),
                                               allow_patterns=delete_patterns)
                if f != '.gitattributes' and f not in files)
        self.files = (self.files - set(self.deleted)) | set(files)
        return types.SimpleNamespace(oid='folder-commit')

    def upload_file(self, path_or_fileobj, path_in_repo, **kwargs):
        self.calls.append(('upload_file', path_in_repo,
                           path_or_fileobj.decode()))
        self.files.add(path_in_repo)
        return types.SimpleNamespace(oid='card-commit')

    def create_tag(self, repo_id, tag, repo_type=None, revision=None,
                   exist_ok=False):
        self.calls.append(('create_tag', tag, revision, exist_ok))


@pytest.fixture
def bundle(tmp_path):
    folder = tmp_path / 'bundle'
    folder.mkdir()
    for name in BUNDLE + ['optimizer_state.pt']:
        (folder / name).write_text('x')
    (folder / 'README.md').write_text('# local notes')
    return folder


@pytest.fixture
def api(monkeypatch):
    holder = {}

    def make(tags=None, exists=True, files=()):
        holder['api'] = FakeApi(tags, exists, files)
        monkeypatch.setattr(
            hub, '_require_hub',
            lambda: types.SimpleNamespace(HfApi=lambda token=None: holder['api']))
        return holder['api']
    return make


def test_card_is_uploaded_last_and_folder_readme_is_skipped(bundle, api):
    fake = api(exists=False)
    hub.push_model_to_hub(bundle, 'org/TERRA-test', corpus='Corpus-X',
                          tag='v1.0')
    names = [call[0] for call in fake.calls]
    assert names == ['create_repo', 'upload_folder', 'upload_file',
                     'create_tag']
    # Bundle files only: no README.md, no training leftovers
    assert fake.calls[1][1] == sorted(BUNDLE)
    # The generated card (not the folder's README.md) is the last upload
    assert fake.calls[2][1] == 'README.md'
    assert 'Corpus-X' in fake.calls[2][2]
    # The tag points at exactly that revision and is not 'exist_ok'
    assert fake.calls[3] == ('create_tag', 'v1.0', 'card-commit', False)


def test_custom_model_card(bundle, api):
    fake = api()
    hub.push_model_to_hub(bundle, 'org/TERRA-test', model_card='# My card')
    assert fake.calls[-1] == ('upload_file', 'README.md', '# My card')


def test_existing_tag_is_refused_before_uploading(bundle, api):
    fake = api(tags={'v1.0': 'abcdef1234567890'})
    with pytest.raises(ValueError, match="Tag 'v1.0' already exists"):
        hub.push_model_to_hub(bundle, 'org/TERRA-test', tag='v1.0')
    assert fake.calls == []
    # A new tag is fine
    hub.push_model_to_hub(bundle, 'org/TERRA-test', tag='v1.0.1')
    assert fake.calls[-1] == ('create_tag', 'v1.0.1', 'card-commit', False)


def test_cli_model_card(bundle, api, tmp_path):
    fake = api()
    card = tmp_path / 'card.md'
    card.write_text('# From file')
    hub.main(['upload', '--folder', str(bundle), '--repo-id', 'org/TERRA-test',
              '--model-card', str(card)])
    assert fake.calls[-1] == ('upload_file', 'README.md', '# From file')


def test_only_bundle_files_that_the_folder_lacks_are_deleted(bundle, api,
                                                             caplog):
    # Bundle files the folder lacks: a pre-rename gene mapping and optional
    # files of an earlier model (inference would read its norm factors)
    stale = ['ensembl_dic.pkl', 'norm_factors.csv', 'pf_targets.csv']
    # Deleted too before: hand-added files with a bundle file's extension (one
    # of them also in the folder) and files in subfolders
    kept = ['.gitattributes', 'notes.txt', 'benchmark_scores.csv',
            'params.yaml', 'optimizer_state.pt',
            'finetuned/model_checkpoint.pt', 'finetuned/model_config.yaml',
            'examples/obs.csv']
    fake = api(files=['README.md', *BUNDLE, *stale, *kept])
    with caplog.at_level(logging.WARNING, logger='terra.hub'):
        hub.push_model_to_hub(bundle, 'org/TERRA-test')
    assert fake.deleted == stale
    assert fake.files == {'README.md', *BUNDLE, *kept}
    assert 'ensembl_dic.pkl, norm_factors.csv, pf_targets.csv' in caplog.text
    # Nothing is deleted with --no-prune
    fake = api(files=['README.md', *BUNDLE, *stale, *kept])
    hub.main(['upload', '--folder', str(bundle), '--repo-id', 'org/TERRA-test',
              '--no-prune'])
    assert fake.deleted == []
    assert fake.files == {'README.md', *BUNDLE, *stale, *kept}


def test_gene_mapping_under_its_earlier_name_is_uploaded(tmp_path, api):
    # Layout of the bundles published before June 2026 (Hugging Face 'v1.0'),
    # uploaded to a repo with the current layout: the upload left out the
    # folder's gene mapping and deleted the repo's
    legacy = tmp_path / 'legacy'
    legacy.mkdir()
    files = ['model_checkpoint.pt', 'model_config.yaml', 'token_dictionary.pkl',
             'ensembl_dic.pkl']
    for name in files:
        (legacy / name).write_text('x')
    fake = api(files=['.gitattributes', 'README.md', *BUNDLE])
    hub.push_model_to_hub(legacy, 'org/TERRA-test')
    assert fake.calls[1] == ('upload_folder', sorted(files))
    assert fake.files == {'.gitattributes', 'README.md', *files}
    # Every name of the gene mapping that inference reads is a bundle file
    from terra.inference.embed import BUNDLE_GENE_MAPPING_FILE_NAMES
    assert set(BUNDLE_GENE_MAPPING_FILE_NAMES) <= set(hub.BUNDLE_FILES)


def test_folder_that_is_not_a_bundle_is_refused_when_pruning(tmp_path, api):
    # e.g. the pretraining run folder: the upload deleted the published model
    run = tmp_path / 'run'
    run.mkdir()
    for name in ['params.yaml', 'jepa-latest.pth.tar', 'token_dictionary.pkl']:
        (run / name).write_text('x')
    fake = api(files=['.gitattributes', 'README.md', *BUNDLE])
    with pytest.raises(FileNotFoundError,
                       match='no model_checkpoint.pt, model_config.yaml'):
        hub.push_model_to_hub(run, 'org/TERRA-test')
    assert fake.calls == []
    # Without pruning, it uploads the bundle files it has
    hub.push_model_to_hub(run, 'org/TERRA-test', prune_stale=False)
    assert fake.calls[1] == ('upload_folder', ['token_dictionary.pkl'])
    assert fake.files == {'.gitattributes', 'README.md', *BUNDLE}


def test_gene_panel_registry_is_part_of_the_bundle(bundle, api):
    # A registry model: the registry is uploaded
    fake = api(files=['README.md', *BUNDLE])
    (bundle / 'gene_panel_registry.json').write_text('{}')
    hub.push_model_to_hub(bundle, 'org/TERRA-test')
    assert fake.calls[1][1] == sorted(BUNDLE + ['gene_panel_registry.json'])
    assert fake.deleted == []
    # A registry left on the Hub by an earlier upload is deleted when the
    # bundle has none: inference would read it with this model
    (bundle / 'gene_panel_registry.json').unlink()
    hub.push_model_to_hub(bundle, 'org/TERRA-test')
    assert fake.calls[-2][1] == sorted(BUNDLE)
    assert fake.deleted == ['gene_panel_registry.json']
    assert 'gene_panel_registry.json' not in fake.files


def test_training_gene_list_is_part_of_the_bundle(bundle, api):
    # A model trained with a training-gene list: the list is uploaded
    fake = api(files=['README.md', 'notes.json', *BUNDLE])
    (bundle / 'training_genes.json').write_text('{}')
    hub.push_model_to_hub(bundle, 'org/TERRA-test')
    assert fake.calls[1][1] == sorted(BUNDLE + ['training_genes.json'])
    assert fake.deleted == []
    # A list left on the Hub by an earlier upload is deleted when the bundle
    # has none (inference would restrict this model's genes with it); other
    # JSON files of the repo are kept
    (bundle / 'training_genes.json').unlink()
    hub.push_model_to_hub(bundle, 'org/TERRA-test')
    assert fake.calls[-2][1] == sorted(BUNDLE)
    assert fake.deleted == ['training_genes.json']
    assert fake.files == {'README.md', 'notes.json', *BUNDLE}
