"""
Inference with a model trained with a gene panel registry: the model folder
holds the registry's copy (``gene_panel_registry.json``), new data get the
value of the panel their genes match, the stored values of a corpus are read
with the registry's values, and cells whose panel is unknown or one the model
was not trained on get all their metatokens padded. Models without a
registry are run as before.
"""

import copy
import pickle
import shutil
import warnings

import numpy as np
import pytest
import yaml

from terra import embed_dataset, harmonize_tokenize_embed_pipeline, infer
from terra.inference.embed import _init_inference_loader
from terra.inference.tokenize import tokenize_adata
from terra.tokenizers.gene_panels import (REGISTRY_FILE_NAME, BatchGenes,
                                          GenePanelRegistry,
                                          LegacyGenePanelWarning,
                                          UnknownGenePanelWarning,
                                          build_registry, file_sha256,
                                          resolve_model_registry,
                                          write_registry)

KW = dict(batch_size=8, num_workers=0)
SPECIAL = ['gene_panel', 'batch']
# _add_special_seq prepends the metatokens in reverse config order
GENE_PANEL_POSITION = len(SPECIAL) - 1 - SPECIAL.index('gene_panel')
# Gene panels of the registry: the 60 genes of the toy data (batch ds1_b0,
# the batch of the toy data), and the first 40 of them (ds1_b1)
PANELS = {'ds1_b0': range(60), 'ds1_b1': range(40)}


def _token_dict():
    """The token dictionary of the toy model folders (conftest.py)."""
    with open(_TOKEN_DICT_PATH[0], 'rb') as f:
        return pickle.load(f)


_TOKEN_DICT_PATH = []


@pytest.fixture(scope='module')
def registry_path(tiny, tmp_path_factory):
    _TOKEN_DICT_PATH[:] = [tiny.bundle('112M') / 'token_dictionary.pkl']
    token_dict = _token_dict()
    genes = sorted((key for key in token_dict if 'ENS' in key),
                   key=token_dict.get)
    batches = [BatchGenes(batch_key=key, gene_ids=[genes[i] for i in idx],
                          n_var_rows=len(idx), n_cells=10)
               for key, idx in PANELS.items()]
    path = tmp_path_factory.mktemp('registry') / 'registry.json'
    write_registry(build_registry(
        batches, token_dict, cohort='toy',
        provenance={'created_utc': '2026-11-30T00:00:00Z'}).registry, path)
    return path


def _registry(registry_path):
    return GenePanelRegistry.load(registry_path, _token_dict())


def _panel_id(registry_path, batch_key):
    registry = _registry(registry_path)
    return next(p['id'] for p in registry.panels
                if batch_key in p['batches'])


def _config(tiny, registry_path=None, trained='all', **data):
    """The 112M layout with the gene_panel and batch metatokens."""
    config = copy.deepcopy(tiny.configs['112M'])
    config['meta']['special_tokens'] = list(SPECIAL)
    if registry_path is not None:
        registry = _registry(registry_path)
        config['data'].update(
            gene_panel_registry_path=str(registry_path),
            gene_panel_registry_sha256=registry.sha256)
        if trained == 'all':
            config['data']['gene_panel_training_panel_ids'] = sorted(
                registry.panel_ids)
        elif trained is not None:
            config['data']['gene_panel_training_panel_ids'] = trained
    config['data'].update(data)
    return config


def _bundle(tiny, registry_path, name, copy_registry=True, **kwargs):
    """A model folder of a model trained with the registry."""
    bundle = tiny.bundle(name, _config(tiny, registry_path, **kwargs))
    if copy_registry and not (bundle / REGISTRY_FILE_NAME).exists():
        shutil.copyfile(registry_path, bundle / REGISTRY_FILE_NAME)
    return bundle


def _first_batch(dataset, bundle, keep=True):
    with open(bundle / 'model_config.yaml') as f:
        config = yaml.safe_load(f)
    with open(bundle / 'token_dictionary.pkl', 'rb') as f:
        token_dict = pickle.load(f)
    from terra.tokenizers.gene_panels import model_lookup
    lookup = model_lookup(config, bundle, token_dict,
                          pad_special_tokens=not keep)
    loader = _init_inference_loader(
        dataset, config, len(token_dict), pad_special_tokens=not keep,
        gene_panel_lookup=lookup, token_dict=token_dict, pin_memory=False,
        **KW)
    return next(iter(loader))[0]


def _tokenize(bundle, adata, cache, **kwargs):
    from terra import harmonize_adata
    harmonized = harmonize_adata(
        adata, gene_mapping_dict_file_path=str(
            bundle / 'ensembl_dictionary.pkl'),
        min_genes_per_cell=0, min_cells_per_gene=0)
    return tokenize_adata(
        harmonized, model_folder_path=str(bundle),
        cache_directory_path=str(cache), nproc=1,
        processing_mode='sequential', include_special_tokens=True, **kwargs)


def _pipeline(bundle, adata, cache, **kwargs):
    kwargs.setdefault('sample_key', None)
    return harmonize_tokenize_embed_pipeline(
        adata=adata, batch_key='batch', model_folder_path=str(bundle),
        cache_directory_path=str(cache), nproc=1,
        processing_mode='sequential', **KW, **kwargs)


def test_new_data_get_their_panel(tiny, registry_path, tmp_path):
    bundle = _bundle(tiny, registry_path, 'gp')
    registry = _registry(registry_path)
    dataset, match = _tokenize(bundle, tiny.adata(uns=tiny.uns), tmp_path,
                               return_gene_panel_match=True)
    value = registry.panel_value(_panel_id(registry_path, 'ds1_b0'))
    assert match.exact and match.value == value
    assert set(np.asarray(dataset['gene_panel_value']).ravel()) == {value}
    # the model is fed it
    batch = _first_batch(dataset, bundle)
    assert (batch['values'][:, GENE_PANEL_POSITION] == value).all()
    assert (batch['gene_panel_value'] == value).all()
    output = embed_dataset(dataset, str(bundle), keep_special_tokens=True,
                           **KW)
    assert np.isfinite(output['cell_emb']).all()


def test_the_model_folder_must_hold_the_recorded_registry(
        tiny, registry_path, tmp_path):
    token_dict = _token_dict()
    registry = _registry(registry_path)
    config = _config(tiny, registry_path)
    folder = tmp_path / 'model'
    folder.mkdir()
    # the recorded path is used when the folder has no copy
    assert resolve_model_registry(config, folder, token_dict).sha256 == (
        registry.sha256)
    # neither the folder nor the recorded path has it
    missing = dict(config, data=dict(config['data'],
                                     gene_panel_registry_path=str(
                                         tmp_path / 'gone.json')))
    with pytest.raises(ValueError, match='neither the model folder nor that '
                                         'path has it'):
        resolve_model_registry(missing, folder, token_dict)
    # a copy with another sha256
    other = tmp_path / 'model' / REGISTRY_FILE_NAME
    other.write_bytes(registry_path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='but the model was trained with'):
        resolve_model_registry(config, folder, token_dict)
    # a copy the config does not record is ignored
    plain = copy.deepcopy(tiny.configs['112M'])
    with pytest.warns(UserWarning, match='the file is ignored'):
        assert resolve_model_registry(plain, folder, token_dict) is None
    # embedding with kept metatokens fails when the folder lacks it
    bundle = _bundle(tiny, None, 'gp_missing', copy_registry=False)
    bundle_config = _config(tiny, registry_path)
    bundle_config['data']['gene_panel_registry_path'] = str(
        tmp_path / 'gone.json')
    with open(bundle / 'model_config.yaml', 'w') as f:
        yaml.safe_dump(bundle_config, f)
    dataset = _tokenize(_bundle(tiny, registry_path, 'gp'),
                        tiny.adata(uns=tiny.uns), tmp_path / 'cache')
    with pytest.raises(ValueError, match='Copy the training run'):
        embed_dataset(dataset, str(bundle), keep_special_tokens=True, **KW)


def test_pipeline_matches_the_genes_before_harmonization_filters(
        tiny, registry_path, tmp_path):
    bundle = _bundle(tiny, registry_path, 'gp_filtered')
    token_dict = _token_dict()
    genes = sorted((key for key in token_dict if 'ENS' in key),
                   key=token_dict.get)
    # 2 of the 60 genes are dropped by the occurrence filter
    with open(bundle / 'gene_count_dictionary.pkl', 'wb') as f:
        pickle.dump({gene: 5 if i < 2 else 1000
                     for i, gene in enumerate(genes)}, f)
    registry = _registry(registry_path)
    panel = _panel_id(registry_path, 'ds1_b0')
    # the filtered genes (J = 58 / 60 < 0.99) match no panel
    with pytest.warns(UnknownGenePanelWarning, match='Jaccard 0.967'):
        from terra import harmonize_adata
        harmonized = harmonize_adata(
            tiny.adata(uns=tiny.uns),
            gene_mapping_dict_file_path=str(bundle / 'ensembl_dictionary.pkl'),
            gene_occurrence_count_file_path=str(
                bundle / 'gene_count_dictionary.pkl'),
            min_genes_per_cell=0, min_cells_per_gene=0)
        assert harmonized.n_vars == 58
        _, match = tokenize_adata(
            harmonized, model_folder_path=str(bundle),
            cache_directory_path=str(tmp_path / 'direct'), nproc=1,
            processing_mode='sequential', include_special_tokens=True,
            return_gene_panel_match=True)
    assert match.value == 0
    # the pipeline matches the genes the data map to
    for sample_key in (None, 'sample'):
        adata = _pipeline(bundle, tiny.adata(uns=tiny.uns),
                          tmp_path / str(sample_key), sample_key=sample_key,
                          keep_special_tokens=True)
        record = adata.uns['terra_gene_panel']
        assert record['panel_id'] == panel and record['exact']
        assert record['value'] == record['value_fed'] == (
            registry.panel_value(panel))
        assert record['registry_sha256'] == registry.sha256
        assert record['seen_in_training'] and not record['metatokens_padded']
        assert record['n_genes'] == 60
    # the record can be written to h5ad
    adata.write_h5ad(tmp_path / 'out.h5ad')
    # no record without a registry or without kept metatokens
    plain = _pipeline(tiny.bundle('112M'), tiny.adata(uns=tiny.uns),
                      tmp_path / 'plain', keep_special_tokens=True)
    assert 'terra_gene_panel' not in plain.uns
    padded = _pipeline(bundle, tiny.adata(uns=tiny.uns), tmp_path / 'padded')
    assert 'terra_gene_panel' not in padded.uns


def test_infer_reads_a_legacy_corpus_with_the_registry(
        tiny, registry_path, tmp_path):
    bundle = _bundle(tiny, registry_path, 'gp')
    legacy_bundle = tiny.bundle('gp_legacy', _config(tiny))
    with pytest.warns(LegacyGenePanelWarning):
        legacy = _tokenize(legacy_bundle, tiny.adata(uns=tiny.uns),
                           tmp_path / 'legacy')
    with_registry = _tokenize(bundle, tiny.adata(uns=tiny.uns),
                              tmp_path / 'registry')
    # the legacy size value (spv_gene_panel60) and the registry's value
    assert set(np.asarray(legacy['gene_panel_value']).ravel()) == {18}
    assert set(np.asarray(with_registry['gene_panel_value']).ravel()) == {19}
    # infer() reads the run folder's registry, as test_model_checkpoint.py
    raw = tmp_path / 'raw'
    raw.mkdir()
    from terra import harmonize_adata
    harmonize_adata(
        tiny.adata(uns=tiny.uns),
        gene_mapping_dict_file_path=str(bundle / 'ensembl_dictionary.pkl'),
        min_genes_per_cell=0, min_cells_per_gene=0).write_h5ad(
            raw / 'S1.h5ad')
    args = _config(tiny, registry_path)
    args['data'].update(
        token_dict_folder_path=str(bundle / 'token_dictionary.pkl'),
        raw_data_folder_path=str(raw), batch_size=8, pin_memory=False,
        num_workers=0)
    args['state'] = {'read_checkpoint': 'model_checkpoint.pt',
                     'write_tag': 'terra'}
    adata = infer(args=args, dataset=legacy, load_folder_path=str(bundle),
                  keep_special_tokens=True)
    expected = embed_dataset(with_registry, str(bundle),
                             keep_special_tokens=True, **KW)
    np.testing.assert_allclose(adata.obsm['cell_emb_layer_2'],
                               expected['cell_emb'], rtol=1e-5, atol=1e-6)


def test_models_without_a_registry(tiny, tmp_path):
    # a model with the gene_panel metatoken: legacy values, with a warning
    bundle = tiny.bundle('gp_legacy', _config(tiny))
    with pytest.warns(LegacyGenePanelWarning):
        dataset = _tokenize(bundle, tiny.adata(uns=tiny.uns), tmp_path / 'a')
    with pytest.warns(LegacyGenePanelWarning,
                      match='reads the gene_panel metatoken'):
        embed_dataset(dataset, str(bundle), keep_special_tokens=True, **KW)
    batch = _first_batch(dataset, bundle)
    assert (batch['values'][:, GENE_PANEL_POSITION] == 18).all()
    # a model without it: no warning
    plain = tiny.bundle('112M')
    with warnings.catch_warnings():
        warnings.simplefilter('error', LegacyGenePanelWarning)
        embed_dataset(tiny.dataset(plain, include_special_tokens=True),
                      str(plain), keep_special_tokens=True, **KW)


def test_untrained_panels_pad_all_metatokens(tiny, registry_path, tmp_path):
    # the model was trained on the 40-gene panel only
    untrained = _bundle(tiny, registry_path, 'gp_untrained',
                        trained=[_panel_id(registry_path, 'ds1_b1')])
    dataset = _tokenize(untrained, tiny.adata(uns=tiny.uns), tmp_path / 'a')
    with pytest.warns(UserWarning, match=(
            r'40 rows of 1 batches get all their metatokens \(gene_panel, '
            r'batch\) padded .* did not see in training')):
        batch = _first_batch(dataset, untrained)
    for key in ('tokens', 'values', 'segments'):
        assert not batch[key][:, :len(SPECIAL)].any(), key
    # the embeddings are those of padded metatokens
    with pytest.warns(UserWarning, match='get all their metatokens'):
        kept = embed_dataset(dataset, str(untrained),
                             keep_special_tokens=True, **KW)
    padded = embed_dataset(dataset, str(untrained), **KW)
    for key in ('cell_emb', 'neighborhood_emb'):
        np.testing.assert_allclose(kept[key], padded[key], rtol=1e-5,
                                   atol=1e-6)
    # the pipeline records it
    with pytest.warns(UserWarning, match='get all their metatokens'):
        adata = _pipeline(untrained, tiny.adata(uns=tiny.uns),
                          tmp_path / 'pipeline', keep_special_tokens=True)
    record = adata.uns['terra_gene_panel']
    assert record['exact'] and not record['seen_in_training']
    assert record['value_fed'] == 0 and record['metatokens_padded']
    np.testing.assert_allclose(adata.obsm['cell_emb'], padded['cell_emb'],
                               rtol=1e-5, atol=1e-6)


def test_unknown_panels_pad_all_metatokens(tiny, registry_path, tmp_path):
    from terra.datasets.special_values import dataset_gene_panel_registry
    bundle = _bundle(tiny, registry_path, 'gp')
    registry = _registry(registry_path)
    # 30 of the 60 genes: no panel (Jaccard 0.75 with the 40-gene panel).
    # The data's batch is ds1_b1, a registry batch whose panel (40 genes)
    # the rows of a legacy corpus of ds1_b1 get: data tokenized with the
    # registry do not get it
    adata = tiny.adata(uns=dict(tiny.uns, batch='b1'))[:, :30].copy()
    with pytest.warns(UnknownGenePanelWarning, match='closest panel'):
        dataset = _tokenize(bundle, adata, tmp_path / 'a')
    assert set(np.asarray(dataset['gene_panel_value']).ravel()) == {0}
    assert dataset_gene_panel_registry(dataset) == ('registry',
                                                    registry.sha256)
    with pytest.warns(UserWarning, match=(
            r'get all their metatokens \(gene_panel, batch\) padded .* '
            r'were tokenized with the registry, and their genes matched '
            r'none of its panels')):
        batch = _first_batch(dataset, bundle)
    for key in ('tokens', 'values', 'segments'):
        assert not batch[key][:, :len(SPECIAL)].any(), key
    with pytest.warns(UserWarning, match='get all their metatokens'):
        kept = embed_dataset(dataset, str(bundle), keep_special_tokens=True,
                             **KW)
    padded = embed_dataset(dataset, str(bundle), **KW)
    np.testing.assert_allclose(kept['cell_emb'], padded['cell_emb'],
                               rtol=1e-5, atol=1e-6)
    # the pipeline feeds and records the same
    with pytest.warns(UserWarning, match='get all their metatokens'):
        out = _pipeline(bundle, adata, tmp_path / 'pipeline',
                        keep_special_tokens=True)
    record = out.uns['terra_gene_panel']
    assert record['value'] == record['value_fed'] == 0
    assert record['metatokens_padded'] and not record['seen_in_training']
    assert record['panel_id'] == ''
    np.testing.assert_allclose(out.obsm['cell_emb'], padded['cell_emb'],
                               rtol=1e-5, atol=1e-6)
    # a legacy corpus row of ds1_b1 stored with 0 gets the batch's panel
    from terra.tokenizers.gene_panels import model_lookup
    lookup = model_lookup(_config(tiny, registry_path), bundle,
                          _token_dict())
    item = {'gene_panel_value': np.array([0]),
            'batch_value': np.asarray(dataset[0]['batch_value']).reshape(1)}
    assert not lookup.with_stored('legacy')(item)
    assert int(item['gene_panel_value'][0]) == registry.panel_value(
        _panel_id(registry_path, 'ds1_b1'))
    # without a batch metatoken the row has no panel either
    config = _config(tiny, registry_path)
    config['meta']['special_tokens'] = ['gene_panel']
    no_batch = tiny.bundle('gp_no_batch', config)
    shutil.copyfile(registry_path, no_batch / REGISTRY_FILE_NAME)
    with pytest.warns(UnknownGenePanelWarning):
        dataset = _tokenize(no_batch, adata, tmp_path / 'b')
    with pytest.warns(UserWarning, match=(
            r'get all their metatokens \(gene_panel\) padded .* genes '
            r'matched none of its panels')):
        batch = _first_batch(dataset, no_batch)
    assert not batch['tokens'][:, 0].any()
    with pytest.warns(UserWarning, match='get all their metatokens'):
        kept = embed_dataset(dataset, str(no_batch),
                             keep_special_tokens=True, **KW)
    padded = embed_dataset(dataset, str(no_batch), **KW)
    np.testing.assert_allclose(kept['cell_emb'], padded['cell_emb'],
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('ratio', [None, 0.3])
def test_padded_rows_are_described_by_the_pad_ratio(tiny, registry_path,
                                                    tmp_path, ratio):
    # the model was trained on the 40-gene panel only, with or without
    # padded metatokens in training
    config = _config(tiny, registry_path,
                     trained=[_panel_id(registry_path, 'ds1_b1')])
    if ratio is not None:
        config.setdefault('mask', {})['special_token_pad_ratio'] = ratio
    bundle = tiny.bundle(f'gp_ratio_{ratio}', config)
    shutil.copyfile(registry_path, bundle / REGISTRY_FILE_NAME)
    dataset = _tokenize(bundle, tiny.adata(uns=tiny.uns), tmp_path / 'a')
    expected = (r'mask.special_token_pad_ratio 0\): these rows are embedded '
                r'out of its training distribution' if ratio is None
                else r'state training gives them .* this model: 0.3')
    with pytest.warns(UserWarning, match=expected):
        _first_batch(dataset, bundle)


def test_configs_without_training_panels_feed_every_panel(
        tiny, registry_path, tmp_path):
    bundle = _bundle(tiny, registry_path, 'gp_no_ids', trained=None)
    dataset = _tokenize(bundle, tiny.adata(uns=tiny.uns), tmp_path / 'a')
    with pytest.warns(UserWarning, match='every panel of the registry counts '
                                         'as trained'):
        batch = _first_batch(dataset, bundle)
    assert (batch['values'][:, GENE_PANEL_POSITION] == 19).all()


def test_metatoken_values_beyond_the_table(tiny, registry_path, tmp_path):
    # a table of 12 rows: the batch value 13 is outside it
    small = _bundle(tiny, None, 'gp_small', copy_registry=False,
                    n_special_values=10)
    with pytest.warns(LegacyGenePanelWarning):
        dataset = _tokenize(small, tiny.adata(uns=tiny.uns), tmp_path / 'a')
    with pytest.raises(ValueError, match=r'gene_panel up to 18, batch up to '
                                         r'13, but the table has 12 rows .* '
                                         r'Set data.n_special_values >= 17'):
        embed_dataset(dataset, str(small), keep_special_tokens=True, **KW)
    # padded metatokens are not checked
    embed_dataset(dataset, str(small), **KW)


def test_registry_copy_has_the_recorded_sha256(registry_path, tmp_path):
    registry = _registry(registry_path)
    registry.write_copy(tmp_path / 'copy.json')
    assert file_sha256(tmp_path / 'copy.json') == registry.sha256


@pytest.mark.parametrize('module', ['finetune', 'finetune_self_supervised'])
def test_finetuning_reads_the_registry_panels(tiny, registry_path, tmp_path,
                                              monkeypatch, module):
    import importlib

    from terra.datasets.cell_datasets import init_cell_dataset

    finetuning = importlib.import_module(f'terra.training.{module}')
    bundle = _bundle(tiny, registry_path, 'gp')
    dataset = _tokenize(bundle, tiny.adata(uns=tiny.uns), tmp_path / 'a')

    class Stop(Exception):
        pass

    captured = {}

    def spy(**kwargs):
        captured.update(kwargs)
        raise Stop

    monkeypatch.setattr(finetuning, 'init_cell_dataset', spy)
    args = {'model': {'pretrained_checkpoint_path': str(bundle)},
            'data': {'batch_size': 8, 'pin_memory': False, 'num_workers': 0},
            'finetune': {'keep_special_tokens': True}}
    with pytest.raises(Stop):
        if module == 'finetune':
            finetuning.finetune(args=args, train_adata=object(),
                                train_dataset=dataset, test_adata=object(),
                                test_dataset=dataset)
        else:
            finetuning.finetune_self_supervised(args=args, dataset=dataset)
    assert captured['gene_panel_lookup'] is not None
    item = init_cell_dataset(**captured)[0]
    assert int(item['values'][GENE_PANEL_POSITION]) == 19
