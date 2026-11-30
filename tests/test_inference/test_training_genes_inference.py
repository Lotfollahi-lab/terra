"""
Inference restricted to a model's training genes
(``terra.tokenizers.training_genes``): a model folder with
``training_genes.json`` leaves the other genes out of new data at
tokenization and out of tokenized data at embedding, warns about them and
records them; a model folder without it (the released models) runs as
before unless a list is passed.
"""

import copy
import json
import pickle
import warnings

import numpy as np
import pytest
import yaml

from terra import (embed_dataset, get_gene_embed, harmonize_adata,
                   harmonize_tokenize_embed_pipeline, infer, tokenize_adata)
from terra.tokenizers.training_genes import (
    TRAINING_GENES_FILE, UNS_KEY, WARNING_PREFIX, excluded_training_genes,
    genes_sha256, write_training_genes)

KW = dict(batch_size=8, num_workers=0)
GENES = [f'ENSG{i + 1:011d}' for i in range(60)]   # the toy vocabulary
TRAINED = [g for i, g in enumerate(GENES) if i % 3 != 1]
UNTRAINED = [g for g in GENES if g not in TRAINED]


def _list_bundle(tiny, name, config=None, genes=TRAINED, record=True,
                 **data):
    """A model folder of a model trained with a training-gene list."""
    config = copy.deepcopy(config or tiny.configs['112M'])
    config['data'].update(data)
    bundle = tiny.bundle(name, config)
    path = bundle / TRAINING_GENES_FILE
    if not path.exists():
        content = write_training_genes(path, genes,
                                       source={'method': 'explicit'})
        if record:
            config['data']['training_genes'] = {
                'status': 'written', 'file': TRAINING_GENES_FILE,
                'path': str(path), 'sha256': content['genes_sha256'],
                'n_genes': content['n_genes'], 'source': 'explicit'}
            with open(bundle / 'model_config.yaml', 'w') as f:
                yaml.safe_dump(config, f)
    return bundle


def _harmonized(tiny, bundle, seed=0, n_cells=40):
    return harmonize_adata(
        tiny.adata(n_cells=n_cells, seed=seed, uns=tiny.uns),
        gene_mapping_dict_file_path=str(bundle / 'ensembl_dictionary.pkl'),
        min_genes_per_cell=0, min_cells_per_gene=0)


def _tokenize(bundle, adata, cache, **kwargs):
    return tokenize_adata(adata, model_folder_path=str(bundle),
                          cache_directory_path=str(cache), nproc=1,
                          processing_mode='sequential', **kwargs)


def _pipeline(bundle, adata, cache, **kwargs):
    kwargs.setdefault('sample_key', None)
    return harmonize_tokenize_embed_pipeline(
        adata=adata, batch_key='batch', model_folder_path=str(bundle),
        cache_directory_path=str(cache), nproc=1,
        processing_mode='sequential', **KW, **kwargs)


def _token_ids(bundle, genes):
    with open(bundle / 'token_dictionary.pkl', 'rb') as f:
        token_dict = pickle.load(f)
    return {token_dict[g] for g in genes}


def _table(dataset):
    return dataset.with_format(None).data.table


def _warnings_about_genes(caught):
    return [str(w.message) for w in caught if WARNING_PREFIX in str(w.message)]


def _renamed(adata):
    """`adata` with the untrained genes renamed to ids outside the vocabulary."""
    renamed = adata.copy()
    renamed.var['ensembl_id'] = [
        g if g in TRAINED else f'NOTINVOCAB{j}'
        for j, g in enumerate(adata.var['ensembl_id'])]
    return renamed


def _n_cells(adata, gene):
    column = list(adata.var['ensembl_id']).index(gene)
    return int((np.asarray(adata.X[:, column].todense()
                           if hasattr(adata.X, 'todense')
                           else adata.X[:, column]) > 0).sum())


# --------------------------------------------------------------------------
# New data (tokenizer stage)
# --------------------------------------------------------------------------

def test_new_data_warn_and_leave_out_the_untrained_genes(tiny, tmp_path):
    bundle = _list_bundle(tiny, 'tg')
    harmonized = _harmonized(tiny, bundle)
    with pytest.warns(UserWarning, match=(
            r"^20 of 60 genes in this dataset were not present in the "
            r"model's training data and are excluded: ")):
        dataset = _tokenize(bundle, harmonized, tmp_path / 'a')
    tokens = set(np.asarray(dataset['gene_tokens']).ravel().tolist()) - {0}
    assert not tokens & _token_ids(bundle, UNTRAINED)
    assert tokens <= _token_ids(bundle, TRAINED)
    # Equal to tokenizing the data with the untrained genes renamed
    renamed = _tokenize(bundle, _renamed(harmonized), tmp_path / 'b',
                        training_genes=None)
    assert _table(dataset).equals(_table(renamed))
    # The full list
    report = excluded_training_genes(harmonized, bundle)
    assert set(report.excluded_genes) == set(UNTRAINED)
    assert report.n_dataset_genes == 60
    assert list(report.excluded_genes_n_cells) == [
        _n_cells(harmonized, g) for g in report.excluded_genes]
    # Embedding the restricted data leaves nothing more out
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        auto = embed_dataset(dataset, str(bundle), **KW)
    assert not _warnings_about_genes(caught)
    off = embed_dataset(dataset, str(bundle), training_genes=None, **KW)
    for key in auto:
        np.testing.assert_array_equal(auto[key], off[key])


def test_pipeline_with_a_training_gene_list(tiny, tmp_path):
    bundle = _list_bundle(tiny, 'tg')
    adata = tiny.adata(uns=tiny.uns)
    harmonized_path = tmp_path / 'harmonized.h5ad'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = _pipeline(bundle, adata, tmp_path / 'cache',
                        harmonized_adata_save_path=harmonized_path,
                        save_dataset_path=tmp_path / 'dataset')
    messages = _warnings_about_genes(caught)
    assert len(messages) == 1
    assert messages[0].startswith('20 of 60 genes in this dataset')
    assert str(tmp_path / 'harmonized_excluded_genes.tsv') in messages[0]
    record = out.uns[UNS_KEY]
    assert record['applied'] and record['stage'] == 'tokenizer'
    assert record['list_sha256'] == genes_sha256(TRAINED)
    assert record['list_source'] == 'model_folder'
    assert record['n_training_genes'] == 40
    assert record['n_dataset_genes'] == 60
    assert record['n_excluded_genes'] == 20
    assert set(record['excluded_genes']) == set(UNTRAINED)
    assert list(record['excluded_genes_n_cells']) == [
        _n_cells(out, g) for g in record['excluded_genes']]
    assert record['excluded_genes_file'] == str(
        tmp_path / 'harmonized_excluded_genes.tsv')
    # Side files: next to the harmonized data and in the dataset folder
    lines = (tmp_path / 'harmonized_excluded_genes.tsv').read_text(
        ).splitlines()
    assert lines[0] == 'ensembl_id\tgene_name\tn_cells' and len(lines) == 21
    assert (tmp_path / 'dataset' / 'terra_excluded_genes.tsv').read_text(
        ).splitlines() == lines
    report = json.loads((tmp_path / 'dataset'
                         / 'terra_training_genes_report.json').read_text())
    assert report['excluded_genes'] == list(record['excluded_genes'])
    import anndata as ad
    saved = ad.read_h5ad(harmonized_path)
    assert list(saved.uns[UNS_KEY]['excluded_genes']) == list(
        record['excluded_genes'])
    from datasets import load_from_disk
    saved_dataset = load_from_disk(str(tmp_path / 'dataset'))
    tokens = set(np.asarray(saved_dataset['gene_tokens']).ravel().tolist())
    assert not tokens & _token_ids(bundle, UNTRAINED)
    # The embeddings are those of the data with the untrained genes renamed
    oracle = _tokenize(bundle, _renamed(_harmonized(tiny, bundle)),
                       tmp_path / 'oracle', training_genes=None)
    expected = embed_dataset(oracle, str(bundle), training_genes=None, **KW)
    for key, value in expected.items():
        np.testing.assert_array_equal(out.obsm[key], value)


def test_pipeline_warns_once_for_all_samples(tiny, tmp_path):
    bundle = _list_bundle(tiny, 'tg')
    adata = tiny.adata(n_cells=40, uns=tiny.uns)
    adata.obs['sample'] = ['S1'] * 20 + ['S2'] * 20
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = _pipeline(bundle, adata, tmp_path / 'cache', sample_key='sample')
    assert len(_warnings_about_genes(caught)) == 1
    assert out.uns[UNS_KEY]['n_excluded_genes'] == 20


# --------------------------------------------------------------------------
# Models without a list: unchanged, unless a list is passed
# --------------------------------------------------------------------------

@pytest.mark.parametrize('layout', ['112M', '96M'])
def test_released_layouts_are_unchanged(tiny, tmp_path, layout):
    bundle = tiny.bundle(layout)
    harmonized = _harmonized(tiny, bundle)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        auto = _tokenize(bundle, harmonized, tmp_path / 'auto')
        auto_embeddings = embed_dataset(auto, str(bundle), **KW)
        pipeline_auto = _pipeline(bundle, tiny.adata(uns=tiny.uns),
                                  tmp_path / 'p_auto')
    assert not _warnings_about_genes(caught)
    off = _tokenize(bundle, harmonized, tmp_path / 'off', training_genes=None)
    assert _table(auto).equals(_table(off))
    off_embeddings = embed_dataset(off, str(bundle), training_genes=None,
                                   **KW)
    for key in off_embeddings:
        np.testing.assert_array_equal(auto_embeddings[key],
                                      off_embeddings[key])
    pipeline_off = _pipeline(bundle, tiny.adata(uns=tiny.uns),
                             tmp_path / 'p_off', training_genes=None)
    assert UNS_KEY not in pipeline_auto.uns
    assert set(pipeline_auto.uns) == set(pipeline_off.uns)
    assert set(pipeline_auto.obsm) == set(pipeline_off.obsm)
    for key in pipeline_off.obsm:
        np.testing.assert_array_equal(pipeline_auto.obsm[key],
                                      pipeline_off.obsm[key])


def test_explicit_list_on_a_model_without_one(tiny, tmp_path):
    bundle = tiny.bundle('96M')
    (tmp_path / 'trained.txt').write_text('\n'.join(TRAINED) + '\n')
    with pytest.warns(UserWarning, match='^20 of 60 genes'):
        out = _pipeline(bundle, tiny.adata(uns=tiny.uns), tmp_path / 'cache',
                        training_genes=tmp_path / 'trained.txt')
    record = out.uns[UNS_KEY]
    assert record['applied'] and record['list_source'] == 'explicit'
    assert record['list_path'] == str(tmp_path / 'trained.txt')
    # The tokenized data hold no untrained gene
    harmonized = _harmonized(tiny, bundle)
    dataset = _tokenize(bundle, harmonized, tmp_path / 't', training_genes=str(
        tmp_path / 'trained.txt'), warn_excluded_genes=False)
    tokens = set(np.asarray(dataset['gene_tokens']).ravel().tolist())
    assert not tokens & _token_ids(bundle, UNTRAINED)


def test_none_turns_a_models_list_off(tiny, tmp_path):
    bundle = _list_bundle(tiny, 'tg')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = _pipeline(bundle, tiny.adata(uns=tiny.uns), tmp_path / 'cache',
                        training_genes=None)
    assert not _warnings_about_genes(caught)
    record = out.uns[UNS_KEY]
    assert not record['applied'] and 'training_genes=None' in record['reason']
    # The same weights without a list (both folders are written with seed 0)
    plain = _pipeline(tiny.bundle('112M'), tiny.adata(uns=tiny.uns),
                      tmp_path / 'plain')
    for key in plain.obsm:
        np.testing.assert_array_equal(out.obsm[key], plain.obsm[key])


# --------------------------------------------------------------------------
# Tokenized data (dataset stage)
# --------------------------------------------------------------------------

def _refill_config(tiny):
    # Rows tokenized with 32 genes per segment, read as 16. Tied genes are
    # ordered by token id: with numpy's unstable sort (the default, as the
    # released models), a tokenization without the untrained genes may order
    # tied genes differently than the stored rows
    config = copy.deepcopy(tiny.configs['112M'])
    config['data'].update(model_input_size=128, tokenized_seq_len_cell=32,
                          stable_rank_ties=True)
    return config


def _short_rows(dataset, drop_ids, stride, read):
    """Rows with a full stored segment that keeps fewer than `read` genes."""
    rows = np.asarray(dataset.with_format('numpy')['gene_tokens'])
    out = []
    for row in rows:
        segments = row.reshape(-1, stride)
        full = segments[:, -1] != 0
        kept = np.array([sum(int(t not in drop_ids) for t in s)
                         for s in segments])
        out.append(bool((full & (kept < read)).any()))
    return np.array(out)


def test_tokenized_data_are_refilled_from_the_stored_genes(tiny, tmp_path):
    config = _refill_config(tiny)
    plain = tiny.bundle('refill', config)
    bundle = _list_bundle(tiny, 'refill_tg', config)
    harmonized = _harmonized(tiny, plain, n_cells=60, seed=3)
    unrestricted = _tokenize(plain, harmonized, tmp_path / 'u')
    with pytest.warns(UserWarning, match=r'^20 of 60 genes'):
        restricted = _tokenize(bundle, harmonized, tmp_path / 'r')
    with pytest.warns(UserWarning, match=r'^20 of 60 genes') as caught:
        dropped = embed_dataset(unrestricted, str(bundle), **KW)
    reference = embed_dataset(restricted, str(bundle), training_genes=None,
                              **KW)
    short = _short_rows(unrestricted, _token_ids(bundle, UNTRAINED), 32, 16)
    assert (~short).sum() > 0
    for key in reference:
        np.testing.assert_array_equal(dropped[key][~short],
                                      reference[key][~short])
    assert 'read segments' not in str(caught[0].message) or short.any()


def test_infer_on_a_run_folder_with_a_list(tiny, tmp_path):
    config = _refill_config(tiny)
    plain = tiny.bundle('refill', config)
    bundle = _list_bundle(tiny, 'refill_tg', config)
    harmonized = _harmonized(tiny, plain)
    dataset = _tokenize(plain, harmonized, tmp_path / 'u')
    raw = tmp_path / 'raw'
    raw.mkdir()
    harmonized.write_h5ad(raw / 'S1.h5ad')
    with open(bundle / 'model_config.yaml') as f:
        args = yaml.safe_load(f)
    args['data'].update({
        'token_dict_folder_path': str(bundle / 'token_dictionary.pkl'),
        'raw_data_folder_path': str(raw), 'batch_size': 8,
        'pin_memory': False, 'num_workers': 0})
    args['state'] = {'read_checkpoint': 'model_checkpoint.pt',
                     'write_tag': 'terra'}
    with pytest.warns(UserWarning, match=r'^20 of 60 genes'):
        adata = infer(args=args, dataset=dataset,
                      load_folder_path=str(bundle))
    record = adata.uns[UNS_KEY]
    assert record['applied'] and record['stage'] == 'dataset'
    assert record['list_sha256'] == genes_sha256(TRAINED)
    assert set(record['excluded_genes']) == set(UNTRAINED)
    assert record['window'] == 32 and record['seq_len_cell'] == 16
    assert record['n_rows'] == len(dataset)
    expected = embed_dataset(dataset, str(bundle), **KW)
    for name in ('cell_emb', 'neighborhood_emb'):
        np.testing.assert_allclose(adata.obsm[f'{name}_layer_2'],
                                   expected[name], rtol=1e-5, atol=1e-6)
    # Off: the run's list is recorded as not applied
    off = infer(args=args, dataset=dataset, load_folder_path=str(bundle),
                training_genes=None)
    assert not off.uns[UNS_KEY]['applied']
    # A run without a list: no record
    plain_args = copy.deepcopy(args)
    del plain_args['data']['training_genes']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        without = infer(args=plain_args, dataset=dataset,
                        load_folder_path=str(plain))
    assert UNS_KEY not in without.uns
    assert not _warnings_about_genes(caught)


def test_the_recorded_list_must_be_in_the_model_folder(tiny, tmp_path):
    bundle = _list_bundle(tiny, 'tg_missing')
    dataset = tiny.dataset(tiny.bundle('112M'))
    with open(bundle / 'model_config.yaml') as f:
        config = yaml.safe_load(f)
    (bundle / TRAINING_GENES_FILE).unlink()
    with pytest.raises(ValueError, match='Copy training_genes.json'):
        embed_dataset(dataset, str(bundle), **KW)
    # Another list than the recorded one
    write_training_genes(bundle / TRAINING_GENES_FILE, TRAINED[:10],
                         source={'method': 'explicit'})
    with pytest.raises(ValueError, match='not the training-gene list'):
        embed_dataset(dataset, str(bundle), **KW)
    # Turned off, the model runs with all genes
    output = embed_dataset(dataset, str(bundle), training_genes=None, **KW)
    assert np.isfinite(output['cell_emb']).all()
    assert config['data']['training_genes']['status'] == 'written'


def test_requested_untrained_genes_get_no_embedding(tiny, tmp_path):
    bundle = _list_bundle(tiny, 'tg')
    dataset = tiny.dataset(tiny.bundle('112M'))
    with pytest.warns(UserWarning, match=(
            f'1 requested cell genes were not present in the model.s '
            f'training data and get no embedding: {UNTRAINED[0]}')):
        out = get_gene_embed(dataset, str(bundle),
                             cell_gene_ensembl_id=[TRAINED[0], UNTRAINED[0]],
                             **KW)
    assert f'cell_emb_gene{TRAINED[0]}' in out
    assert f'cell_emb_gene{UNTRAINED[0]}' not in out
