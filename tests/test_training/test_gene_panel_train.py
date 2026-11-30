"""
Training with a gene panel registry (``data.gene_panel_registry_path``):
``train()`` reads a corpus tokenized with the legacy size rule with the
registry's panel values, copies the registry into the run folder and records
its path, sha256 and the panels of the training rows in ``params.yaml``. The
metatoken values are checked against the special value table before
training starts. Without a registry nothing changes but a warning for models
that read the gene panel.
"""

import importlib
import sys
import types
import warnings

import pytest
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel

from terra.datasets.utils import prepare_dataset
from terra.tokenizers.gene_panels import (GenePanelRegistry,
                                          LegacyGenePanelWarning)

T = importlib.import_module('terra.training.train')

SPECIAL = ['gene_panel', 'batch']
# _add_special_seq prepends the metatokens in reverse config order
GENE_PANEL_POSITION = len(SPECIAL) - 1 - SPECIAL.index('gene_panel')
# params.yaml data keys of this config before the registry existed (c298f8c):
# the config's keys, the normalization file paths and the optional settings
# the dataset record adds
DATA_KEYS_WITHOUT_REGISTRY = {
    'dataset_name', 'token_dict_folder_path', 'tokenized_data_folder_path',
    'tokenizer_type', 'seq_len_cell', 'seq_len_neighborhood', 'n_segments',
    'sampling_strategy', 'batch_size', 'num_workers', 'pin_memory',
    'use_sampler', 'n_special_values', 'nz_spc',
    'precomputed_n_nonzero_tokens', 'rank_cell_norm_method',
    'rank_gene_norm_method', 'rank_count_norm_method',
    'count_cell_norm_method', 'count_gene_norm_method',
    'count_count_norm_method', 'norm_factor_file_path',
    'pf_targets_file_path', 'stable_rank_ties', 'rank_tie_break_norm_factor',
    'zero_expr_from_raw_counts', 'gcrd_basis_target_read_depth',
    'gcrd_target_read_depth_per_gene', 'seurat_loess_span',
    'eliminate_stored_zeros', 'pad_empty_neighbors', 'test_batch_ids'}
NEW_KEYS = {'gene_panel_registry_path', 'gene_panel_registry_sha256',
            'gene_panel_training_panel_ids'}
# The training-gene list record train() writes for every run (here
# 'unavailable': the norm factors have no record)
TRAINING_GENES_KEY = 'training_genes'


def _args(panel_corpus, folder, data=None, **overrides):
    args = {
        'data': dict(
            dataset_name='panels',
            token_dict_folder_path=str(panel_corpus.token_dictionary_path),
            tokenized_data_folder_path=str(
                panel_corpus.legacy_corpus('compact')),
            tokenizer_type='cell_graph', seq_len_cell=panel_corpus.seq,
            seq_len_neighborhood=panel_corpus.seq * panel_corpus.n_neighs,
            n_segments=panel_corpus.n_neighs + 1, sampling_strategy=None,
            batch_size=8, num_workers=0, pin_memory=False, use_sampler=True,
            n_special_values=129, nz_spc=True,
            precomputed_n_nonzero_tokens=None,
            rank_cell_norm_method=None, rank_gene_norm_method=None,
            rank_count_norm_method=None, count_cell_norm_method=None,
            count_gene_norm_method=None,
            count_count_norm_method='shifted_log',
            norm_factor_file_path=str(panel_corpus.norm_factor_path),
            test_batch_ids=list(panel_corpus.heldout)),
        'meta': dict(
            add_cls=False, gt_type='combined', count_encoding='value_bins',
            n_value_bins=20, cell_pos_enc='segment', enc_depth=1,
            enc_emb_dim=16, pred_depth=1, pred_emb_dim=8, num_heads=2,
            mlp_ratio=4, special_tokens=list(SPECIAL), use_bfloat16=False,
            use_flash_attention=True, use_layer_norm=True, new_spc=True,
            predict_gene=True, pos_learnable=False),
        'mask': dict(
            n_contexts=1, n_targets=1, block_masking=True,
            cell_masking=False, context_mask_size=200, target_mask_size=50,
            per_block_mask_ratio=0.6, sample_segments=True,
            targets_list=None),
        'optimization': dict(
            warmup=1, epochs=1, ema=[0.9995, 1.0], start_lr=1e-6, lr=6e-5,
            final_lr=1e-6, weight_decay=0.04, final_weight_decay=0.4,
            ipe_scale=1.25, clip_grad=2.0),
        'state': dict(
            log_freq=1, checkpoint_freq=1, write_tag='terra',
            folder_path=str(folder), load_checkpoint=False,
            read_checkpoint=None, checkpoint_freq_iter=10**9),
    }
    args['data'].update(data or {})
    for section, values in overrides.items():
        args.setdefault(section, {}).update(values)
    return args


@pytest.fixture
def run_train(tmp_path, monkeypatch, panel_corpus):
    """
    Return a function that runs ``train`` on the panel corpus and reports
    the logged payloads and the items given to the model (the gene panel
    value of the metatoken and of the metadata).
    """
    precision = torch.get_float32_matmul_precision()
    backend_flags = (torch.backends.cudnn.deterministic,
                     torch.backends.cudnn.benchmark,
                     torch.backends.cuda.matmul.allow_tf32,
                     torch.backends.cudnn.allow_tf32)
    monkeypatch.setattr(T, 'DistributedDataParallel', lambda module, **kw: (
        DistributedDataParallel(module, **{
            k: v for k, v in kw.items()
            if k not in ('device_ids', 'output_device')})))
    dist.init_process_group('gloo', init_method=f"file://{tmp_path / 'pg'}",
                            rank=0, world_size=1)

    class RecordingCollator(T.BlockMaskCollator):
        seen = []

        def __call__(self, batch):
            for item in batch:
                RecordingCollator.seen.append((
                    int(item['values'][GENE_PANEL_POSITION]),
                    int(item['gene_panel_value']),
                    int(item['batch_value'])))
            return super().__call__(batch)

    monkeypatch.setattr(T, 'BlockMaskCollator', RecordingCollator)

    def run(data=None, dataset=None, folder='run', **overrides):
        folder = tmp_path / folder
        folder.mkdir(exist_ok=True)
        args = _args(panel_corpus, folder, data, **overrides)
        if dataset is None:
            dataset = prepare_dataset(args, train_mode=True)[0]
        result = {'logged': [], 'args': args, 'folder': folder}
        RecordingCollator.seen = result['seen'] = []
        monkeypatch.setitem(sys.modules, 'wandb', types.SimpleNamespace(
            log=lambda payload, **kw: result['logged'].append(payload)))
        T.train(args, train_dataset=dataset, save_folder_path=str(folder),
                LOCAL_RANK=0, WORLD_RANK=0)
        with open(folder / 'params.yaml') as f:
            result['params'] = yaml.safe_load(f)
        return result

    yield run
    dist.destroy_process_group()
    torch.set_float32_matmul_precision(precision)
    (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
     torch.backends.cuda.matmul.allow_tf32,
     torch.backends.cudnn.allow_tf32) = backend_flags


def _panel_values(panel_corpus, registry):
    """Registry value per batch value."""
    return {panel_corpus.batch_value(key): panel['value']
            for panel in registry.panels for key in panel['batches']}


def test_training_reads_the_registry_panels(run_train, panel_corpus):
    path = panel_corpus.registry_path()
    registry = GenePanelRegistry.load(path, panel_corpus.token_dict)
    result = run_train(data={'gene_panel_registry_path': str(path)})
    data = result['params']['data']
    assert data['gene_panel_registry_path'] == str(path)
    assert data['gene_panel_registry_sha256'] == registry.sha256
    copied = result['folder'] / 'gene_panel_registry.json'
    assert copied.read_bytes() == path.read_bytes()
    # the model is fed the panel of each row's batch
    values = _panel_values(panel_corpus, registry)
    assert result['seen']
    for slot, metadata, batch in result['seen']:
        assert slot == metadata == values[batch]
    assert all(torch.isfinite(torch.tensor(p['loss']))
               for p in result['logged'] if 'loss' in p)


def test_training_panels_are_recorded(run_train, panel_corpus):
    registry = panel_corpus.registry()
    result = run_train(
        data={'gene_panel_registry_path': str(panel_corpus.registry_path())})
    panel_b = next(p['id'] for p in registry.panels
                   if '8_b0' in p['batches'])
    # 8_b0 (the only batch of panel B) and 7_b1 are held out
    assert result['params']['data']['gene_panel_training_panel_ids'] == sorted(
        set(registry.panel_ids) - {panel_b})


def test_epoch_splits_record_the_union_of_their_panels(run_train,
                                                       panel_corpus):
    registry = panel_corpus.registry()
    args = _args(panel_corpus, panel_corpus.root)
    args['data'].pop('test_batch_ids')
    dataset = prepare_dataset(args, train_mode=False)[0]
    keys = ['_'.join(c.split('_')[:2]) for c in dataset['cell_id']]
    splits = [dataset.select([i for i, k in enumerate(keys) if k == key][:16])
              for key in ('7_b0', '13_b0')]
    splits = [split.remove_columns(['cell_id']) for split in splits]
    result = run_train(
        dataset=splits, optimization={'epochs': 2},
        data={'gene_panel_registry_path': str(panel_corpus.registry_path())})
    expected = sorted(p['id'] for p in registry.panels
                      if {'7_b0', '13_b0'} & set(p['batches']))
    assert result['params']['data']['gene_panel_training_panel_ids'] == (
        expected)


def test_without_registry_training_is_unchanged(run_train, panel_corpus):
    with pytest.warns(LegacyGenePanelWarning, match='legacy size rule'):
        result = run_train()
    data = result['params']['data']
    assert set(data) == DATA_KEYS_WITHOUT_REGISTRY | {TRAINING_GENES_KEY}
    assert data[TRAINING_GENES_KEY]['status'] == 'unavailable'
    assert not (NEW_KEYS & set(data))
    assert not (result['folder'] / 'gene_panel_registry.json').exists()
    # the stored legacy values are fed (8_b0 and 7_b1 are held out)
    legacy = {panel_corpus.batch_value(key): value for key, value in {
        '7_b0': 108, '9_b0': 0, '10_b0': 107, '11_b0': 107, '12_b0': 107,
        '12_b1': 108, '13_b0': 108, '13_b1': 0, '13_b2': 109, '14_b0': 105,
        '14_b1': 106}.items()}
    for slot, metadata, batch in result['seen']:
        assert slot == metadata == legacy[batch]


def test_a_model_without_the_gene_panel_does_not_warn(run_train,
                                                      panel_corpus):
    with warnings.catch_warnings():
        warnings.simplefilter('error', LegacyGenePanelWarning)
        result = run_train(meta={'special_tokens': ['batch']})
    assert not (NEW_KEYS & set(result['params']['data']))


def test_table_too_small_for_the_registry(run_train, panel_corpus):
    with pytest.raises(ValueError, match=(
            r'gene_panel up to 130, but the table has 130 rows .* Set '
            r'data.n_special_values >= 129 \(the gene panel registry needs '
            r'>= 129\)')):
        run_train(data={
            'gene_panel_registry_path': str(panel_corpus.registry_path()),
            'n_special_values': 128})
    # without a registry, the stored values (up to 122) fit
    with pytest.raises(ValueError, match=r'batch up to 122'):
        run_train(data={'n_special_values': 100})


def test_registry_hash_and_resume_checks(run_train, panel_corpus, tmp_path):
    path = str(panel_corpus.registry_path())
    with pytest.raises(ValueError, match='gene_panel_registry_path is not'):
        run_train(data={'gene_panel_registry_sha256': 'ab' * 32})
    with pytest.raises(ValueError, match='the file changed'):
        run_train(data={'gene_panel_registry_path': path,
                        'gene_panel_registry_sha256': 'ab' * 32})
    # resuming into a run folder that holds another registry
    other = panel_corpus.registry_path(jaccard_threshold='0.98')
    folder = tmp_path / 'resumed'
    folder.mkdir()
    (folder / 'gene_panel_registry.json').write_bytes(other.read_bytes())
    with pytest.raises(ValueError, match='holds a gene_panel_registry.json '
                                         'with another sha256'):
        run_train(folder='resumed',
                  data={'gene_panel_registry_path': path})


def test_data_tokenized_with_another_registry_is_refused(run_train,
                                                         panel_corpus):
    corpus = str(panel_corpus.registry_corpus('compact'))
    other = str(panel_corpus.registry_path(jaccard_threshold='0.98'))
    with pytest.raises(ValueError, match='tokenized with gene panel registry'):
        run_train(data={'tokenized_data_folder_path': corpus,
                        'gene_panel_registry_path': other})
    with pytest.raises(ValueError, match='without a registry'):
        run_train(data={'tokenized_data_folder_path': corpus})
    # with its own registry it trains
    result = run_train(data={
        'tokenized_data_folder_path': corpus,
        'gene_panel_registry_path': str(panel_corpus.registry_path())})
    assert result['params']['data']['gene_panel_registry_sha256']


def test_rank_models_refuse_a_registry(run_train, panel_corpus):
    with pytest.raises(ValueError, match="cannot be used with gt_type 'rank'"):
        run_train(meta={'gt_type': 'rank'}, data={
            'gene_panel_registry_path': str(panel_corpus.registry_path())})


def test_reconcile_refuses_data_of_another_registry(panel_corpus, tmp_path):
    from terra.tokenizers.params import reconcile_tokenizer_params

    registry = panel_corpus.registry()
    corpus = str(panel_corpus.registry_corpus('compact'))
    data = dict(_args(panel_corpus, tmp_path, {
        'tokenized_data_folder_path': corpus})['data'],
        pf_targets_file_path=None)
    reconcile_tokenizer_params(dict(
        data, gene_panel_registry_sha256=registry.sha256))
    with pytest.raises(ValueError, match=(
            'gene_panel_registry: the dataset was tokenized with gene panel '
            f'registry {registry.sha256[:12]}, the config gives ababab')):
        reconcile_tokenizer_params(dict(
            data, gene_panel_registry_sha256='ab' * 32))
    with pytest.raises(ValueError, match='the config gives none'):
        reconcile_tokenizer_params(dict(data))
    # a legacy corpus is read with any registry (its values are remapped)
    legacy = dict(_args(panel_corpus, tmp_path)['data'],
                  pf_targets_file_path=None)
    reconcile_tokenizer_params(dict(
        legacy, gene_panel_registry_sha256=registry.sha256))
