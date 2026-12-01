"""
``train()`` writes the run's training-gene list (``training_genes.json``,
``terra.tokenizers.training_genes``) into the run folder and records it in
``params.yaml`` (``data.training_genes``): derived from the train-only norm
factors and their record, or an explicit list. A list that cannot be derived
does not stop training (status 'unavailable', with a warning), and a resumed
run never changes its list.
"""

import importlib
import json
import pickle
import sys
import types
import warnings

import pandas as pd
import pytest
import torch
import torch.distributed as dist
import yaml
from datasets import Dataset
from torch.nn.parallel import DistributedDataParallel

from terra.tokenizers.training_genes import (TRAINING_GENES_FILE,
                                             genes_sha256,
                                             read_training_genes)

T = importlib.import_module('terra.training.train')

SEQ_LEN_CELL, N_SEGMENTS, N_CELLS, BATCH_SIZE = 8, 4, 32, 8
VOCAB = 700
# Token ids 107.. are genes; the dataset uses ids 107..606
GENE_IDS = range(107, VOCAB)


def gene(token_id):
    return f'ENSG{token_id:011d}'


# Genes expressed in the training cells (the others are probed only)
EXPRESSED = [gene(i) for i in range(107, 607) if i % 2 == 0]


def _dataset() -> Dataset:
    rng = torch.Generator().manual_seed(4)
    rows = {'gene_tokens': [], 'gene_expr': [], 'n_nonzero_tokens': [],
            'batch_value': [], 'cell_id': []}
    for cell in range(N_CELLS):
        tokens, values = [], []
        for _ in range(N_SEGMENTS):
            n = int(torch.randint(3, SEQ_LEN_CELL + 1, (1,), generator=rng))
            tokens += (torch.randperm(500, generator=rng)[:n] + 107).tolist()
            tokens += [0] * (SEQ_LEN_CELL - n)
            values += sorted(torch.randint(1, 50, (n,), generator=rng)
                             .float().tolist(), reverse=True)
            values += [0.0] * (SEQ_LEN_CELL - n)
        rows['gene_tokens'].append(tokens)
        rows['gene_expr'].append(values)
        rows['n_nonzero_tokens'].append(sum(t != 0 for t in tokens))
        rows['batch_value'].append([5])
        rows['cell_id'].append(f'cell_{cell}')
    dataset = Dataset.from_dict(rows)
    dataset.set_format(type='torch',
                       columns=[c for c in rows if c != 'cell_id'],
                       output_all_columns=True)
    return dataset


def _norm_factors(folder, record=True, n_cells=N_CELLS,
                  excluded=('9_batch0', '9_batch1')):
    rows = []
    for i in range(107, 607):
        expressed = gene(i) in EXPRESSED
        rows.append({'gene_id': gene(i),
                     'n_cells': 40 if expressed else 0,
                     'n_nonzero_cells': 3 if expressed else 0,
                     'n_probing_cells': 40,
                     'tie_break_mean': 0.1 + i / 1000 if expressed else 5.0})
    path = folder / 'cohort_train_norm_factors.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    if record:
        path.with_suffix('.json').write_text(json.dumps({
            'n_cells': n_cells, 'excluded_batch_ids': list(excluded),
            'tie_break_mean_fill': 5.0}))
    return path


def _args(folder, token_dict_path, data):
    args = {
        'data': dict(
            dataset_name='synthetic', token_dict_folder_path=token_dict_path,
            tokenizer_type='cell_graph', seq_len_cell=SEQ_LEN_CELL,
            seq_len_neighborhood=SEQ_LEN_CELL * (N_SEGMENTS - 1),
            n_segments=N_SEGMENTS, sampling_strategy=None,
            batch_size=BATCH_SIZE, num_workers=0, pin_memory=False,
            use_sampler=True, n_special_values=16, nz_spc=True,
            precomputed_n_nonzero_tokens=None,
            val_batch_ids=['9_batch0'], test_batch_ids=['9_batch1']),
        'meta': dict(
            add_cls=False, gt_type='combined', count_encoding='value_bins',
            n_value_bins=20, cell_pos_enc='segment', enc_depth=1,
            enc_emb_dim=16, pred_depth=1, pred_emb_dim=8, num_heads=2,
            mlp_ratio=4, special_tokens=['batch'], use_bfloat16=False,
            use_flash_attention=True, use_layer_norm=True, new_spc=True,
            predict_gene=True, pos_learnable=False),
        'mask': dict(
            n_contexts=1, n_targets=1, block_masking=True, cell_masking=False,
            context_mask_size=200, target_mask_size=50,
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
    args['data'].update(data)
    return args


@pytest.fixture
def run_train(tmp_path, monkeypatch):
    """Run ``train`` with `data` overrides; returns the run folder and the
    saved params.yaml."""
    precision = torch.get_float32_matmul_precision()
    backend_flags = (torch.backends.cudnn.deterministic,
                     torch.backends.cudnn.benchmark,
                     torch.backends.cuda.matmul.allow_tf32,
                     torch.backends.cudnn.allow_tf32)
    monkeypatch.setattr(T, 'DistributedDataParallel', lambda module, **kw: (
        DistributedDataParallel(module, **{
            k: v for k, v in kw.items()
            if k not in ('device_ids', 'output_device')})))
    monkeypatch.setitem(sys.modules, 'wandb',
                        types.SimpleNamespace(log=lambda *a, **k: None))
    dist.init_process_group('gloo', init_method=f"file://{tmp_path / 'pg'}",
                            rank=0, world_size=1)
    token_dict_path = tmp_path / 'token_dictionary.pkl'
    with open(token_dict_path, 'wb') as f:
        pickle.dump({(gene(i) if i in GENE_IDS else f't{i}'): i
                     for i in range(VOCAB)}, f)

    def run(data=None, dataset=None, folder='run', resume=False, epochs=1):
        folder = tmp_path / folder
        folder.mkdir(exist_ok=True)
        args = _args(folder, str(token_dict_path), data or {})
        # A resume reads <folder>/terra-latest.pth.tar
        args['state']['load_checkpoint'] = resume
        args['optimization']['epochs'] = epochs
        T.train(args, train_dataset=_dataset() if dataset is None else dataset,
                save_folder_path=str(folder), LOCAL_RANK=0, WORLD_RANK=0)
        with open(folder / 'params.yaml') as f:
            params = yaml.safe_load(f)
        return folder, params

    yield run
    dist.destroy_process_group()
    torch.set_float32_matmul_precision(precision)
    (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
     torch.backends.cuda.matmul.allow_tf32,
     torch.backends.cudnn.allow_tf32) = backend_flags


def _training_gene_warnings(caught):
    return [str(w.message) for w in caught
            if 'training-gene list' in str(w.message)
            or str(w.message).startswith('Training genes')]


def test_list_derived_from_the_train_only_norm_factors(run_train, tmp_path):
    path = _norm_factors(tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        folder, params = run_train({'norm_factor_file_path': str(path)})
    assert not _training_gene_warnings(caught)
    listed = read_training_genes(folder / TRAINING_GENES_FILE)
    assert listed.genes == set(EXPRESSED)
    record = params['data']['training_genes']
    assert record['status'] == 'written'
    assert record['sha256'] == genes_sha256(EXPRESSED) == listed.sha256
    assert record['n_genes'] == len(EXPRESSED)
    assert record['source'] == 'norm_factors'
    assert record['path'] == str((folder / TRAINING_GENES_FILE).resolve())
    source = listed.record['source']
    assert source['n_training_rows'] == source['n_training_cells'] == N_CELLS
    assert source['excluded_batch_ids'] == ['9_batch0', '9_batch1']
    assert source['notes'] == []
    assert len(listed.record['token_dictionary_sha256']) == 64


def test_no_record_no_list(run_train, tmp_path):
    path = _norm_factors(tmp_path, record=False)
    with pytest.warns(UserWarning, match='No training-gene list: .*19bf480e'):
        folder, params = run_train({'norm_factor_file_path': str(path)})
    assert not (folder / TRAINING_GENES_FILE).exists()
    record = params['data']['training_genes']
    assert record['status'] == 'unavailable'
    assert '19bf480e' in record['reason']
    assert (folder / 'terra-ep0.pth.tar').exists()


def test_more_training_rows_than_norm_factor_cells(run_train, tmp_path):
    path = _norm_factors(tmp_path, n_cells=N_CELLS - 1)
    with pytest.warns(UserWarning, match='more than'):
        folder, params = run_train({'norm_factor_file_path': str(path)})
    assert params['data']['training_genes']['status'] == 'unavailable'
    assert not (folder / TRAINING_GENES_FILE).exists()


def test_fewer_training_rows_give_the_superset_with_a_warning(run_train,
                                                              tmp_path):
    path = _norm_factors(tmp_path, n_cells=N_CELLS + 10)
    with pytest.warns(UserWarning, match='never saw'):
        folder, params = run_train({'norm_factor_file_path': str(path)})
    assert params['data']['training_genes']['status'] == 'written'
    assert read_training_genes(folder / TRAINING_GENES_FILE).genes == set(
        EXPRESSED)


def test_heldout_batches_missing_from_the_record(run_train, tmp_path):
    path = _norm_factors(tmp_path, excluded=('9_batch0',))
    with pytest.warns(UserWarning, match='did not train on'):
        _, params = run_train({'norm_factor_file_path': str(path)})
    assert params['data']['training_genes']['status'] == 'unavailable'


def test_explicit_list(run_train, tmp_path):
    (tmp_path / 'genes.txt').write_text(
        '\n'.join([gene(200), gene(201), 'ENSG99999999999']) + '\n')
    with pytest.warns(UserWarning, match="not in the model's vocabulary"):
        folder, params = run_train({
            'training_genes_file_path': str(tmp_path / 'genes.txt')})
    listed = read_training_genes(folder / TRAINING_GENES_FILE)
    assert listed.genes == {gene(200), gene(201)}
    record = params['data']['training_genes']
    assert record['status'] == 'written' and record['source'] == 'explicit'
    assert listed.record['source']['method'] == 'explicit'
    (tmp_path / 'outside.txt').write_text('ENSG99999999999\n')
    with pytest.raises(ValueError, match="no gene of the model's vocabulary"):
        run_train({'training_genes_file_path': str(tmp_path / 'outside.txt')},
                  folder='run2')


def test_disabled_and_no_norm_factors(run_train, tmp_path):
    path = _norm_factors(tmp_path)
    _, params = run_train({'norm_factor_file_path': str(path),
                           'derive_training_genes': False})
    assert params['data']['training_genes'] == {'status': 'disabled'}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        folder, params = run_train(folder='run2')
    # Nothing configured to derive from: no warning
    assert not _training_gene_warnings(caught)
    assert params['data']['training_genes']['status'] == 'unavailable'
    assert not (folder / TRAINING_GENES_FILE).exists()


def test_a_resumed_run_keeps_its_list(run_train, tmp_path):
    path = _norm_factors(tmp_path)
    folder, _ = run_train({'norm_factor_file_path': str(path)})
    written = (folder / TRAINING_GENES_FILE).read_bytes()
    folder, params = run_train({'norm_factor_file_path': str(path)})
    assert (folder / TRAINING_GENES_FILE).read_bytes() == written
    assert params['data']['training_genes']['status'] == 'written'
    # Derivation now fails: the run folder keeps its list
    path.with_suffix('.json').unlink()
    with pytest.warns(UserWarning, match='keeps its list'):
        folder, params = run_train({'norm_factor_file_path': str(path)})
    assert params['data']['training_genes']['sha256'] == genes_sha256(
        EXPRESSED)
    # Another list is refused
    (tmp_path / 'other.txt').write_text(gene(300) + '\n')
    with pytest.raises(ValueError, match='never changes its training-gene'):
        run_train({'training_genes_file_path': str(tmp_path / 'other.txt')})
    assert (folder / TRAINING_GENES_FILE).read_bytes() == written


def _drop_params_record(folder):
    """params.yaml as a TERRA before training-gene lists wrote it."""
    with open(folder / 'params.yaml') as f:
        params = yaml.safe_load(f)
    params['data'].pop('training_genes', None)
    with open(folder / 'params.yaml', 'w') as f:
        yaml.dump(params, f)


def test_a_resumed_run_started_without_a_list_gets_none(run_train,
                                                        tmp_path):
    from terra.tokenizers.training_genes import (resolve_training_genes,
                                                 write_training_genes)
    path = _norm_factors(tmp_path)
    # A run started before training-gene lists (its params.yaml has no
    # record), resumed with a config that names the train-only norm factors
    folder, _ = run_train()
    _drop_params_record(folder)
    with pytest.warns(UserWarning, match='No training-gene list: the run '
                                         'resumes or starts from a '
                                         'checkpoint'):
        folder, params = run_train({'norm_factor_file_path': str(path)},
                                   resume=True, epochs=2)
    assert not (folder / TRAINING_GENES_FILE).exists()
    record = params['data']['training_genes']
    assert record['status'] == 'not_written'
    assert 'make_training_gene_list.py' in record['reason']
    assert (folder / 'terra-ep1.pth.tar').exists()
    # inference keeps using all genes
    assert resolve_training_genes('auto', folder, params)[0] is None
    # A list added to the run folder (make_training_gene_list.py) is kept
    # by the next resume, and inference applies it
    write_training_genes(folder / TRAINING_GENES_FILE, EXPRESSED, {
        'method': 'norm_factors', 'norm_factor_file_path': str(path)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        folder, params = run_train({'norm_factor_file_path': str(path)},
                                   resume=True, epochs=3)
    assert not _training_gene_warnings(caught)
    assert params['data']['training_genes']['status'] == 'written'
    assert params['data']['training_genes']['sha256'] == genes_sha256(
        EXPRESSED)
    assert resolve_training_genes('auto', folder, params)[0].sha256 == (
        genes_sha256(EXPRESSED))
    # Another configured list does not stop the resumed run: the folder's
    # list is kept
    (tmp_path / 'other.txt').write_text(gene(300) + '\n')
    with pytest.warns(UserWarning, match="the run folder's .* is kept"):
        folder, params = run_train(
            {'training_genes_file_path': str(tmp_path / 'other.txt')},
            resume=True, epochs=4)
    assert params['data']['training_genes']['sha256'] == genes_sha256(
        EXPRESSED)
    assert read_training_genes(folder / TRAINING_GENES_FILE).genes == set(
        EXPRESSED)


def test_a_resumed_run_keeps_the_record_of_its_start(run_train, tmp_path):
    # A run on all rows (no held-out batches) with train-only norm factors:
    # no list ('unavailable'); resumed with a config whose held-out lists
    # would allow one, it keeps its record (it did train on those batches)
    path = _norm_factors(tmp_path)
    full = {'norm_factor_file_path': str(path), 'val_batch_ids': [],
            'test_batch_ids': []}
    with pytest.warns(UserWarning, match='does not hold out'):
        folder, params = run_train(full)
    record = params['data']['training_genes']
    assert record['status'] == 'unavailable'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        folder, params = run_train({'norm_factor_file_path': str(path)},
                                   resume=True, epochs=2)
    assert not _training_gene_warnings(caught)
    assert params['data']['training_genes'] == record
    assert not (folder / TRAINING_GENES_FILE).exists()


def test_a_resumed_run_without_a_list_and_an_explicit_list(run_train,
                                                           tmp_path):
    folder, _ = run_train()
    _drop_params_record(folder)
    (tmp_path / 'genes.txt').write_text(gene(200) + '\n' + gene(202) + '\n')
    with pytest.warns(UserWarning, match='written into the folder of a '
                                         'resumed run'):
        folder, params = run_train(
            {'training_genes_file_path': str(tmp_path / 'genes.txt')},
            resume=True, epochs=2)
    assert params['data']['training_genes']['status'] == 'written'
    assert read_training_genes(folder / TRAINING_GENES_FILE).genes == {
        gene(200), gene(202)}


def test_a_resumed_run_restores_its_recorded_list(run_train, tmp_path):
    path = _norm_factors(tmp_path)
    folder, _ = run_train({'norm_factor_file_path': str(path)})
    written = (folder / TRAINING_GENES_FILE).read_bytes()
    (folder / TRAINING_GENES_FILE).unlink()
    # params.yaml records the list: it is derived again
    folder, params = run_train({'norm_factor_file_path': str(path)},
                               resume=True, epochs=2)
    assert params['data']['training_genes']['status'] == 'written'
    assert read_training_genes(folder / TRAINING_GENES_FILE).sha256 == (
        genes_sha256(EXPRESSED))
    assert len((folder / TRAINING_GENES_FILE).read_bytes()) == len(written)
    # It cannot be derived again: the resume stops
    (folder / TRAINING_GENES_FILE).unlink()
    path.with_suffix('.json').unlink()
    with pytest.raises(ValueError, match='Restore the file'):
        run_train({'norm_factor_file_path': str(path)}, resume=True,
                  epochs=3)
