"""
Gene-panel subsampling in ``train()`` (``data.panel_subsample``), on CPU with
the tiny model and synthetic rows of ``test_train_loop.py``:

* off (keys absent, or false with other keys) trains bit for bit as before,
  and on at ratio 1 trains like off: the option uses no random stream;
* on, training runs with the TERRA-96M masking (no metatokens, MLP counts,
  trimmed masks, ``sample_segments``) at the stored and at a sliced layout,
  with and without DataLoader workers, and logs its statistics; batches
  reduced to the index cells (k = 1) train thanks to the index-cell floor and
  stop on a NaN loss without it;
* a resumed run continues the uninterrupted one, and a resume with other
  keys (or the option switched on or off) is refused; ``params.yaml``
  records the keys; a run folder whose keys a TERRA without the option
  recorded (no ``panel_subsample_rng``) resumes with the option off only;
* options it does not work with are refused (also normalizations by sums
  over a cell's genes, and keys outside the data section), and a dataset
  whose epoch does not follow the sampler's stops training.
"""

import copy
import importlib.util
import logging
import math
import os
import warnings
from pathlib import Path

import pytest
import yaml

from terra.datasets import panel_subsampling as P
from terra.datasets.cell_datasets import CellBaseDataset
from terra.tokenizers.gene_panels import LegacyGenePanelWarning


def _train_loop_harness():
    """
    `test_train_loop.py` as a module (tests import each other by path with
    --import-mode=importlib), for its `run_train` fixture and helpers.
    """
    path = Path(__file__).with_name('test_train_loop.py')
    spec = importlib.util.spec_from_file_location(
        '_panel_subsampling_train_loop_harness', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TL = _train_loop_harness()
T = TL.T
run_train = TL.run_train   # the fixture, registered in this module
ITERATIONS_PER_EPOCH = TL.ITERATIONS_PER_EPOCH

# The TERRA-96M masking: no metatokens, MLP count encoding, trimmed masks,
# sample_segments (the fixture's default)
RECIPE = {'data': {'nz_spc': False},
          'meta': {'special_tokens': [], 'count_encoding': 'mlp'}}
# Every row subsampled, down to 10% of its genes; the cells of the fixture
# have 3 to 8 genes per segment (the floor is at most seq_len_cell)
ON = {'panel_subsample': True, 'panel_subsample_prob': 1.0,
      'panel_subsample_min_ratio': 0.1, 'panel_subsample_max_ratio': 1.0,
      'panel_subsample_min_index_genes': 3}
STAT_KEYS = ['applied', 'floor_raised', 'keep_fraction', 'read_genes_kept',
             'emptied_neighbours', 'short_segments', 'context_len',
             'target_len', 'gene_tokens_per_cell', 'mask_token_use']


def _config(*parts):
    """Overrides of `run_train` merged section by section."""
    out = {}
    for part in parts:
        for section, values in part.items():
            if section in ('dataset', 'vocab_size'):
                out[section] = values
            else:
                out.setdefault(section, {}).update(copy.deepcopy(values))
    return out


def _compact():
    return TL._compact_dataset(TL._dataset())


def _params(tmp_path):
    with open(tmp_path / 'run' / 'params.yaml') as f:
        return yaml.safe_load(f)


def _without_panel_keys(payloads):
    return [{key: value for key, value in payload.items()
             if not key.startswith('panel_subsample/')}
            for payload in payloads]


def test_off_is_bit_identical(run_train, tmp_path):
    compact = _compact()
    absent = run_train(dataset=compact)
    state = TL._final_state(tmp_path)
    params = _params(tmp_path)
    # Off with other keys: they are ignored (with a warning) and recorded as
    # given
    off_keys = {'panel_subsample': False, 'panel_subsample_prob': 0.3,
                'panel_subsample_min_ratio': 0.5}
    with pytest.warns(UserWarning, match='are ignored'):
        off = run_train(dataset=compact, data=off_keys)
    assert off['logged'] == absent['logged']
    assert TL._same_training_state(TL._final_state(tmp_path), state)
    params_off = _params(tmp_path)
    for key, value in off_keys.items():
        assert params_off['data'].pop(key) == value
    assert params_off == params
    assert not any(key.startswith('panel_subsample')
                   for key in params['data'])
    assert not any(key.startswith('panel_subsample')
                   for payload in off['logged'] for key in payload)


@pytest.mark.parametrize('compact', [False, True])
def test_identity_ratio_matches_off(run_train, tmp_path, compact):
    # On at ratio 1 drops nothing and draws from no random stream: the same
    # training as off, only the logs differ
    dataset = _compact() if compact else TL._dataset()
    off = run_train(dataset=dataset)
    state = TL._final_state(tmp_path)
    on = run_train(dataset=dataset, data={**ON, 'panel_subsample_min_ratio': 1.0})
    assert TL._same_training_state(TL._final_state(tmp_path), state)
    assert _without_panel_keys(on['logged']) == off['logged']
    for payload in on['logged']:
        assert payload['panel_subsample/applied'] == 1.0
        assert payload['panel_subsample/keep_fraction'] == 1.0
        assert payload['panel_subsample/read_genes_kept'] == 1.0


def _check_smoke(result):
    assert len(result['logged']) == 2 * ITERATIONS_PER_EPOCH
    losses = [payload['loss'] for payload in result['logged']]
    assert all(math.isfinite(float(loss)) for loss in losses)
    for payload in result['logged']:
        for key in STAT_KEYS:
            assert math.isfinite(payload[f'panel_subsample/{key}']), key
        assert payload['panel_subsample/applied'] == 1.0
        assert 0.1 <= payload['panel_subsample/keep_fraction'] < 1.0
        assert payload['panel_subsample/read_genes_kept'] < 1.0
        assert 0 < payload['panel_subsample/mask_token_use'] <= 1.0
        assert payload['panel_subsample/gene_tokens_per_cell'] > 0
        assert payload['panel_subsample/context_len'] >= 1
        assert payload['panel_subsample/target_len'] >= 1
    return losses


@pytest.mark.parametrize('sliced', [False, True])
def test_cpu_training_smoke(run_train, tmp_path, sliced):
    compact = _compact()
    layout = {}
    if sliced:
        # 4 of the 8 stored genes per cell and the nearest neighbour,
        # refilled from the stored genes
        layout = {'data': dict(
            seq_len_cell=4, seq_len_neighborhood=4, n_segments=2,
            truncate_neighbors=True,
            tokenized_seq_len_cell=TL.SEQ_LEN_CELL)}
    config = _config(RECIPE, layout)
    off = run_train(dataset=compact, **config)
    off_losses = [payload['loss'] for payload in off['logged']]
    on_losses = None
    for num_workers in (0, 2):
        result = run_train(dataset=compact, **_config(
            config, {'data': {**ON, 'num_workers': num_workers}}))
        losses = _check_smoke(result)
        if num_workers == 0:
            on_losses = losses
    assert on_losses != off_losses
    data = _params(tmp_path)['data']
    assert P.recorded_data_keys(data) == P.PanelSubsampler(
        prob=1.0, min_ratio=0.1, min_index_genes=3).as_data_keys()


def test_padded_masks(run_train):
    # pad_masks_to_batch_max: the logged list lengths count the valid entries
    config = _config(RECIPE, {
        'data': ON,
        'meta': {'zero_fully_masked_attention_rows': True},
        'mask': {'pad_masks_to_batch_max': True}})
    result = run_train(dataset=_compact(), **config)
    _check_smoke(result)


class _K1Collator(T.BlockMaskCollator):
    """Every batch keeps only the index cells (k = 1)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cell_segment_sampling_ratio = 1.0


def test_forced_k1_batches(run_train, monkeypatch):
    monkeypatch.setattr(T, 'BlockMaskCollator', _K1Collator)
    compact = _compact()
    config = _config(RECIPE, {'data': {
        **ON, 'panel_subsample_min_ratio': 0.05,
        'panel_subsample_max_ratio': 0.3}})
    result = run_train(dataset=compact, **config)
    assert len(result['logged']) == 2 * ITERATIONS_PER_EPOCH
    assert all(math.isfinite(float(payload['loss']))
               for payload in result['logged'])
    # The floor raised the threshold of rows whose index cell kept too few
    assert max(payload['panel_subsample/floor_raised']
               for payload in result['logged']) > 0
    # Negative control: without the floor, an index cell that keeps no gene
    # empties the targets of its batch
    from_config = T.panel_subsampler_from_config

    def without_floor(*args, **kwargs):
        subsampler = from_config(*args, **kwargs)
        subsampler.min_index_genes = 0
        return subsampler
    monkeypatch.setattr(T, 'panel_subsampler_from_config', without_floor)
    with pytest.raises(FloatingPointError, match='Non-finite loss'):
        run_train(dataset=compact, **config)


def test_resume_continues_the_uninterrupted_run(run_train, tmp_path):
    compact = _compact()
    config = _config(RECIPE, {'data': ON})
    run_train(dataset=compact, **config)
    uninterrupted = TL._final_state(tmp_path)
    # From the end of epoch 0: epoch 1 draws the same sub-panels and masks
    result = run_train(dataset=compact, **_config(config, TL.RESUME))
    assert len(result['logged']) == ITERATIONS_PER_EPOCH
    assert TL._same_training_state(TL._final_state(tmp_path), uninterrupted)


def test_resume_after_a_mid_epoch_checkpoint(run_train, tmp_path,
                                              monkeypatch):
    compact = _compact()
    config = _config(RECIPE, {'data': ON,
                              'state': {'checkpoint_freq_iter': 2}})
    run_train(dataset=compact, **config)
    uninterrupted = TL._final_state(tmp_path)
    # The same run, killed in epoch 1 after its mid-epoch checkpoint
    for name in os.listdir(tmp_path / 'run'):
        os.remove(tmp_path / 'run' / name)
    mean_over_ranks, n_steps = T._mean_over_ranks, []

    def killed_at_step_7(*args, **kwargs):
        n_steps.append(1)
        if len(n_steps) == ITERATIONS_PER_EPOCH + 3:
            raise TL._Killed()
        return mean_over_ranks(*args, **kwargs)
    monkeypatch.setattr(T, '_mean_over_ranks', killed_at_step_7)
    with pytest.raises(TL._Killed):
        run_train(dataset=compact, **config)
    monkeypatch.setattr(T, '_mean_over_ranks', mean_over_ranks)
    assert (tmp_path / 'run' / 'terra-ep1_1.pth.tar').exists()
    # The resume restarts epoch 1 at iteration 0 with its draws
    result = run_train(dataset=compact, **_config(
        config, {'state': {'load_checkpoint': True}}))
    assert len(result['logged']) == ITERATIONS_PER_EPOCH
    assert TL._same_training_state(TL._final_state(tmp_path), uninterrupted)


def test_resume_check(run_train, tmp_path):
    compact = _compact()
    on = _config(RECIPE, {'data': ON, 'optimization': {'epochs': 1}})
    resume = {'state': {'load_checkpoint': True},
              'optimization': {'epochs': 2}}
    run_train(dataset=compact, **on)
    # Another value
    with pytest.raises(ValueError, match='panel_subsample_prob: 1.0.*'
                       'panel_subsample_prob: 0.5'):
        run_train(dataset=compact, **_config(
            on, resume, {'data': {'panel_subsample_prob': 0.5}}))
    # On -> off
    with pytest.raises(ValueError, match='this run has off: resume with'):
        run_train(dataset=compact, **_config(
            RECIPE, resume, {'optimization': {'epochs': 2}}))
    # The same keys pass
    result = run_train(dataset=compact, **_config(on, resume))
    assert len(result['logged']) == ITERATIONS_PER_EPOCH
    # Off -> on
    run_train(dataset=compact, **_config(RECIPE, {'optimization':
                                                  {'epochs': 1}}))
    with pytest.raises(ValueError, match='trained with gene-panel '
                       'subsampling off, but this run has'):
        run_train(dataset=compact, **_config(on, resume))
    # A folder without keys (e.g. of a run started before the option)
    # resumes off
    result = run_train(dataset=compact, **_config(RECIPE, resume))
    assert len(result['logged']) == ITERATIONS_PER_EPOCH
    assert P.recorded_data_keys(_params(tmp_path)['data']) == {}


def test_params_yaml_records_keys(run_train, tmp_path):
    run_train(data={'panel_subsample': True, 'panel_subsample_prob': 1,
                    'panel_subsample_min_index_genes': 4},
              optimization={'epochs': 1})
    data = _params(tmp_path)['data']
    recorded = {key: data[key] for key in P.CONFIG_KEYS}
    assert recorded == {
        'panel_subsample': True, 'panel_subsample_prob': 1.0,
        'panel_subsample_min_ratio': 0.25, 'panel_subsample_max_ratio': 1.0,
        'panel_subsample_min_index_genes': 4,
        'panel_subsample_rng': 'splitmix64-v1'}
    assert type(data['panel_subsample_prob']) is float


def _correction(enabled):
    return {'special_token_correction': {
        'keys': ['gene_panel_value', 'batch_value'], 'n_classes': [8, 8],
        'offsets': [0, 0],
        'adv_classifier': {'enabled': enabled, 'hidden_dim': 8,
                           'dropout': 0.0, 'lambda_adv': 1.0,
                           'grl_alpha': 1.0}}}


@pytest.mark.parametrize('overrides, match', [
    ({'meta': {'special_tokens': ['gene_panel']}}, "'gene_panel' metatoken"),
    (_correction(True), 'gene_panel_value'),
    ({'data': {'sampling_strategy': 'rand_sampling'}},
     "sampling_strategy 'rand_sampling'"),
    ({'data': {'tokenizer_type': 'cell_neigh'}}, "tokenizer_type 'cell_neigh'"),
    # Values normalized by sums over the cell's genes (full panel)
    ({'data': {'count_count_norm_method': 'pflog1ppf'}},
     "data.count_count_norm_method 'pflog1ppf' .normalized by sums over a "
     "cell's genes"),
    ({'data': {'count_count_norm_method': 'analytic_pearson_residuals'}},
     "data.count_count_norm_method 'analytic_pearson_residuals'"),
    ({'data': {'count_cell_norm_method': 'read_depth',
               'count_count_norm_method': 'shifted_log'}},
     "data.count_cell_norm_method 'read_depth'"),
    ({'data': {'count_cell_norm_method': 'gene_corrected_read_depth'}},
     "data.count_cell_norm_method 'gene_corrected_read_depth'"),
    # A gene order by them, also for models that read no values
    ({'data': {'rank_count_norm_method': 'analytic_pearson_residuals'},
      'meta': {'gt_type': 'rank'}},
     "data.rank_count_norm_method 'analytic_pearson_residuals'"),
], ids=['gene_panel_metatoken', 'gene_panel_correction', 'sampling_strategy',
        'cell_neigh', 'pflog1ppf', 'pearson_values', 'read_depth', 'gcrd',
        'pearson_order'])
def test_refusals(run_train, overrides, match):
    with warnings.catch_warnings():
        # A model reading the gene panel without a registry warns first
        warnings.simplefilter('ignore', LegacyGenePanelWarning)
        with pytest.raises(ValueError, match=match):
            run_train(**_config({'data': ON}, overrides))


def test_value_normalizations_of_models_without_values(run_train):
    # gt_type 'rank' reads no values: a per-cell value normalization (a
    # per-cell factor of the rank values keeps the order) is accepted
    result = run_train(**_config(RECIPE, {
        'data': {**ON, 'count_count_norm_method': 'pflog1ppf',
                 'rank_cell_norm_method': 'read_depth'},
        'meta': {'gt_type': 'rank'}, 'optimization': {'epochs': 1}}))
    assert len(result['logged']) == ITERATIONS_PER_EPOCH
    assert result['logged'][0]['panel_subsample/applied'] == 1.0


@pytest.mark.parametrize('section', ['mask', 'meta', 'optimization'])
def test_keys_outside_the_data_section_are_refused(run_train, section):
    # A switch outside data: would otherwise train without subsampling
    with pytest.raises(ValueError, match=f'^{section}.panel_subsample: the '
                       'gene-panel subsampling keys .* are read from the data '
                       'section only'):
        run_train(**{section: {'panel_subsample': True}})


def test_resume_of_a_run_that_ignored_the_keys(run_train, tmp_path, caplog):
    # A TERRA without gene-panel subsampling, given a config with the keys,
    # trains without subsampling and dumps the keys as given, without
    # panel_subsample_rng
    compact = _compact()
    run_train(dataset=compact,
              **_config(RECIPE, {'optimization': {'epochs': 1}}))
    path = tmp_path / 'run' / 'params.yaml'
    params = yaml.safe_load(path.read_text())
    params['data'].update(ON)
    path.write_text(yaml.dump(params))
    resume = {'state': {'load_checkpoint': True},
              'optimization': {'epochs': 2}}
    # On: refused, with the reason and what works
    with pytest.raises(ValueError, match='sets data.panel_subsample: true '
                       'without data.panel_subsample_rng: a TERRA without '
                       'gene-panel subsampling wrote it.*Resume it with '
                       'data.panel_subsample: false'):
        run_train(dataset=compact, **_config(RECIPE, resume, {'data': ON}))
    # Off: resumes (as the run was trained), with a warning
    with caplog.at_level(logging.WARNING, logger='terra.training.train'):
        result = run_train(dataset=compact, **_config(RECIPE, resume))
    assert len(result['logged']) == ITERATIONS_PER_EPOCH
    assert any('without data.panel_subsample_rng' in record.getMessage()
               and 'The run resumes without it' in record.getMessage()
               for record in caplog.records)


def test_disabled_gene_panel_correction_is_accepted(run_train):
    # As in the production recipe: gene_panel_value listed, every mechanism
    # disabled
    result = run_train(**_config({'data': ON, 'optimization': {'epochs': 1}},
                                 _correction(False)))
    assert len(result['logged']) == ITERATIONS_PER_EPOCH


def test_persistent_workers_are_refused(run_train, monkeypatch):
    init = T.init_dataloader_and_sampler

    def persistent(**kwargs):
        kwargs.update(persistent_workers=True, num_workers=1,
                      prefetch_factor=2)
        return init(**kwargs)
    monkeypatch.setattr(T, 'init_dataloader_and_sampler', persistent)
    with pytest.raises(ValueError, match='persistent workers'):
        run_train(data=ON)


def test_stale_epoch_guard(run_train, monkeypatch):
    compact = _compact()
    monkeypatch.setattr(CellBaseDataset, 'set_epoch',
                        lambda self, epoch: None)
    # The length-grouped sampler sees the dataset's epoch
    with pytest.raises(RuntimeError, match='the cell dataset is at epoch 0, '
                       'the sampler at epoch 1'):
        run_train(dataset=compact, **_config(RECIPE, {'data': ON}))
    # Without it, the epoch of each row's draws is checked
    with pytest.warns(UserWarning, match='use_sampler false'):
        with pytest.raises(RuntimeError, match=r'a batch of epoch 1 holds '
                           r'rows drawn for epoch\(s\) \[0\]'):
            run_train(dataset=compact, **_config(
                RECIPE, {'data': {**ON, 'use_sampler': False}}))
