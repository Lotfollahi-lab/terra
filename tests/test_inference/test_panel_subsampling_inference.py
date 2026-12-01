"""
Gene-panel subsampling (``data.panel_subsample``) is a training option: a
model whose config records the keys (as ``train()`` writes them into
``params.yaml``) embeds exactly like the same model without them, with
`infer` and `embed_dataset`. Inference never subsamples.
"""

import copy

import numpy as np
import yaml

from terra import embed_dataset, infer

KW = dict(batch_size=8, num_workers=0)
KEYS = {'panel_subsample': True, 'panel_subsample_prob': 1.0,
        'panel_subsample_min_ratio': 0.25, 'panel_subsample_max_ratio': 1.0,
        'panel_subsample_min_index_genes': 10,
        'panel_subsample_rng': 'splitmix64-v1'}


def _infer_args(bundle, raw):
    with open(bundle / 'model_config.yaml') as f:
        args = yaml.safe_load(f)
    args['data'].update({
        'token_dict_folder_path': str(bundle / 'token_dictionary.pkl'),
        'raw_data_folder_path': str(raw), 'batch_size': 8,
        'pin_memory': False, 'num_workers': 0})
    args['state'] = {'read_checkpoint': 'model_checkpoint.pt',
                     'write_tag': 'terra'}
    return args


def test_inference_ignores_the_panel_subsampling_keys(tiny, tmp_path):
    plain = tiny.bundle('96M')
    config = copy.deepcopy(tiny.configs['96M'])
    config['data'].update(KEYS)
    keyed = tiny.bundle('96M_panel_subsample', config)
    with open(keyed / 'model_config.yaml') as f:
        assert yaml.safe_load(f)['data']['panel_subsample'] is True
    dataset = tiny.dataset(plain)
    # embed_dataset
    expected = embed_dataset(dataset, str(plain), **KW)
    got = embed_dataset(dataset, str(keyed), **KW)
    assert set(got) == set(expected)
    for key in expected:
        np.testing.assert_array_equal(got[key], expected[key])
    # infer (the model config as a training run's params.yaml holds it)
    raw = tmp_path / 'raw'
    raw.mkdir()
    tiny.harmonized(plain).write_h5ad(raw / 'S1.h5ad')
    expected = infer(args=_infer_args(plain, raw), dataset=dataset,
                     load_folder_path=str(plain))
    got = infer(args=_infer_args(keyed, raw), dataset=dataset,
                load_folder_path=str(keyed))
    assert set(got.obsm) == set(expected.obsm) and len(expected.obsm)
    for key in expected.obsm:
        np.testing.assert_array_equal(np.asarray(got.obsm[key]),
                                      np.asarray(expected.obsm[key]))
