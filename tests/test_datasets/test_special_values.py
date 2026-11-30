"""
Metatoken values against the special value table of a model
(``terra.datasets.special_values``).

Models with ``data.nz_spc`` look the metatoken values up in a table of
``2 + data.n_special_values`` rows without a range check: a value beyond it
was an IndexError on CPU and a device-side assert on GPU at the first batch
holding it (round-5 B-5 / D-2). ``check_special_value_range`` raises a clear
error before training or inference starts.
"""

import pickle
import warnings

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
from datasets import Dataset

from terra.datasets.special_values import (SPECIAL_VALUE_NAMES,
                                           check_gene_panel_label_range,
                                           check_special_value_range,
                                           special_value_limit,
                                           special_value_maxima, spv_layout)
from terra.datasets import compact
from terra.tokenizers import CellGraphTokenizer


def test_special_value_names_are_those_of_the_tokenizers():
    from terra.tokenizers.cell_tokenizers import SPECIAL_TOKEN_NAMES
    assert SPECIAL_VALUE_NAMES == compact.SPECIAL_TOKEN_NAMES
    assert SPECIAL_VALUE_NAMES == SPECIAL_TOKEN_NAMES


def _compact_test_dict():
    # The layout of tests/test_datasets/test_compact.py: no CLS tokens
    token_dict = {'<pad>': 0, '<mask>': 1}
    token_dict.update({f'ENSG{i:011d}': 20000 + i for i in range(30)})
    token_dict.update({'spv_0_b0': 30000, 'spv_xenium': 30001,
                       'spv_homo_sapiens': 30002, 'spv_lung': 30003})
    return token_dict


def _inference_test_dict():
    # The layout of tests/test_inference/conftest.py: 11 CLS tokens
    token_dict = {'<pad>': 0}
    for i in range(11):
        token_dict[f'cls_{i}'] = len(token_dict)
    while len(token_dict) < 103:
        token_dict[f'reserved_{len(token_dict)}'] = len(token_dict)
    for key in ['spt_tissue', 'spt_assay', 'spt_gene_panel', 'spt_batch']:
        token_dict[key] = len(token_dict)
    for i in range(30):
        token_dict[f'ENSG{i:011d}'] = len(token_dict)
    for key in ['spv_0_b0', 'spv_xenium', 'spv_homo_sapiens', 'spv_lung']:
        token_dict[key] = len(token_dict)
    return token_dict


@pytest.mark.parametrize('make_dict, n_cls', [(_compact_test_dict, 0),
                                              (_inference_test_dict, 11)])
def test_spv_layout_is_the_tokenizers_subtraction(tmp_path, make_dict, n_cls):
    token_dict = make_dict()
    path = tmp_path / 'td.pkl'
    with open(path, 'wb') as f:
        pickle.dump(token_dict, f)
    rng = np.random.default_rng(0)
    adata = ad.AnnData(X=sp.csr_matrix(rng.poisson(1, (5, 30)).astype(
        np.float32)))
    adata.var['ensembl_id'] = [f'ENSG{i:011d}' for i in range(30)]
    adata.uns.update(dataset_id='0', batch='b0', assay='xenium',
                     species='homo_sapiens', tissue='lung')
    tokenizer = CellGraphTokenizer(token_dictionary_file_path=path,
                                   special_tokens=['batch', 'assay',
                                                   'species', 'tissue'])
    values = tokenizer._special_token_values(adata, 1)
    layout = spv_layout(token_dict)
    assert layout.n_cls == n_cls
    assert layout.value_min == 2 + n_cls
    for name, key in (('batch', 'spv_0_b0'), ('assay', 'spv_xenium'),
                      ('species', 'spv_homo_sapiens'), ('tissue', 'spv_lung')):
        assert values[f'{name}_value'] == [token_dict[key] - layout.subtract]
    assert values['batch_value'] == [layout.value_min]
    assert layout.value_max == values['tissue_value'][0]
    with pytest.raises(ValueError, match="no 'spv_' keys"):
        spv_layout({'<pad>': 0, 'ENSG1': 1})


def _model(**kwargs):
    return dict(dict(gt_type='combined', nz_spc=True, n_special_values=10,
                     vocab_size=500, api_version=None), **kwargs)


def test_values_beyond_the_table_raise():
    # 2 + 10 rows: values 0 to 11
    check_special_value_range(['batch'], {'batch': 11}, **_model())
    with pytest.raises(ValueError, match=(
            r'batch up to 12, but the table has 12 rows \(data.n_special_values'
            r' 10 \+ 2\), i.e. values up to 11. Set data.n_special_values >= '
            r'11\.')):
        check_special_value_range(['batch'], {'batch': 12}, **_model())
    # api_version v1 tables have 105 more rows
    check_special_value_range(['batch'], {'batch': 116},
                              **_model(api_version='v1'))
    with pytest.raises(ValueError, match='>= 11'):
        check_special_value_range(['batch'], {'batch': 117},
                                  **_model(api_version='v1'))
    # tokens that are not read, and CLS tokens, are not checked
    check_special_value_range(['cls_0', 'assay'], {'batch': 99}, **_model())


def test_registry_maximum_replaces_the_stored_gene_panel_values():
    # legacy values below the table, registry panels beyond it
    with pytest.raises(ValueError, match=(
            r'gene_panel up to 20, .* Set data.n_special_values >= 19 \(the '
            r'gene panel registry needs >= 19\)')):
        check_special_value_range(['gene_panel', 'batch'],
                                  {'gene_panel': 5, 'batch': 7},
                                  gene_panel_max_value=20, **_model())
    check_special_value_range(['gene_panel', 'batch'],
                              {'gene_panel': 50, 'batch': 7},
                              gene_panel_max_value=11, **_model())


def test_models_without_a_table_warn_and_rank_models_check_token_ids():
    with pytest.warns(UserWarning, match='fed to the count encoder'):
        check_special_value_range(['batch'], {'batch': 10 ** 6},
                                  **_model(nz_spc=False))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        check_special_value_range([], {'batch': 10 ** 6},
                                  **_model(nz_spc=False))
    offset = 21957
    rank = _model(gt_type='rank', vocab_size=offset + 18)
    check_special_value_range(['batch'], {'batch': 17}, **rank)
    with pytest.raises(ValueError, match='no special value token'):
        check_special_value_range(['batch'], {'batch': 18}, **rank)
    with pytest.raises(ValueError, match="cannot be used with gt_type 'rank'"):
        check_special_value_range(['gene_panel'], {}, gene_panel_max_value=5,
                                  **rank)
    assert special_value_limit('combined', False, 10, 500) == (
        None, special_value_limit('counts', False, 3, 9)[1])


def test_correction_labels_must_take_every_panel_value():
    # panel values 50..57
    check_gene_panel_label_range([('adaln', 8, 50)], base=50, n_panels=8)
    check_gene_panel_label_range([('adaln', 0, 0)], base=50, n_panels=8)
    with pytest.raises(ValueError, match='offsets to 50 and n_classes to 8'):
        check_gene_panel_label_range([('adaln', 8, 49)], base=50, n_panels=8)
    with pytest.raises(ValueError, match='adv_classifier'):
        check_gene_panel_label_range([('adv_classifier', 4, 50)], base=50,
                                     n_panels=8)
    with pytest.raises(ValueError, match='offset 51'):
        check_gene_panel_label_range([('moe', 100, 51)], base=50, n_panels=8)


def test_maxima_follow_the_rows_a_dataset_reads():
    rows = {'batch_value': [[3], [9], [4], [5]],
            'gene_panel_value': [[1], [2], [7], [0]],
            'gene_tokens': [[1, 2], [3], [4], [5]]}
    dataset = Dataset.from_dict(rows).with_format('torch')
    assert special_value_maxima(dataset, ['batch', 'gene_panel', 'assay']) == {
        'batch': 9, 'gene_panel': 7}
    selected = dataset.select([0, 2, 0])
    assert special_value_maxima(selected, ['batch', 'gene_panel']) == {
        'batch': 4, 'gene_panel': 7}
    assert special_value_maxima([selected, dataset.select([3])],
                                ['batch'], group_rows=2) == {'batch': 5}
    assert special_value_maxima(dataset.select([]), ['batch']) == {}
    # scalar columns
    scalar = Dataset.from_dict({'batch_value': [2, 8]})
    assert special_value_maxima(scalar, ['batch']) == {'batch': 8}
