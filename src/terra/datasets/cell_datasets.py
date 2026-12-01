import logging
from collections.abc import Callable
from typing import Literal

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .compact import (check_n_nonzero_tokens, data_segment_length,
                      expand_compact_item, is_compact,
                      layout_n_nonzero_tokens)
from .gene_filter import drop_tokens_compact, drop_tokens_padded
from .panel_subsampling import PanelSubsampler


logger = logging.getLogger(__name__)


# Encoder modes that need per-token rel_x / rel_y coordinates attached
# to each batch item. 'coord' uses them directly via sincos; 'polar'
# recomputes (log(1+r), theta) from them at encoder forward time;
# 'alibi' uses them to build the per-head attention distance bias;
# 'polar+alibi' uses both; 'laplacian' builds a spatial graph from
# them and uses its Laplacian eigenvectors as per-cell PE; 'rope'
# uses them to rotate q/k inside attention.
# 'segment' and 'none' only need the segment IDs (or nothing), so
# coords are not attached.
_COORD_BASED_POS_ENCS = (
    'coord', 'polar', 'alibi', 'polar+alibi', 'laplacian', 'rope')


def rank_special_value_offset(vocab_size: int) -> int:
    """
    Offset from a special value (e.g. ``batch_value``) to the id of its
    special value token, which carries the value in rank models (see the
    tokenizers module).

    Parameters
    -----------
    vocab_size:
        Size of the token dictionary.

    Returns
    -----------
    offset:
        Offset of the mus musculus (2785 tokens) or homo sapiens token
        dictionary.
    """
    return 1674 if vocab_size == 2785 else 21957


class CellBaseDataset(Dataset):
    """Base torch ``Dataset`` wrapping a Hugging Face tokenized cell dataset.

    Holds the shared configuration (gene-transformer type, cell position
    encoding, sequence lengths, special tokens, sampling strategy) and the
    common helpers (segment retrieval, token sampling, special-token
    prepending, metadata attachment) used to turn a tokenized cell and its
    spatial neighborhood into model-ready tensors. Not used directly; the
    concrete ``__getitem__`` layout is provided by its subclasses.
    """

    def __init__(self,
                 gt_type: Literal['rank', 'counts', 'combined'],
                 cell_pos_enc: Literal['segment', 'coord'],
                 dataset: datasets.Dataset,
                 vocab_size: int,
                 seq_len_cell: int,
                 seq_len_neighborhood: int,
                 special_tokens: list[str] = [],
                 sampling_strategy: Literal['norm_value_rank_sampling',
                                            'norm_value_rank_sampling_rep',
                                            'rand_sampling',
                                            'rand_sampling_rep'] | None = None,
                 n_nonzero_tokens_list: list[int] | None = None,
                 include_cell_id: bool = False,
                 sep_gene_tokens_neb: bool = False,
                 nz_spc: bool = True,
                 pad_special_tokens: bool = False,
                 truncate_neighbors: bool = False,
                 tokenized_seq_len_cell: int | None = None,
                 gene_panel_lookup=None,
                 drop_gene_tokens: np.ndarray | Callable | None = None,
                 panel_subsampler: PanelSubsampler | None = None,
                 ):
        """
        Torch CellBaseDataset class.

        Parameters
        -----------
        gt_type:
            Gene transformer type.
        cell_pos_enc:
            Encoding used to encode cell positions.
        dataset:
            Hugging Face dataset with tokenized data.
        vocab_size:
            Size of the token vocabulary.
        seq_len_cell:
            Sequence length of the index cell (number of gene tokens).
        seq_len_neighborhood:
            Sequence length of the neighborhood (number of gene tokens).
        special_tokens:
            Special tokens to be included in the sequence.
        sampling_strategy:
            Token sampling strategy.
        n_nonzero_tokens_list:
            List of number of nonzero tokens (the lengths the length-grouped
            sampler groups cells by). If not given, the dataset's
            `n_nonzero_tokens`; for a compact dataset (see
            `terra.datasets.compact`), the lengths of the layout read
            (`truncate_neighbors` / `tokenized_seq_len_cell`), derived from
            its segment lengths, and a given list is checked against them.
        include_cell_id:
            If `True`, return cell ID string in getitem().
        sep_gene_tokens_neb:
            If `True`, use separate tokens for genes in neighborhood vs
            index cell.
        gene_panel_lookup:
            `terra.datasets.special_values.GenePanelLookup` of a gene panel
            registry: each row's `gene_panel_value` is replaced by the value
            of its batch's panel when it is read, before anything else reads
            it (metatoken and metadata), and the rows the dataset reads are
            checked when it is built (`GenePanelLookup.check`, whose summary
            is kept as `gene_panel_summary`). The lookup is bound to the
            dataset (`GenePanelLookup.for_dataset`): data tokenized with the
            registry keep their values, and their rows stored with 0 (genes
            that matched no panel) have no panel. Rows that get no panel the
            model was trained on (value 0, at inference) have all their
            metatokens padded when 'gene_panel' is one of `special_tokens`
            and they are kept: in the state the mask collator gives padded
            metatokens in training (tokens, values, segments and positions
            0), with their metadata 0 as with `pad_special_tokens`. `None`
            (default) reads the stored values.
        drop_gene_tokens:
            Genes to leave out of the rows (`terra.datasets.gene_filter`):
            a bool lookup table over the token ids, `True` for the genes to
            leave out of every row (e.g. the genes outside a model's
            training genes at inference, `terra.tokenizers.training_genes`),
            or a function of a row that returns the table for that row,
            ``drop_gene_tokens(index, row)`` with the row's index and the
            stored row as the dataset's format returns it (before compact
            rows are expanded; the function must not change it), returning
            a table or `None` to read the row as stored. It runs where the
            row is read (in DataLoader workers), so a random choice must
            draw from a generator seeded per worker. The genes are removed
            from each stored segment of the row (the cell and its
            neighbours) before the layout cut, and the segment's other
            entries move up: compact rows and padded rows stored with longer
            segments than the model reads are refilled from their stored
            genes; rows stored at the read length lose the genes. The
            lengths the length-grouped sampler uses still count the
            left-out genes (upper bounds of the lengths read). `None`
            (default) reads the rows as stored.
        panel_subsampler:
            Gene-panel subsampling of training rows
            (`terra.datasets.panel_subsampling.PanelSubsampler`): in each
            epoch, a random share of the rows is read with a random subset of
            its genes, the same in the cell and its neighbours, removed from
            each stored segment before the layout cut as with
            `drop_gene_tokens` (compact rows are refilled from their stored
            genes). The draws depend on the subsampler's seed, the dataset's
            `epoch` (`set_epoch`, before each epoch's DataLoader iterator is
            made, so that its workers copy it) and the row's index only. Items
            get a 'panel_subsample_stats' vector (the subsampler's `STATS`,
            the epoch among them), and `sampler_lengths` gives the
            length-grouped sampler each epoch's expected lengths. Training
            only, never for inference or evaluation; cell-graph datasets
            only, and not with `drop_gene_tokens` or a `sampling_strategy`.
            `None` (default) reads the rows as stored.
        """
        if panel_subsampler is not None:
            if drop_gene_tokens is not None:
                raise ValueError(
                    'panel_subsampler (training) and drop_gene_tokens '
                    '(inference) cannot be combined.')
            if sampling_strategy is not None:
                raise ValueError(
                    'panel_subsampler cannot be combined with the sampling '
                    f"strategy '{sampling_strategy}'.")
        if gt_type not in ['rank', 'counts', 'combined']:
            raise ValueError(f'Invalid "gt_type": {gt_type}.')
        # 'polar' and 'alibi' both consume the same per-cell rel_x /
        # rel_y the dataset already provides in 'coord' mode (polar
        # recomputes (r, theta) from them at the encoder; alibi uses
        # them to build the attention distance bias). 'segment' uses
        # only segment IDs. So at the dataset level, polar/alibi need
        # exactly the same rel-coord columns as coord.
        if cell_pos_enc not in [
                'none', 'segment', 'coord', 'polar', 'alibi',
                'polar+alibi', 'laplacian', 'rope']:
            raise ValueError(f'Invalid "cell_pos_enc": {cell_pos_enc}.')
        
        self.gt_type = gt_type
        self.cell_pos_enc = cell_pos_enc

        exclude_cols = [
            #'gene_panel_value',
            #'assay_value',
            'species_value',
            #'tissue_value'
            ]
        #if self.cell_pos_enc != 'coord':
        #    exclude_cols += [
        #        'rel_x_coord',
        #        'rel_y_coord']
        #if not include_cell_id:
        #    exclude_cols += ['cell_id']
        for col in exclude_cols:
            if col in dataset.features.keys():
                dataset = dataset.remove_columns(col)

        self.dataset = dataset
        # Compact cell-graph rows (terra.datasets.compact) are padded back to
        # the padded layout in __getitem__ before anything reads them
        self.compact = is_compact(dataset)
        self.len = len(self.dataset)
        self.vocab_size = vocab_size
        self.seq_len_cell = seq_len_cell
        self.seq_len_neighborhood = seq_len_neighborhood
        self.special_tokens = special_tokens
        self.n_special_tokens = len(special_tokens)
        self.seq_len = (seq_len_cell +
                        seq_len_neighborhood +
                        self.n_special_tokens)
        self.n_segments = (seq_len_cell + seq_len_neighborhood) / seq_len_cell
        self.sampling_strategy = sampling_strategy
        self.include_cell_id = include_cell_id
        self.sep_gene_tokens_neb = sep_gene_tokens_neb
        self.nz_spc = nz_spc
        self.pad_special_tokens = pad_special_tokens
        # If True, a dataset tokenized with MORE neighbors than the config's
        # n_neighs is truncated at load time to the first n_segments segments
        # (cell + nearest n_neighs neighbors), so one tokenized dataset can
        # serve several neighbor counts without re-tokenizing. cell_graph only.
        self.truncate_neighbors = truncate_neighbors
        # The dataset's per-segment token count (stride). When larger than
        # seq_len_cell, each segment is truncated at load time to the first
        # seq_len_cell (top-ranked) genes -- equivalent to tokenizing with a
        # smaller seq_len_cell, no re-tokenization. Defaults to seq_len_cell
        # (no gene-per-cell truncation). Composes with truncate_neighbors.
        self.tokenized_seq_len_cell = tokenized_seq_len_cell or seq_len_cell

        # Per-cell lengths for the length-grouped sampler
        if self.compact:
            # The rows must be read with the dataset's segment length as the
            # stride: another stride that divides the rows misreads them
            # without an error (e.g. a model of 256 genes per cell without
            # tokenized_seq_len_cell, on a 16 x 512 corpus). Checked first,
            # since the lengths below count the rows of such a layout one by
            # one.
            data_stride = data_segment_length(self.dataset)
            if (data_stride is not None
                    and data_stride != self.tokenized_seq_len_cell):
                raise ValueError(
                    f"The dataset's segments hold {data_stride} entries, but "
                    f"the cell dataset reads segments of "
                    f"{self.tokenized_seq_len_cell} (tokenized_seq_len_cell, "
                    f"else seq_len_cell), which misreads the rows: set "
                    f"data.tokenized_seq_len_cell: {data_stride} in the model "
                    f"config, with seq_len_cell <= {data_stride} and "
                    "truncate_neighbors: true to read fewer neighbours.")
            # The gene tokens of the layout read (e.g. 10 x 256 of a 16 x 512
            # corpus), from the stored segment lengths: no per-layout list
            layout = dict(seq_len_cell=self.seq_len_cell,
                          n_segments=int(self.n_segments),
                          tokenized_seq_len_cell=self.tokenized_seq_len_cell,
                          truncate_neighbors=self.truncate_neighbors)
            if n_nonzero_tokens_list:
                check_n_nonzero_tokens(n_nonzero_tokens_list, self.dataset,
                                       **layout)
                self.n_nz_tokens = n_nonzero_tokens_list
            else:
                self.n_nz_tokens = layout_n_nonzero_tokens(self.dataset,
                                                           **layout)
        elif n_nonzero_tokens_list:
            self.n_nz_tokens = n_nonzero_tokens_list
        else:
            self.n_nz_tokens = list(self.dataset['n_nonzero_tokens'])

        # Auto-detect per-cell metadata columns (anything ending in
        # ``_value`` in the HF dataset features). These are exposed
        # as scalar fields in the per-cell item_dict independently of
        # ``special_tokens``, so downstream batch-correction code can
        # read batch / assay / etc. labels even when nothing is
        # concatenated into the encoder's input sequence. The
        # encoder-side ``special_tokens`` config is now strictly
        # about what gets INTO the token stream; this metadata path
        # is what gets used by AdaLN / adv_classifier /
        # distribution_alignment / cycle_consistency /
        # special_token_moe for their batch-label needs.
        # Only include numeric ``_value`` columns. HF dataset
        # features expose a dtype via ``.dtype`` for primitive columns
        # and via the ``feature.dtype`` of a Sequence's inner element
        # for list-of-X columns. A string-typed metadata column (e.g.
        # if someone names a column ``tissue_value`` storing strings)
        # would crash ``torch.tensor(...)`` in ``_attach_metadata`` --
        # filter it out at init time so per-item iteration stays
        # fast and crash-free.
        def _is_numeric_feature(feat) -> bool:
            try:
                # Sequence-of-X: inspect the element dtype.
                inner = getattr(feat, 'feature', None)
                dt = getattr(inner if inner is not None else feat,
                             'dtype', None)
                if dt is None:
                    return False
                dt = str(dt)
                return any(prefix in dt for prefix in (
                    'int', 'float', 'bool'))
            except Exception:
                return False
        self.metadata_keys = [
            col for col in self.dataset.features.keys()
            if col.endswith('_value')
            and _is_numeric_feature(self.dataset.features[col])
        ]

        # Genes left out of the rows (None: none): one lookup table for every
        # row, or a function of the row that returns its table
        if drop_gene_tokens is None or callable(drop_gene_tokens):
            self.drop_gene_tokens = drop_gene_tokens
        else:
            self.drop_gene_tokens = np.asarray(drop_gene_tokens, dtype=bool)

        # Gene-panel subsampling of training rows (None: off) and the epoch
        # its draws are made for (set_epoch)
        self.panel_subsampler = panel_subsampler
        self.epoch = 0

        # Gene panel registry: the stored gene_panel values are replaced by
        # the registry's panel values in __getitem__. Rows that get no
        # panel the model was trained on (inference) have all their
        # metatokens padded when the metatokens are kept and include
        # gene_panel (GenePanelLookup). The lookup is bound to the dataset:
        # its record says whether its values were set by the registry (a
        # row stored with 0 then has no panel) or by the legacy size rule,
        # and data of another registry are refused
        self.gene_panel_lookup = (
            gene_panel_lookup.for_dataset(self.dataset)
            if gene_panel_lookup is not None else None)
        self.gene_panel_summary = None
        self.pad_metatokens_without_panel = (
            gene_panel_lookup is not None and not pad_special_tokens
            and 'gene_panel' in special_tokens)
        if gene_panel_lookup is not None:
            self.gene_panel_summary = self.gene_panel_lookup.check(
                self.dataset,
                padded_metatokens=(list(special_tokens)
                                   if self.pad_metatokens_without_panel
                                   else None))

    def __len__(self) -> int:
        return self.len

    def set_epoch(self, epoch: int) -> None:
        """
        The epoch of the gene-panel subsampling draws (`panel_subsampler`).
        DataLoader workers copy the dataset when the loader's iterator is
        made, so call it before each epoch's iterator (with the sampler's
        `set_epoch`).
        """
        self.epoch = int(epoch)

    def sampler_lengths(self, epoch: int) -> np.ndarray | None:
        """
        The lengths the length-grouped sampler sorts the rows of `epoch` by
        under gene-panel subsampling: each row's expected subsampled length
        (`PanelSubsampler.sampler_lengths` of `n_nz_tokens`, int32), or
        `None` without a subsampler (the sampler then sorts by
        `n_nz_tokens`).
        """
        if self.panel_subsampler is None:
            return None
        # Zero-copy for a numpy array or an array.array of lengths; nothing is
        # kept, so the workers the dataset is sent to get nothing large
        return self.panel_subsampler.sampler_lengths(
            np.asarray(self.n_nz_tokens), epoch)

    def _subsample_panel(self, index: int, item: dict
                         ) -> tuple[dict, np.ndarray | None]:
        """
        Gene-panel subsampling of the stored row `index` (`item`), before
        compact rows are expanded and before the layout cut: the row and its
        statistics, or the row unchanged and `None` without a subsampler.
        """
        if self.panel_subsampler is None:
            return item, None
        return self.panel_subsampler.apply(
            item, int(index), self.epoch, compact=self.compact,
            stride=self.tokenized_seq_len_cell,
            seq_len_cell=self.seq_len_cell,
            n_read=(int(self.n_segments) if self.truncate_neighbors
                    else None))

    def _row_drop(self, index: int, item: dict) -> np.ndarray | None:
        """
        The lookup table of the genes to leave out of the row `index` (the
        stored row `item`), or `None` to read it as stored
        (`drop_gene_tokens`).
        """
        drop = self.drop_gene_tokens
        if drop is None or not callable(drop):
            return drop
        drop = drop(index, item)
        return None if drop is None else np.asarray(drop, dtype=bool)

    def _apply_gene_panel_lookup(self, item: dict) -> bool:
        """
        Give a row read from the Hugging Face dataset the registry's panel
        value (in place, before the metatokens and the metadata read it).

        Returns
        ----------
        without_panel:
            Whether the row's metatokens are padded because it gets no panel
            the model was trained on while its metatokens, gene_panel among
            them, are kept (`_pad_metatoken_slots`).
        """
        if self.gene_panel_lookup is None:
            return False
        no_panel = self.gene_panel_lookup(item)
        return no_panel and self.pad_metatokens_without_panel

    def _pad_metatoken_slots(self, item_dict: dict) -> None:
        """
        Give the metatoken slots of an item (their tokens and values are
        already 0) the state the mask collator gives padded metatokens in
        training: segments and positions 0 as well (coordinates are -inf).
        """
        n = self.n_special_tokens
        for key in ('tokens', 'segments', 'positions'):
            if key in item_dict:
                item_dict[key][:n] = 0
        if 'values' in item_dict:
            item_dict['values'][:n] = 0.0

    def _add_special_seq(self,
                         item: int,
                         item_dict: dict,
                         ) -> dict:
        """
        Add special tokens to sequence and update positions, segments,
        and values.

        Parameters
        -----------
        item:
            Index of the cell in the Hugging Face dataset.
        item_dict:
            All attributes of the cell in the Hugging Face dataset,
            including positions, segments, tokens and values.

        Returns
        -----------
        item_dict:
            All attributes of the cell in the Hugging Face dataset with
            special tokens considered at sequence start.
        """
        for spc_tk in self.special_tokens:
            if self.gt_type != 'rank':
                item_dict['tokens'] = torch.cat(
                    [item[f'{spc_tk}_token'],
                    item_dict['tokens']])
            else:
                spv_idx_subtract = torch.tensor(
                    [rank_special_value_offset(self.vocab_size)])
                item_dict['tokens'] = torch.cat(
                    [item[f'{spc_tk}_value'] + spv_idx_subtract, # see tokenizers module
                    item_dict['tokens']])

            if self.gt_type != 'rank':
                item_dict['values'] = torch.cat(
                    [item[f'{spc_tk}_value'],
                     item_dict['values']])
            
        if self.gt_type != 'counts':
            if self.nz_spc:
                # Add special token positions
                item_dict['positions'] = torch.cat(
                    [torch.arange(
                        1,
                        self.n_special_tokens + 1,
                        dtype=torch.long),
                    item_dict['positions']])
            else:
                # Add special token positions
                item_dict['positions'] = torch.cat(
                    [torch.zeros(self.n_special_tokens, dtype=torch.long),
                    item_dict['positions']])

        # Add special token segments
        if self.nz_spc:
            item_dict['segments'] = torch.cat(
                [torch.arange(
                    1,
                    self.n_special_tokens + 1,
                    dtype=torch.long),
                item_dict['segments']])
        else:
            item_dict['segments'] = torch.cat(
                [torch.zeros(self.n_special_tokens, dtype=torch.long),
                item_dict['segments']])

        # Add special token coords
        if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
            item_dict['rel_x_coords'] = torch.cat(
                [torch.full((self.n_special_tokens,),
                 float('-inf'), dtype=torch.float),
                 item_dict['rel_x_coords']])   
            item_dict['rel_y_coords'] = torch.cat(
                [torch.full((self.n_special_tokens,),
                 float('-inf'), dtype=torch.float),
                 item_dict['rel_y_coords']])

        return item_dict

    def _attach_metadata(self,
                         item: dict,
                         item_dict: dict,
                         ) -> dict:
        """Expose per-cell metadata (``*_value`` columns from the HF
        dataset) as scalar fields in ``item_dict``. These are the
        offset-subtracted spv_*_<id> token IDs for batch / assay /
        gene_panel / tissue / ... -- one integer per cell.

        Importantly this happens REGARDLESS of ``self.special_tokens``,
        so batch_correction mechanisms downstream can read the labels
        even when no special tokens are concatenated into the
        sequence. The encoder-side input is decoupled from the
        loss-side label source.

        The collator stacks across cells; scalar 0-d tensors become
        ``(B,)`` LongTensors per metadata key. The encoder ignores
        these keys; batch_correction code reads them by name.
        """
        for key in self.metadata_keys:
            if key not in item:
                continue
            val = item[key]
            # HF dataset usually returns 1-element lists / tensors.
            # Normalize to a 0-d long tensor so the collator stacks
            # into a clean (B,) per key.
            if isinstance(val, list):
                val = val[0] if len(val) > 0 else 0
            if not isinstance(val, torch.Tensor):
                val = torch.tensor(val)
            val = val.reshape(-1)
            if val.numel() == 0:
                continue
            item_dict[key] = val[0].long()
        return item_dict

    def _sample_seq(self,
                    tokens: list[int],
                    values: list[float] | None,
                    rel_x_coords: list[float] | None,
                    rel_y_coords: list[float] | None,
                    n_nz_tokens: int,
                    size: int,
                    ) -> tuple[list[int], list[float]]:
        """
        Sample a subset of gene tokens and corresponding values based on
        a sampling strategy.

        Parameters
        -----------
        tokens:
            List of tokens.
        values:
            List of values.
        rel_x_coords:
            List of relative x coordinates.
        rel_y_coords:
            List of relative y coordinates.
        n_nz_tokens:
            Number of nonzero tokens in `tokens`.
        size:
            Size of the sampled subset.
            
        Returns
        --------
        sampled_tokens:
            List of sampled tokens.
        sampled_values:
            List of (corresponding) sampled values.
        """
        if 'norm_value_rank_sampling' in self.sampling_strategy:
            # Calculate weights based on rank and number of nonzero
            # tokens:
            # the higher the rank, the higher the weight
            # seq = [4, 1, 3, 2, 5, 0, 0, 0]
            # n_nz_tokens = 5  
            # sum_rank = 5 * (5 + 1) / 2.0 = 15.0
            # weights = [(n_nz_tokens - i)/sum_rank for i in range(
            #     n_nz_tokens)] 
            # = [0.333, 0.266, 0.2, 0.133, 0.066]
            # np.sum(weights) = 1.0
            sum_rank = (n_nz_tokens * (n_nz_tokens + 1) / 2.0) + 1e-9
            weights = [(n_nz_tokens - i)/sum_rank for i in range(n_nz_tokens)]
            assert np.isclose(np.sum(weights), 1.0)
        elif 'rand_sampling' in self.sampling_strategy:
            weights = np.ones(n_nz_tokens) / n_nz_tokens
        else:
            raise ValueError(f"'{self.sampling_strategy}' is invalid.")
            
        # Sample token indices based on weights
        sampled_indices = np.random.choice(
            np.arange(n_nz_tokens),
            size=min(size, n_nz_tokens),
            p=weights,
            replace=(True if 'rep' in self.sampling_strategy else False))
            
        # Sort sampled indices to preserve rank order
        sampled_indices = np.sort(sampled_indices)
        sampled_tokens = [tokens[i] for i in sampled_indices]
        if values is not None:
            sampled_values = [values[i] for i in sampled_indices]
        else:
            sampled_values = None
        if rel_x_coords is not None: # the coordinates are all the same so sampling is just for length
            sampled_rel_x_coords = rel_x_coords[:len(sampled_indices)]
        else:
            sampled_rel_x_coords = None
        if rel_y_coords is not None: # the coordinates are all the same so sampling is just for length
            sampled_rel_y_coords = rel_y_coords[:len(sampled_indices)]
        else:
            sampled_rel_y_coords = None

        if size > n_nz_tokens:
            sampled_tokens.extend([0] * (size - len(sampled_tokens)))
            if values is not None:
                sampled_values.extend([0.0] * (size - len(sampled_values)))
            if sampled_rel_x_coords is not None:
                sampled_rel_x_coords.extend([float('-inf')] * (
                    size - len(sampled_rel_x_coords)))
            if sampled_rel_y_coords is not None:
                sampled_rel_y_coords.extend([float('-inf')] * (
                    size - len(sampled_rel_y_coords)))

        return (
            sampled_tokens,
            sampled_values,
            sampled_rel_x_coords,
            sampled_rel_y_coords)
         
    def _get_segment_seq(self, 
                         item: int,
                         segment: int,
                         segment_seq_len: int,
                         ) -> tuple[list[int], list[float]]:
            """
            Get gene tokens and values for a given segment based on a
            sampling strategy.

            Parameters
            -----------
            item:
                Index of the cell in the Hugging Face dataset.
            segment:
                Index of the segment for which tokens are retrieved.
            segment_seq_len:
                Desired length of the segment token sequence.

            Returns
            --------
            segment_tokens:
                List of tokens for a given segment.
            segment_values:
                List of values for a given segment.
            """
            #seg_tokens = torch.where(
            #    item['seg_tokens'] != 0,
            #    item['seg_tokens'] - 104,
            #    item['seg_tokens'])

            # Only keep gene tokens, values, and coords of specified
            # segment
            segment_start_idx = int((segment - 1) * self.seq_len_cell)
            segment_end_idx = int(segment * self.seq_len_cell)
            segment_tokens = item['gene_tokens'][
                segment_start_idx: segment_end_idx]
            if self.gt_type != 'rank':
                segment_values = item['gene_expr'][
                    segment_start_idx: segment_end_idx]
            else:
                segment_values = None
            if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
                segment_rel_x_coords = item['rel_x_coord'][
                    segment_start_idx: segment_end_idx]
                segment_rel_y_coords = item['rel_y_coord'][
                    segment_start_idx: segment_end_idx]
            else:
                segment_rel_x_coords = None
                segment_rel_y_coords = None

            if segment != 1 and self.sep_gene_tokens_neb:
                # Create new tokens for neighbor genes
                segment_token_nz_mask = segment_tokens.ne(0)
                segment_tokens[segment_token_nz_mask] += self.vocab_size

            # Validate that segment length is specified correctly
            if (self.sampling_strategy is not None and 'rep' in
            self.sampling_strategy):
                pass
            else:
                if segment_tokens.size(0) < segment_seq_len:
                    raise ValueError(
                        'Sequence length for a given segment cannot be larger '
                        'than segment size when not sampling with replacement. '
                        f'segment_tokens.size(0)={segment_tokens.size(0)}, '
                        f"seg_tokens={item['seg_tokens']}."
                        )

            # If no sampling strategy is specified, use all tokens up to
            # specified length
            if self.sampling_strategy is None:
                segment_tokens = segment_tokens[:segment_seq_len]
                if self.gt_type != 'rank':
                    segment_values = segment_values[:segment_seq_len]
                if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
                    segment_rel_x_coords = segment_rel_x_coords[
                        :segment_seq_len]
                    segment_rel_y_coords = segment_rel_y_coords[
                        :segment_seq_len]
            # Otherwise, sample a subset of tokens based on the sampling
            # strategy
            else:
                segment_n_nz_tokens = int(
                    torch.count_nonzero(segment_tokens))

                segment_tokens, \
                segment_values, \
                segment_rel_x_coords, \
                segment_rel_y_coords = self._sample_seq(
                    tokens=segment_tokens,
                    values=segment_values,
                    rel_x_coords=segment_rel_x_coords,
                    rel_y_coords=segment_rel_y_coords,
                    n_nz_tokens=segment_n_nz_tokens,
                    size=segment_seq_len)       
                    
            return (segment_tokens,
                    segment_values,
                    segment_rel_x_coords,
                    segment_rel_y_coords)


class CellGraphDataset(CellBaseDataset):
    """Cell dataset using a multi-segment spatial-graph layout.

    Each item is the index cell plus its nearest-neighbor cells, where every
    cell occupies its own segment of gene tokens (segment 1 is the index cell,
    segments 2.. are neighbors ordered nearest-first). ``__getitem__`` returns
    a dict of per-position tensors (tokens, values, positions, segments and,
    for coord-based position encodings, relative x/y coordinates) plus optional
    special tokens, cell ID and per-cell metadata.
    """

    def __init__(self,
                 **base_dataset_kwargs,
                 ):
        """
        Torch CellGraphDataset class.

        Parameters
        -----------
        **base_dataset_kwargs:
            Keyword arguments for the initialization of the 
            CellBaseDataset.
        """
        super().__init__(**base_dataset_kwargs)

    def __getitem__(self,
                    item: int,
                    ) -> dict:
        item_dict = {}

        # Retrieve Hugging Face item once
        index = item
        item = self.dataset[index]
        # Gene-panel subsampling of a training row (panel_subsampler), before
        # the layout cut: each stored segment loses the row's dropped genes
        item, panel_stats = self._subsample_panel(index, item)
        # The genes to leave out of this row (drop_gene_tokens), if any
        drop = self._row_drop(index, item)
        if self.compact:
            if drop is not None:
                # Leave out genes: each segment refilled from its stored genes
                item = drop_tokens_compact(item, drop)
            # Rebuild the padded gene_tokens / gene_expr of a compact row
            item = expand_compact_item(item)
        elif drop is not None:
            # Leave out genes per stored segment (the stride read)
            item = drop_tokens_padded(item, drop,
                                      window=self.tokenized_seq_len_cell)
        # A row without a (trained) gene panel gets all metatokens padded
        without_panel = self._apply_gene_panel_lookup(item)

        # TODO: add special tokens from token dict directly (1 value per row)
        item['tissue_token'] = torch.tensor([103])
        item['assay_token'] = torch.tensor([104])
        item['gene_panel_token'] = torch.tensor([105])
        item['batch_token'] = torch.tensor([106])

        # Optionally subset a larger-tokenized dataset to the config layout at
        # load time -- no re-tokenization -- along TWO independent axes:
        #   * neighbors: keep the first n_segments segments (cell + nearest
        #     n_neighs neighbours); enabled by `truncate_neighbors`.
        #   * genes/cell: keep the first seq_len_cell gene tokens of each
        #     segment (top-ranked genes); enabled by setting
        #     `tokenized_seq_len_cell` (the dataset's per-segment stride) larger
        #     than seq_len_cell.
        # The cell-graph layout is dense per segment (segment s occupies
        # [(s-1)*stride : s*stride]; segment 1 = cell, 2.. = neighbours
        # nearest-first; genes within a segment are rank/count-descending), so
        # gathering the first seq_len_cell tokens of the first n_segments
        # segments matches a knn_<n_neighs> / seq_len_cell_<...> tokenization.
        # Runs BEFORE coord expansion / seg_tokens reconstruction so all
        # per-cell arrays stay aligned. No-op when neither axis is reduced.
        stride = self.tokenized_seq_len_cell
        if self.truncate_neighbors or stride != self.seq_len_cell:
            n_tok = len(item['gene_tokens'])
            if n_tok % stride != 0:
                raise ValueError(
                    f"stored gene_tokens length {n_tok} is not a multiple of "
                    f"tokenized_seq_len_cell {stride}; set tokenized_seq_len_cell "
                    "to the dataset's per-segment token count.")
            if self.seq_len_cell > stride:
                raise ValueError(
                    f"seq_len_cell {self.seq_len_cell} exceeds the dataset's "
                    f"tokenized_seq_len_cell {stride}; cannot keep more genes "
                    "per cell than were tokenized.")
            n_seg_data = n_tok // stride
            keep_seg = (int(self.n_segments) if self.truncate_neighbors
                        else n_seg_data)
            if keep_seg > n_seg_data:
                raise ValueError(
                    f"n_segments {keep_seg} exceeds the dataset's {n_seg_data} "
                    "segments; the dataset has fewer neighbours than requested.")
            # Only re-slice if a dimension actually shrinks.
            if keep_seg != n_seg_data or self.seq_len_cell != stride:
                idx = torch.cat([
                    torch.arange(s * stride, s * stride + self.seq_len_cell)
                    for s in range(keep_seg)])
                item['gene_tokens'] = item['gene_tokens'][idx]
                if 'gene_expr' in item:
                    item['gene_expr'] = item['gene_expr'][idx]
                if 'seg_tokens' in item:
                    item['seg_tokens'] = item['seg_tokens'][idx]
                for _ck in ('rel_x_coord', 'rel_y_coord'):
                    if _ck in item:
                        item[_ck] = (item[_ck][idx]
                                     if len(item[_ck]) == n_tok
                                     else item[_ck][:keep_seg])

        # Expand spatial coordinates (TODO: if statement to support old API)
        if 'rel_x_coord' in item.keys():
            if len(item['rel_x_coord']) != len(item['gene_tokens']):
                item['rel_x_coord'] = torch.repeat_interleave(
                    item['rel_x_coord'], self.seq_len_cell)
                item['rel_y_coord'] = torch.repeat_interleave(
                    item['rel_y_coord'], self.seq_len_cell)

        # Add segment to item (TODO: if statement to support old API)
        if 'seg_tokens' not in item.keys():
            seg_tokens = torch.arange(1, self.n_segments + 1)
            seg_tokens = torch.repeat_interleave(
                seg_tokens, self.seq_len_cell)
            # Mask out positions where gene_tokens == 0
            seg_tokens = seg_tokens * (item['gene_tokens'] != 0).long()
            item['seg_tokens'] = seg_tokens

        # Get (sampled) gene tokens, positions, segments, and values for
        # index cell segment
        item_dict['tokens'], \
        item_dict['values'], \
        item_dict['rel_x_coords'], \
        item_dict['rel_y_coords'] = self._get_segment_seq(
            item=item,
            segment=1, # index cell segment
            segment_seq_len=self.seq_len_cell)

        if self.gt_type == 'rank':
            del(item_dict['values'])

        segment_token_zero_mask = item_dict['tokens'].eq(0)
            
        if self.gt_type != 'counts':
            item_dict['positions'] = torch.arange(
                1, item_dict['tokens'].size(0) + 1, dtype=torch.long)
            item_dict['positions'][segment_token_zero_mask] = torch.tensor(
                0, dtype=torch.long)
        item_dict['segments'] = torch.ones_like(item_dict['tokens'])
        item_dict['segments'][segment_token_zero_mask] = torch.tensor(
            0, dtype=torch.long)

        if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
            item_dict['rel_x_coords'][segment_token_zero_mask] = torch.tensor(
                float('-inf'), dtype=torch.float)
            item_dict['rel_y_coords'][segment_token_zero_mask] = torch.tensor(
                float('-inf'), dtype=torch.float)
        else:
            del(item_dict['rel_x_coords'])
            del(item_dict['rel_y_coords'])

        # Get (sampled) gene tokens, positions, segments and values for
        # neighbor cell segments
        #seg_tokens = torch.where(
        #    item['seg_tokens'] != 0,
        #    item['seg_tokens'] - 104,
        #    item['seg_tokens'])

        for segment in torch.unique(item['seg_tokens']):
            if segment.item() > 1: # neighbor cell segments
                segment_tokens, \
                segment_values, \
                segment_rel_x_coords, \
                segment_rel_y_coords = self._get_segment_seq(
                    item=item,
                    segment=segment.item(),
                    segment_seq_len=self.seq_len_cell)

                segment_zero_mask = segment_tokens.eq(0)

                if self.gt_type != 'counts':
                    segment_pos = torch.arange(
                        1, segment_tokens.size(0) + 1, dtype=torch.long)
                    segment_pos[segment_zero_mask] = torch.tensor(
                        0, dtype=torch.long)
                    item_dict['positions'] = torch.cat(
                        [item_dict['positions'], segment_pos], dim=0)
                if self.gt_type != 'rank':
                    item_dict['values'] = torch.cat(
                        [item_dict['values'], segment_values], dim=0)
                item_dict['tokens'] = torch.cat(
                    [item_dict['tokens'], segment_tokens], dim=0)
                segment_tensor = torch.where(
                    segment_tokens != 0,
                    segment,
                    torch.tensor(0, dtype=torch.long)).to(dtype=torch.long)
                item_dict['segments'] = torch.cat(
                    [item_dict['segments'], segment_tensor], dim=0)
                if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
                    segment_rel_x_coords[segment_zero_mask] = torch.tensor(
                        float('-inf'), dtype=torch.float)
                    segment_rel_y_coords[segment_zero_mask] = torch.tensor(
                        float('-inf'), dtype=torch.float)
                    item_dict['rel_x_coords'] = torch.cat(
                    [item_dict['rel_x_coords'], segment_rel_x_coords], dim=0)
                    item_dict['rel_y_coords'] = torch.cat(
                    [item_dict['rel_y_coords'], segment_rel_y_coords], dim=0)

        current_len = item_dict['tokens'].size(0)
        target_len = self.seq_len_cell + self.seq_len_neighborhood

        if current_len > target_len:
            # Truncate tokens
            item_dict['tokens'] = item_dict['tokens'][:target_len]
            item_dict['segments'] = item_dict['segments'][:target_len]
            if self.gt_type != 'counts':
                item_dict['positions'] = item_dict['positions'][:target_len]
            if self.gt_type != 'rank':
                item_dict['values'] = item_dict['values'][:target_len]
            if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
                item_dict['rel_x_coords'] = item_dict['rel_x_coords'][
                    :target_len]
                item_dict['rel_y_coords'] = item_dict['rel_y_coords'][
                    :target_len]
        elif current_len < target_len:
            # Pad tokens
            pad_len = target_len - current_len
            item_dict['tokens'] = F.pad(
                item_dict['tokens'], (0, pad_len), value=0)
            item_dict['segments'] = F.pad(
                item_dict['segments'], (0, pad_len), value=0)
            if self.gt_type != 'counts':
                item_dict['positions'] = F.pad(
                    item_dict['positions'], (0, pad_len), value=0)
            if self.gt_type != 'rank':
                item_dict['values'] = F.pad(
                    item_dict['values'], (0, pad_len), value=0.0)
            if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
                item_dict['rel_x_coords'] = F.pad(
                    item_dict['rel_x_coords'],
                    (0, pad_len),
                    value=float('-inf'))
                item_dict['rel_y_coords'] = F.pad(
                    item_dict['rel_y_coords'],
                    (0, pad_len),
                    value=float('-inf'))                     

        # Add special tokens
        if self.n_special_tokens > 0:
            if self.pad_special_tokens or without_panel:
                # IMPORTANT: each special token slot is ONE sequence
                # position. `_add_special_seq` iterates over
                # ``self.special_tokens`` and prepends
                # ``item[f'{spc_tk}_token']`` per iteration; the total
                # number of prepended tokens is therefore
                # ``len(special_tokens) * len(item[f'{spc_tk}_token'])``.
                # Per-slot vectors must be length 1 (not
                # n_special_tokens) so the prepend count matches the
                # n_special_tokens entries prepended to coords /
                # segments / positions. Using
                # `[0] * self.n_special_tokens` here happens to work
                # at n_special_tokens=1 (1*1=1) but produces an
                # n_special_tokens**2-sized prepend for >1, which
                # misaligns tokens vs coords at inference.
                for spc_tk in self.special_tokens:
                    item[f'{spc_tk}_token'] = torch.tensor([0])
                    item[f'{spc_tk}_value'] = torch.tensor([0])
            item_dict = self._add_special_seq(item=item,
                                              item_dict=item_dict)

        # Add cell ID
        if self.include_cell_id:
            item_dict['cell_id'] = item['cell_id']

        if self.nz_spc:
            item_dict['segments'][
                (item_dict['segments'] != 0) & (
                    torch.arange(len(item_dict['segments'])
                    ) >= self.n_special_tokens)] += self.n_special_tokens

        if without_panel and self.n_special_tokens > 0:
            self._pad_metatoken_slots(item_dict)

        # Expose per-cell metadata (batch_value, assay_value, ...) as
        # scalar fields independent of self.special_tokens.
        item_dict = self._attach_metadata(item=item, item_dict=item_dict)

        if panel_stats is not None:
            # Not a `_value` key: no metadata or correction code reads it
            item_dict['panel_subsample_stats'] = torch.from_numpy(panel_stats)

        return item_dict


class CellNeighborhoodDataset(CellBaseDataset):
    """Cell dataset using a two-segment cell-plus-neighborhood layout.

    Each item consists of exactly two segments produced by the
    ``CellNeighborhoodTokenizer``: segment 1 is the index cell and segment 2 is
    a single aggregated neighborhood. ``__getitem__`` returns a dict of
    per-position tensors (tokens, values, positions, segments and, for
    coord-based position encodings, relative x/y coordinates) plus optional
    special tokens, cell ID and per-cell metadata.
    """

    def __init__(self,
                 **base_dataset_kwargs
                 ):
        """
        Torch CellNeighborhoodDataset class.

        Parameters
        -----------
        **base_dataset_kwargs:
            Keyword arguments for the initialization of the
            CellBaseDataset.
        """
        if is_compact(base_dataset_kwargs.get('dataset')):
            raise ValueError(
                'The compact storage format is only written for cell-graph '
                'datasets (CellGraphTokenizer).')
        if base_dataset_kwargs.get('panel_subsampler') is not None:
            raise ValueError(
                'Gene-panel subsampling (panel_subsampler) is only '
                'implemented for cell-graph datasets (CellGraphTokenizer).')
        super().__init__(**base_dataset_kwargs)

    def _get_segment_seq(self,
                         item: int,
                         segment: int,
                         segment_seq_len: int,
                         ) -> tuple[list[int], list[float]]:
        """
        Get gene tokens and values for a given segment. Overrides the
        base class method to handle the two-segment layout (cell +
        aggregated neighborhood) used by the CellNeighborhoodTokenizer.

        Parameters
        -----------
        item:
            Index of the cell in the Hugging Face dataset.
        segment:
            Index of the segment for which tokens are retrieved.
        segment_seq_len:
            Desired length of the segment token sequence.

        Returns
        --------
        segment_tokens:
            List of tokens for a given segment.
        segment_values:
            List of values for a given segment.
        segment_rel_x_coords:
            List of relative x coordinates for a given segment.
        segment_rel_y_coords:
            List of relative y coordinates for a given segment.
        """
        # Determine segment boundaries based on the two-segment layout
        if segment == 1:
            segment_start_idx = 0
            segment_end_idx = self.seq_len_cell
        elif segment == 2:
            segment_start_idx = self.seq_len_cell
            segment_end_idx = self.seq_len_cell + self.seq_len_neighborhood
        else:
            raise ValueError(
                f"CellNeighborhoodDataset only supports segments 1 and 2, "
                f"got {segment}.")

        segment_tokens = item['gene_tokens'][
            segment_start_idx:segment_end_idx]
        if self.gt_type != 'rank':
            segment_values = item['gene_expr'][
                segment_start_idx:segment_end_idx]
        else:
            segment_values = None
        if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
            segment_rel_x_coords = item['rel_x_coord'][
                segment_start_idx:segment_end_idx]
            segment_rel_y_coords = item['rel_y_coord'][
                segment_start_idx:segment_end_idx]
        else:
            segment_rel_x_coords = None
            segment_rel_y_coords = None

        if segment != 1 and self.sep_gene_tokens_neb:
            segment_token_nz_mask = segment_tokens.ne(0)
            segment_tokens[segment_token_nz_mask] += self.vocab_size

        # Validate segment length
        if (self.sampling_strategy is not None and 'rep' in
        self.sampling_strategy):
            pass
        else:
            if segment_tokens.size(0) < segment_seq_len:
                raise ValueError(
                    'Sequence length for a given segment cannot be larger '
                    'than segment size when not sampling with replacement.')

        # If no sampling strategy is specified, use all tokens up to
        # specified length
        if self.sampling_strategy is None:
            segment_tokens = segment_tokens[:segment_seq_len]
            if self.gt_type != 'rank':
                segment_values = segment_values[:segment_seq_len]
            if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
                segment_rel_x_coords = segment_rel_x_coords[
                    :segment_seq_len]
                segment_rel_y_coords = segment_rel_y_coords[
                    :segment_seq_len]
        # Otherwise, sample a subset of tokens based on the sampling
        # strategy
        else:
            segment_n_nz_tokens = int(
                torch.count_nonzero(segment_tokens))

            segment_tokens, \
            segment_values, \
            segment_rel_x_coords, \
            segment_rel_y_coords = self._sample_seq(
                tokens=segment_tokens,
                values=segment_values,
                rel_x_coords=segment_rel_x_coords,
                rel_y_coords=segment_rel_y_coords,
                n_nz_tokens=segment_n_nz_tokens,
                size=segment_seq_len)

        return (segment_tokens,
                segment_values,
                segment_rel_x_coords,
                segment_rel_y_coords)

    def __getitem__(self,
                    item: int
                    ) -> dict:
        item_dict = {}

        # Retrieve Hugging Face item once
        index = item
        item = self.dataset[index]
        # The genes to leave out of this row (drop_gene_tokens), if any
        drop = self._row_drop(index, item)
        if drop is not None:
            # Leave out genes within the cell and the neighborhood segment
            item = drop_tokens_padded(
                item, drop,
                window=[0, self.seq_len_cell,
                        self.seq_len_cell + self.seq_len_neighborhood])
        # A row without a (trained) gene panel gets all metatokens padded
        without_panel = self._apply_gene_panel_lookup(item)

        # TODO: add special tokens from token dict directly (1 value per row)
        item['tissue_token'] = torch.tensor([103])
        item['assay_token'] = torch.tensor([104])
        item['gene_panel_token'] = torch.tensor([105])
        item['batch_token'] = torch.tensor([106])

        # Add segment to item (TODO: if statement to support old API)
        if 'seg_tokens' not in item.keys():
            seg_tokens = torch.cat([
                torch.ones(self.seq_len_cell, dtype=torch.long),
                torch.full((self.seq_len_neighborhood,), 2, dtype=torch.long),
            ])
            # Mask out positions where gene_tokens == 0
            seg_tokens = seg_tokens * (item['gene_tokens'] != 0).long()
            item['seg_tokens'] = seg_tokens
        
        # Get (sampled) gene tokens, positions, segments, and values
        gene_tokens_cell, \
        values_cell, \
        rel_x_coords_cell, \
        rel_y_coords_cell = self._get_segment_seq(
            item=item,
            segment=1, # cell seg
            segment_seq_len=self.seq_len_cell)
        gene_tokens_neigh, \
        values_neigh, \
        rel_x_coords_neigh, \
        rel_y_coords_neigh = self._get_segment_seq(
            item=item,
            segment=2, # neigh seg
            segment_seq_len=self.seq_len_neighborhood)
        item_dict['tokens'] = torch.cat(
            [gene_tokens_cell, gene_tokens_neigh], dim=0)

        segments_cell = torch.where(
            gene_tokens_cell != 0, torch.tensor(1), torch.tensor(0)).to(
                dtype=torch.long)
        segments_neigh = torch.where(
            gene_tokens_neigh != 0, torch.tensor(2), torch.tensor(0)).to(
                dtype=torch.long)
        item_dict['segments'] = torch.cat(
            [segments_cell, segments_neigh], dim=0)
        if self.cell_pos_enc in _COORD_BASED_POS_ENCS:
            item_dict['rel_x_coords'] = torch.cat(
                [rel_x_coords_cell, rel_x_coords_neigh], dim=0)
            item_dict['rel_y_coords'] = torch.cat(
                [rel_y_coords_cell, rel_y_coords_neigh], dim=0)

        if self.gt_type != 'counts':
            item_dict['positions'] = torch.cat([
                torch.arange(1, gene_tokens_cell.size(0) + 1),
                torch.arange(1, gene_tokens_neigh.size(0) + 1)])
            item_dict['positions'] = item_dict['positions'] * (
                item_dict['tokens'] != 0).to(item_dict['positions'].dtype)

        if self.gt_type != 'rank':
            item_dict['values'] = torch.cat([values_cell, values_neigh], dim=0)

        # Add special tokens
        if self.n_special_tokens > 0:
            if self.pad_special_tokens or without_panel:
                # See CellGraphDataset for the rationale: each
                # special-token slot is ONE sequence position, so the
                # per-slot vector must have length 1. Using
                # `[0] * n_special_tokens` here was the same off-by-N
                # bug -- works at n_special_tokens=1, breaks for >1.
                for spc_tk in self.special_tokens:
                    item[f'{spc_tk}_token'] = torch.tensor([0])
                    item[f'{spc_tk}_value'] = torch.tensor([0])
            item_dict = self._add_special_seq(item=item,
                                              item_dict=item_dict)

        # Add cell ID
        if self.include_cell_id:
            item_dict['cell_id'] = item['cell_id']

        if self.nz_spc:
            item_dict['segments'][
                (item_dict['segments'] != 0) & (
                    torch.arange(len(item_dict['segments'])
                    ) >= self.n_special_tokens)] += self.n_special_tokens

        if without_panel and self.n_special_tokens > 0:
            self._pad_metatoken_slots(item_dict)

        # Expose per-cell metadata (batch_value, assay_value, ...) as
        # scalar fields independent of self.special_tokens.
        item_dict = self._attach_metadata(item=item, item_dict=item_dict)

        return item_dict


def init_cell_dataset(tokenizer_type: Literal['cell_graph',
                                              'cell_neigh'],
                      **cell_dataset_kwargs,
                      ) -> CellGraphDataset | CellNeighborhoodDataset:
    """
    Initialize CellDataset based on tokenizer type.
    """
    if tokenizer_type == 'cell_graph':
        cell_dataset = CellGraphDataset(**cell_dataset_kwargs)
    elif tokenizer_type  == 'cell_neigh':
        cell_dataset = CellNeighborhoodDataset(**cell_dataset_kwargs)

    return cell_dataset