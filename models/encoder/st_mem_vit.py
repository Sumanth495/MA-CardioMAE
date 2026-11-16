# # Original work Copyright (c) lucidrains. <https://github.com/lucidrains/vit-pytorch>
# # Modified work Copyright (c) VUNO Inc. All rights reserved. <https://github.com/vuno/ST-MEM>

# # This source code is licensed under the license found in the
# # LICENSE file in the root directory of this source tree.
# # --------------------------------------------------------
# # References:
# # timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# # vit_pytorch: https://github.com/lucidrains/vit-pytorch
# # --------------------------------------------------------

# from typing import Optional

# import torch
# import torch.nn as nn
# from einops import rearrange
# from einops.layers.torch import Rearrange

# from models.encoder.vit import TransformerBlock


# __all__ = ['ST_MEM_ViT', 'st_mem_vit_small', 'st_mem_vit_base']


# class ST_MEM_ViT(nn.Module):
#     def __init__(self,
#                  seq_len: int,
#                  patch_size: int,
#                  num_leads: int,
#                  num_modalities: int = 1,
#                  num_classes: Optional[int] = None,
#                  width: int = 768,
#                  depth: int = 12,
#                  mlp_dim: int = 3072,
#                  heads: int = 12,
#                  dim_head: int = 64,
#                  qkv_bias: bool = True,
#                  drop_out_rate: float = 0.,
#                  attn_drop_out_rate: float = 0.,
#                  drop_path_rate: float = 0.):
#         super().__init__()
#         assert seq_len % patch_size == 0, 'The sequence length must be divisible by the patch size.'
#         self._repr_dict = {'seq_len': seq_len,
#                            'patch_size': patch_size,
#                            'num_leads': num_leads,
#                            'num_modalities': num_modalities,
#                            'num_classes': num_classes if num_classes is not None else 'None',
#                            'width': width,
#                            'depth': depth,
#                            'mlp_dim': mlp_dim,
#                            'heads': heads,
#                            'dim_head': dim_head,
#                            'qkv_bias': qkv_bias,
#                            'drop_out_rate': drop_out_rate,
#                            'attn_drop_out_rate': attn_drop_out_rate,
#                            'drop_path_rate': drop_path_rate}
#         self.width = width
#         self.depth = depth

#         # embedding layers
#         num_patches = seq_len // patch_size
#         patch_dim = patch_size
#         self.to_patch_embedding = nn.Sequential(Rearrange('b c (n p) -> b c n p', p=patch_size),
#                                                 nn.LayerNorm(patch_dim),
#                                                 nn.Linear(patch_dim, width),
#                                                 nn.LayerNorm(width))

#         self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 2, width))
#         self.sep_embedding = nn.Parameter(torch.randn(width))
#         self.lead_embeddings = nn.ParameterList(nn.Parameter(torch.randn(width))
#                                                 for _ in range(num_leads))
#         # one embedding vector per modality (e.g. 0=ECG, 1=PCG), added uniformly
#         # across every lead/patch of a given sample
#         self.modality_embeddings = nn.ParameterList(nn.Parameter(torch.randn(width))
#                                                      for _ in range(num_modalities))

#         # transformer layers
#         drop_path_rate_list = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
#         for i in range(depth):
#             block = TransformerBlock(input_dim=width,
#                                      output_dim=width,
#                                      hidden_dim=mlp_dim,
#                                      heads=heads,
#                                      dim_head=dim_head,
#                                      qkv_bias=qkv_bias,
#                                      drop_out_rate=drop_out_rate,
#                                      attn_drop_out_rate=attn_drop_out_rate,
#                                      drop_path_rate=drop_path_rate_list[i])
#             self.add_module(f'block{i}', block)
#         self.dropout = nn.Dropout(drop_out_rate)
#         self.norm = nn.LayerNorm(width)

#         # classifier head
#         self.head = nn.Identity() if num_classes is None else nn.Linear(width, num_classes)

#     def reset_head(self, num_classes: Optional[int] = None):
#         del self.head
#         self.head = nn.Identity() if num_classes is None else nn.Linear(self.width, num_classes)

#     def forward_encoding(self, series, modality_idx=None):
#         """
#         series: (b, num_leads, seq_len)
#         modality_idx: optional (b,) long tensor, one modality id per sample
#                       (e.g. 0=ECG, 1=PCG). If None, no modality embedding is added
#                       (fully backward-compatible with single-modality checkpoints/configs).
#         """
#         num_leads = series.shape[1]
#         if num_leads > len(self.lead_embeddings):
#             raise ValueError(f'Number of leads ({num_leads}) exceeds the number of lead embeddings')
#         if modality_idx is not None and modality_idx.max().item() >= len(self.modality_embeddings):
#             raise ValueError(f'modality_idx exceeds the number of modality embeddings '
#                              f'({len(self.modality_embeddings)})')

#         x = self.to_patch_embedding(series)
#         b, _, n, _ = x.shape
#         x = x + self.pos_embedding[:, 1:n + 1, :].unsqueeze(1)

#         # lead indicating modules
#         sep_embedding = self.sep_embedding[None, None, None, :]
#         left_sep = sep_embedding.expand(b, num_leads, -1, -1) + self.pos_embedding[:, :1, :].unsqueeze(1)
#         right_sep = sep_embedding.expand(b, num_leads, -1, -1) + self.pos_embedding[:, -1:, :].unsqueeze(1)
#         x = torch.cat([left_sep, x, right_sep], dim=2)
#         lead_embeddings = torch.stack([self.lead_embeddings[i] for i in range(num_leads)]).unsqueeze(0)
#         lead_embeddings = lead_embeddings.unsqueeze(2).expand(b, -1, n + 2, -1)
#         x = x + lead_embeddings

#         # modality indicating module: same vector added to every lead/patch of a sample
#         if modality_idx is not None:
#             mod_embeddings = torch.stack([self.modality_embeddings[m] for m in modality_idx])  # (b, width)
#             mod_embeddings = mod_embeddings[:, None, None, :].expand(-1, num_leads, n + 2, -1)
#             x = x + mod_embeddings

#         x = rearrange(x, 'b c n p -> b (c n) p')

#         x = self.dropout(x)
#         for i in range(self.depth):
#             x = getattr(self, f'block{i}')(x)

#         # remove SEP embeddings
#         x = rearrange(x, 'b (c n) p -> b c n p', c=num_leads)
#         x = x[:, :, 1:-1, :]

#         x = torch.mean(x, dim=(1, 2))
#         return self.norm(x)

#     def forward(self, series, modality_idx=None):
#         x = self.forward_encoding(series, modality_idx)
#         return self.head(x)

#     def __repr__(self):
#         print_str = f"{self.__class__.__name__}(\n"
#         for k, v in self._repr_dict.items():
#             print_str += f'    {k}={v},\n'
#         print_str += ')'
#         return print_str


# def st_mem_vit_small(num_leads, num_modalities=1, num_classes=None, seq_len=2250, patch_size=75, **kwargs):
#     model_args = dict(seq_len=seq_len,
#                       patch_size=patch_size,
#                       num_leads=num_leads,
#                       num_modalities=num_modalities,
#                       num_classes=num_classes,
#                       width=384,
#                       depth=12,
#                       heads=6,
#                       mlp_dim=1536,
#                       **kwargs)
#     return ST_MEM_ViT(**model_args)


# def st_mem_vit_base(num_leads, num_modalities=1, num_classes=None, seq_len=2250, patch_size=75, **kwargs):
#     model_args = dict(seq_len=seq_len,
#                       patch_size=patch_size,
#                       num_leads=num_leads,
#                       num_modalities=num_modalities,
#                       num_classes=num_classes,
#                       width=768,
#                       depth=12,
#                       heads=12,
#                       mlp_dim=3072,
#                       **kwargs)
#     return ST_MEM_ViT(**model_args)



# Original work Copyright (c) lucidrains. <https://github.com/lucidrains/vit-pytorch>
# Modified work Copyright (c) VUNO Inc. All rights reserved. <https://github.com/vuno/ST-MEM>

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# vit_pytorch: https://github.com/lucidrains/vit-pytorch
# --------------------------------------------------------

from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange

from models.encoder.vit import TransformerBlock


__all__ = ['ST_MEM_ViT', 'st_mem_vit_small', 'st_mem_vit_base']


class ST_MEM_ViT(nn.Module):
    def __init__(self,
                 seq_len: int,
                 patch_size: int,
                 num_leads: int,
                 num_modalities: int = 1,
                 num_classes: Optional[int] = None,
                 width: int = 768,
                 depth: int = 12,
                 mlp_dim: int = 3072,
                 heads: int = 12,
                 dim_head: int = 64,
                 qkv_bias: bool = True,
                 drop_out_rate: float = 0.,
                 attn_drop_out_rate: float = 0.,
                 drop_path_rate: float = 0.):
        super().__init__()
        assert seq_len % patch_size == 0, 'The sequence length must be divisible by the patch size.'
        self._repr_dict = {'seq_len': seq_len,
                           'patch_size': patch_size,
                           'num_leads': num_leads,
                           'num_modalities': num_modalities,
                           'num_classes': num_classes if num_classes is not None else 'None',
                           'width': width,
                           'depth': depth,
                           'mlp_dim': mlp_dim,
                           'heads': heads,
                           'dim_head': dim_head,
                           'qkv_bias': qkv_bias,
                           'drop_out_rate': drop_out_rate,
                           'attn_drop_out_rate': attn_drop_out_rate,
                           'drop_path_rate': drop_path_rate}
        self.width = width
        self.depth = depth

        # embedding layers
        num_patches = seq_len // patch_size
        patch_dim = patch_size
        self.to_patch_embedding = nn.Sequential(Rearrange('b c (n p) -> b c n p', p=patch_size),
                                                nn.LayerNorm(patch_dim),
                                                nn.Linear(patch_dim, width),
                                                nn.LayerNorm(width))

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 2, width))
        self.sep_embedding = nn.Parameter(torch.randn(width))
        self.lead_embeddings = nn.ParameterList(nn.Parameter(torch.randn(width))
                                                for _ in range(num_leads))
        # one embedding vector per modality (e.g. 0=ECG, 1=PCG), added uniformly
        # across every lead/patch of a given sample
        self.modality_embeddings = nn.ParameterList(nn.Parameter(torch.randn(width))
                                                     for _ in range(num_modalities))

        # transformer layers
        drop_path_rate_list = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        for i in range(depth):
            block = TransformerBlock(input_dim=width,
                                     output_dim=width,
                                     hidden_dim=mlp_dim,
                                     heads=heads,
                                     dim_head=dim_head,
                                     qkv_bias=qkv_bias,
                                     drop_out_rate=drop_out_rate,
                                     attn_drop_out_rate=attn_drop_out_rate,
                                     drop_path_rate=drop_path_rate_list[i])
            self.add_module(f'block{i}', block)
        self.dropout = nn.Dropout(drop_out_rate)
        self.norm = nn.LayerNorm(width)

        # classifier head
        self.head = nn.Identity() if num_classes is None else nn.Linear(width, num_classes)

    def reset_head(self, num_classes: Optional[int] = None):
        del self.head
        self.head = nn.Identity() if num_classes is None else nn.Linear(self.width, num_classes)

    def forward_encoding(self, series, modality_idx=None, return_sequence=False):
        """
        series: (b, num_leads, seq_len)
        modality_idx: optional (b,) long tensor, one modality id per sample
                      (e.g. 0=ECG, 1=PCG). If None, no modality embedding is added
                      (fully backward-compatible with single-modality checkpoints/configs).
        """
        num_leads = series.shape[1]
        if num_leads > len(self.lead_embeddings):
            raise ValueError(f'Number of leads ({num_leads}) exceeds the number of lead embeddings')
        if modality_idx is not None and modality_idx.max().item() >= len(self.modality_embeddings):
            raise ValueError(f'modality_idx exceeds the number of modality embeddings '
                             f'({len(self.modality_embeddings)})')

        x = self.to_patch_embedding(series)
        b, _, n, _ = x.shape
        x = x + self.pos_embedding[:, 1:n + 1, :].unsqueeze(1)

        # lead indicating modules
        sep_embedding = self.sep_embedding[None, None, None, :]
        left_sep = sep_embedding.expand(b, num_leads, -1, -1) + self.pos_embedding[:, :1, :].unsqueeze(1)
        right_sep = sep_embedding.expand(b, num_leads, -1, -1) + self.pos_embedding[:, -1:, :].unsqueeze(1)
        x = torch.cat([left_sep, x, right_sep], dim=2)
        lead_embeddings = torch.stack([self.lead_embeddings[i] for i in range(num_leads)]).unsqueeze(0)
        lead_embeddings = lead_embeddings.unsqueeze(2).expand(b, -1, n + 2, -1)
        x = x + lead_embeddings

        # modality indicating module: same vector added to every lead/patch of a sample
        if modality_idx is not None:
            mod_embeddings = torch.stack([self.modality_embeddings[m] for m in modality_idx])  # (b, width)
            mod_embeddings = mod_embeddings[:, None, None, :].expand(-1, num_leads, n + 2, -1)
            x = x + mod_embeddings

        x = rearrange(x, 'b c n p -> b (c n) p')

        x = self.dropout(x)
        for i in range(self.depth):
            x = getattr(self, f'block{i}')(x)

        # remove SEP embeddings
        x = rearrange(x, 'b (c n) p -> b c n p', c=num_leads)
        x = x[:, :, 1:-1, :]

        if return_sequence:
            # (b, num_leads, n, width) per-patch embeddings, pre-pooling -- added for
            # cross-modal generation (see models/pcg_to_ecg_generator.py), which needs
            # per-timestep structure that the pooled embedding discards. Does not
            # affect any existing call site: default is False, identical to the
            # original return value in that case.
            return self.norm(x)

        x = torch.mean(x, dim=(1, 2))
        return self.norm(x)

    def forward(self, series, modality_idx=None):
        x = self.forward_encoding(series, modality_idx)
        return self.head(x)

    def __repr__(self):
        print_str = f"{self.__class__.__name__}(\n"
        for k, v in self._repr_dict.items():
            print_str += f'    {k}={v},\n'
        print_str += ')'
        return print_str


def st_mem_vit_small(num_leads, num_modalities=1, num_classes=None, seq_len=2250, patch_size=75, **kwargs):
    model_args = dict(seq_len=seq_len,
                      patch_size=patch_size,
                      num_leads=num_leads,
                      num_modalities=num_modalities,
                      num_classes=num_classes,
                      width=384,
                      depth=12,
                      heads=6,
                      mlp_dim=1536,
                      **kwargs)
    return ST_MEM_ViT(**model_args)


def st_mem_vit_base(num_leads, num_modalities=1, num_classes=None, seq_len=2250, patch_size=75, **kwargs):
    model_args = dict(seq_len=seq_len,
                      patch_size=patch_size,
                      num_leads=num_leads,
                      num_modalities=num_modalities,
                      num_classes=num_classes,
                      width=768,
                      depth=12,
                      heads=12,
                      mlp_dim=3072,
                      **kwargs)
    return ST_MEM_ViT(**model_args)