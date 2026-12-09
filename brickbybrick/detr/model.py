"""Parallel 3D brick-set prediction, inspired by DETR. Trained from scratch."""
import math
import torch
from torch import nn
from brickbybrick.common.backbone import stage


class BrickDETR(nn.Module):
    def __init__(self, num_queries=256, base_channels=32, hidden_dim=128,
                 decoder_layers=4, heads=8, dropout=.1, blocks_per_stage=2):
        super().__init__()
        if min(num_queries, decoder_layers, heads, blocks_per_stage) < 1 or base_channels < 4:
            raise ValueError('Invalid model sizes')
        if hidden_dim < 8 or hidden_dim % heads or not 0 <= dropout < 1:
            raise ValueError('hidden_dim must divide heads and dropout must be in [0,1)')
        self.num_queries = num_queries
        self.backbone = nn.Sequential(stage(1, base_channels, blocks_per_stage, dropout),
                                      nn.MaxPool3d(2),
                                      stage(base_channels, base_channels * 2, blocks_per_stage, dropout),
                                      nn.Conv3d(base_channels * 2, hidden_dim, 1))
        # 10^3 memory tokens. Continuous XYZ features allow positions to be shared.
        z, y, x = torch.meshgrid(*(torch.linspace(-1, 1, 10) for _ in range(3)), indexing='ij')
        xyz = torch.stack([x, y, z], -1).reshape(1000, 3)
        self.register_buffer('positions', torch.cat([xyz, torch.sin(math.pi * xyz), torch.cos(math.pi * xyz)], -1))
        self.position_projection = nn.Sequential(nn.Linear(9, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.queries = nn.Embedding(num_queries, hidden_dim)
        self.layers = nn.ModuleList([nn.TransformerDecoderLayer(
            hidden_dim, heads, hidden_dim * 4, dropout, activation='gelu', batch_first=True, norm_first=True)
            for _ in range(decoder_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.class_head = nn.Linear(hidden_dim, 15)  # oriented types 0..13; no-object 14
        self.anchor_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 60))

    def predict(self, features):
        features = self.norm(features)
        return dict(type_logits=self.class_head(features),
                    anchor_logits=self.anchor_head(features).reshape(*features.shape[:2], 3, 20))

    def forward(self, x):
        if x.ndim != 5 or x.shape[1:] != (1, 20, 20, 20):
            raise ValueError('BrickDETR input must be [B,1,20,20,20]')
        memory = self.backbone(x).flatten(2).transpose(1, 2)
        memory = memory + self.position_projection(self.positions)[None]
        query_pos = self.queries.weight[None].expand(x.shape[0], -1, -1)
        features = torch.zeros_like(query_pos)
        outputs = []
        for layer in self.layers:
            features = layer(features + query_pos, memory)
            outputs.append(self.predict(features))
        result = outputs[-1]
        result['aux_outputs'] = outputs[:-1]
        return result
