import torch.nn as nn

from MultiHeadAttention import MultiHeadAttention
from NeuralNetwork import FeedForward
from DummyGPTModel import LayerNorm

# Transformer块：多头注意力 + 前馈网络，均带层归一化和快捷连接（残差连接）
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # ---- 注意力块部分 ----
        shortcut = x            # 在注意力块中添加快捷连接
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut        # 将原始输入添加回来

        # ---- 前馈层部分 ----
        shortcut = x            # 在前馈层中添加快捷连接
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut        # 将原始输入添加回来

        return x
