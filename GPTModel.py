import torch
import torch.nn as nn

from TransformerBlock import TransformerBlock
from DummyGPTModel import LayerNorm

# GPT模型：将DummyGPTModel中的DummyTransformerBlock替换为真正的TransformerBlock
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])#相当于词汇表
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        # Token嵌入,将ID转换为向量
        tok_embeds = self.tok_emb(in_idx)
        # 位置编码,device 的设置允许我们在CPU或GPU上训练模型，具体取决于输入数据所在的设备
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        # 输出头将隐藏状态转换为词表上的logits
        logits = self.out_head(x)
        return logits
