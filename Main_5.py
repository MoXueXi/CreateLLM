from CausalAttention import CausalAttention
from DummyGPTModel import DummyGPTModel
from DummyGPTModel import LayerNorm

from GPTDatasetV1 import GPTDatasetV1, create_dataloader_v1
from GPTModel import GPTModel
from MultiHeadAttention import MultiHeadAttention
from MultiHeadAttentionWrapper import MultiHeadAttentionWrapper
from NeuralNetwork import FeedForward, NeuralNetwork
from SimpleTokenizerV1 import SimpleTokenizerV1
from importlib.metadata import version
import tiktoken
import torch
from ToyDataset import ToyDataset
from torch.utils.data import DataLoader
import torch.nn.functional as F
from SelfAttention_v1 import SelfAttention_v1
import torch.nn as nn

from TransformerBlock import TransformerBlock
from GenerateTextSimple import generate_text_simple


def main_5():
    #print("Hello, World!")
    GPT_CONFIG_124M = {
        "vocab_size": 50257,     # 词汇表大小
        "context_length": 256,  # 上下文长度
        "emb_dim": 768,          # 嵌入维度
        "n_heads": 12,           # 注意力头的数量
        "n_layers": 12,          # 层数
        "drop_rate": 0.1,        # dropout率
        "qkv_bias": False        # 查询-键-值偏置
    }
    torch.manual_seed(123)
    # model = GPTModel(GPT_CONFIG_124M)
    # # model.eval()
    # text = "every effort moves"
    # tokenizer = tiktoken.get_encoding("gpt2")
    # token_ids = text_to_token_ids(text, tokenizer)
    # res = generate_text_simple(model, token_ids, 10, GPT_CONFIG_124M["context_length"])
    # text = token_ids_to_text(res, tokenizer)
    # print(text)

    file_path = "the-verdict.txt"
    tokenizer = tiktoken.get_encoding("gpt2")
    with open(file_path, "r", encoding="utf-8") as file:
        text_data = file.read()
    total_characters = len(text_data)
    total_tokens = len(tokenizer.encode(text_data))
    print("Characters:", total_characters)
    print("Tokens:", total_tokens)
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]
    train_loader = create_dataloader_v1(
        train_data,
        batch_size=2,
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0
    )
    val_loader = create_dataloader_v1(
        val_data,
        batch_size=2,
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=False,
        shuffle=False,
        num_workers=0
    )



def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    return torch.tensor(encoded).unsqueeze(0)

def token_ids_to_text(token_ids, tokenizer):
    decoded = tokenizer.decode(token_ids.squeeze(0).tolist())
    return decoded



