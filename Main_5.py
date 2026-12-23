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
    # print("Characters:", total_characters)
    # print("Tokens:", total_tokens)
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
    print("Train loader:")
    for x, y in train_loader:
        print(x.shape, y.shape)

    print("\nValidation loader:")
    for x, y in val_loader:
        print(x.shape, y.shape)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(GPT_CONFIG_124M)
    model.to(device)    # 如果有一台支持 CUDA 的 GPU 机器，那么大语言模型将自动在 GPU 上训练且不需要修改代码
    with torch.no_grad():   # 因为还没有开始训练，所以不使用梯度追踪，这样会更高效
        train_loss = calc_loss_loader(train_loader, model, device)
        val_loss = calc_loss_loader(val_loader, model, device)
    print("Training loss:", train_loss)
    print("Validation loss:", val_loss)

    # 训练前重置随机种子，保证权重初始化可复现
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.to(device)
    #.parameters() 方法返回模型的所有可训练权重参数
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004, weight_decay=0.1
    )
    num_epochs = 10
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=5, eval_iter=5,
        start_context="Every effort moves you", tokenizer=tokenizer
    )



def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)    # .to(device) 可以将我们的数据转移到 GPU 上
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)      # 如果没有指定遍历多少个批次（num_batches），那么遍历所有批次
    else:
        # 如果 num_batches 超过数据加载器中的批次数，那么就减少批次数量，以匹配数据加载器中的总批次数
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            total_loss += loss.item()       # 每个批次的损失的总和
        else:
            break
    return total_loss / num_batches         # 对所有批次的损失求平均值


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model, encoded, max_new_tokens=50, context_size=context_size
        )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))      # 每轮之后打印一个文本样本
    model.train()

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

def train_model_simple(model, train_loader, val_loader,
                       optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    # 初始化列表以跟踪损失和所见的词元
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):             # 开始主训练循环
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()               # 重置上一个批次迭代中的损失梯度
            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            loss.backward()                     # 计算损失梯度
            optimizer.step()                    # 使用损失梯度更新模型权重
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:    # 可选的评估步骤
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {val_loss:.3f}")

        generate_and_print_sample(              # 每轮之后打印一个文本样本
            model, tokenizer, device, start_context
        )
    return train_losses, val_losses, track_tokens_seen


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    return torch.tensor(encoded).unsqueeze(0)

def token_ids_to_text(token_ids, tokenizer):
    decoded = tokenizer.decode(token_ids.squeeze(0).tolist())
    return decoded



