import torch

from GPTModel import GPTModel


# 简单文本生成：贪心解码，每轮取概率最大的词作为下一个token
# idx 是当前文本的索引数组，形状为(batch, n_tokens)
def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        # 将当前文本截断至模型支持的最大长度
        # 如果模型只支持1024个token，但当前文本长度已超过，则只保留最后1024个token作为输入
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)

        # 只关注最后一个输出的内容，因此形状会从(batch, n_tokens, vocab_size)变为(batch, vocab_size)
        logits = logits[:, -1, :]
        # 用softmax将logits转换为概率分布，形状为(batch, vocab_size)
        probas = torch.softmax(logits, dim=-1)
        # 取概率最大的词的ID作为下一个token，形状为(batch, 1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        # 将计算出的下一个词的索引添加到索引数组中，idx的形状变为(batch, n_tokens+1)
        idx = torch.cat((idx, idx_next), dim=1)

    return idx
