# micro_gpt.py
import math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import random
import re

# ------------- Hyperparameters -------------
device = "cuda" if torch.cuda.is_available() else "cpu"
vocab = None  
block_size = 20        
batch_size = 32
n_layers = 4            
n_heads = 4
d_model = 128
d_ff = 1024
dropout = 0.1
lr = 3e-4
epochs = 50
# -------------------------------------------

# ---------------- Tokenizer ----------------
class WordTokenizer:
    def __init__(self, texts):
        # Split on non-alphanumeric characters
        words = []
        for t in texts:
            tokens = re.findall(r"\b\w+\b", t.lower())
            words.extend(tokens)

        unique_words = sorted(list(set(words)))
        self.stoi = {w: i for i, w in enumerate(unique_words)}
        self.itos = {i: w for w, i in self.stoi.items()}
        self.vocab_size = len(self.stoi)

    def encode(self, text):
        return [self.stoi[w] for w in re.findall(r"\b\w+\b", text.lower()) if w in self.stoi]

    def decode(self, tokens):
        return " ".join([self.itos[t] for t in tokens])

class CharTokenizer:
    def __init__(self, texts):
        chars = sorted(list(set("".join(texts) + "\n")))
        self.chars = chars
        self.stoi = {c:i for i,c in enumerate(chars)}
        self.itos = {i:c for i,c in enumerate(chars)}
        self.vocab_size = len(chars)
    def encode(self, s):
        return [self.stoi[c] for c in s]
    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

# ---------------- Dataset -------------------
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, block_size):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.data = []
        # concatenate texts with a separator
        joined = "\n".join(texts)
        tokens = tokenizer.encode(joined)
        #for i in range(0, max(1, len(tokens) - block_size), block_size):
        for i in range(0, max(1, len(tokens) - block_size)):
            x = tokens[i:i+block_size]
            y = tokens[i+1:i+block_size+1]
            if len(x) == block_size and len(y) == block_size:
                self.data.append((x,y))
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        x,y = self.data[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

# ------------- Model Blocks ----------------
def causal_mask(sz, device):
    return torch.tril(torch.ones(sz, sz, device=device)).unsqueeze(0).unsqueeze(0)  # (1,1,sz,sz)

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x, mask=None):
        B, T, C = x.size()
        qkv = self.qkv(x)  # (B,T,3C)
        q,k,v = qkv.chunk(3, dim=-1)
        # split heads
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1,2)  # (B,heads,T,head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1,2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1,2)
        # scaled dot product
        att = (q @ k.transpose(-2,-1)) / math.sqrt(self.head_dim)  # (B,heads,T,T)
        if mask is not None:
            att = att.masked_fill(mask[:, :, :T, :T] == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        att = self.dropout(att)
        out = att @ v  # (B,heads,T,head_dim)
        out = out.transpose(1,2).contiguous().view(B, T, C)
        out = self.out(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask=mask)
        x = x + self.ff(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, d_ff, block_size, dropout):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.block_size = block_size
    def forward(self, idx, targets=None):
        B, T = idx.size()
        if T > self.block_size:
            raise ValueError("Sequence length too long")
        tok = self.token_emb(idx)           # (B,T,C)
        pos = self.pos_emb(torch.arange(T, device=idx.device))[None, :, :]
        x = self.drop(tok + pos)
        mask = causal_mask(T, idx.device)  # shape (1,1,T,T)
        for b in self.blocks:
            x = b(x, mask=mask)
        x = self.ln_f(x)
        logits = self.head(x)  # (B,T,vocab)
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

# ------------- Utilities -------------------
def generate(model, tokenizer, start_str="", max_new_tokens=200, temperature=1.0, top_k=None):
    model.eval()
    device = next(model.parameters()).device
    idx = torch.tensor([tokenizer.encode(start_str)], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        if idx.size(1) > model.block_size:
            idx = idx[:, -model.block_size:]
        logits, _ = model(idx)
        logits = logits[:, -1, :] / max(1e-8, temperature)
        if top_k is not None:
            top_k = min(top_k, logits.size(-1))
            v, _ = torch.topk(logits, top_k)
            min_topk = v[:, -1].unsqueeze(1)
            logits = torch.where(logits < min_topk, torch.full_like(logits, -1e10), logits)
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return tokenizer.decode(idx[0].tolist())

# ------------- Training --------------------
def train(
    texts,
    epochs=50,
    d_model=128,
    n_layers=4,
    n_heads=4,
    d_ff=1024,
    block_size=20,
    dropout=0.1,
    lr=3e-4,
    batch_size=32
):
    global vocab
    tokenizer = WordTokenizer(texts)
    # tokenizer = CharTokenizer(texts)
    vocab = tokenizer
    dataset = TextDataset(texts, tokenizer, block_size)
    if len(dataset) == 0:
        raise RuntimeError("Dataset is empty — provide more text or reduce block_size.")
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    model = TinyGPT(tokenizer.vocab_size, d_model, n_layers, n_heads, d_ff, block_size, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        total_loss = 0.0
        for xb, yb in pbar:
            xb = xb.to(device)
            yb = yb.to(device)
            logits, loss = model(xb, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=total_loss/ (pbar.n + 1e-9))
        # simple eval sample
        sample = generate(model, tokenizer, start_str="The ", max_new_tokens=200, temperature=1.0, top_k=50)
        print(f"Sample after epoch {epoch+1}:\n{sample}\n")
    return model, tokenizer


