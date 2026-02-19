# Hints for Project 0 (Only read when stuck!)

## Part 1: Bigram Model

### Hint 1: Building the Count Matrix

```python
# names.txt has one name per line
words = open('names.txt', 'r').read().splitlines()

# Use special tokens for start/end
# '.' is a common choice (or '<S>', '</S>')

# Count bigrams
import torch
N = torch.zeros((27, 27), dtype=torch.int32)  # 26 letters + '.'

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]  # string to index mapping
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1
```

### Hint 2: Converting Counts to Probabilities

```python
# Add smoothing to avoid zero probabilities
P = (N + 1).float()  # +1 smoothing
P = P / P.sum(dim=1, keepdim=True)  # normalize rows

# Now P[i, j] = P(j | i)
```

### Hint 3: Generating from the Model

```python
ix = 0  # start token '.'
name = []
while True:
    p = P[ix]
    ix = torch.multinomial(p, num_samples=1).item()
    if ix == 0:  # end token
        break
    name.append(itos[ix])
print(''.join(name))
```

### Hint 4: Computing Loss (NLL)

```python
log_likelihood = 0.0
n = 0
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        prob = P[stoi[ch1], stoi[ch2]]
        log_likelihood += torch.log(prob)
        n += 1

nll = -log_likelihood / n  # average negative log likelihood
```

---

## Part 2: MLP Model

### Hint 5: Building the Dataset

```python
block_size = 3  # context length

def build_dataset(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size  # start with '...'
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]  # slide window
    return torch.tensor(X), torch.tensor(Y)
```

### Hint 6: Embedding Lookup

```python
# C is your embedding table: (vocab_size, embed_dim)
C = torch.randn((27, 10))  # 27 chars, 10-dim embeddings

# For a batch of contexts X of shape (batch_size, block_size):
emb = C[X]  # shape: (batch_size, block_size, embed_dim)

# Flatten for the MLP:
emb_flat = emb.view(emb.shape[0], -1)  # (batch_size, block_size * embed_dim)
```

### Hint 7: The MLP Forward Pass

```python
# Parameters
C = torch.randn((27, 10))
W1 = torch.randn((30, 200))  # 3 * 10 = 30 input features
b1 = torch.randn(200)
W2 = torch.randn((200, 27))
b2 = torch.randn(27)

# Forward
emb = C[X]  # (batch, 3, 10)
h = torch.tanh(emb.view(-1, 30) @ W1 + b1)  # (batch, 200)
logits = h @ W2 + b2  # (batch, 27)
loss = F.cross_entropy(logits, Y)
```

### Hint 8: Training Loop Skeleton

```python
parameters = [C, W1, b1, W2, b2]
for p in parameters:
    p.requires_grad = True

for i in range(10000):
    # Minibatch
    ix = torch.randint(0, X.shape[0], (32,))
    
    # Forward
    emb = C[X[ix]]
    h = torch.tanh(emb.view(-1, 30) @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Y[ix])
    
    # Backward
    for p in parameters:
        p.grad = None
    loss.backward()
    
    # Update
    for p in parameters:
        p.data -= 0.1 * p.grad
```

---

## Part 3: Activations & BatchNorm

### Hint 9: Visualizing Activations

```python
# After computing h = tanh(...)
plt.hist(h.view(-1).tolist(), 50)
plt.title('Activation distribution')

# If most values are -1 or 1: saturated (bad!)
# If most values are near 0: might have dead gradients
# Ideal: spread across the range
```

### Hint 10: BatchNorm from Scratch

```python
# During training:
mean = h.mean(dim=0, keepdim=True)
var = h.var(dim=0, keepdim=True)
h_norm = (h - mean) / torch.sqrt(var + 1e-5)
h_out = gamma * h_norm + beta  # learnable scale and shift

# gamma and beta are parameters (same shape as features)
```

### Hint 11: Running Mean/Var for Inference

```python
# During training, track running stats:
running_mean = 0.9 * running_mean + 0.1 * mean
running_var = 0.9 * running_var + 0.1 * var

# During inference, use running stats (not batch stats)
```

---

## Part 4: Backprop Ninja

### Hint 12: Strategy for Manual Backprop

1. Write out forward pass step by step, saving all intermediates
2. Start from loss, work backwards
3. For each step, compute local gradient and chain
4. Compare with PyTorch: `torch.allclose(your_grad, p.grad)`

### Hint 13: Common Gradients

```python
# If y = x @ W, then:
# dy/dx = grad @ W.T
# dy/dW = x.T @ grad

# If y = x + b (broadcast), then:
# dy/db = grad.sum(dim=0)  # sum over batch

# If y = tanh(x), then:
# dy/dx = (1 - y**2) * grad
```

### Hint 14: Cross-Entropy Gradient

```python
# If loss = F.cross_entropy(logits, targets), then:
probs = F.softmax(logits, dim=1)
dlogits = probs.clone()
dlogits[range(n), targets] -= 1
dlogits /= n  # average over batch
```

---

## Still Stuck?

1. **Watch the video again** — Karpathy explains everything step by step
2. **Print shapes** — Shape mismatches are 90% of bugs
3. **Compare with PyTorch** — Use autograd to check your work
4. **Start simpler** — Test on tiny examples first (2 names, batch size 1)


