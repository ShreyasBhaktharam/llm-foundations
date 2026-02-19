# Project 0: Autograd & Language Models - Notes

## Karpathy Zero to Hero Progress

| Video | Status | Date Completed |
|-------|--------|----------------|
| micrograd | ✅ Done | |
| makemore Part 1 (bigram) | ⬜ | |
| makemore Part 2 (MLP) | ⬜ | |
| makemore Part 3 (activations/BatchNorm) | ⬜ | |
| makemore Part 4 (backprop ninja) | ⬜ | |
| makemore Part 5 (WaveNet) | ⬜ Optional | |

---

## Key Concepts

### micrograd (completed)
- Value class wraps scalars, tracks gradients
- Computational graph built during forward pass
- `backward()` propagates gradients via chain rule
- This is the foundation of PyTorch's autograd

### Bigram Model (Part 1)
- Simplest language model: P(next char | current char)
- Just a lookup table / count matrix
- Loss: negative log likelihood
- No neural network yet — just statistics

### MLP Language Model (Part 2)
- Bengio et al. 2003 architecture
- Embed characters → concatenate context → hidden layer → output
- Gradient descent to learn embeddings and weights
- First "neural" language model you'll build

### Training Dynamics (Part 3)
- Why activations matter (dead neurons, saturation)
- BatchNorm: normalize activations during training
- Gain/bias parameters for normalization
- Visualizing gradient flow

### Backprop Ninja (Part 4)
- Manually compute gradients for every operation
- Verify against PyTorch's autograd
- Deep understanding of chain rule in practice

---

## Questions to Answer as You Build

### Bigram
- [ ] Why is the bigram model so limited?
- [ ] What's the theoretical minimum loss for bigrams?
- [ ] How does smoothing affect the model?

### MLP
- [ ] Why do we need embeddings instead of one-hot?
- [ ] How does context window size affect quality?
- [ ] What happens with deeper networks?

### Training Dynamics
- [ ] What does a "healthy" activation histogram look like?
- [ ] Why do gradients vanish/explode?
- [ ] How does BatchNorm fix this?

---

## My Implementation Notes

### Bigram Model

**What worked:**


**What didn't work:**


**Observations:**


### MLP Model

**What worked:**


**What didn't work:**


**Observations:**


### Training Dynamics

**Interesting activation plots:**


**Gradient flow observations:**


---

## Checkpoint Progress

### Part 1: Bigram
- [ ] Count matrix built from names dataset
- [ ] Probability matrix computed (with smoothing)
- [ ] Can generate names (even if bad)
- [ ] Negative log likelihood computed
- [ ] Converted to neural network formulation

### Part 2: MLP
- [ ] Character embeddings implemented
- [ ] Context window concatenation working
- [ ] Hidden layer + tanh activation
- [ ] Output layer + softmax
- [ ] Training loop with minibatches
- [ ] Loss decreasing, generating decent names

### Part 3: Activations & BatchNorm
- [ ] Plotted activation histograms
- [ ] Identified saturation/dead neurons
- [ ] Implemented BatchNorm from scratch
- [ ] Training is more stable

### Part 4: Backprop Ninja
- [ ] Manual backward pass for embeddings
- [ ] Manual backward pass for linear layers
- [ ] Manual backward pass for BatchNorm
- [ ] Manual backward pass for cross-entropy
- [ ] All gradients match PyTorch (within tolerance)

---

## Resources

- [Karpathy Zero to Hero playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ)
- [makemore GitHub](https://github.com/karpathy/makemore)
- [names.txt dataset](https://github.com/karpathy/makemore/blob/master/names.txt)
- Bengio et al. 2003: "A Neural Probabilistic Language Model"

---

## Meme-worthy moments

(Screenshots/observations that made you laugh or cry)


