# Project 1: Tokenization & Embeddings - Notes

## Key Concepts to Understand

### Why Tokenization?
- Neural networks need numbers, not text
- Character-level: too long sequences, no semantic units
- Word-level: huge vocab, can't handle new words
- BPE: sweet spot - subword units, handles OOV

### The BPE Algorithm
1. Start with character vocabulary
2. Count all adjacent pairs
3. Merge most frequent pair → new token
4. Repeat until desired vocab size

### Questions to Answer as You Build

- [ ] Why do we merge the MOST frequent pair first?
- [ ] What happens if you merge in a different order?
- [ ] How does vocab size affect tokenization quality?
- [ ] What's the relationship between num_merges and vocab_size?

---

## My Implementation Notes

(Write your observations here as you build)

### What worked:


### What didn't work (and why):


### Surprising discoveries:


### Things I'd do differently:


---

## Checkpoint Progress

- [ ] `get_pair_counts()` working
- [ ] `merge_pair()` working  
- [ ] `train()` working
- [ ] `encode()` working
- [ ] `decode()` working
- [ ] Round-trip test passing
- [ ] Token visualizer built
- [ ] Embedding comparison plotted

---

## Resources I Used

(Add links as you research)

- Original BPE paper: https://arxiv.org/abs/1508.07909
- 

---

## Meme-worthy moments

(Screenshots/observations that made you laugh or cry)

