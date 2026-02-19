# Hints for Project 1 (Only read when stuck!)

## Hint 1: Getting Started with Bytes

Python 3 strings are Unicode. For BPE, you'll work with bytes.

```python
text = "hello"
as_bytes = text.encode('utf-8')  # b'hello'
byte_list = list(as_bytes)       # [104, 101, 108, 108, 111]

# To get single-byte tokens:
tokens = [bytes([b]) for b in text.encode('utf-8')]
# [b'h', b'e', b'l', b'l', b'o']
```

---

## Hint 2: Counting Pairs

Think about iterating with `zip`:

```python
sequence = [b'a', b'b', b'c']
pairs = zip(sequence[:-1], sequence[1:])
# (b'a', b'b'), (b'b', b'c')
```

---

## Hint 3: Merging Strategy

When merging `(b'l', b'o')` in `[b'l', b'o', b'w']`:

Don't try to do it in-place. Build a new list:
- Walk through the sequence
- If current + next == pair, append merged token, skip next
- Otherwise, append current

---

## Hint 4: Training Loop Structure

```python
def train(self, text, num_merges):
    # 1. Initialize: convert text to list of byte sequences
    #    (one sequence per word/line depending on your design)
    
    # 2. Initialize vocab with single bytes (0-255)
    
    # 3. For each merge:
    #    a. Count pairs
    #    b. Find max
    #    c. Merge everywhere
    #    d. Add to self.merges
    #    e. Add new token to self.vocab
```

---

## Hint 5: Encoding New Text

Encoding uses the merges you learned, in ORDER:

```python
def encode(self, text):
    # Start with character-level tokens
    tokens = [bytes([b]) for b in text.encode('utf-8')]
    
    # Apply each merge rule in order
    for (a, b) in self.merges:
        # Merge all occurrences of (a, b) in tokens
        tokens = self._apply_merge(tokens, a, b)
    
    # Convert tokens to IDs
    return [self._token_to_id(t) for t in tokens]
```

---

## Still Stuck?

1. Print everything! Add `print()` statements liberally
2. Test with tiny inputs: `"aa"`, `"ab"`, `"aab"`
3. Draw the algorithm on paper first
4. Ask me for a specific hint (not the solution!)

