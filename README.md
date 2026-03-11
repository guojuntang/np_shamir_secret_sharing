# shamir-secret-sharing-numpy

A NumPy-based implementation of Shamir's Secret Sharing over finite fields, with support for floating-point secrets and homomorphic share arithmetic.

## Performance

The default prime is `P = 2^61 - 1` (a Mersenne prime). All arithmetic stays in `int64` and uses a specialized overflow-free modular multiplier that exploits the structure of this prime via 31-bit splitting — no Python big integers, no 128-bit intermediates.

Any other prime is also supported, using Python's arbitrary-precision integers as a fallback.

## Features

- Secrets are **arrays** — share an entire vector in one call
- Fixed-point encoding/decoding for `float64` data
- Homomorphic addition and multiplication (MPC building blocks)

## Requirements

- Python 3.10+
- NumPy

## Usage

See `main.py` for full examples. Quick overview:

```python
from shamir_secret_sharing import fixpoint_encode, fixpoint_decode, make_shares, reconstruct, share_add, share_mul
import numpy as np

# --- Integer secret ---
secret = np.array([42, 1337], dtype=np.int64)
shares = make_shares(secret, n=5, k=3)   # 5 shares, threshold 3
recovered = reconstruct(shares[:3])       # any k shares reconstruct

# --- Float secret ---
data = np.array([1.5, -2.3, 0.001])
shares = make_shares(fixpoint_encode(data), n=5, k=3)
recovered = fixpoint_decode(reconstruct(shares[:3]))

# --- Homomorphic addition (k shares suffice) ---
combined = [share_add(sa, sb) for sa, sb in zip(shares_a, shares_b)]
result = reconstruct(combined[:k])        # recovers a + b

# --- Homomorphic multiplication (needs 2k-1 shares) ---
product = [share_mul(sa, sb) for sa, sb in zip(shares_a, shares_b)]
result = reconstruct(product)             # needs n = 2k-1 shares, recovers a * b

# --- Custom prime ---
P31 = 2**31 - 1
shares = make_shares(secret, n=5, k=3, prime=P31)
recovered = reconstruct(shares[:3], prime=P31)
```

## API

| Function | Description |
|---|---|
| `make_shares(secret, n, k, prime=P)` | Split a 1-D int64 array into `n` shares with threshold `k` |
| `reconstruct(shares, prime=P)` | Recover the secret from any `>= k` shares |
| `fixpoint_encode(x, scale=2**16, prime=P)` | Encode float array to field elements |
| `fixpoint_decode(y, scale=2**16, prime=P)` | Decode field elements back to floats |
| `share_add(s1, s2, prime=P)` | Add two shares; result reconstructable from `k` shares |
| `share_mul(s1, s2, prime=P)` | Multiply two shares; result reconstructable from `2k-1` shares |
# np_shamir_secret_sharing
