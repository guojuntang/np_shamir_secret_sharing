import numpy as np

from shamir_secret_sharing import (
    P, SCALE,
    fixpoint_encode, fixpoint_decode,
    make_shares, reconstruct,
    share_add, share_mul,
)

P31 = 2**31 - 1  # alternative Mersenne prime


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# ── 1. Integer secret ────────────────────────────────────────────
section("1. Integer secret sharing (default prime 2^61-1)")

secret = np.array([42, 1337, 0, P - 1], dtype=np.int64)
print(f"Secret:    {secret}")

n, k = 5, 3
shares = make_shares(secret, n=n, k=k)
print(f"Shares (n={n}, k={k}):")
for x, y in shares:
    print(f"  share {x}: {y}")

recovered = reconstruct(shares[:k])
print(f"Recovered from first {k} shares: {recovered}")
print(f"Match: {np.array_equal(recovered, secret)}")


# ── 2. Threshold property ────────────────────────────────────────
section("2. Threshold property")

wrong = reconstruct(shares[:k - 1])
print(f"Recovered from only {k-1} shares: {wrong}")
print(f"Matches secret: {np.array_equal(wrong, secret)}  (expected False)")


# ── 3. Float secret via fixed-point encoding ─────────────────────
section("3. Float secret sharing")

data = np.array([1.5, -2.3, 0.001, 100.0])
print(f"Original floats: {data}")

encoded = fixpoint_encode(data)
print(f"Encoded (field elements): {encoded}")

shares = make_shares(encoded, n=5, k=3)
recovered_encoded = reconstruct(shares[:3])
recovered = fixpoint_decode(recovered_encoded)
print(f"Recovered floats: {recovered}")
print(f"Max error: {np.max(np.abs(recovered - data)):.2e}  (scale=1/{SCALE})")


# ── 4. Custom prime ───────────────────────────────────────────────
section(f"4. Custom prime (P31 = 2^31-1 = {P31})")

data_small = np.array([0.5, -0.25, 1.0])
encoded = fixpoint_encode(data_small, prime=P31)
shares = make_shares(encoded, n=5, k=3, prime=P31)
recovered = fixpoint_decode(reconstruct(shares[:3], prime=P31), prime=P31)
print(f"Original: {data_small}")
print(f"Recovered: {recovered}")
print(f"Max error: {np.max(np.abs(recovered - data_small)):.2e}")


# ── 5. Homomorphic addition ──────────────────────────────────────
section("5. Homomorphic addition  (a + b without revealing a or b)")

a = np.array([10, 20, 30], dtype=np.int64)
b = np.array([ 1,  2,  3], dtype=np.int64)
print(f"a = {a},  b = {b},  a+b = {a + b}")

n, k = 5, 3
shares_a = make_shares(a, n=n, k=k)
shares_b = make_shares(b, n=n, k=k)

# Each party adds their own shares locally — no reconstruction needed
combined = [share_add(shares_a[i], shares_b[i]) for i in range(n)]

recovered = reconstruct(combined[:k])
print(f"Recovered a+b from combined shares: {recovered}")
print(f"Match: {np.array_equal(recovered, a + b)}")


# ── 6. Homomorphic multiplication ────────────────────────────────
section("6. Homomorphic multiplication  (a * b without revealing a or b)")

# Pointwise share multiplication doubles the polynomial degree to 2(k-1),
# so reconstruction requires at least 2k-1 shares.
a = np.array([2, 3, 5], dtype=np.int64)
b = np.array([4, 6, 7], dtype=np.int64)
print(f"a = {a},  b = {b},  a*b = {a * b}")

k = 3
n = 2 * k - 1   # minimum shares needed after degree doubling
print(f"k={k}, so we need n >= 2k-1 = {n} shares")

shares_a = make_shares(a, n=n, k=k)
shares_b = make_shares(b, n=n, k=k)

product_shares = [share_mul(shares_a[i], shares_b[i]) for i in range(n)]

recovered = reconstruct(product_shares)
print(f"Recovered a*b from product shares: {recovered}")
print(f"Match: {np.array_equal(recovered, a * b)}")
