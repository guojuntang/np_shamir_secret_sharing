import numpy as np
from functools import reduce

# Default prime field (fits in signed 64-bit)
P = 2 ** 61 - 1
MASK31 = 2 ** 31 - 1
SCALE = 2 ** 16


def fixpoint_encode(x, scale=SCALE, prime=P):
    """Encode numpy array of real numbers to fixed-point integers modulo prime.

    Rounds to nearest integer after scaling, returns ndarray of dtype int64
    in the range [0, prime-1].
    """
    arr = np.array(x, copy=False)
    # allow scalars
    is_scalar = np.isscalar(x) or arr.ndim == 0
    vals = np.rint(arr * scale).astype(np.int64)
    # map negatives into field [0, prime-1]
    vals = np.mod(vals, prime).astype(np.int64)
    if is_scalar:
        return vals.item()
    return vals


def fixpoint_decode(y, scale=SCALE, prime=P):
    """Decode fixed-point integers (mod prime) back to floats.

    Values > prime//2 are interpreted as negative residues.
    Returns ndarray of dtype float64 (or scalar float for scalar input).
    """
    arr = np.array(y, copy=False)
    is_scalar = np.isscalar(y) or arr.ndim == 0
    vals = arr.astype(np.int64)
    # Bring residues into signed representation
    signed = np.where(vals > (prime // 2), vals - prime, vals).astype(np.int64)
    out = signed.astype(np.float64) / float(scale)
    if is_scalar:
        return out.item()
    return out

    

def mul_mod(a, b):
    a = a % P
    b = b % P

    a0 = a & MASK31
    a1 = a >> 31
    b0 = b & MASK31
    b1 = b >> 31

    c0 = a0 * b0
    c1 = a0 * b1 + a1 * b0
    c2 = a1 * b1

    t = (c0 & P) + (c0 >> 61)
    t += (c1 << 31) & P
    t += (c1 >> 30)
    t += (c2 << 1)

    t = (t & P) + (t >> 61)
    t -= P * (t >= P)
    return t.astype(np.int64)


def _eval_polynomial(coeffs, x, prime):
    """Evaluate polynomial with given coefficients at x modulo prime.
    coeffs are in increasing order: [a0, a1, a2, ...] representing a0 + a1*x + ...
    """
    if prime == P:
        res = np.zeros(x.shape, dtype=np.int64)
        for c in reversed(coeffs):
            res = (mul_mod(res, x) + c) % prime
    else:
        res = np.zeros(x.shape, dtype=object)
        x_obj = x.astype(object)
        for c in reversed(coeffs):
            res = (res * x_obj + c.astype(object)) % prime
        res = res.astype(np.int64)
    return res


def make_shares(secret, n, k, prime=P):
    secret_len = secret.shape[0]
    coeffs = np.array(secret, dtype=np.int64)  # a0
    random_coeffs = np.random.randint(0, prime, size=(k-1, secret_len), dtype=np.int64)
    coeffs = np.vstack((coeffs, random_coeffs))  # shape (k, secret_len)
    x = np.arange(1, n + 1).reshape(-1, 1)  # shape (n, 1)
    y = _eval_polynomial(coeffs, x, prime)
    results = []
    for i in range(1, n + 1):
        results.append((i, y[i - 1]))
    return results


def modinv(a, p):
    # modular inverse using Fermat's little theorem (p must be prime)
    return pow(a, p - 2, p)



def lagrange_interpolate_at_zero(x, y, p=P):
    # In the reconstruction step, we usually select small x values like 1, 2, ...
    # So we only consider small values for x here to optimize performance.
    if np.prod(x).bit_count() > 61:
        Warning("x values may be too large or too many and cause overflow")
    # Check if x values are unique
    if len(np.unique(x)) != len(x):
        raise ValueError("x values must be distinct for Lagrange interpolation")
    n = x.size

    # Pairwise differences: diff[i,j] = x_i - x_j
    diff = (x[:, None] - x[None, :])

    # Mask out diagonal (j == i)
    mask = ~np.eye(n, dtype=bool)

    # Numerator matrix: num[i,j] = -x_j  (and 1 on diagonal so it doesn't affect product)
    num = (-x[None, :])
    num_mat = np.where(mask, np.broadcast_to(num, (n, n)), 1)

    # Denominator matrix: den[i,j] = x_i - x_j (and 1 on diagonal)
    den_mat = np.where(mask, diff, 1)

    # Products over j != i
    if p == P:
        num_prod = np.prod(num_mat, axis=1) % p
        den_prod = np.prod(den_mat, axis=1) % p
    else:
        num_prod = np.prod(num_mat.astype(object), axis=1) % p
        den_prod = np.prod(den_mat.astype(object), axis=1) % p

    # Check invertibility
    if np.any(den_prod == 0):
        raise ValueError("Some denominator product is 0 mod p. Are there duplicate x_i (mod p)?")

    # Modular inverse via Fermat's little theorem (requires p prime)
    inv_den = np.array([pow(int(d), p - 2, p) for d in den_prod], dtype=np.int64)

    if p == P:
        lam = mul_mod(num_prod, inv_den) % p
    else:
        lam = (num_prod.astype(object) * inv_den.astype(object)) % p
    lam = lam.reshape(-1, 1)  # shape (n, 1)

    if p == P:
        y_lambda = mul_mod(lam, y) % p
    else:
        y_lambda = (lam * y.astype(object)) % p

    # Sum up one by one to avoid overflow
    result = np.zeros(y.shape[1], dtype=np.int64)
    for i in range(y_lambda.shape[0]):
        result = (result + y_lambda[i].astype(np.int64)) % p
    return result



def reconstruct(shares, prime=P):
    """Reconstruct secret from a list of shares (x, y).

    You may pass any subset of at least `k` shares; `k` is inferred from
    """
    if len(shares) == 0:
        raise ValueError("need at least one share to reconstruct")
    x_s, y_s = zip(*shares)
    return lagrange_interpolate_at_zero(np.array(x_s, dtype=np.int64), np.array(y_s, dtype=np.int64), prime)

def share_add(share1, share2, prime=P):
    (x1, y1) = share1
    (x2, y2) = share2
    if x1 != x2:
        raise ValueError("Shares must have the same x values for addition")
    return (x1, (y1 + y2) % prime)

def share_mul(share1, share2, prime=P):
    (x1, y1) = share1
    (x2, y2) = share2
    if x1 != x2:
        raise ValueError("Shares must have the same x values for multiplication")
    if prime == P:
        return (x1, mul_mod(y1, y2) % prime)
    return (x1, (y1.astype(object) * y2.astype(object) % prime).astype(np.int64))
