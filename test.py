"""
Tests and usage examples for shamir_secret_sharing.py
"""

import unittest
import numpy as np

from shamir_secret_sharing import (
    P, SCALE,
    fixpoint_encode, fixpoint_decode,
    make_shares, reconstruct,
    share_add, share_mul,
)

# A small Mersenne prime for custom-prime tests
P31 = 2**31 - 1


class TestFixpointCodec(unittest.TestCase):
    """Round-trip encoding/decoding of floats."""

    def test_positive_floats(self):
        x = np.array([1.5, 3.14, 0.001])
        recovered = fixpoint_decode(fixpoint_encode(x))
        np.testing.assert_allclose(recovered, x, atol=1 / SCALE)

    def test_negative_floats(self):
        x = np.array([-1.0, -0.5, -3.14])
        recovered = fixpoint_decode(fixpoint_encode(x))
        np.testing.assert_allclose(recovered, x, atol=1 / SCALE)

    def test_scalar(self):
        v = fixpoint_decode(fixpoint_encode(2.718))
        self.assertAlmostEqual(v, 2.718, delta=1 / SCALE)

    def test_custom_prime(self):
        # P31 is much smaller, so the range of representable values shrinks.
        # Use small values well within the field.
        x = np.array([0.5, -0.25, 1.0])
        encoded = fixpoint_encode(x, prime=P31)
        recovered = fixpoint_decode(encoded, prime=P31)
        np.testing.assert_allclose(recovered, x, atol=1 / SCALE)


class TestBasicSharing(unittest.TestCase):
    """Split and reconstruct integer secrets."""

    def _secret(self, prime=P):
        return np.array([42, 1337, 0, prime - 1], dtype=np.int64)

    def test_reconstruct_from_exactly_k_shares(self):
        secret = self._secret()
        n, k = 5, 3
        shares = make_shares(secret, n, k)
        # Use the first k shares
        recovered = reconstruct(shares[:k])
        np.testing.assert_array_equal(recovered, secret)

    def test_reconstruct_from_all_shares(self):
        secret = self._secret()
        shares = make_shares(secret, n=7, k=4)
        recovered = reconstruct(shares)
        np.testing.assert_array_equal(recovered, secret)

    def test_reconstruct_from_random_subset(self):
        secret = self._secret()
        n, k = 6, 3
        shares = make_shares(secret, n, k)
        # Pick k shares at random indices
        rng = np.random.default_rng(0)
        indices = rng.choice(n, size=k, replace=False).tolist()
        subset = [shares[i] for i in indices]
        recovered = reconstruct(subset)
        np.testing.assert_array_equal(recovered, secret)

    def test_fewer_than_k_shares_gives_wrong_result(self):
        """Below the threshold, reconstruction does not reveal the secret."""
        secret = self._secret()
        n, k = 5, 3
        shares = make_shares(secret, n, k)
        wrong = reconstruct(shares[:k - 1])   # only k-1 shares
        self.assertFalse(np.array_equal(wrong, secret))


class TestFloatSharing(unittest.TestCase):
    """Share floating-point data via fixed-point encoding."""

    def test_float_round_trip(self):
        data = np.array([1.5, -2.3, 0.001, 100.0])
        secret = fixpoint_encode(data)

        shares = make_shares(secret, n=5, k=3)
        recovered_encoded = reconstruct(shares[:3])
        recovered = fixpoint_decode(recovered_encoded)

        np.testing.assert_allclose(recovered, data, atol=1 / SCALE)

    def test_float_round_trip_custom_prime(self):
        data = np.array([0.5, -0.25, 1.0])
        secret = fixpoint_encode(data, prime=P31)

        shares = make_shares(secret, n=5, k=3, prime=P31)
        recovered_encoded = reconstruct(shares[:3], prime=P31)
        recovered = fixpoint_decode(recovered_encoded, prime=P31)

        np.testing.assert_allclose(recovered, data, atol=1 / SCALE)


class TestCustomPrime(unittest.TestCase):
    """Sharing with a prime other than the default 2^61-1."""

    def test_small_prime(self):
        prime = 1009  # small prime
        secret = np.array([0, 1, 500, 1008], dtype=np.int64)
        shares = make_shares(secret, n=5, k=3, prime=prime)
        recovered = reconstruct(shares[:3], prime=prime)
        np.testing.assert_array_equal(recovered, secret)

    def test_mersenne_31(self):
        secret = np.array([0, 1, P31 // 2, P31 - 1], dtype=np.int64)
        shares = make_shares(secret, n=5, k=3, prime=P31)
        recovered = reconstruct(shares[:3], prime=P31)
        np.testing.assert_array_equal(recovered, secret)


class TestHomomorphicAddition(unittest.TestCase):
    """
    Shamir sharing is linear: shares of (a + b) can be computed by adding
    the individual shares, without reconstructing a or b first.
    The result has degree k-1, so k shares suffice to reconstruct.
    """

    def _run(self, prime=P):
        n, k = 5, 3
        a = np.array([10, 20, 30], dtype=np.int64)
        b = np.array([1, 2, 3], dtype=np.int64)
        expected = (a + b) % prime

        shares_a = make_shares(a, n, k, prime=prime)
        shares_b = make_shares(b, n, k, prime=prime)

        # Add shares pointwise (same x index)
        combined = [share_add(shares_a[i], shares_b[i], prime=prime) for i in range(n)]

        recovered = reconstruct(combined[:k], prime=prime)
        np.testing.assert_array_equal(recovered, expected)

    def test_default_prime(self):
        self._run(prime=P)

    def test_custom_prime(self):
        self._run(prime=P31)


class TestHomomorphicMultiplication(unittest.TestCase):
    """
    Pointwise multiplication of shares evaluates the product polynomial
    f_a(x) * f_b(x), which has degree 2(k-1).  Reconstructing f_a(0)*f_b(0)
    therefore requires at least 2k-1 shares.
    """

    def _run(self, prime=P):
        k = 3
        n = 2 * k - 1   # minimum shares needed after degree doubling

        a = np.array([2, 3, 5], dtype=np.int64)
        b = np.array([4, 6, 7], dtype=np.int64)
        expected = (a * b) % prime

        shares_a = make_shares(a, n, k, prime=prime)
        shares_b = make_shares(b, n, k, prime=prime)

        product_shares = [share_mul(shares_a[i], shares_b[i], prime=prime) for i in range(n)]

        recovered = reconstruct(product_shares, prime=prime)
        np.testing.assert_array_equal(recovered, expected)

    def test_default_prime(self):
        self._run(prime=P)

    def test_custom_prime(self):
        self._run(prime=P31)


if __name__ == "__main__":
    unittest.main(verbosity=2)
