import random

import pytest

from polynomial_root_finder import derivative, durand_kerner_roots, eval_poly, newton_raphson_root


def _match_roots(found, expected, tol=1e-6):
    remaining = list(expected)
    for r in found:
        best_idx = min(range(len(remaining)), key=lambda i: abs(remaining[i] - r))
        if abs(remaining[best_idx] - r) > tol:
            return False
        remaining.pop(best_idx)
    return len(remaining) == 0


class TestEvalAndDerivative:
    def test_eval_poly_evaluates_at_a_point(self):
        # 2 + 3x + x^2 at x=2 -> 2+6+4=12
        assert eval_poly([2, 3, 1], 2) == 12

    def test_derivative_of_x_squared_is_2x(self):
        assert derivative([0, 0, 1]) == [0, 2]

    def test_derivative_of_a_constant_is_empty(self):
        assert derivative([5]) == []


class TestNewtonRaphson:
    def test_finds_the_square_root_of_two(self):
        root = newton_raphson_root([-2, 0, 1], 1.0)
        assert abs(root - 2**0.5) < 1e-8

    def test_finds_a_negative_root(self):
        root = newton_raphson_root([-2, 0, 1], -1.0)
        assert abs(root - (-(2**0.5))) < 1e-8

    def test_rejects_a_constant_polynomial(self):
        with pytest.raises(ValueError):
            newton_raphson_root([5], 1.0)


class TestDurandKerner:
    def test_rejects_a_constant_polynomial(self):
        with pytest.raises(ValueError):
            durand_kerner_roots([5])

    def test_rejects_a_zero_leading_coefficient(self):
        with pytest.raises(ValueError):
            durand_kerner_roots([1, 2, 0])

    def test_finds_two_real_roots_of_a_quadratic(self):
        # x^2 - 5x + 6 = (x-2)(x-3)
        roots = durand_kerner_roots([6, -5, 1])
        assert _match_roots(roots, [2, 3])

    def test_finds_complex_roots(self):
        # x^2 + 1 -> roots i, -i
        roots = durand_kerner_roots([1, 0, 1])
        assert _match_roots(roots, [1j, -1j])

    def test_finds_three_real_roots_of_a_cubic(self):
        # x^3 - 6x^2 + 11x - 6 = (x-1)(x-2)(x-3)
        roots = durand_kerner_roots([-6, 11, -6, 1])
        assert _match_roots(roots, [1, 2, 3])


class TestRandomStressEveryRootZeroesThePolynomial:
    def test_every_found_root_zeroes_its_polynomial(self):
        """The core correctness property, usable even without
        knowing a polynomial's true roots in advance: evaluating
        the polynomial at each root Durand-Kerner finds must give
        (approximately) zero, across many random polynomials of
        varying degree."""
        rng = random.Random(0)
        for trial in range(50):
            degree = rng.randint(1, 5)
            coeffs = [rng.uniform(-10, 10) for _ in range(degree)] + [rng.uniform(1, 10)]
            roots = durand_kerner_roots(coeffs, max_iterations=2000)
            assert len(roots) == degree
            for root in roots:
                assert abs(eval_poly(coeffs, root)) < 1e-4, f"trial {trial}: root {root} does not zero {coeffs}"
