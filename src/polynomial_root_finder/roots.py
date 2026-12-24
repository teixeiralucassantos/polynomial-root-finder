"""Polynomial root finding - built from scratch - two classic
numerical methods for the same problem, each suited to a different
need: Newton-Raphson homes in on *one* root near a starting guess,
while Durand-Kerner finds *every* root (real and complex) of the
polynomial at once.

## Convention: ascending coefficients

A polynomial is a list `[a0, a1, ..., an]` representing
`a0 + a1*x + a2*x^2 + ... + an*x^n` - index equals power. This
matches the natural way to write `derivative()`: differentiating
`x^i` gives `i * x^(i-1)`, so the derivative's coefficient list is
simply `[i * coeffs[i] for i in range(1, len(coeffs))]`.

## Newton-Raphson: one root, informed by the derivative

Starting from a guess `x`, each step moves to
`x - f(x) / f'(x)` - the point where the tangent line at `x`
crosses zero. It converges quadratically once close to a simple
root, but needs a derivative that doesn't vanish along the way and
only ever finds the one root nearest wherever it started.

## Durand-Kerner: every root, simultaneously

Starting from `n` complex guesses spread around a circle (one per
root of a degree-`n` polynomial), each guess is updated by
`root_i - p(root_i) / prod(root_i - root_j for j != i)` - dividing
by the product of its distance to every *other* current guess
naturally keeps the guesses spreading apart toward the distinct
roots, real or complex, with no derivative needed at all.
"""

from __future__ import annotations

__all__ = ["eval_poly", "derivative", "newton_raphson_root", "durand_kerner_roots"]


def eval_poly(coeffs: list, x) -> complex:
    result = 0
    power = 1
    for c in coeffs:
        result += c * power
        power *= x
    return result


def derivative(coeffs: list) -> list:
    return [i * coeffs[i] for i in range(1, len(coeffs))]


def newton_raphson_root(coeffs: list, initial_guess, tol: float = 1e-10, max_iterations: int = 1000):
    """Returns one root near `initial_guess` (real or complex)."""
    deriv = derivative(coeffs)
    if not deriv:
        raise ValueError("a constant polynomial has no roots to find")

    x = initial_guess
    for _ in range(max_iterations):
        fx = eval_poly(coeffs, x)
        dfx = eval_poly(deriv, x)
        if dfx == 0:
            raise ZeroDivisionError("derivative vanished during Newton-Raphson iteration")

        x_next = x - fx / dfx
        if abs(x_next - x) < tol:
            return x_next
        x = x_next

    raise RuntimeError(f"did not converge within {max_iterations} iterations")


def durand_kerner_roots(coeffs: list, tol: float = 1e-10, max_iterations: int = 1000) -> list:
    """Returns all `n` roots (real and complex) of a degree-`n`
    polynomial simultaneously."""
    degree = len(coeffs) - 1
    if degree < 1:
        raise ValueError("a constant polynomial has no roots to find")
    if coeffs[-1] == 0:
        raise ValueError("the leading coefficient must be nonzero")

    monic = [c / coeffs[-1] for c in coeffs]
    roots = [(0.4 + 0.9j) ** k for k in range(degree)]

    for _ in range(max_iterations):
        new_roots = []
        for i in range(degree):
            numerator = eval_poly(monic, roots[i])
            denominator = 1
            for j in range(degree):
                if j != i:
                    denominator *= roots[i] - roots[j]
            new_roots.append(roots[i] - numerator / denominator)

        max_change = max(abs(new - old) for new, old in zip(new_roots, roots))
        roots = new_roots
        if max_change < tol:
            break

    return roots
