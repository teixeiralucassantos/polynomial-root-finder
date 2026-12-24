# polynomial-root-finder

Polynomial root finding - built entirely from scratch - two
classic numerical methods for the same problem: Newton-Raphson
homes in on *one* root near a starting guess, while Durand-Kerner
finds *every* root (real and complex) of the polynomial at once.

## Decisions worth knowing

- **Convention: ascending coefficients**: a polynomial is
  `[a0, a1, ..., an]` representing `a0 + a1*x + ... + an*x^n` -
  index equals power, which is also why `derivative()` is simply
  `[i * coeffs[i] for i in range(1, len(coeffs))]`.
- **Newton-Raphson**: each step moves to `x - f(x)/f'(x)`, the
  tangent line's zero crossing - quadratic convergence near a
  simple root, but it needs a non-vanishing derivative along the
  way and only ever finds the one root nearest the start.
- **Durand-Kerner**: `n` complex guesses, spread around a circle,
  are updated simultaneously via `root_i - p(root_i) /
  prod(root_i - root_j for j != i)` - dividing by the distance to
  every *other* current guess naturally pushes the guesses apart
  toward the distinct roots, with no derivative needed at all.

## Usage

```python
from polynomial_root_finder import newton_raphson_root, durand_kerner_roots

# x^2 - 2 = 0  (ascending coefficients: [-2, 0, 1])
newton_raphson_root([-2, 0, 1], initial_guess=1.0)   # ~1.4142135...

# x^2 + 1 = 0 -> both roots at once
durand_kerner_roots([1, 0, 1])                         # [~1j, ~-1j]
```

## Tests

`pytest` (12 tests, including known quadratics and cubics with
real and complex roots) plus an end-to-end demo: a projectile-
landing-time scenario via Newton-Raphson, a characteristic-
polynomial scenario with mixed real/complex roots via
Durand-Kerner, and 100 random polynomials of varying degree.

- `test_every_found_root_zeroes_its_polynomial` is the strongest
  available correctness check, and the only one that doesn't need
  the true roots known in advance - it works for any polynomial by
  just checking that evaluating it at each found root gives
  (approximately) zero.

## Known limitations

- Durand-Kerner's convergence is not guaranteed for every starting
  configuration, though the `(0.4+0.9j)**k` circle used here is
  the method's standard, well-behaved choice.
- Neither method deduplicates or orders its output - repeated
  roots of a polynomial with a repeated factor can appear close
  together rather than merged into one reported root.
