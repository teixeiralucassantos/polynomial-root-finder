"""Polynomial root finding via Newton-Raphson and Durand-Kerner, built from scratch."""

from .roots import derivative, durand_kerner_roots, eval_poly, newton_raphson_root

__version__ = "0.1.0"

__all__ = ["eval_poly", "derivative", "newton_raphson_root", "durand_kerner_roots"]
