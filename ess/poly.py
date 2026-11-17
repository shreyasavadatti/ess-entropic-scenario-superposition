"""
poly.py
A small helper that accumulates polynomial monomials and exports them in the
exact (coefficients, indices) format expected by eqc_models.base.PolynomialModel.

eqc-models index convention (verified against the installed package):
  * variables are 1-based,
  * each monomial is a row of length = max polynomial degree,
  * lower-degree monomials are LEFT-padded with 0s,
  * indices within a row are non-decreasing,
  * the all-zero (constant) term is unsupported and is dropped (it never changes
    the argmin).

Example:  2*x1 + 3*x1^2 - x1^3   ->
  coeffs  = [2, 3, -1]
  indices = [[0,0,1],[0,1,1],[1,1,1]]
"""

from __future__ import annotations
import numpy as np
from collections import defaultdict


class PolyBuilder:
    """Accumulate monomials over 0-based variable ids, export degree-D form."""

    def __init__(self, n_vars: int):
        self.n = n_vars
        self._terms = defaultdict(float)   # key: sorted tuple of 1-based ids

    def add(self, coeff: float, vars_0based):
        """Add coeff * prod(x[v] for v in vars_0based). Empty tuple = constant (dropped)."""
        if coeff == 0.0:
            return
        key = tuple(sorted(v + 1 for v in vars_0based))  # 1-based, non-decreasing
        self._terms[key] += coeff

    # convenience helpers -----------------------------------------------------
    def add_linear(self, coeff, i):
        self.add(coeff, (i,))

    def add_square(self, coeff, i):
        self.add(coeff, (i, i))

    def add_cubic(self, coeff, i):
        self.add(coeff, (i, i, i))

    def add_bilinear(self, coeff, i, j):
        self.add(coeff, (i, j))

    def add_affine_sq(self, rho, coeffs, ids, const):
        """Add rho * (sum_k coeffs[k]*x[ids[k]] + const)^2 expanded to monomials.

        The pure-constant part (rho*const^2) is dropped automatically on export.
        """
        L = list(zip(coeffs, ids))
        # cross terms
        for a in range(len(L)):
            ca, ia = L[a]
            self.add(rho * ca * ca, (ia, ia))
            for b in range(a + 1, len(L)):
                cb, ib = L[b]
                self.add(2.0 * rho * ca * cb, (ia, ib))
            # linear from 2*const*coeff*x
            self.add(2.0 * rho * const * ca, (ia,))
        # constant rho*const^2 intentionally omitted

    def export(self):
        """Return (coefficients ndarray, indices ndarray) for PolynomialModel."""
        terms = {k: v for k, v in self._terms.items() if len(k) > 0 and v != 0.0}
        if not terms:
            # degenerate: a single zero linear term keeps PolynomialModel happy
            return np.array([0.0]), np.array([[0, 1]])
        D = max(len(k) for k in terms)
        coeffs, idx = [], []
        for key, val in terms.items():
            row = [0] * (D - len(key)) + list(key)
            coeffs.append(val)
            idx.append(row)
        return np.array(coeffs, dtype=float), np.array(idx, dtype=int)

    @property
    def degree(self):
        ks = [k for k in self._terms if len(k) > 0]
        return max((len(k) for k in ks), default=0)
