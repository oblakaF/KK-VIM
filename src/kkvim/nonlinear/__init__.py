"""R11: physically nonlinear plate CCCC, N = 1 — restricted research implementation (D-071). RESEARCH / NOT_QUALIFIED.

Model ILY-INC-EXP (review R11, OD-1): Ilyushin's deformation theory of small elastic-plastic strains (L-021, (4.125)-(4.137')),
incompressible material (mu = 1/2), plate without stretching of the middle surface, exponential law of P82 (A12)
sigma_i = sigma_s (1 - exp(-e_i/e_s)), stiffness J = c_J * int E_s z^2 dz with c_J = 4/3.

Scheme (D-022, review section 6.1): outer method of variable elasticity parameters (MPPU, Birger 1951, 1°-2°), inner KK-VIM
N = 1 (w = X(x) Y(y), half-steps Y, X, Y, ...) on the frozen stiffness of each outer step; monotonic loading with warm starts.

The specification is the review ``R11_PHYSICAL_NONLINEARITY_SPEC.review.md`` (SHA-256 5313e16e...acd), sections 3-9; its numbers
of section 6.2 are PROPOSED (not accepted): see ``kkvim.nonlinear.policy``. Nothing here is a qualified or converged solution,
outer convergence is observed only, and no linear solver of kkvim is changed.

Modules (contract 9.1): material, thickness, grid, curvature, operator, inner, outer, loading, results; strip — the 1D analog
(plane strain) used for the strip benchmark (NL-7). This package does not import kkvim_reference.
"""

APPLICATION_STATUS = "RESEARCH / NOT_QUALIFIED"
MODEL = "ILY-INC-EXP"
MODEL_TEXT = ("ILY-INC-EXP: Ilyushin deformation theory (L-021, (4.125)-(4.137')), incompressible (mu = 1/2), no stretching of the middle "
              "surface, simple (monotonic) loading, exponential law P82 A12, c_J = 4/3")
SPEC = "scratch/r11_physical_nonlinearity_review_01/R11_PHYSICAL_NONLINEARITY_SPEC.review.md"
SPEC_SHA256 = "5313e16e2dbfcf9b759f09426588d1092a9186dc1e066247ced0a33ad4e25acd"
DECISION = "D-071"
