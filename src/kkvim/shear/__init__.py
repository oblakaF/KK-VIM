"""R8/R9 research implementation (D-072): static plates with transverse shear by the KK-VIM extended to three fields.

- R8 «Uflyand–Mindlin» = static FSDT in displacements w, psi_x, psi_y (review R8, section 3; L-063 [10]-[12], [19], [29];
  supports L-100 (III.54)-(III.55) SSH and (III.58) CC); shear coefficient kappa^2 (default 5/6, OD-R8-2).
- R9 «Reddy» = linear static isotropic TSDT (review R9, section 3; L-068 (5), (18)-(21); L-069 (12)); thickness
  coefficients 17/315, -8/315, 1/252, 8/15; supports SSH (L-068 (19)) and CC (w = dw/dn = psi_n = psi_s = 0, project choice).

Levels (AGENTS.md, section 2): the half-step condition and the order Y1, X2, Y3, ... are the author's method (P80 (10), D-030);
separate factors for each field and the coupled 3N-function half-step are a project extension (OD-C1, Q-R89-1 open);
the discrete energies (FSDT staggered scheme, TSDT scheme B) are the project discretization (OD-C4); QR, Cholesky and sparse
products are the engineering implementation. Status: RESEARCH_ONLY / NOT_QUALIFIED.
"""

APPLICATION_STATUS = "RESEARCH_ONLY / NOT_QUALIFIED"
DECISION = "D-072"
THEORIES = {"fsdt": "R8 Uflyand–Mindlin (FSDT)", "tsdt": "R9 Reddy (TSDT)"}
SPECS = {
    "fsdt": ("R8_TIMOSHENKO_SPEC.review.md", "fa5a4cf3ed7bb1ae552396260a8e0cddd9f1ec8a081a16fd362a3e83961edd64"),
    "tsdt": ("R9_REDDY_SPEC.review.md", "0bc45212c17e75b17ef1355916220fab0533905e2504c280558c3fc835900d90"),
    "owner": ("OWNER_DECISIONS_R8_R9.review.md", "f8a04814102f3ce3fd7bfc12859bacf672ede5c9c3ddce93333099ff0d01bca6"),
    "manifest": ("REVIEW_MANIFEST.sha256", "d10b57e9904b4ad6a99d7e8c410d6054579d71e1d78a8356dd2d69e755bbbe64"),
}
