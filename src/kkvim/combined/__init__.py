"""R12: combined physical and geometric nonlinearity, project model ILY-INC-EXP-VK, displacements (u, v, w), N = 1 (D-074).

Research implementation of the reviewed contract R12r 9 (OD-R12-1, -2, -3, -5, -6, -8). Every result is RESEARCH / NOT_QUALIFIED.

Levels (AGENTS.md, section 2):
- [A]  author's elements used: KK-VIM half-step order Y1, X2, ... (D-030); MPPU (Birger 2deg, secant) of P82 as the outer method of the
       physically nonlinear problem (by analogy with D-022 — NOT an author's statement for the combined problem, R12r 1, 6);
- [B]  project: the model ILY-INC-EXP-VK (R12r 2), the discrete potential Pi_h of R12r 4 (2 x 2 Gauss points per cell, Q1 for u, v,
       interpolated nodal second differences with the ghost rules of R10, cell mixed difference, composite Gauss through the
       thickness, trapezoid load), the nesting V-1 (load -> MPPU -> KK-VIM -> Newton with line search in a half-step) — a project
       extension, separate factors for u, v, w (Q-R89-1 OPEN);
- [V]  engineering: scaling (lengths / a, stresses / E_0), dense Cholesky of the 3 m restricted Hessian, Armijo line search, budgets,
       rounding model, node averaging of Gauss-point quantities for display.
"""

APPLICATION_STATUS = "RESEARCH / NOT_QUALIFIED"
DECISION = "D-074"
STAGE = "R12"
MODEL = "ILY-INC-EXP-VK"
MODEL_TEXT = ("модель проекта ILY-INC-EXP-VK: Кирхгоф–Ляв, деформации фон Кармана ε = ε₀ + zκ, ε₀ = (u_x + ½w_x², v_y + ½w_y², "
              "u_y + v_x + w_x w_y), κ = (−w_xx, −w_yy, −2w_xy); деформационная теория Ильюшина при μ = ½ и σ_z = 0; закон A12 "
              "σᵢ = σ_s(1 − exp(−eᵢ/e_s)); eᵢ² = εᵀCε, C = (4/3)[[1, ½, 0], [½, 1, 0], [0, 0, ¼]] по полной деформации в каждой точке "
              "толщины; σ = E_s(eᵢ)Cε (R12r 2); изотропная однородная пластина, равномерное давление, прямоугольник")
SPEC = r"D:\git\KK-VIM\scratch\r10_r12_nonlinear_review_01\R12_COMBINED_NONLINEARITY_SPEC.review.md"
SPEC_SHA256 = "7e70bfdd450b4327e4eca536e1d29e530ed6c679a51ca62a32870a265ce6a78b"
OWNER_DECISIONS = r"D:\git\KK-VIM\scratch\r10_r12_nonlinear_review_01\OWNER_DECISIONS_R10_R12.review.md"
OWNER_DECISIONS_SHA256 = "ad2033032fc2c85d8373497158b6d2a9378e085a0bde4cfba8697877ffd8a283"
PROPOSAL = r"D:\git\Test_Versions\KK-VIM\KK-VIM-Q4-ENERGY-BOUND-LIT\scratch\r10_r12_nonlinear_prep_01\R12_COMBINED_NONLINEARITY_SPEC.proposal.md"
PROPOSAL_SHA256 = "a8f4675643a1abdb42b49f16d6c45261b506c1e5f11b3984762e6f738ef629b0"
R11_SPEC_SHA256 = "5313e16e2dbfcf9b759f09426588d1092a9186dc1e066247ced0a33ad4e25acd"

# Complete boundary conditions (D-074; R12r 3). CC-IMM of R12 is NOT CC-M2 of R10 (a different physical constraint).
BOUNDARY = {
    "CC-IMM": {
        "label": "CC-IMM", "bending": "w = 0, w_n = 0 (both essential)",
        "membrane": "u = 0, v = 0 on every edge (immovable edges)",
        "w_ghost": "even", "membrane_kind": "IMM",
        "not": "CC-M2 of R10 (in-plane free edges, F = F_n = 0) and CC-NRM (Levy TN 847)",
    },
    "SS-M1": {
        "label": "SS-M1", "bending": "w = 0 (essential), M_n = 0 (natural)",
        "membrane": "N_n = 0 (natural), u_t = c_e = const on every edge, integral of N_nt over the edge = 0 (R10r 3.1); for the doubly "
                    "mirror-symmetric problems of R12 (uniform pressure, rectangle) the edge constants vanish and u_t = 0 is imposed "
                    "(the reviewed symmetric domain)",
        "w_ghost": "odd", "membrane_kind": "M1",
        "not": "SSSS-3 (IMM) and the R10 mixed form; finite load capacity is NOT claimed (H-R12-1)",
    },
}
BOUNDARIES = tuple(BOUNDARY)
FIELDS = ("u", "v", "w")
