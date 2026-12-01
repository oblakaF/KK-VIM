"""R10: geometrically nonlinear (von Karman) Kirchhoff plate in the mixed form (w, F), N_w = N_F = 1 (D-073).

Research implementation of the reviewed contract R10r 8 (OD-R10-1...-6, -8, -10, -11). Every result is RESEARCH / NOT_QUALIFIED.

Levels of every component (AGENTS.md, section 2):
- [A]  structure of algorithm II of P81-S, p. 55: linearisation, then KK-VIM of the linearised problem; half-step order Y1, X2, ...
       (D-030);
- [B]  project: full Newton-Kantorovich (the author's "modified" NK formula is not printed, R10-1); separate factors for w and F
       (R10-2; Q-R89-1 stays OPEN); coupled solve of the linearised system on a half-step (R10-3, Q-R10-H2); the nodal energy scheme
       J_h (R10-3 of the Literature proposal, section 4); the mixed functional (R10-2) and the scaling a = t = E = 1;
- [V]  engineering: dense symmetric indefinite solve (LAPACK sytrf/sytrs) of the 2 (n - 1) half-step system; Kronecker-product
       assembly of the half-step coefficients; budgets, divergence counter, load-step subdivision (policy.py).
"""

APPLICATION_STATUS = "RESEARCH / NOT_QUALIFIED"
DECISION = "D-073"
STAGE = "R10"
MODEL = "VK-MIXED-WF"
MODEL_TEXT = ("статическая пластина Кирхгофа–Лява с деформациями фон Кармана в смешанной форме (w, F): N_x = F_yy, N_y = F_xx, "
              "N_xy = −F_xy; DΔ²w − L(w, F) = q, Δ²F = −(Et/2) L(w, w) (R10r R10-1); изотропный однородный материал, равномерное "
              "давление, прямоугольник")
SPEC = r"D:\git\KK-VIM\scratch\r10_r12_nonlinear_review_01\R10_GEOMETRIC_NONLINEARITY_SPEC.review.md"
SPEC_SHA256 = "f4bafde6313be772954398fde7ae5b226a42b4d4b03483d6241b527c1ac35ce2"
OWNER_DECISIONS = r"D:\git\KK-VIM\scratch\r10_r12_nonlinear_review_01\OWNER_DECISIONS_R10_R12.review.md"
OWNER_DECISIONS_SHA256 = "ad2033032fc2c85d8373497158b6d2a9378e085a0bde4cfba8697877ffd8a283"
PROPOSAL = r"D:\git\Test_Versions\KK-VIM\KK-VIM-Q4-ENERGY-BOUND-LIT\scratch\r10_r12_nonlinear_prep_01\R10_GEOMETRIC_NONLINEARITY_SPEC.proposal.md"
PROPOSAL_SHA256 = "9fb4300d3f3c261716b18f9ae4caa94ba0a1345c7e5d4932fb11aa3d56a14c48"

# Complete boundary conditions (R10r 3.3; OD-R10-2). The labels "SSSS" / "CCCC" without the membrane part are never used.
BOUNDARY = {
    "SS-M1": {
        "label": "SS-M1",
        "bending": "w = 0, M_n = 0 (natural; on a straight edge w_nn = 0)",
        "membrane": "F = 0 (essential), F_nn = 0 (natural) <=> N_n = 0, N_t = 0 <=> N_n = 0, eps_t = 0 <=> N_n = 0, u_t = c_e = const "
                    "on every edge e, integral of N_nt over e = 0 (rigid motions excluded); NOT u_t = 0 in general (R10r 3.1)",
        "w_ghost": "odd", "F_ghost": "odd",
        "equivalent": "L-109 (2), (3); Zhang SSSS-2 (N_n = 0, u_s = 0) ONLY for a doubly mirror-symmetric problem (uniform q, "
                      "rectangle: the non-rigid edge mode vanishes)",
        "not": "SSSS-3 (IMM), SSSS-4 (straight edges), Levy TN 846",
    },
    "CC-M2": {
        "label": "CC-M2",
        "bending": "w = 0, w_n = 0 (both essential)",
        "membrane": "F = 0, F_n = 0 (both essential) <=> N_n = 0, N_nt = 0: edges free in the plane (traction free)",
        "w_ghost": "even", "F_ghost": "even",
        "equivalent": "P81-S (2), P80 (12), L-109 (4); Zhang SSSS-1 analogue for the clamped plate (no symmetry needed)",
        "not": "Levy TN 847 (CC-NRM: u_n = 0), CC-IMM (u = v = 0)",
    },
}
BOUNDARIES = tuple(BOUNDARY)
