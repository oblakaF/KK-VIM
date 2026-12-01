"""Texts of the complete boundary conditions of R10 and R12 shown in the input windows (D-073, D-074; R10r 3.3, R12r 3).

The GUI does not import kkvim; the saved package records the solver's own text (result.json, model.boundary), which the analysis
window shows. These texts only explain the choice before a run.
"""

BOUNDARY_TEXT = {
    "R10": {
        "SS-M1": ("SS-M1: изгиб — w = 0, M_n = 0; мембрана — F = 0, F_nn = 0 ⇔ N_n = 0, ε_t = 0 ⇔ N_n = 0, u_t = const на каждой кромке, "
                  "∫N_nt ds = 0 (не «u_t = 0» в общем случае; совпадает с Zhang SSSS-2 только при двоякой симметрии; R10r 3.1)."),
        "CC-M2": ("CC-M2: изгиб — w = 0, w_n = 0; мембрана — F = 0, F_n = 0 ⇔ N_n = 0, N_nt = 0: кромки свободны в плоскости "
                  "(не Levy 847 CC-NRM и не CC-IMM)."),
    },
    "R12": {
        "CC-IMM": "CC-IMM: изгиб — w = 0, w_n = 0; мембрана — u = v = 0 (неподвижные кромки). Это не CC-M2 R10: другое физическое закрепление.",
        "SS-M1": ("SS-M1: изгиб — w = 0, M_n = 0 (естественное); мембрана — N_n = 0, u_t = const на кромке, ∫N_nt = 0; в двоякосимметричной "
                  "задаче (равномерная нагрузка, прямоугольник) u_t = 0 (R10r 3.1, R12r 3)."),
    },
}
