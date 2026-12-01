"""Numerical policy of R10 (D-073; OD-R10-8, OD-R10-9; R10r 5.4, 7). Recorded completely in every result.

Statuses of the numbers:
- REVIEWED_REQUIREMENT — part of the reviewed contract R10r 5.4 (composition of the criteria, the contraction switch rho_hat >= 0.5);
- PROPOSED_RESEARCH (D-073) — tau_out = 1e-10, tau_res = 1e-10, tau_in = 1e-11: authorised for explicitly identified research
  calculations only, not qualified accuracy guarantees;
- ENGINEERING_DEFAULT / NOT_APPROVED — budgets and controls the review leaves to NUMERICAL_SPEC (n_max, s_max, m_diverging, the
  subdivision depth that defines h_min, the contraction estimate window): explicit choices of this implementation (level V);
- USER_SUPPLIED — any value typed by the user (research run).
No qualification tolerance is defined here. CONVERGED means only that all the stopping conditions of R10r 5.4 hold with these
numbers (an operational research stopping status); it is never inferred from a budget limit or a missing check.
"""

from dataclasses import dataclass, field

REVIEWED = "REVIEWED_REQUIREMENT (R10r 5.4)"
PROPOSED = "PROPOSED_RESEARCH (D-073, OD-R10-9; не квалификационный допуск)"
ENGINEERING = "ENGINEERING_DEFAULT / NOT_APPROVED (уровень В)"
USER = "USER_SUPPLIED (исследовательский расчёт)"

PROPOSED_VALUES = {"tau_out": 1e-10, "tau_res": 1e-10, "tau_in": 1e-11}
ENGINEERING_VALUES = {"n_max": 50, "s_max": 400, "m_diverging": 3, "max_halvings": 6}
CONTRACTION_SWITCH = 0.5      # R10r 5.4 (c): at rho_hat >= 0.5 the estimate replaces (a)
RATIO_WINDOW = 3              # rho_hat = median of the last three delta ratios (the R11 rule; level V)

MEANING = {
    "tau_out": "(a) δ_n = |Δw_c|/|w_c| ≤ τ_out; (c) при ρ̂ ≥ 0,5: δ_n ρ̂/(1 − ρ̂) ≤ τ_out",
    "tau_res": "(b) max(ρ_X, ρ_Y) ≤ τ_res — нелинейные проектированные невязки обоих направлений",
    "tau_in": "внутренний цикл: ρ_in = ‖T_dᵀ(J_n z − rⁿ)‖/‖T_{d,w}ᵀ q f‖ ≤ τ_in после s ≥ 2 (d — следующее направление); иначе INNER_NOT_CONVERGED",
    "n_max": "MAX_OUTER: шагов НК на уровне",
    "s_max": "INNER_NOT_CONVERGED: полушагов внутреннего цикла на шаге НК",
    "m_diverging": "DIVERGING: δ_n растёт m раз подряд при δ_n > τ_out",
    "max_halvings": "h_min = Δq / 2^k: число делений шага нагрузки пополам (LOAD_STEP_TOO_LARGE), только с тёплого старта",
}


@dataclass(frozen=True)
class Policy:
    tau_out: float = PROPOSED_VALUES["tau_out"]
    tau_res: float = PROPOSED_VALUES["tau_res"]
    tau_in: float = PROPOSED_VALUES["tau_in"]
    n_max: int = ENGINEERING_VALUES["n_max"]
    s_max: int = ENGINEERING_VALUES["s_max"]
    m_diverging: int = ENGINEERING_VALUES["m_diverging"]
    max_halvings: int = ENGINEERING_VALUES["max_halvings"]
    linearisation: str = "NK"          # NK (full Newton-Kantorovich, default) | MMNK_LEVEL_START (project interpretation)
    subdivision: bool = True           # LOAD_STEP_TOO_LARGE handling from a warm start
    user_set: tuple = field(default=())

    def status_of(self, name):
        if name in self.user_set:
            return USER
        return PROPOSED if name in PROPOSED_VALUES else ENGINEERING

    def record(self) -> dict:
        out = {name: {"value": getattr(self, name), "status": self.status_of(name), "meaning": MEANING[name]}
               for name in ("tau_out", "tau_res", "tau_in", "n_max", "s_max", "m_diverging", "max_halvings")}
        out["contraction_switch"] = {"value": CONTRACTION_SWITCH, "status": REVIEWED, "meaning": "(c) заменяет (a) при ρ̂ ≥ 0,5"}
        out["rho_hat"] = {"value": f"медиана последних {RATIO_WINDOW} отношений δ_n/δ_(n−1); нет оценки при n ≤ {RATIO_WINDOW}",
                          "status": ENGINEERING}
        out["residual_normalisation"] = {"value": "фиксированные множители T_d — единичной 2-нормы (инвариантность к перепараметризации)",
                                         "status": ENGINEERING}
        out["linearisation"] = {"value": self.linearisation, "status": (
            "REVIEWED (R10r 5.8): полный НК по умолчанию [Б]" if self.linearisation == "NK" else
            "MMNK_LEVEL_START (project interpretation): якобиан на начало уровня; только с делением шага; не эквивалентен НК (R10r 5.8)")}
        out["subdivision"] = {"value": self.subdivision, "status": REVIEWED + ": деление шага только с тёплого старта при DIVERGING / "
                              "ERROR_NONFINITE / INNER_NOT_CONVERGED"}
        out["energy_criteria"] = "не применяются: у смешанной задачи нет структуры минимизации (R10r 5.3)"
        out["full_2d_residual"] = "только диагностика ошибки N-членного приближения (R10r 5.4)"
        out["exploratory"] = True
        out["note"] = ("Числа τ_out, τ_res, τ_in разрешены D-073 только для исследовательских расчётов; остальные — инженерные выборы. "
                       "CONVERGED — операционный исследовательский статус остановки, не квалификация.")
        return out
