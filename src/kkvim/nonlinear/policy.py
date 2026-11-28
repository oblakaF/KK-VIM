"""Numerical policy of R11 (review R11, 6.2; contract 6.1-8, 6.1-9). Nothing here is accepted: every number is PROPOSED or set
by the user, and every result is RESEARCH / NOT_QUALIFIED (D-071).

The review proposes start values only for tau_out, tau_in (rule), rho_max, n_max and s_max ("для обсуждения владельцем (не
приняты)"). They are the defaults of exploratory runs and are written into every result with the status PROPOSED_6_2. The review
gives no numbers for tau_res, tau_J, m, j_floor, eps_lim, tau_P (with its noise level) and c_R: they are not invented. Without a
value the criterion or guard is NOT_SET — its quantity is still computed and recorded every outer step, but it does not decide
anything. A user may set any of them explicitly (USER_SUPPLIED), still only for an exploratory run.

Engineering choices of this implementation (level V, recorded in every result):
- tau_in = tau_out (1 - rho_hat) / 10 (6.1-6) needs rho_hat; while it is not available (fewer than three ratios, n <= 3) the rule
  is evaluated at rho_hat = 0, i.e. tau_in = tau_out / 10, and at rho_hat >= rho_max at rho_max. In the first outer steps delta_n is
  far above tau_out, so the inner accuracy does not decide the stop there; with rho_max in place of the unknown rho_hat the inner
  cycle could not reach tau_in on the 96 x 96 grid of OD-7 (rounding level ~8e-11 > 5e-11; scratch evidence R11);
- criterion 8a is met when delta_n rho/(1 - rho) <= tau_out holds for rho = rho_hat < rho_max (6.1-8a) or for rho = rho_max
  (the same bound with the largest admissible contraction factor, which needs no estimate of rho_hat).
"""

from dataclasses import dataclass, field

PROPOSED = "PROPOSED_6_2 (не утверждено владельцем)"
USER = "USER_SUPPLIED (исследовательский расчёт)"
NOT_SET = "NOT_SET (число не утверждено и не предложено: величина записывается, критерий не применяется)"

PROPOSED_VALUES = {"tau_out": 1e-8, "rho_max": 0.95, "n_max": 1000, "s_max": 400}
OPTIONAL = ("tau_res", "tau_J", "m_diverging", "j_floor", "eps_lim", "tau_P", "unloading_noise", "c_R")

MEANING = {
    "tau_out": "6.1-8a: оценка ошибки по сжатию δ_n ρ̂/(1 − ρ̂) ≤ τ_out",
    "tau_in": "6.1-6: ρ_s ≤ τ_in (1 + τ_floor), τ_in = τ_out (1 − ρ̂)/10",
    "rho_max": "6.1-8a и SLOW_CONTRACTION (ρ̂ ≥ ρ_max)",
    "n_max": "MAX_OUTER (n = n_max)",
    "s_max": "INNER_NOT_CONVERGED (s = s_max)",
    "tau_res": "6.1-8b: проектированные невязки с J(w^(n)) ≤ τ_res",
    "tau_J": "6.1-8c: max|J^(n+1) − J^(n)|/J_0 ≤ τ_J",
    "m_diverging": "DIVERGING: рост δ_n m раз подряд",
    "j_floor": "NEAR_LIMIT_LOAD: J_min/J_0 ≤ j_floor",
    "eps_lim": "STRAIN_LIMIT: e_max/e_s > ε_lim",
    "tau_P": "UNLOADING_DETECTED: P^(ℓ+1) < P^(ℓ)(1 − τ_P) в узле с P^(ℓ) выше порога шума",
    "unloading_noise": "порог шума проверки разгрузки: доля max P^(ℓ)",
    "c_R": "модель округления τ_floor = c_R u |||H||w|||/||F||; STAGNATED (δ_n ≤ c_R u); ERROR_ENERGY_INCREASE",
}


@dataclass(frozen=True)
class Policy:
    tau_out: float = PROPOSED_VALUES["tau_out"]
    rho_max: float = PROPOSED_VALUES["rho_max"]
    n_max: int = PROPOSED_VALUES["n_max"]
    s_max: int = PROPOSED_VALUES["s_max"]
    tau_res: float | None = None
    tau_J: float | None = None
    m_diverging: int | None = None
    j_floor: float | None = None
    eps_lim: float | None = None
    tau_P: float | None = None
    unloading_noise: float | None = None
    c_R: float | None = None
    warm_start: bool = True  # OD-3 variant B (default); False: variant A, elastic J at every level
    relaxation: bool = False  # 6.3: J <- (J_new + J_old)/2 only as a protective measure at rho_hat >= 1; off by default
    user_set: tuple = field(default=())  # names given explicitly by the user

    def status_of(self, name: str) -> str:
        if name in self.user_set:
            return USER
        if name in PROPOSED_VALUES:
            return PROPOSED
        return NOT_SET if getattr(self, name) is None else USER

    def tau_in(self, rho_hat: float | None) -> float:
        rho = 0.0 if rho_hat is None else min(rho_hat, self.rho_max)
        return self.tau_out * (1.0 - rho) / 10.0

    def record(self) -> dict:
        names = ("tau_out", "rho_max", "n_max", "s_max") + OPTIONAL
        out = {name: {"value": getattr(self, name), "status": self.status_of(name), "meaning": MEANING[name]} for name in names}
        out["tau_in"] = {"value": "τ_out (1 − ρ̂)/10; ρ̂ = 0, пока оценки ρ̂ нет (n ≤ 3); ρ_max при ρ̂ ≥ ρ_max", "status": PROPOSED + "; правило при отсутствии ρ̂ — "
                         "инженерный выбор реализации (уровень В)", "meaning": MEANING["tau_in"]}
        out["criterion_8a_rule"] = ("δ_n ρ/(1 − ρ) ≤ τ_out при ρ = ρ̂ < ρ_max (6.1-8a) или при ρ = ρ_max (та же оценка с наибольшим "
                                    "допустимым коэффициентом сжатия; инженерный выбор реализации, уровень В)")
        out["warm_start"] = {"value": self.warm_start, "status": "OD-3: вариант B по умолчанию; вариант A — упругий J на каждом уровне"}
        out["relaxation"] = {"value": self.relaxation, "status": "6.3: только защитная мера при ρ̂ ≥ 1; по умолчанию выключена"}
        out["exploratory"] = True
        out["note"] = ("Числа 6.2 не утверждены владельцем (OD-6). Расчёт с ними — исследовательский; статус STOP_CRITERIA_MET означает только "
                       "выполнение применённых предложенных критериев, а не сходимость, точность или квалификацию.")
        return out
