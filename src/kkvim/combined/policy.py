"""Numerical policy of R12 (D-074, OD-R12-7; R12r 5.2, 8). Recorded completely in every result.

- PROPOSED_RESEARCH (D-074): tau_out = 1e-8 (contraction estimate of the MPPU), tau_res = 1e-7 (true projected residuals of both
  directions), tau_E = 1e-6 (max |dEbar|), j_floor = 1e-3 (NEAR_LIMIT_LOAD warning: min Ebar/E_0), eps_lim = 50 (STRAIN_LIMIT:
  e_max/e_s); the thickness study uses n_z = 4, 6, 8 points per layer (default 6);
- ENGINEERING_DEFAULT / NOT_APPROVED: budgets (n_max MPPU steps, s_max half-steps per inner solve, newton_max), tau_in of the
  inner KK-VIM (frozen projected residual of the next direction), tau_hs of the half-step Newton and its stagnation rule, the
  Armijo constant and the number of halvings, the rounding model c_round u sum|terms| (C7), the divergence counter, the slow
  contraction rule, the unloading threshold tau_unl and the strain level that counts as nonlinear, the step subdivision;
- USER_SUPPLIED: any value typed by the user.
CONVERGED means only that the conditions (a)-(c) with these numbers and the inner convergence hold (an operational research status).
"""

from dataclasses import dataclass, field

PROPOSED = "PROPOSED_RESEARCH (D-074, OD-R12-7; не квалификационный допуск)"
ENGINEERING = "ENGINEERING_DEFAULT / NOT_APPROVED (уровень В)"
USER = "USER_SUPPLIED (исследовательский расчёт)"
REVIEWED = "REVIEWED_REQUIREMENT (R12r 5.2, 8)"

PROPOSED_VALUES = {"tau_out": 1e-8, "tau_res": 1e-7, "tau_E": 1e-6, "j_floor": 1e-3, "eps_lim": 50.0}
ENGINEERING_VALUES = {"n_max": 300, "s_max": 200, "newton_max": 40, "tau_in": 1e-9, "tau_hs": 1e-11, "c_floor_hs": 1e3, "armijo": 1e-4,
                      "max_backtracks": 40, "c_round": 16.0, "m_diverging": 3, "tau_unl": 1e-2, "unl_strain": 1.0, "max_halvings": 4,
                      "n_z": 6}
RATIO_WINDOW = 3

MEANING = {
    "tau_out": "(a) δ_n ρ̂/(1 − ρ̂) ≤ τ_out, δ_n = ‖wⁿ − wⁿ⁻¹‖∞/‖wⁿ‖∞, ρ̂ — медиана последних трёх отношений δ (нужно ρ̂ < 1)",
    "tau_res": "(b) max(ρ_X, ρ_Y) ≤ τ_res — истинные проектированные невязки ∇Π_h обоих направлений",
    "tau_E": "(c) max|Ēⁿ⁺¹ − Ēⁿ| ≤ τ_E (в долях E₀)",
    "j_floor": "NEAR_LIMIT_LOAD (предупреждение): min Ē ≤ j_floor; вывод о предельной нагрузке не делается",
    "eps_lim": "STRAIN_LIMIT: e_max/e_s > ε_lim (уровень не принимается)",
    "n_max": "MAX_OUTER: шагов МППУ на уровне",
    "s_max": "INNER_NOT_CONVERGED: полушагов внутреннего КК-МВИ",
    "newton_max": "INNER_NOT_CONVERGED: итераций Ньютона в полушаге",
    "tau_in": "внутренний КК-МВИ: проектированная невязка Π_s следующего направления ≤ τ_in (после s ≥ 2)",
    "tau_hs": "Ньютон полушага: ‖Tᵀ∇Π_s‖/‖T_wᵀ q f‖ ≤ τ_hs или застой у порога (≤ c_floor_hs τ_hs без уменьшения вдвое)",
    "c_floor_hs": "множитель застоя Ньютона полушага (инженерное правило, не число рецензии R10)",
    "armijo": "линейный поиск: Π_s(c + α d) ≤ Π_s(c) + armijo α gᵀd",
    "max_backtracks": "делений α пополам; без убывания — INNER_DESCENT_FAIL (C5)",
    "c_round": "C7: модель округления c_round·u·Σ|слагаемых|; рост сверх неё — INNER_DESCENT_FAIL (Π_s) или ERROR_ENERGY_INCREASE (Π_h)",
    "m_diverging": "DIVERGING: δ_n растёт m раз подряд (δ_n > τ_out)",
    "tau_unl": "UNLOADING_DETECTED: eᵢ в точке (gp, z) уменьшилась больше чем на τ_unl·eᵢ прежнего принятого уровня",
    "unl_strain": "проверка разгрузки — в точках с eᵢ прежнего уровня ≥ unl_strain·e_s (нелинейная область закона)",
    "max_halvings": "делений шага нагрузки пополам с тёплого старта (минимальное приращение Δq/2^k)",
    "n_z": "точек Гаусса на слой по толщине (2 слоя, разбиение в z = 0); исследование 4, 6, 8 — PROPOSED_RESEARCH",
}


@dataclass(frozen=True)
class Policy:
    tau_out: float = PROPOSED_VALUES["tau_out"]
    tau_res: float = PROPOSED_VALUES["tau_res"]
    tau_E: float = PROPOSED_VALUES["tau_E"]
    j_floor: float = PROPOSED_VALUES["j_floor"]
    eps_lim: float = PROPOSED_VALUES["eps_lim"]
    n_max: int = ENGINEERING_VALUES["n_max"]
    s_max: int = ENGINEERING_VALUES["s_max"]
    newton_max: int = ENGINEERING_VALUES["newton_max"]
    tau_in: float = ENGINEERING_VALUES["tau_in"]
    tau_hs: float = ENGINEERING_VALUES["tau_hs"]
    c_floor_hs: float = ENGINEERING_VALUES["c_floor_hs"]
    armijo: float = ENGINEERING_VALUES["armijo"]
    max_backtracks: int = ENGINEERING_VALUES["max_backtracks"]
    c_round: float = ENGINEERING_VALUES["c_round"]
    m_diverging: int = ENGINEERING_VALUES["m_diverging"]
    tau_unl: float = ENGINEERING_VALUES["tau_unl"]
    unl_strain: float = ENGINEERING_VALUES["unl_strain"]
    max_halvings: int = ENGINEERING_VALUES["max_halvings"]
    n_z: int = ENGINEERING_VALUES["n_z"]
    # verification hooks (not offered by the CLI / GUI): CN-6 / CN-7 artificial violations of C5 / C3
    line_search: bool = True
    relaxation_omega: float = 1.0
    user_set: tuple = field(default=())

    def status_of(self, name):
        if name in self.user_set:
            return USER
        if name in PROPOSED_VALUES:
            return PROPOSED
        if name == "n_z":
            return ENGINEERING + "; исследование n_z = 4, 6, 8 — PROPOSED_RESEARCH"
        return ENGINEERING

    def record(self) -> dict:
        names = tuple(PROPOSED_VALUES) + tuple(ENGINEERING_VALUES)
        out = {n: {"value": getattr(self, n), "status": self.status_of(n), "meaning": MEANING[n]} for n in names}
        out["rho_hat"] = {"value": f"медиана последних {RATIO_WINDOW} отношений δ_n/δ_(n−1)", "status": ENGINEERING}
        out["slow_contraction"] = {"value": "ρ̂ ≥ 1 при n > 2·3", "status": ENGINEERING, "meaning": "SLOW_CONTRACTION"}
        out["subdivision"] = {"value": "с тёплого старта при DIVERGING, ERROR_NONFINITE, INNER_NOT_CONVERGED, MAX_OUTER, SLOW_CONTRACTION",
                              "status": ENGINEERING}
        out["relaxation"] = {"value": "нет (ω = 1): C3 — точный пересчёт в тех же точках", "status": REVIEWED}
        out["exploratory"] = True
        out["note"] = ("Числа τ_out, τ_res, τ_E, j_floor, ε_lim разрешены D-074 только для исследовательских расчётов; прочие — инженерные "
                       "выборы. CONVERGED — операционный исследовательский статус, не сходимость, не точность и не квалификация.")
        if self.relaxation_omega != 1.0 or not self.line_search:
            out["verification_hook"] = {"relaxation_omega": self.relaxation_omega, "line_search": self.line_search,
                                        "status": "проверочный сценарий нарушения C3 / C5 (CN-6, CN-7); не рабочий режим"}
        return out
