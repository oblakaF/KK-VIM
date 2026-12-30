"""RunRequest: the input of one computation as the solver receives it (GUI_DESIGN.md, 3.3). Qt-free.

Every dimensional value keeps the entered text and unit (``entered``) next to its value in the base
SI unit that is passed to the solver (``units.to_base``). The request is immutable and picklable: it
is sent to the computing process unchanged and is written to the run protocol.

``route`` names the existing kkvim entry of (supports, N); the GUI implements no method of its own.
"""

from dataclasses import asdict, dataclass

# Modes of N = 2-3 (kkvim.coupled_run; D-047, D-048 and its dated addendum of 2026-10-18)
R4_RESEARCH_STOP = "research_stop"  # research_mode=True, stop_on_stabilization=True (D-048.3-4)
R4_RESEARCH_FIXED = "research_fixed"  # research_mode=True, stop_on_stabilization=False (addendum to D-048)
R4_NORMATIVE = "normative"  # research_mode=False (D-047): NOT_QUALIFIED after s = 1
R4_MODES = (R4_NORMATIVE, R4_RESEARCH_STOP, R4_RESEARCH_FIXED)  # the first is the default
R4_RESEARCH_MODES = (R4_RESEARCH_STOP, R4_RESEARCH_FIXED)  # continuation through a QR only on explicit choice (D-048.5)
TRANSFORMS = ("fft", "dense")  # D-048.6: fft is the main path

# Routes: (supports, N) -> the existing kkvim entry that computes it (backend.kkvim_adapter; no method in the GUI)
SUPPORTS = ("SSSS", "CCCC")
ROUTE_R3 = "ssss_r3"  # SSSS, N = 1: kkvim.rectangle_run.run_rectangle_physical (R3, ACCEPTED, D-043)
ROUTE_R4 = "ssss_r4"  # SSSS, N = 2-3: kkvim.coupled_run.run_coupled (R4, D-047, D-048)
ROUTE_SSSS_N46 = "ssss_n46"  # SSSS, N = 4-6: kkvim.research_ssss.run_research, explicit research only (D-056.7, D-060)
ROUTE_CCCC_N1 = "cccc_n1"  # CCCC, N = 1: kkvim.cccc_n1, fixed half-steps s = 1...8 (D-061)
ROUTE_CCCC_N23 = "cccc_n23"  # CCCC, N = 2-3: kkvim.cccc_n23, s = 1, guarded s = 2 (D-063, D-065), certified s = 3...32 (D-075)
ROUTE_CCCC_N46 = "cccc_n46"  # CCCC, N = 4-6: kkvim.cccc_n46, s = 1, guarded s = 2 (D-067, D-068), certified s = 3...32 (D-075)
CCCC_ROUTES = (ROUTE_CCCC_N1, ROUTE_CCCC_N23, ROUTE_CCCC_N46)
N_ALL = (1, 2, 3, 4, 5, 6)
# CCCC: N = 1 — s = 1...8 (D-061); N = 2-6 — K = 1...32 (D-075.5; s >= 3 only through the certificate of the exact sequence of the run,
# which the solver itself computes and checks; for a grid above 32 the solver keeps its stop before the QR that would open s = 2)
CCCC_HALF_STEPS = {ROUTE_CCCC_N1: tuple(range(1, 9)), ROUTE_CCCC_N23: tuple(range(1, 33)), ROUTE_CCCC_N46: tuple(range(1, 33))}
CERTIFIED_FROM = 3  # D-075: the half-steps s >= 3 of CCCC N = 2-6 exist only through the certificate of the run


def route_of(supports: str, N: int) -> str | None:
    """The route of (supports, N), or None if no solver computes it."""
    if N not in N_ALL:
        return None
    if supports == "SSSS":
        return ROUTE_R3 if N == 1 else ROUTE_R4 if N <= 3 else ROUTE_SSSS_N46
    if supports == "CCCC":
        return ROUTE_CCCC_N1 if N == 1 else ROUTE_CCCC_N23 if N <= 3 else ROUTE_CCCC_N46
    return None


@dataclass(frozen=True)
class RunRequest:
    entered: tuple  # ((key, text, unit), ...) exactly as typed
    a: float  # m
    b: float  # m
    t: float  # m
    E: float  # Pa
    nu: float
    q: float  # Pa
    n_x: int
    n_y: int
    N: int
    supports: str = "SSSS"
    # N = 1 (R2/R3 stopping, NUMERICAL_SPEC.md 11.2)
    tol_inf: float | None = None
    tol_E: float | None = None
    s_min: int | None = None
    s_max: int | None = None
    strict: bool = False
    # N = 2-3 (R4); research continuation is never the default (D-048.3, D-048.5)
    r4_mode: str = R4_NORMATIVE
    transform: str | None = None
    half_steps: int | None = None  # R4: limit or fixed number; SSSS N = 4-6 and CCCC: the exact number of half-steps
    # SSSS, N = 4-6: computed only when the research route is selected explicitly (D-056.7, D-060)
    ssss_research: bool = False
    # CCCC, N = 2-6, K >= 3: the engineering parameters of the certificate of D-075.2 (level V; fixed before the run and written into
    # the result). None = the production default of ``kkvim.cccc_sequence_certificate.CertificateSettings``.
    cert_bits: int | None = None
    cert_time_limit_s: float | None = None
    cert_memory_limit_mb: float | None = None
    # A request read back from a saved result (backend.saved_run) whose file did not record these method parameters (a historical
    # format): their values above are the dataclass defaults, not the values of that run. Such a request is never executed
    # (``kkvim_adapter.check_request``); () for every request of the form and of every new package.
    unavailable: tuple = ()

    @property
    def route(self) -> str | None:
        return route_of(self.supports, self.N)

    @property
    def certified(self) -> bool:
        """True if the run asks for s >= 3 of CCCC N = 2-6: the certified continuation of D-075."""
        return self.route in (ROUTE_CCCC_N23, ROUTE_CCCC_N46) and isinstance(self.half_steps, int) and self.half_steps >= CERTIFIED_FROM

    @property
    def research_mode(self) -> bool:
        """``research_mode`` of ``run_coupled``: True only for an explicitly chosen research mode."""
        return self.r4_mode in R4_RESEARCH_MODES

    @property
    def stop_on_stabilization(self) -> bool:
        """``stop_on_stabilization`` of ``run_coupled``: False only for the fixed number of half-steps."""
        return self.r4_mode != R4_RESEARCH_FIXED

    def as_dict(self) -> dict:
        d = asdict(self)
        d["entered"] = [{"key": k, "text": text, "unit": unit} for k, text, unit in self.entered]
        d["unavailable"] = list(self.unavailable)
        return d


def method_keys(route: str | None, certified: bool = False) -> tuple:
    """The method parameters of ``route`` that a request carries to its solver (written into every package, ``export._method``)."""
    if route == ROUTE_R3:
        return ("tol_inf", "tol_E", "s_min", "s_max", "strict")
    if route == ROUTE_SSSS_N46:
        return ("ssss_research", "half_steps")
    if route in CCCC_ROUTES:
        return ("half_steps",) + (("cert_bits", "cert_time_limit_s", "cert_memory_limit_mb") if certified else ())
    if route == ROUTE_R4:
        return ("r4_mode", "transform", "half_steps")
    return ()
