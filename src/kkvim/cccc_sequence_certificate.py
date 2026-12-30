"""Certified continuation of CCCC, N = 2...6, beyond s = 2 (D-075; OP-1, OP-2(a), OP-3): a run-specific certificate of the EXACT
discrete sequence O4-h in rational arithmetic with directed rounding, and its binding to the binary64 trajectory of one run.

    SequenceCertificate(run, settings, qr, start)   -- one run, one record; ``gate_before_qr``, ``e3_after_qr``, ``certify_terminal``
    certify_exact_sequence(a, b, D, q, n_x, n_y, N, K, settings)   -- E-1/E-2 alone (a mathematical tool, no production domain)

The binary64 solver is not changed and does not use anything computed here except the verdicts (D-075.2, OP-2(a)). The certificate starts
from the EXACT start set T_N (sin^2(i pi l / n_x)), not from the stored doubles, and follows the same discrete half-step (MATH_SPEC part C,
ВБC-12...ВБC-14; Y1, X2, ...; all N functions solved jointly). Nothing here is a theorem of Kirichenko-Krysko: REV-1...REV-7 are a
derivation of the project (level B), accepted by D-075.1 with the corrections Л-1...Л-3; P, the time and memory budgets are engineering
parameters (level V), fixed before the run and written into the record.

| Component                                          | Specification                          | Level | Decision | Check                      |
| start enclosure of T_N (Machin, Taylor, radius)    | REV-5                                  | B / V | D-075.1  | independent sin/pi below   |
| certified half-step: lambda_low, ||dK||, Delta     | REV-2, REV-3                           | B     | D-075.1  | QA Arb 320/320; tests      |
| E-1 lambda_low > ||dK||; E-2 V^T V - Delta^2 I > 0 | reviewer report sect. 5, items 1, 2    | B     | D-075.1  | exact, strict              |
| next basis Gc' = round_P(Vc S), eps'               | REV-4                                  | B / V | D-075.1  | tests                      |
| E-3 transversality of the actual G_hat_{s+1}       | REV-7(b), Л-3; sect. 5 item 3          | B     | D-075.3  | exact, strict              |
| E-4 field bound (observation, outward, Л-2)        | REV-7(a)                               | B     | D-075.4  | observation only           |
| binding: input hash, s, direction, hashes, chain   | D-075.3 item 1                         | V     | D-075.3  | mutation tests             |
| refinement of the centre (float LU + exact residual) | engineering; any rational x_k is valid | V   | D-075.2  | residual is exact          |

Statuses (D-075.3): an inequality E-1, E-2 or E-3 that is not established -> the caller stops with STOPPED_RANK_GUARD_UNCERTIFIED (a failed
sufficient condition never proves a loss of rank); an invalid start enclosure, an invalid or unbound record, a time or memory budget
exhausted, an exception or an indeterminate comparison -> CertificateFailure, a separate execution failure that is never CERTIFIED. A
repeat with another P is a new run with its own record. No tolerance or threshold is introduced: every inequality is strict, without a
constant. Exact helpers (band_ldl, sqrt_up, sqrt_dn) are those of ``kkvim.cccc_n23_certificate``, which is not changed.
"""

import ctypes
import hashlib
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np
import scipy.linalg as sla

from kkvim.cccc_n23_certificate import band_ldl, sqrt_dn, sqrt_up

VERSION = "kkvim.cccc_sequence_certificate/1"
DECISION = "D-075"
N_VALUES = (2, 3, 4, 5, 6)  # D-075.5
GRID_MAX = 32  # D-075.5: a bound of the authorization, not a certificate of these grids
K_MAX = 32  # D-075.5
BITS_MIN = 64  # P below this cannot even hold the binary64 inputs exactly scaled; an engineering bound of the arithmetic, not a tolerance

CERTIFIED = "CERTIFIED"
E1_NOT_ESTABLISHED = "E1_NOT_ESTABLISHED"
E2_NOT_ESTABLISHED = "E2_NOT_ESTABLISHED"
E3_NOT_ESTABLISHED = "E3_NOT_ESTABLISHED"

INVALID_BINDING = "INVALID_BINDING"
INVALID_START_ENCLOSURE = "INVALID_START_ENCLOSURE"
INSUFFICIENT_PRECISION = "INSUFFICIENT_PRECISION"
INDETERMINATE_COMPARISON = "INDETERMINATE_COMPARISON"
TIME_LIMIT = "TIME_LIMIT"
MEMORY_LIMIT = "MEMORY_LIMIT"
EXCEPTION = "EXCEPTION"
FAILURE_KINDS = (INVALID_BINDING, INVALID_START_ENCLOSURE, INSUFFICIENT_PRECISION, INDETERMINATE_COMPARISON, TIME_LIMIT, MEMORY_LIMIT, EXCEPTION)


class CertificateFailure(Exception):
    """An execution failure of the certificate (D-075.3): never CERTIFIED, never a continuation."""

    def __init__(self, kind: str, reason: str):
        super().__init__(f"{kind}: {reason}")
        self.kind, self.reason = kind, reason


@dataclass(frozen=True)
class CertificateSettings:
    """Engineering parameters (level V), fixed before the run and written into the record (D-075.2)."""

    bits: int = 2000  # P: centres on the dyadic grid 2^-P; the enclosures of pi and cos use P + 40 bits
    time_limit_s: float = 3600.0  # the whole certificate of one run
    memory_limit_mb: float = 4096.0  # peak working set of the process, checked between operations (not preemptive)
    max_refinement_iterations: int = 400  # of the centre x_k; any rational x_k gives a valid bound (REV-2), only rho changes

    def __post_init__(self):
        # API boundary (post-audit hardening): a NaN limit would never trigger (every comparison with NaN is False), an infinite
        # or non-positive one is no limit; such settings are refused before any run instead of silently disabling a budget.
        for name in ("time_limit_s", "memory_limit_mb"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise CertificateSettingsError(f"CertificateSettings.{name} must be a finite number > 0, got {value!r}")


class CertificateSettingsError(ValueError):
    """Invalid engineering parameters of the certificate (D-075.2): refused at construction, nothing is run."""


# the memory budget of a run as measured (``Budget.memory_measurement``): only MEASURED means that every check compared the
# measured peak with the limit; otherwise the limit was NOT verified (it is never reported as passed)
MEMORY_MEASURED = "MEASURED"
MEMORY_UNAVAILABLE = "UNAVAILABLE"  # no check could measure the peak memory of the process
MEMORY_PARTIAL = "PARTIAL"  # some checks could not measure it
MEMORY_NOT_CHECKED = "NOT_CHECKED"  # no check was made
MEMORY_NOTES = {
    MEMORY_UNAVAILABLE: "пиковая память процесса не измерена (измерение недоступно): предел памяти сертификата не проверен; "
                        "это не означает, что бюджет памяти соблюдён",
    MEMORY_PARTIAL: "пиковая память процесса измерена не при каждой проверке: предел памяти проверен не везде; "
                    "это не означает, что бюджет памяти соблюдён",
    MEMORY_NOT_CHECKED: "проверок памяти не было: предел памяти сертификата не проверен",
}


# --- outward rounding, logs and printing of rationals ---------------------------------------------------------------------------------

def up(x, bits: int = 64) -> Fraction:
    """A dyadic upper bound of the rational x with about ``bits`` significant bits."""
    x = Fraction(x)
    if x <= 0:
        return Fraction(0) if x == 0 else -dn(-x, bits)
    e = bits - (x.numerator.bit_length() - x.denominator.bit_length())
    m = -((-x.numerator << e) // x.denominator) if e >= 0 else -((-x.numerator) // (x.denominator << -e))
    return Fraction(m, 1 << e) if e >= 0 else Fraction(m << -e)


def dn(x, bits: int = 64) -> Fraction:
    """A dyadic lower bound of the rational x."""
    x = Fraction(x)
    if x <= 0:
        return Fraction(0) if x == 0 else -up(-x, bits)
    e = bits - (x.numerator.bit_length() - x.denominator.bit_length())
    m = (x.numerator << e) // x.denominator if e >= 0 else x.numerator // (x.denominator << -e)
    return Fraction(m, 1 << e) if e >= 0 else Fraction(m << -e)


def lg2(x) -> float | None:
    """log2 of a positive rational without float underflow (for reading only); None for x <= 0."""
    x = Fraction(x)
    if x <= 0:
        return None
    e = x.numerator.bit_length() - x.denominator.bit_length()
    return e + math.log2(float(x / (Fraction(2) ** e)))


def sci(x, upward: bool = True) -> str | None:
    """A decimal string m.mmmmmme±E of a nonnegative rational, rounded upward (or downward) in the last digit; for reading only."""
    x = Fraction(x)
    if x < 0:
        return None
    if x == 0:
        return "0"
    exp = math.floor(lg2(x) * math.log10(2))

    def scaled(e):
        return x / Fraction(10) ** (e - 6) if e >= 6 else x * Fraction(10) ** (6 - e)

    while scaled(exp) >= 10**7:
        exp += 1
    while scaled(exp) < 10**6:
        exp -= 1
    v = scaled(exp)
    m = math.ceil(v) if upward else math.floor(v)
    if m == 10**7:
        m, exp = 10**6, exp + 1
    digits = str(m)
    return f"{digits[0]}.{digits[1:]}e{exp:+d}"


def _strict_float_upper(x: Fraction) -> float:
    """A double >= x (for reading only)."""
    f = float(x)
    return f if Fraction(f) >= x else math.nextafter(f, math.inf)


# --- enclosures of pi and cos(2 pi k / n) (the reviewed construction, REV-5) -----------------------------------------------------------

def _atan_inv(x: int, bits: int):
    s, parts, k = Fraction(0), [], 0
    while True:
        term = Fraction((-1) ** k, (2 * k + 1) * x ** (2 * k + 1))
        s += term
        parts.append(s)
        if abs(term) < Fraction(1, 2 ** (bits + 60)) and k > 2:
            return min(parts[-2:]), max(parts[-2:])
        k += 1


def pi_enclosure(bits: int):
    """Machin: pi = 16 atan(1/5) - 4 atan(1/239); alternating series, the limit lies between consecutive partial sums."""
    a, b = _atan_inv(5, bits), _atan_inv(239, bits)
    lo, hi = 16 * a[0] - 4 * b[1], 16 * a[1] - 4 * b[0]
    K = 2 ** (bits + 40)
    return Fraction(math.floor(lo * K), K), Fraction(math.ceil(hi * K), K)


def cos2pi(num: int, den: int, PI, bits: int):
    """cos(2 pi num / den) = centre +- radius (0 <= num <= den / 2): fixed-point Taylor series with rigorous error accounting.

    B = bits + 80 fraction bits; t is enclosed by the pi enclosure; |cos t - cos t'| <= |t - t'|; every truncated product or division adds at
    most 2 ulp to a term, propagated by factors bounded by cosh(pi) < 12, hence <= 24 ulp per term; the tail is bounded by the first omitted
    term. All bounds are added to the radius.
    """
    if num == 0:
        return Fraction(1), Fraction(0)
    if 2 * num == den:
        return Fraction(-1), Fraction(0)
    B = bits + 80
    tlo, thi = 2 * PI[0] * num / den, 2 * PI[1] * num / den
    tm = (tlo + thi) / 2
    T = round(tm * (1 << B))
    rt = (thi - tlo) / 2 + Fraction(1, 1 << B)
    one = 1 << B
    T2 = (T * T) >> B
    s, term, j, nterms = 0, one, 0, 0
    while True:
        s += term
        nterms += 1
        term = -((term * T2) >> B) // ((2 * j + 1) * (2 * j + 2)) if term >= 0 else ((-term * T2) >> B) // ((2 * j + 1) * (2 * j + 2))
        j += 1
        if abs(term) < 2 and 2 * j + 2 > 4:
            break
    radius = rt + Fraction(24 * nterms + abs(term) + 2, 1 << B)
    return Fraction(s, 1 << B), radius


# --- an independent enclosure of sin^2(pi k / n) to check the start enclosure (D-075.3 item 2) ---------------------------------------
# Another construction: pi by Euler's formula pi = 4 (atan(1/2) + atan(1/3)) and sin by its own Taylor series at the endpoints of the
# angle interval, every term bounded from below and from above in integer fixed point (floor / ceil); sin is increasing on [0, pi/2].

def _atan_inv_fixed(x: int, B: int):
    """(lo, hi) integers with lo 2^-B <= atan(1/x) <= hi 2^-B (x >= 2): partial sums of the alternating decreasing series bracket the
    limit (ending with a negative term from below, with a positive term from above); every term is truncated in the safe direction."""
    one = 1 << B
    lo = hi = 0
    k, power = 0, x
    while True:
        d = (2 * k + 1) * power
        t_dn, t_up = one // d, -((-one) // d)
        if k % 2 == 0:
            lo, hi = lo + t_dn, hi + t_up
        else:
            lo, hi = lo - t_up, hi - t_dn
        if k % 2 == 1 and k >= 3 and t_up <= 1:
            d_next = (2 * k + 3) * power * x * x
            return lo, hi + (-((-one) // d_next))
        k += 1
        power *= x * x


def _pi_fixed(B: int):
    a, b = _atan_inv_fixed(2, B), _atan_inv_fixed(3, B)
    return 4 * (a[0] + b[0]), 4 * (a[1] + b[1])


def _sin_bound(theta: int, B: int, lower: bool) -> int:
    """An integer bound of 2^B sin(theta 2^-B), 0 < theta 2^-B < pi/2 (< 2, so the Taylor terms decrease and S_J brackets sin: J odd from
    below, J even from above). Terms from below by floor chains, from above by ceil chains."""
    one = 1 << B
    t2_dn, t2_up = (theta * theta) >> B, -((-(theta * theta)) >> B)
    t_dn = t_up = theta
    total, i = 0, 0
    while True:
        if i % 2 == 0:
            total += t_dn if lower else t_up
        else:
            total -= t_up if lower else t_dn
        if i >= 1 and t_up <= 1 and (i % 2 == 1) == lower:
            return total
        d = (2 * i + 2) * (2 * i + 3)
        t_dn = (t_dn * t2_dn) // (one * d)
        t_up = -((-(t_up * t2_up)) // (one * d))
        i += 1


def sin2_independent(k: int, n: int, bits: int):
    """(lo, hi) rationals with lo <= sin^2(pi k / n) <= hi, 0 <= k <= n / 2, by the independent construction above."""
    if k == 0:
        return Fraction(0), Fraction(0)
    if 2 * k == n:
        return Fraction(1), Fraction(1)
    B = bits + 100
    p_lo, p_hi = _pi_fixed(B)
    th_lo = (p_lo * k) // n  # pi k / n from below and from above, scale 2^-B
    th_hi = -((-(p_hi * k)) // n)
    s_lo = max(_sin_bound(th_lo, B, True), 0)
    s_hi = _sin_bound(th_hi, B, False)
    return Fraction(s_lo * s_lo, 1 << (2 * B)), Fraction(s_hi * s_hi, 1 << (2 * B))


# --- integer-scaled matrices: value = M 2^-P ---------------------------------------------------------------------------------------------

def to_int(M_frac, P: int):
    """Round a Fraction matrix to the grid 2^-P (nearest); the object int array and a bound of the Frobenius rounding error."""
    out = np.empty(M_frac.shape, dtype=object)
    for idx, v in np.ndenumerate(M_frac):
        out[idx] = int(round(v * (1 << P)))
    return out, up(sqrt_up(M_frac.size) * Fraction(1, 1 << (P + 1)))


def exact_double_ints(X):
    """(object int array M, E) with X = M 2^-E exactly, for an array of finite doubles."""
    X = np.asarray(X, dtype=float)
    if not np.all(np.isfinite(X)):
        raise CertificateFailure(INDETERMINATE_COMPARISON, "a binary64 array to compare is not finite")
    E = 0
    for v in X.flat:
        if v != 0.0:
            m, e = math.frexp(v)
            E = max(E, 53 - e)
    out = np.empty(X.shape, dtype=object)
    for idx, v in np.ndenumerate(X):
        f = Fraction(float(v)) * (1 << E) if E >= 0 else Fraction(float(v)) / (1 << -E)
        if f.denominator != 1:
            raise CertificateFailure(INDETERMINATE_COMPARISON, "a double is not an integer at the common scale")
        out[idx] = int(f)
    return out, E


def st2(M):
    """Second difference by columns (zero boundary values), the integer stencil (1, -2, 1) without 1/h^2."""
    Pd = np.zeros((M.shape[0] + 2, M.shape[1]), dtype=object)
    Pd[1:-1] = M
    return Pd[:-2] - 2 * Pd[1:-1] + Pd[2:]


D4_BOUNDARY = 7  # the clamped boundary row (7, -4, 1) of ВБC-12 / D-049.1; a name only so that the D4 mutation test can change it


def st4(M):
    """D4 stencil (1, -4, 6, -4, 1), boundary rows (7, -4, 1) (clamped, ВБC-12), without 1/h^4."""
    Pd = np.zeros((M.shape[0] + 4, M.shape[1]), dtype=object)
    Pd[2:-2] = M
    out = Pd[:-4] - 4 * Pd[1:-3] + 6 * Pd[2:-2] - 4 * Pd[3:-1] + Pd[4:]
    out[0] = D4_BOUNDARY * M[0] - 4 * M[1] + M[2]
    out[-1] = D4_BOUNDARY * M[-1] - 4 * M[-2] + M[-3]
    return out


def frob2_int(M) -> int:
    return sum(int(v) * int(v) for v in M.flat)


def fr(M, scale):
    return np.vectorize(lambda v: Fraction(int(v)) * scale, otypes=[object])(M)


def lam_low_pd(X: list, est: float):
    """The largest tried rational c with X - c I > 0 proved exactly (N x N); 0 if only X > 0 is proved; None if X > 0 is not proved."""
    n = len(X)
    Kd = {(i, j): X[i][j] for i in range(n) for j in range(n)}
    if math.isfinite(est):
        for f in (1 - 1e-9, 1 - 1e-6, 1 - 1e-3, 0.9, 0.5, 0.1, 0.01):
            c = Fraction(est * f)
            if c > 0 and band_ldl(Kd, n, n, c)[0]:
                return c
    return Fraction(0) if band_ldl(Kd, n, n)[0] else None


def pd_shift(X: list, shift: Fraction) -> bool:
    """X - shift I > 0, proved by the exact LDL^T (strict)."""
    n = len(X)
    return band_ldl({(i, j): X[i][j] for i in range(n) for j in range(n)}, n, n, shift)[0]


def ldl_exact(M: list):
    n = len(M)
    L = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    d = [Fraction(0)] * n
    for j in range(n):
        d[j] = M[j][j] - sum(L[j][k] ** 2 * d[k] for k in range(j))
        if d[j] <= 0:
            raise ArithmeticError("not positive definite")
        for i in range(j + 1, n):
            L[i][j] = (M[i][j] - sum(L[i][k] * L[j][k] * d[k] for k in range(j))) / d[j]
    return L, d


def inv_unit_lower(L):
    n = len(L)
    X = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i):
            X[i][j] = -sum(L[i][k] * X[k][j] for k in range(j, i))
    return X


def _float_matrix(X: list) -> np.ndarray:
    return np.array([[float(v) for v in row] for row in X])


# --- resources -------------------------------------------------------------------------------------------------------------------------

def peak_memory_mb() -> float | None:
    """Peak working set (Windows) or maximum resident set (POSIX) of this process, MB; None if unknown."""
    try:
        if platform.system() == "Windows":
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / 2**20
            return None
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if platform.system() == "Darwin" else peak / 2**10
    except Exception:  # noqa: BLE001 - unknown memory is reported as unknown, never as a pass of a budget
        return None


class Budget:
    """Time and memory budgets of one certificate; ``check`` raises CertificateFailure (TIME_LIMIT, MEMORY_LIMIT)."""

    def __init__(self, settings: CertificateSettings):
        self.settings = settings
        self.started = time.perf_counter()
        self.peak_mb = None
        self.memory_checks = 0  # checks of the memory budget made
        self.memory_unmeasured = 0  # of them without a measurement of the peak (the limit was not compared)

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def memory_measurement(self) -> str:
        if self.memory_checks == 0:
            return MEMORY_NOT_CHECKED
        if self.memory_unmeasured == 0:
            return MEMORY_MEASURED
        return MEMORY_UNAVAILABLE if self.memory_unmeasured == self.memory_checks else MEMORY_PARTIAL

    def check(self, where: str) -> None:
        if self.elapsed() > self.settings.time_limit_s:
            raise CertificateFailure(TIME_LIMIT, f"{where}: время сертификата {self.elapsed():.1f} с > {self.settings.time_limit_s} с")
        peak = peak_memory_mb()
        self.memory_checks += 1
        if peak is None:  # unknown memory: recorded as not measured, never as a pass of the budget
            self.memory_unmeasured += 1
        else:
            self.peak_mb = peak
            if peak > self.settings.memory_limit_mb:
                raise CertificateFailure(MEMORY_LIMIT, f"{where}: пиковая память процесса {peak:.0f} МБ > {self.settings.memory_limit_mb} МБ")


# --- one certified half-step (REV-2, REV-3) ---------------------------------------------------------------------------------------------

class Ctx:
    def __init__(self, D, q, P, PI, bits, budget: Budget | None = None, max_iter: int = 400):
        self.D, self.q, self.P, self.PI, self.bits = Fraction(D), Fraction(q), P, PI, bits
        self.budget, self.max_iter = budget, max_iter

    def check(self, where):
        if self.budget is not None:
            self.budget.check(where)


def halfstep(ctx: Ctx, Gint, eps: Fraction, l_g: Fraction, n_g: int, l_s: Fraction, n_s: int) -> dict:
    """REV-2 on one half-step. Gint: the given centre (m_g x N) at the scale 2^-P with ||G* - Gc||_F <= eps for some basis G* of U*_s.

    Returns lam_low, dK, Delta, Vint (m_s x N, scale 2^-P), E1, E2 (strict, exact) and the observation sigma_N_low.
    """
    P, D, q = ctx.P, ctx.D, ctx.q
    N = Gint.shape[1]
    m_g, m_s = n_g - 1, n_s - 1
    h_g, h_s = l_g / n_g, l_s / n_s
    sc = Fraction(1, 1 << (2 * P))
    GtG = Gint.T.dot(Gint)
    GtLG = Gint.T.dot(st2(Gint))
    GtD4G = Gint.T.dot(st4(Gint))
    Gt1 = Gint.sum(axis=0)
    A = fr(GtG, h_g * sc)
    B = fr(GtLG, -h_g * sc / h_g**2)
    C = fr(GtD4G, h_g * sc / h_g**4)
    # the float system K = D [A (x) D4 - 2 B (x) L + C (x) I] (column-stacked vec V) only proposes corrections; the residual is exact
    Ls = (np.diag(-2 * np.ones(m_s)) + np.diag(np.ones(m_s - 1), 1) + np.diag(np.ones(m_s - 1), -1)) / float(h_s) ** 2
    D4s = Ls @ Ls
    D4s[0, 0] += (D4_BOUNDARY - 5) / float(h_s) ** 4
    D4s[-1, -1] += (D4_BOUNDARY - 5) / float(h_s) ** 4
    Af, Bf, Cf = (_float_matrix(X) for X in (A, B, C))
    Kf = float(D) * (np.kron(Af, D4s) - 2 * np.kron(Bf, Ls) + np.kron(Cf, np.eye(m_s)))
    if not np.all(np.isfinite(Kf)):
        raise CertificateFailure(INDETERMINATE_COMPARISON, "the float matrix proposing the corrections is not finite")
    lu = sla.lu_factor(Kf, check_finite=False)
    # REV-3: lambda_min(K(Gc)) >= D [lmin(A) mu1^2 + 2 lmin(B) mu1 + lmin(C)], all Kronecker factors PSD, D4 >= L^2
    Al, Bl, Cl = ([list(r) for r in X] for X in (A, B, C))
    lA = lam_low_pd(Al, float(np.linalg.eigvalsh(Af)[0]))
    lB = lam_low_pd(Bl, float(np.linalg.eigvalsh(Bf)[0]))
    lC = lam_low_pd(Cl, float(np.linalg.eigvalsh(Cf)[0]))
    out = {"ok": False, "E1": False, "E2": False}
    if lA is None or lB is None or lC is None:
        out.update(reason="A, B или C > 0 не доказано (E-1 не установлено)", lam_low=None, dK=None)
        return out
    c, rc = cos2pi(1, 2 * n_s, ctx.PI, ctx.bits)  # sin^2(pi/(2n)) = (1 - cos(pi/n)) / 2
    mu1 = dn(4 / h_s**2 * (1 - (c + rc)) / 2)
    lam_low = dn(D * (lA * mu1**2 + 2 * lB * mu1 + lC))
    # the centre x_k: float corrections, the EXACT residual R = D (D4 V A^T - 2 L V B^T + V C^T) - 1 F^T, V = Vint 2^-P
    Vint = np.zeros((m_s, N), dtype=object)
    terms_scale = [D / h_s**4 * h_g * Fraction(1, 1 << (3 * P)), -2 * D / h_s**2 * (-h_g / h_g**2) * Fraction(1, 1 << (3 * P)),
                   D * h_g / h_g**4 * Fraction(1, 1 << (3 * P))]
    Fscale = q * h_g * Fraction(1, 1 << P)
    lcd = 1
    for s_ in terms_scale + [Fscale]:
        lcd = lcd * s_.denominator // math.gcd(lcd, s_.denominator)
    ints = [int(s_ * lcd) for s_ in terms_scale]
    fint = int(Fscale * lcd)
    ones = np.ones(m_s, dtype=object)

    def residual(Vi):
        R = ints[0] * st4(Vi).dot(GtG.T) + ints[1] * st2(Vi).dot(GtLG.T) + ints[2] * Vi.dot(GtD4G.T)
        return R - fint * np.outer(ones, Gt1)  # the true residual is R / lcd

    it, settled = 0, False
    for it in range(ctx.max_iter):
        ctx.check("уточнение центра")
        R = residual(Vint)
        mx = max(abs(int(v)) for v in R.flat)
        if mx == 0:
            settled = True
            break
        e = mx.bit_length() - 60
        Rf = np.array([[float(Fraction(int(v), 1 << e) if e >= 0 else int(v) << -e) for v in row] for row in R])
        delta = sla.lu_solve(lu, Rf.flatten(order="F"), check_finite=False).reshape((m_s, N), order="F")
        if not np.all(np.isfinite(delta)):
            raise CertificateFailure(INDETERMINATE_COMPARISON, "a float correction of the centre is not finite")
        num = Fraction(1 << P) * (Fraction(1 << e) if e >= 0 else Fraction(1, 1 << -e)) / lcd
        dint = np.vectorize(lambda v: int(round(Fraction(float(v)) * num)), otypes=[object])(delta)
        Vint = Vint - dint
        if max(abs(int(v)) for v in dint.flat) <= 1:
            settled = True
            break
    R = residual(Vint)
    r_norm = sqrt_up(Fraction(frob2_int(R), lcd * lcd))
    x_norm = sqrt_up(Fraction(frob2_int(Vint), 1 << (2 * P)))
    rho_r = up(r_norm / lam_low) if lam_low > 0 else None
    g_norm = sqrt_up(Fraction(frob2_int(Gint), 1 << (2 * P)))
    pe = up(2 * g_norm * eps + eps * eps)
    dA, dB, dC = up(h_g * pe), up(h_g * 4 / h_g**2 * pe), up(h_g * 16 / h_g**4 * pe)
    dK = up(D * (dA * 16 / h_s**4 + 2 * dB * 4 / h_s**2 + dC))
    dF = up(abs(q) * h_g * sqrt_up(m_g) * eps * sqrt_up(m_s))
    out.update(iters=it + 1, refinement_settled=settled, lam_low=lam_low, dK=dK, r_norm=r_norm, x_norm=x_norm, Vint=Vint)
    out["E1"] = bool(lam_low > dK)  # strict, exact rationals
    if not out["E1"]:
        out["reason"] = "λ_low ≤ ‖δ𝒦‖ (E-1 не установлено)"
        return out
    Delta = up((dF + dK * (x_norm + rho_r)) / (lam_low - dK) + rho_r)
    VtV = Vint.T.dot(Vint)
    VtVf = [[Fraction(int(VtV[i, j]), 1 << (2 * P)) for j in range(N)] for i in range(N)]
    VtV_float = _float_matrix(VtVf)
    c2 = lam_low_pd(VtVf, float(np.linalg.eigvalsh(VtV_float)[0]))
    sig_low = sqrt_dn(c2) if c2 else Fraction(0)
    out.update(Delta=Delta, VtV=VtVf, sigma_N_low=sig_low, sigma_1=math.sqrt(max(float(np.linalg.eigvalsh(VtV_float)[-1]), 0.0)),
               centre_full_rank_proved=c2 is not None)
    out["E2"] = pd_shift(VtVf, Delta * Delta)  # sigma_N(V_k)^2 > Delta^2: V_k^T V_k - Delta^2 I > 0, exact LDL^T (sect. 5 item 2)
    out["ok"] = bool(out["E1"] and out["E2"])
    if not out["E2"]:
        out["reason"] = "σ_N(V_k) ≤ Δ не исключено (E-2 не установлено)"
    return out


def next_basis(ctx: Ctx, Vint, VtVf, Delta: Fraction, h_s: Fraction):
    """REV-4: Gc' = round_P(Vc S), S = L^-T diag(r_i) from the exact LDL^T of h_s Vc^T Vc (upper triangular, nonzero diagonal, invertible);
    eps' = Delta ||S||_F + rounding. S only changes the basis inside the exact span (REV-1)."""
    P = ctx.P
    N = Vint.shape[1]
    M = [[h_s * v for v in row] for row in VtVf]
    L, d = ldl_exact(M)
    Linv = inv_unit_lower(L)
    r = [up(Fraction(1) / sqrt_dn(di, 60)) for di in d]
    S = [[(r[j] if i == j else (up(Linv[j][i] * r[j], 80) if j > i else Fraction(0))) for j in range(N)] for i in range(N)]
    S_norm = sqrt_up(sum(v * v for row in S for v in row))
    VS = np.empty(Vint.shape, dtype=object)
    for i in range(Vint.shape[0]):
        for j in range(N):
            VS[i, j] = sum(Fraction(int(Vint[i, k]), 1 << P) * S[k][j] for k in range(N))
    Gnew, rerr = to_int(VS, P)
    return Gnew, up(Delta * S_norm + rerr), S_norm


def start_centre(ctx: Ctx, n_x: int, N: int):
    """The centre of the EXACT start T*_{l,i} = sin^2(i pi l / n_x) on the grid 2^-P and the radius of one entry (REV-5)."""
    P = ctx.P
    cache, rad = {}, Fraction(0)
    T = np.empty((n_x - 1, N), dtype=object)
    ks = np.empty((n_x - 1, N), dtype=object)
    for i in range(1, N + 1):
        for l in range(1, n_x):  # noqa: E741 - the node index of the policy
            k = (i * l) % n_x
            k = min(k, n_x - k)
            if k not in cache:
                c, r = cos2pi(k, n_x, ctx.PI, ctx.bits) if k else (Fraction(1), Fraction(0))
                cache[k] = ((1 - c) / 2, r / 2)
            T[l - 1, i - 1] = cache[k][0]
            ks[l - 1, i - 1] = k
            rad = max(rad, cache[k][1])
    Tint, _ = to_int(T, P)
    return Tint, rad, ks


def check_start_enclosure(ctx: Ctx, n_x: int, N: int, Tint, rad: Fraction, ks, eps0: Fraction) -> dict:
    """D-075.3 item 2: every exact entry sin^2(pi k / n_x) lies in [t - e, t + e], e = rad + 2^-(P+1), by the independent enclosure, and
    eps0^2 >= e^2 (n_x - 1) N, so that ||T* - Tc||_F <= eps0. CertificateFailure(INVALID_START_ENCLOSURE) otherwise."""
    P = ctx.P
    e = rad + Fraction(1, 1 << (P + 1))
    seen = {}
    for idx, k in np.ndenumerate(ks):
        k = int(k)
        if k not in seen:
            seen[k] = sin2_independent(k, n_x, ctx.bits)
        lo, hi = seen[k]
        t = Fraction(int(Tint[idx]), 1 << P)
        if not (t - e <= lo and hi <= t + e):
            raise CertificateFailure(INVALID_START_ENCLOSURE, f"оболочка старта не содержит точное T_N в элементе {tuple(int(i) for i in idx)} "
                                     f"(k = {k}, n_x = {n_x})")
    if not eps0 * eps0 >= e * e * (n_x - 1) * N:
        raise CertificateFailure(INVALID_START_ENCLOSURE, "радиус старта ε₀ меньше суммы радиусов элементов")
    return {"entries_checked": int(ks.size), "distinct_k": len(seen), "entry_radius_log2": lg2(e), "construction":
            "π по Эйлеру 4(atan 1/2 + atan 1/3), sin по Тейлору в концах интервала угла, направленное округление (независимо от REV-5)"}


# --- E-3 and E-4 against the stored binary64 arrays (REV-7) ----------------------------------------------------------------------------

def e3_transversality(ctx: Ctx, Gint, eps: Fraction, G_hat) -> dict:
    """REV-7(b), Л-3: (||Gc - G_hat M||_F + eps) / (sigma_N(Gc) - eps) bounds sin theta_max(span G_hat, U*); E-3 holds iff
    sigma_N(Gc) - eps > 0 and the bound is < 1 (both strict, exact). M = least-squares in binary64 (any M is admissible)."""
    P = ctx.P
    Gh_int, Eg = exact_double_ints(G_hat)
    Gc_float = np.array([[float(Fraction(int(v), 1 << P)) for v in row] for row in Gint])
    M = np.linalg.lstsq(np.asarray(G_hat, dtype=float), Gc_float, rcond=None)[0]
    M_int, Em = exact_double_ints(M)
    GM = Gh_int.dot(M_int)  # scale 2^-(Eg + Em)
    S = Eg + Em
    if S >= P:
        diff = Gint * (1 << (S - P)) - GM
        res = sqrt_up(Fraction(frob2_int(diff), 1 << (2 * S)))
    else:
        diff = Gint - GM * (1 << (P - S))
        res = sqrt_up(Fraction(frob2_int(diff), 1 << (2 * P)))
    GtG = Gint.T.dot(Gint)
    N = Gint.shape[1]
    GtGf = [[Fraction(int(GtG[i, j]), 1 << (2 * P)) for j in range(N)] for i in range(N)]
    c2 = lam_low_pd(GtGf, float(np.linalg.eigvalsh(_float_matrix(GtGf))[0]))
    sig = sqrt_dn(c2) if c2 else Fraction(0)
    held = bool(sig - eps > 0 and res + eps < sig - eps)
    bound = up((res + eps) / (sig - eps)) if sig > eps else None
    return {"E3": held, "sin_theta_upper": bound, "residual_upper": res, "sigma_N_Gc_low": sig, "eps": eps}


def e4_field_bound(ctx: Ctx, Gint, eps, Vint, Delta, G_hat, V_hat) -> dict:
    """REV-7(a), Л-2: ||w_hat - w_h^(s)||_F <= ||w_hat - Wc||_F + eps ||Vc||_F + (||Gc||_F + eps) Delta, outward; relative to the lower bound
    ||Wc||_F - encl of ||w_h^(s)||_F. An OBSERVATION without a threshold (D-075.4)."""
    P = ctx.P
    Gh, Eg = exact_double_ints(G_hat)
    Vh, Ev = exact_double_ints(V_hat)
    Wh = Gh.dot(Vh.T)  # scale 2^-(Eg + Ev)
    Wc = Gint.dot(Vint.T)  # scale 2^-2P
    S, T = Eg + Ev, 2 * P
    scale = max(S, T)
    diff = Wc * (1 << (scale - T)) - Wh * (1 << (scale - S))
    d = sqrt_up(Fraction(frob2_int(diff), 1 << (2 * scale)))
    gN = sqrt_up(Fraction(frob2_int(Gint), 1 << (2 * P)))
    vN = sqrt_up(Fraction(frob2_int(Vint), 1 << (2 * P)))
    encl = up(eps * vN + (gN + eps) * Delta)
    bound = up(d + encl)
    wN = sqrt_dn(Fraction(frob2_int(Wc), 1 << (4 * P)))
    rel = up(bound / (wN - encl)) if wN > encl else None
    return {"field_error_upper": bound, "field_error_upper_rel": rel, "enclosure_radius": encl}


# --- the exact sequence alone -----------------------------------------------------------------------------------------------------------

def _directions(s: int, a, b, n_x, n_y):
    """(l_g, n_g, l_s, n_s, direction): s odd -> Y solved (x given), s even -> X solved (D-049.3, Y1, X2, ...)."""
    return (a, n_x, b, n_y, "Y") if s % 2 else (b, n_y, a, n_x, "X")


class ExactSequence:
    """The certified enclosure of the exact sequence O4-h from T_N, row by row; independent of any binary64 trajectory."""

    def __init__(self, a, b, D, q, n_x: int, n_y: int, N: int, settings: CertificateSettings, budget: Budget | None = None):
        if not isinstance(settings.bits, int) or settings.bits < BITS_MIN:
            raise CertificateFailure(INSUFFICIENT_PRECISION, f"P = {settings.bits!r} < {BITS_MIN}: точность не позволяет построить оболочки")
        self.a, self.b = Fraction(a), Fraction(b)
        self.n_x, self.n_y, self.N = int(n_x), int(n_y), int(N)
        self.settings = settings
        self.budget = budget or Budget(settings)
        P = settings.bits
        self.ctx = Ctx(D, q, P, pi_enclosure(P + 40), P + 40, self.budget, settings.max_refinement_iterations)
        self.rows: list = []
        self.row_data: list = []  # the exact Vint, Delta of each row (for E-4)
        self.centres: list = []  # (Gint, eps) of the given set of row s at index s - 1, then the next one
        self.start = None
        self._G = self._eps = None

    def build_start(self, override=None) -> dict:
        t0 = time.perf_counter()
        ctx = self.ctx
        Tint, rad, ks = start_centre(ctx, self.n_x, self.N)
        if override is not None:  # tests only: a start enclosure supplied from outside (it must still pass the check)
            Tint, rad = override
        eps0 = up(rad * sqrt_up((self.n_x - 1) * self.N) + sqrt_up((self.n_x - 1) * self.N) * Fraction(1, 1 << (ctx.P + 1)))
        check = check_start_enclosure(ctx, self.n_x, self.N, Tint, rad, ks, eps0)
        TtT = Tint.T.dot(Tint)
        TtTf = [[Fraction(int(TtT[i, j]), 1 << (2 * ctx.P)) for j in range(self.N)] for i in range(self.N)]
        try:
            G, eps1, _ = next_basis(ctx, Tint, TtTf, eps0, self.a / self.n_x)
        except ArithmeticError as exc:
            raise CertificateFailure(INVALID_START_ENCLOSURE, f"центр старта не положительно определён: {exc}") from None
        self._G, self._eps = G, eps1
        self.centres.append((G, eps1))
        self.start = {"eps0_log2": lg2(eps0), "eps0": sci(eps0), "eps1_log2": lg2(eps1), "check": check,
                      "seconds": round(time.perf_counter() - t0, 3)}
        return self.start

    def certify(self, s: int) -> dict:
        """Row s (rows 1..s-1 must be certified): E-1, E-2; on success the centre of row s + 1."""
        if self.start is None:
            self.build_start()
        if len(self.rows) != s - 1 or (self.rows and self.rows[-1]["verdict"] != CERTIFIED):
            raise CertificateFailure(INVALID_BINDING, f"строка {s} без сертифицированных строк 1…{s - 1} той же цепочки")
        t0 = time.perf_counter()
        l_g, n_g, l_s, n_s, direction = _directions(s, self.a, self.b, self.n_x, self.n_y)
        G, eps = self._G, self._eps
        hs = halfstep(self.ctx, G, eps, l_g, n_g, l_s, n_s)
        row = {"s": s, "direction": direction, "P_bits": self.ctx.P, "eps_given": sci(eps), "eps_given_log2": lg2(eps),
               "lam_low": sci(hs["lam_low"], False) if hs.get("lam_low") is not None else None,
               "lam_low_log2": lg2(hs["lam_low"]) if hs.get("lam_low") else None,
               "dK": sci(hs["dK"]) if hs.get("dK") is not None else None, "dK_log2": lg2(hs["dK"]) if hs.get("dK") else None,
               "E1": hs["E1"], "E2": hs["E2"], "refinement_iterations": hs.get("iters"), "refinement_settled": hs.get("refinement_settled")}
        if "Delta" in hs:
            row.update(Delta=sci(hs["Delta"]), Delta_log2=lg2(hs["Delta"]), sigma_N_low=sci(hs["sigma_N_low"], False),
                       sigma_N_low_log2=lg2(hs["sigma_N_low"]), sigma_1_float=hs["sigma_1"],
                       margin_log10=(lg2(hs["sigma_N_low"]) - lg2(hs["Delta"])) * math.log10(2)
                       if hs["sigma_N_low"] > 0 and hs["Delta"] > 0 else None,
                       centre_full_rank_proved=hs["centre_full_rank_proved"])
        if hs["ok"]:
            row["verdict"] = CERTIFIED
            Gn, epsn, S_norm = next_basis(self.ctx, hs["Vint"], hs["VtV"], hs["Delta"], l_s / n_s)
            self._G, self._eps = Gn, epsn
            self.centres.append((Gn, epsn))
            row.update(eps_next=sci(epsn), eps_next_log2=lg2(epsn), S_norm=float(S_norm))
        else:
            row["verdict"] = E1_NOT_ESTABLISHED if not hs["E1"] else E2_NOT_ESTABLISHED
            row["reason"] = hs.get("reason")
            # precision-limited: the inequality holds for the centre itself; a repeat with a larger P is a new run (D-075.3)
            row["precision_limited_indication"] = bool((hs.get("lam_low") or 0) > 0 if not hs["E1"] else hs.get("centre_full_rank_proved"))
        row["seconds"] = round(time.perf_counter() - t0, 3)
        self.budget.check(f"строка s = {s}")
        row["peak_memory_mb"] = self.budget.peak_mb
        row["memory_measurement"] = self.budget.memory_measurement()
        self.rows.append(row)
        self.row_data.append({"Vint": hs.get("Vint"), "Delta": hs.get("Delta")})
        return row


def certify_exact_sequence(a, b, D, q, n_x, n_y, N, K, settings: CertificateSettings | None = None) -> dict:
    """E-1, E-2 for s = 1..K of the exact sequence alone (stops at the first row that is not CERTIFIED); no production domain check."""
    seq = ExactSequence(a, b, D, q, n_x, n_y, N, settings or CertificateSettings())
    seq.build_start()
    for s in range(1, K + 1):
        if seq.certify(s)["verdict"] != CERTIFIED:
            break
    return {"start": seq.start, "rows": seq.rows, "sequence": seq}


# --- the certificate of one production run (D-075.3) ----------------------------------------------------------------------------------

def array_sha256(X) -> str:
    """SHA-256 of the shape and the bytes of a binary64 array (C order, little-endian)."""
    X = np.ascontiguousarray(np.asarray(X, dtype="<f8"))
    return hashlib.sha256(json.dumps(list(X.shape)).encode() + X.tobytes()).hexdigest()


def run_record(a, b, D, q, n_x, n_y, N, K, bits) -> dict:
    """The input record bound by D-075.3 item 1: a, b, D_solver, q, n_x, n_y, N, K, P (doubles by float.hex)."""
    return {"a": float(a).hex(), "b": float(b).hex(), "D_solver": float(D).hex(), "q": float(q).hex(), "n_x": int(n_x), "n_y": int(n_y),
            "N": int(N), "K": int(K), "P": int(bits)}


def record_sha256(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def domain_refusal(record: dict) -> str | None:
    """Why the run is outside the certified domain of D-075.5, or None."""
    N, n_x, n_y, K = record["N"], record["n_x"], record["n_y"], record["K"]
    if N not in N_VALUES:
        return f"N = {N} вне 2…6 (D-075.5)"
    low = 7 if N <= 3 else 2 * N + 1
    for name, n in (("n_x", n_x), ("n_y", n_y)):
        if not low <= n <= GRID_MAX:
            return f"{name} = {n} вне {low}…{GRID_MAX} (D-075.5)"
    if not 1 <= K <= K_MAX:
        return f"K = {K} вне 1…{K_MAX} (D-075.5)"
    a, b = float.fromhex(record["a"]), float.fromhex(record["b"])
    if not (a > 0 and b > 0 and 0.2 <= b / a <= 5):
        return "b/a вне 0,2…5 (D-075.5)"
    if not float.fromhex(record["D_solver"]) > 0 or not math.isfinite(float.fromhex(record["q"])) or float.fromhex(record["q"]) == 0:
        return "D ≤ 0 или q = 0 (D-075.5)"
    return None


class SequenceCertificate:
    """The certificate of ONE run: bound to its input record and to its own binary64 arrays (D-075.3). Never transferred between runs.

    ``qr(V, h) -> (G, R)`` and ``start(n_x, N)`` are the unchanged production functions, used only to check the chain bit for bit.
    """

    def __init__(self, record: dict, settings: CertificateSettings, qr, start):
        self.record = dict(record)
        self.settings = settings
        self.run_sha256 = record_sha256(self.record)
        self.qr, self.start_set = qr, start
        self.budget = Budget(settings)
        self.binding: list = []
        self.e3: dict = {}
        self.e4: dict = {}
        self.failure = None
        reason = domain_refusal(self.record)
        if reason is not None:
            raise CertificateFailure(INVALID_BINDING, f"запуск вне области сертификата: {reason}")
        if record["P"] != settings.bits:
            raise CertificateFailure(INVALID_BINDING, "P записи не равно P настроек")
        r = self.record
        self.seq = ExactSequence(float.fromhex(r["a"]), float.fromhex(r["b"]), float.fromhex(r["D_solver"]), float.fromhex(r["q"]),
                                 r["n_x"], r["n_y"], r["N"], settings, self.budget)

    # -- binding (D-075.3 item 1) --
    def _bind(self, actual: dict, steps, s: int) -> None:
        """The input record, the index s and the direction, the hashes of G_hat_s and V_hat_s, the chain G_hat_s = QR(V_hat_{s-1})."""
        if record_sha256(actual) != self.run_sha256:
            changed = sorted(k for k in set(actual) | set(self.record) if actual.get(k) != self.record.get(k))
            raise CertificateFailure(INVALID_BINDING, f"запись входа не совпадает с записью сертификата ({', '.join(changed)})")
        if len(steps) < s:
            raise CertificateFailure(INVALID_BINDING, f"нет полушага s = {s} этого запуска")
        r = self.record
        for t in range(1, s + 1):
            step = steps[t - 1]
            l_g, n_g, l_s, n_s, direction = _directions(t, float.fromhex(r["a"]), float.fromhex(r["b"]), r["n_x"], r["n_y"])
            if step.s != t or step.direction != direction:
                raise CertificateFailure(INVALID_BINDING, f"полушаг {t}: индекс {step.s} или направление {step.direction} не равны "
                                         f"{t}, {direction} (нечётный — Y, чётный — X)")
            if not step.done or step.G is None or step.V is None:
                raise CertificateFailure(INVALID_BINDING, f"полушаг {t} не завершён")
            mg, ms = n_g - 1, n_s - 1
            if step.G.shape != (mg, r["N"]) or step.V.shape != (ms, r["N"]):
                raise CertificateFailure(INVALID_BINDING, f"полушаг {t}: формы {step.G.shape}, {step.V.shape} не ({mg}, {r['N']}), ({ms}, {r['N']})")
            expected = (self.qr(self.start_set(r["n_x"], r["N"]), l_g / n_g)[0] if t == 1 else self.qr(steps[t - 2].V, l_g / n_g)[0])
            if not np.array_equal(expected, step.G):
                raise CertificateFailure(INVALID_BINDING, f"цепочка: Ĝ_{t} не равен побитово QR " + ("старта" if t == 1 else f"V̂_{t - 1}") +
                                         " этого запуска")
            g, v = array_sha256(step.G), array_sha256(step.V)
            if t <= len(self.binding):
                if self.binding[t - 1]["G_sha256"] != g or self.binding[t - 1]["V_sha256"] != v:
                    raise CertificateFailure(INVALID_BINDING, f"полушаг {t}: массивы изменились после привязки")
            else:
                if t in self.e3 and self.e3[t]["G_hat_sha256"] != g:
                    raise CertificateFailure(INVALID_BINDING, f"Ĝ_{t} не тот, на котором проверено E-3")
                self.binding.append({"s": t, "direction": direction, "G_sha256": g, "V_sha256": v,
                                     "chain": "Ĝ_1 = QR(T̂_N)" if t == 1 else f"Ĝ_{t} = QR(V̂_{t - 1}) побитово"})

    def _certify_through(self, s: int) -> dict | None:
        """E-1, E-2 for s' = 1..s (one chain); the first row that is not CERTIFIED, or None."""
        if self.seq.start is None:
            self.seq.build_start()
        while len(self.seq.rows) < s:
            row = self.seq.certify(len(self.seq.rows) + 1)
            if row["verdict"] != CERTIFIED:
                return row
        for row in self.seq.rows[:s]:
            if row["verdict"] != CERTIFIED:
                return row
        return None

    def _observe_e4(self, steps, s: int) -> None:
        for t in range(1, s + 1):
            if t in self.e4 or t > len(self.seq.rows) or self.seq.rows[t - 1]["verdict"] != CERTIFIED:
                continue
            Gint, eps = self.seq.centres[t - 1]
            hs = self.seq.row_data[t - 1]
            e4 = e4_field_bound(self.seq.ctx, Gint, eps, hs["Vint"], hs["Delta"], steps[t - 1].G, steps[t - 1].V)
            self.e4[t] = {"field_error_upper": sci(e4["field_error_upper"]), "field_error_upper_log2": lg2(e4["field_error_upper"]),
                          "field_error_upper_rel": sci(e4["field_error_upper_rel"]) if e4["field_error_upper_rel"] is not None else None,
                          "field_error_upper_rel_float": _strict_float_upper(e4["field_error_upper_rel"])
                          if e4["field_error_upper_rel"] is not None else None, "role": "НАБЛЮДЕНИЕ (D-075.4), без порога"}

    def gate_before_qr(self, s: int, steps, actual: dict) -> dict:
        """D-075.3 items 1, 2 before the QR of V_hat_s that opens s + 1: binding, then E-1 and E-2 for s' = 1..s. Returns
        {"passed": bool, "row": the first failed row or None}; CertificateFailure for an execution failure."""
        self._bind(actual, steps, s)
        failed = self._certify_through(s)
        self._observe_e4(steps, s)
        self.budget.check(f"шлюз s = {s}")
        return {"passed": failed is None, "row": failed}

    def e3_after_qr(self, s_next: int, G_hat) -> dict:
        """After the QR, before any use of G_hat_{s+1}: E-3 on the actual array with Gc_{s+1}, eps_{s+1} of the same chain (strict)."""
        if len(self.seq.centres) < s_next or len(self.seq.rows) < s_next - 1 or self.seq.rows[s_next - 2]["verdict"] != CERTIFIED:
            raise CertificateFailure(INVALID_BINDING, f"E-3 для s = {s_next} без сертифицированной строки {s_next - 1}")
        t0 = time.perf_counter()
        Gint, eps = self.seq.centres[s_next - 1]
        r = self.record
        mg = (r["n_x"] if s_next % 2 else r["n_y"]) - 1
        if np.asarray(G_hat).shape != (mg, r["N"]):
            raise CertificateFailure(INVALID_BINDING, f"E-3: форма Ĝ_{s_next} {np.asarray(G_hat).shape} не ({mg}, {r['N']})")
        e3 = e3_transversality(self.seq.ctx, Gint, eps, G_hat)
        rec = {"s": s_next, "E3": e3["E3"], "sin_theta_upper": sci(e3["sin_theta_upper"]) if e3["sin_theta_upper"] is not None else None,
               "sin_theta_upper_float": _strict_float_upper(e3["sin_theta_upper"]) if e3["sin_theta_upper"] is not None else None,
               "residual_upper": sci(e3["residual_upper"]), "sigma_N_Gc_low": sci(e3["sigma_N_Gc_low"], False), "eps": sci(eps),
               "G_hat_sha256": array_sha256(G_hat), "seconds": round(time.perf_counter() - t0, 3),
               "inequality": "σ_N(Gc) − ε > 0 и (‖Gc − ĜM‖_F + ε)/(σ_N(Gc) − ε) < 1, точно; только евклидова трансверсальность"}
        self.e3[s_next] = rec
        self.budget.check(f"E-3 s = {s_next}")
        return rec

    def certify_terminal(self, K: int, steps, actual: dict) -> dict:
        """The terminal half-step K: binding of all K half-steps and E-1, E-2 for s' = 1..K."""
        return self.gate_before_qr(K, steps, actual)

    def summary(self) -> dict:
        rows = self.seq.rows
        certified = sum(1 for r in rows if r["verdict"] == CERTIFIED)
        return {
            "version": VERSION, "decision": DECISION, "run_record": self.record, "run_sha256": self.run_sha256,
            "settings": asdict(self.settings), "start": self.seq.start, "rows": rows, "certified_rows": certified,
            "binding": self.binding, "e3": [self.e3[k] for k in sorted(self.e3)], "e4": {str(k): v for k, v in sorted(self.e4.items())},
            "seconds_total": round(self.budget.elapsed(), 3), "peak_memory_mb": self.budget.peak_mb,
            "memory_measurement": self.budget.memory_measurement(),
            "memory_limit_verified": self.budget.memory_measurement() == MEMORY_MEASURED,
            **({"memory_note": MEMORY_NOTES[self.budget.memory_measurement()]}
               if self.budget.memory_measurement() != MEMORY_MEASURED else {}),
            "failure": self.failure,
            "statement": "E-1, E-2 — сертификат rank w_h⁽ˢ⁾ = N точной дискретной последовательности O4-h этого запуска (D-075.1, уровень Б); "
                         "не ранг сохранённых binary64-множителей, не точность траектории, не сходимость. Отказ не доказывает потерю ранга.",
        }
