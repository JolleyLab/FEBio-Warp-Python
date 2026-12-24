"""NumPy transcriptions of FEBio closed forms. Test-only code.

Each function returns (Cauchy stress 3x3, spatial tangent 6x6 in tens4ds order)
for one deformation gradient, written independently of the Warp models from the
FEBio source named in its docstring. FEBio's fourth-order products are

    dyad1s(a)_ijkl = a_ij a_kl
    dyad4s(a)_ijkl = (a_ik a_jl + a_il a_jk) / 2

(https://github.com/febiosoftware/FEBio/blob/develop/FECore/tens4d.h)
"""

import numpy as np

VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))
_I = np.eye(3)


def _voigt(c4):
    return np.array([[c4[i, j, k, l] for (k, l) in VOIGT] for (i, j) in VOIGT])


def _dyad1s(a):
    return np.einsum("ij,kl->ijkl", a, a)


def _dyad4s(a):
    return 0.5 * (np.einsum("ik,jl->ijkl", a, a) + np.einsum("il,jk->ijkl", a, a))


def _lame(E, v):
    return v * E / ((1 + v) * (1 - 2 * v)), 0.5 * E / (1 + v)


def lee_sacks_isotropic(F, c0, c1, c2, k):
    """FEIsotropicLeeSacks::Stress and ::Tangent with tangent_scale = 1."""
    b = F @ F.T
    J = np.linalg.det(F)
    s = np.trace(b) - 3.0
    eQ = np.exp(c2 * s * s)
    lnJ = np.log(J)
    p = k * lnJ / J
    pJ = k * (1.0 - lnJ) / J**2
    sigma = p * _I + (c0 / J) * (b - _I) + (2.0 * c1 * c2 * s * eQ / J) * b
    cw = 4.0 * c1 * c2 * eQ * (1.0 + 2.0 * c2 * s * s) / J
    c4 = cw * _dyad1s(b) + (p + J * pJ) * _dyad1s(_I) + (2.0 * c0 / J - 2.0 * p) * _dyad4s(_I)
    return sigma, _voigt(c4)


def neo_hookean(F, E, v):
    """FENeoHookean::Stress and ::Tangent."""
    lam, mu = _lame(E, v)
    b = F @ F.T
    J = np.linalg.det(F)
    lnJ = np.log(J)
    sigma = (mu / J) * (b - _I) + (lam * lnJ / J) * _I
    c4 = (lam / J) * _dyad1s(_I) + 2.0 * ((mu - lam * lnJ) / J) * _dyad4s(_I)
    return sigma, _voigt(c4)


def isotropic_elastic(F, E, v):
    """FEIsotropicElastic::Stress and ::Tangent."""
    lam, mu = _lame(E, v)
    b = F @ F.T
    J = np.linalg.det(F)
    trE = 0.5 * (np.trace(b) - 3.0)
    sigma = (b * (lam * trE - mu) + mu * (b @ b)) / J
    c4 = (lam / J) * _dyad1s(b) + (2.0 * mu / J) * _dyad4s(b)
    return sigma, _voigt(c4)


def hgo_unconstrained(F, Q, c, k1, k2, kappa, gamma, k):
    """FEHolzapfelUnconstrained::Stress and ::Tangent. Q holds the material axes;
    its first two columns span the fiber plane."""
    b = F @ F.T
    C = F.T @ F
    J = np.linalg.det(F)
    I1 = np.trace(C)
    angle = gamma * np.pi / 180.0
    n1, n2 = Q[:, 0], Q[:, 1]
    s = c * (b - _I) + _I * ((J * J - 1.0) * (k * 0.5))
    c4 = _dyad4s(_I) * (2.0 * c - (J * J - 1.0) * k) + _dyad1s(_I) * (J * J * k)
    for sign in (1.0, -1.0):
        ar = n1 * np.cos(angle) + sign * n2 * np.sin(angle)
        a = F @ ar
        E = kappa * (I1 - 3.0) + (1.0 - 3.0 * kappa) * (ar @ C @ ar - 1.0)
        if E >= 0:
            h = kappa * b + (1.0 - 3.0 * kappa) * np.outer(a, a)
            s = s + h * (2.0 * k1 * E * np.exp(k2 * E * E))
            c4 = c4 + _dyad1s(h) * (4.0 * k1 * (1.0 + 2.0 * k2 * E * E) * np.exp(k2 * E * E))
    return s / J, _voigt(c4 / J)


def _dyad1s_pair(a, b):
    """FEBio's dyad1s(a, b) = a (x) b + b (x) a."""
    return np.einsum("ij,kl->ijkl", a, b) + np.einsum("ij,kl->ijkl", b, a)


def _dyad4s_pair(a, b):
    """FEBio's dyad4s(a, b) (FECore/tens4ds.hpp)."""
    return 0.5 * (
        np.einsum("ik,jl->ijkl", a, b)
        + np.einsum("il,jk->ijkl", a, b)
        + np.einsum("ik,jl->ijkl", b, a)
        + np.einsum("il,jk->ijkl", b, a)
    )


def _dev(a):
    return a - np.trace(a) / 3.0 * _I


def _dev_tangent(c4, s):
    """The projection that ends FEBio's DevTangent functions:
    c += -1/3 (ddots(c, IxI) - IxI c.tr() / 3) + 2/3 ((I4 - IxI / 3) s.tr() - dyad1s(s.dev(), I)),
    with ddots(a, b)_ijkl = a_ijmn b_mnkl + b_ijmn a_mnkl and c.tr() = I : c : I."""
    IxI = _dyad1s(_I)
    ddots = np.einsum("ijmn,mnkl->ijkl", c4, IxI) + np.einsum("ijmn,mnkl->ijkl", IxI, c4)
    trc = np.einsum("iikk->", c4)
    return (
        c4
        - (ddots - IxI * (trc / 3.0)) / 3.0
        + 2.0 / 3.0 * ((_dyad4s(_I) - IxI / 3.0) * np.trace(s) - _dyad1s_pair(_dev(s), _I))
    )


def _ogden(b, J, cp, c, m):
    """The stress and tangent FEOgdenUnconstrained builds from b; with cp = 0
    and the deviatoric b it is what FEOgdenMaterial builds before its
    projection. Eigenvalues are corrected as in FEBio's EigenValues."""
    lam2, ev = np.linalg.eigh(b)
    eps = 1e-12
    d01, d12, d02 = abs(lam2[0] - lam2[1]), abs(lam2[1] - lam2[2]), abs(lam2[0] - lam2[2])
    if d01 < eps:
        lam2[1] = lam2[0]
    if d02 < eps:
        lam2[2] = lam2[0]
    if d12 < eps:
        lam2[2] = lam2[1]
    lam = np.sqrt(lam2)
    N = [np.outer(ev[:, i], ev[:, i]) for i in range(3)]
    lamp = lam[:, None] ** m[None, :]
    T = cp * (J - 1.0) + (c / m * (lamp - 1.0)).sum(axis=1) / J
    s = sum(N[i] * T[i] for i in range(3))
    c4 = np.zeros((3, 3, 3, 3))
    for j in range(3):
        Djj = cp + (c / m * ((m - 2.0) * lamp[j] + 2.0)).sum() / J
        c4 += _dyad1s(N[j]) * Djj
        for i in range(j + 1, 3):
            Dij = cp * (2.0 * J - 1.0)
            if lam2[j] != lam2[i]:
                Eij = 2.0 * (lam2[j] * T[i] - lam2[i] * T[j]) / (lam2[i] - lam2[j])
            else:
                Eij = 2.0 * cp * (1.0 - J) + (c / m * ((m - 2.0) * lamp[j] + 2.0)).sum() / J
            c4 += _dyad1s_pair(N[i], N[j]) * Dij + _dyad4s_pair(N[i], N[j]) * Eij
    return s, c4


def _ogden_terms(params):
    c = np.array([params[f"c{j}"] for j in range(1, 7)], dtype=float)
    m = np.array([params[f"m{j}"] for j in range(1, 7)], dtype=float)
    return c, m


def ogden_unconstrained(F, cp, **terms):
    """FEOgdenUnconstrained::Stress and ::Tangent."""
    s, c4 = _ogden(F @ F.T, np.linalg.det(F), cp, *_ogden_terms(terms))
    return s, _voigt(c4)


def ogden_uncoupled(F, k, **terms):
    """FEOgdenMaterial::DevStress and ::DevTangent (the deviatoric part; k is not used)."""
    J = np.linalg.det(F)
    s, c4 = _ogden(J ** (-2.0 / 3.0) * (F @ F.T), J, 0.0, *_ogden_terms(terms))
    return _dev(s), _voigt(_dev_tangent(c4, s))


def _fung_moduli(E1, E2, E3, G12, G23, G31, v12, v23, v31):
    """mu and lam of FEFungOrthotropic::Validate (FEFungOrthoCompressible has the same lines)."""
    mu = np.array([G12 + G31 - G23, G12 - G31 + G23, -G12 + G31 + G23])
    lam = np.array(
        [
            [1.0 / E1, -v12 / E1, -v31 / E3],
            [-v12 / E1, 1.0 / E2, -v23 / E2],
            [-v31 / E3, -v23 / E2, 1.0 / E3],
        ]
    )
    lam = np.linalg.inv(lam)
    lam[np.diag_indices(3)] -= 2.0 * mu
    return mu, lam


def _fung(F, J, Q, mu, lam, c):
    """The stress and tangent both Fung forms build from F (the deviatoric F
    for the uncoupled form), before the volumetric terms or the projection."""
    b = F @ F.T
    C = F.T @ F
    C2 = C @ C
    K = np.array([Q[:, i] @ C @ Q[:, i] for i in range(3)])
    L = np.array([Q[:, i] @ C2 @ Q[:, i] for i in range(3)])
    A = []
    for i in range(3):
        a = F @ Q[:, i] / np.sqrt(K[i])
        A.append(np.outer(a, a))
    eQ = sum(2.0 * mu[i] * (L[i] - 2.0 * K[i] + 1.0) for i in range(3))
    eQ += sum(lam[i, j] * (K[i] - 1.0) * (K[j] - 1.0) for i in range(3) for j in range(3))
    eQ = np.exp(eQ / (4.0 * c))
    bmi = b - _I
    s = np.zeros((3, 3))
    c4 = np.zeros((3, 3, 3, 3))
    for i in range(3):
        M = A[i] @ bmi
        s += 0.5 * (M + M.T) * (2.0 * mu[i] * K[i])
        c4 += mu[i] * K[i] * _dyad4s_pair(A[i], b)
        for j in range(3):
            s += lam[i, j] * ((K[i] - 1.0) * K[j] * A[j] + (K[j] - 1.0) * K[i] * A[i]) / 2.0
            c4 += lam[i, j] * K[i] * K[j] * _dyad1s_pair(A[i], A[j]) / 2.0
    s *= eQ / (2.0 * J)
    c4 = (eQ / J) * c4 + (2.0 * J / c / eQ) * _dyad1s(s)
    return s, c4


def fung_ortho_compressible(F, Q, E1, E2, E3, G12, G23, G31, v12, v23, v31, c, k):
    """FEFungOrthoCompressible::Stress and ::Tangent. Q holds the material axes in its columns."""
    mu, lam = _fung_moduli(E1, E2, E3, G12, G23, G31, v12, v23, v31)
    J = np.linalg.det(F)
    s, c4 = _fung(F, J, Q, mu, lam, c)
    s = s + _I * (k * np.log(J) / J)
    c4 = c4 + (_dyad1s(_I) - _dyad4s(_I) * (2.0 * np.log(J))) * (k / J)
    return s, _voigt(c4)


def fung_orthotropic(F, Q, E1, E2, E3, G12, G23, G31, v12, v23, v31, c, k):
    """FEFungOrthotropic::DevStress and ::DevTangent (the deviatoric part; k is not used)."""
    mu, lam = _fung_moduli(E1, E2, E3, G12, G23, G31, v12, v23, v31)
    J = np.linalg.det(F)
    s, c4 = _fung(J ** (-1.0 / 3.0) * F, J, Q, mu, lam, c)
    return _dev(s), _voigt(_dev_tangent(c4, s))


def _invariant_dev(F, W1, W2, W11):
    """FEMooneyRivlin::DevStress and ::DevTangent for given dW/dI1~ (W1),
    dW/dI2~ (W2) and d2W/dI1~^2 (W11); FEVerondaWestmann and FEArrudaBoyce
    are the same lines with their own three numbers."""
    J = np.linalg.det(F)
    B = J ** (-2.0 / 3.0) * (F @ F.T)
    B2 = B @ B
    I1 = np.trace(B)
    I2 = 0.5 * (I1 * I1 - np.trace(B2))
    devs = _dev(B * (W1 + W2 * I1) - B2 * W2) * (2.0 / J)
    WC = W1 * I1 + 2.0 * W2 * I2
    CWWC = W11 * I1 * I1 + 2.0 * I2 * W2
    WCCxC = B * (I1 * (W11 + W2)) - B2 * W2
    IxI = _dyad1s(_I)
    cw = (
        _dyad1s(B) * ((W11 + W2) * 4.0 / J)
        - _dyad4s(B) * (W2 * 4.0 / J)
        - _dyad1s_pair(WCCxC, _I) * (4.0 / 3.0 / J)
        + IxI * (4.0 / 9.0 / J * CWWC)
    )
    c4 = _dyad1s_pair(devs, _I) * (-2.0 / 3.0) + (_dyad4s(_I) - IxI / 3.0) * (4.0 / 3.0 / J * WC) + cw
    return devs, _voigt(c4)


def _dev_i1(F):
    return np.linalg.det(F) ** (-2.0 / 3.0) * np.trace(F @ F.T)


def mooney_rivlin(F, c1, c2, k):
    """FEMooneyRivlin::DevStress and ::DevTangent (the deviatoric part; k is not used)."""
    return _invariant_dev(F, c1, c2, 0.0)


def coupled_mooney_rivlin(F, c1, c2, k):
    """FECoupledMooneyRivlin::Stress and ::Tangent."""
    J = np.linalg.det(F)
    B = F @ F.T
    I1 = np.trace(B)
    s = (B * (c1 + I1 * c2) - B @ B * c2 - _I * (c1 + 2.0 * c2)) * (2.0 / J) + _I * (k * np.log(J) / J)
    c4 = (
        _dyad1s(B) * (4.0 * c2 / J)
        - _dyad4s(B) * (4.0 * c2 / J)
        + _dyad4s(_I) * (4.0 * (c1 + 2.0 * c2) / J)
        + _dyad1s(_I) * (k / J)
        - _dyad4s(_I) * (2.0 * k * np.log(J) / J)
    )
    return s, _voigt(c4)


def veronda_westmann(F, c1, c2, k):
    """FEVerondaWestmann::DevStress and ::DevTangent (the deviatoric part; k is not used)."""
    W1 = c1 * c2 * np.exp(c2 * (_dev_i1(F) - 3.0))
    return _invariant_dev(F, W1, -0.5 * c1 * c2, c2 * W1)


def coupled_veronda_westmann(F, c1, c2, k):
    """FECoupledVerondaWestmann::Stress and ::Tangent."""
    J = np.linalg.det(F)
    B = F @ F.T
    I1 = np.trace(B)
    ex = np.exp(c2 * (I1 - 3.0))
    s = B * (c1 * c2 * (2.0 * ex - I1) / J) + B @ B * (c1 * c2 / J) + _I * (k * np.log(J) / J)
    c4 = (
        _dyad1s(B) * (2.0 * c1 * c2 * (2.0 * c2 * ex - 1.0) / J)
        + _dyad4s(B) * (2.0 * c1 * c2 / J)
        + _dyad1s(_I) * (k / J)
        - _dyad4s(_I) * (2.0 * k * np.log(J) / J)
    )
    return s, _voigt(c4)


def arruda_boyce(F, mu, N, k, febio_4_13=False):
    """FEArrudaBoyce::DevStress and ::DevTangent (the deviatoric part; k is not used).

    FEBio corrected the coefficients in commit 2be6e71. `febio_4_13=True`
    gives those of 4.13.0, i a_i for a_i (docs/design/deviations.md)."""
    a = (0.5, 1.0 / 20.0, 11.0 / 1050.0, 19.0 / 7000.0, 519.0 / 673750.0)
    if febio_4_13:
        a = tuple(i * ai for i, ai in enumerate(a, start=1))
    f = _dev_i1(F) / N
    W1 = mu * (a[0] + (2.0 * a[1] + (3 * a[2] + (4 * a[3] + 5 * a[4] * f) * f) * f) * f)
    W11 = 2.0 * mu * (a[1] + (3 * a[2] + (6 * a[3] + 10 * a[4] * f) * f) * f) / N
    return _invariant_dev(F, W1, 0.0, W11)


def yeoh(F, k, febio_tangent=False, **c):
    """FEYeoh::DevStress and ::DevTangent (the deviatoric part; k is not used).

    The tangent of FEBio 4.13.0 starts from dyad1s(b~) * (2 W11 / J); the
    derivative of the stress has 4 W11 / J there, and so has FEBio develop.
    `febio_tangent=True` gives the line of 4.13.0, and the default the
    derivative, which the model implements (docs/design/deviations.md)."""
    c = [c[f"c{i}"] for i in range(1, 7)]
    J = np.linalg.det(F)
    B = J ** (-2.0 / 3.0) * (F @ F.T)
    x = np.trace(B) - 3.0
    total = sum((i + 1) * c[i] * x**i for i in range(6))
    csum = sum((i + 1) * i * c[i] * x ** (i - 1) for i in range(1, 6))
    sd = B * (total * 2.0 / J)
    c4 = _dyad1s(B) * (csum * (2.0 if febio_tangent else 4.0) / J)
    return _dev(sd), _voigt(_dev_tangent(c4, sd))


def _fiber_exp_pow(F, J, n0, alpha, beta, ksi, mu, lam0, eps):
    """FEFiberExpPow::FiberStress and ::FiberTangent at the deformation F
    (FEFiberExpPowUC has the same lines on the deviatoric F, with lam0 = 1)."""
    C = F.T @ F
    x = n0 @ C @ n0 - lam0 * lam0
    if x < eps:
        return np.zeros((3, 3)), np.zeros((3, 3, 3, 3))
    nt = F @ n0
    N = np.outer(nt, nt)
    B = F @ F.T
    W1l = ksi * x ** (beta - 1.0) * np.exp(alpha * x**beta)
    tmp = alpha * x**beta
    W2l = ksi * x ** (beta - 2.0) * ((tmp + 1.0) * beta - 1.0) * np.exp(tmp)
    M = N @ (B - _I)
    s = N * (2.0 * W1l / J) + 0.5 * (M + M.T) * (mu / J)
    c4 = _dyad1s(N) * (4.0 * W2l / J) + _dyad4s_pair(N, B) * (mu / J)
    return s, c4


def fiber_exp_pow(F, Q, f, alpha, beta, ksi, mu, lam0):
    """FEElasticFiberExpPow: Stress and Tangent, with the fiber n0 = Q f."""
    s, c4 = _fiber_exp_pow(F, np.linalg.det(F), Q @ f, alpha, beta, ksi, mu, lam0, np.finfo(float).eps)
    return s, _voigt(c4)


def fiber_exp_pow_uncoupled(F, Q, f, alpha, beta, ksi, mu, k):
    """FEUncoupledFiberExpPow: DevStress and DevTangent (the deviatoric part; k is not used)."""
    J = np.linalg.det(F)
    s, c4 = _fiber_exp_pow(J ** (-1.0 / 3.0) * F, J, Q @ f, alpha, beta, ksi, mu, 1.0, 0.0)
    return _dev(s), _voigt(_dev_tangent(c4, s))


def _fiber_pow_linear(F, J, n0, E, lam0, beta):
    """FEFiberPowLinear::FiberStress and ::FiberTangent at the deformation F, tension only."""
    I0 = lam0 * lam0
    ksi = E / 4.0 / (beta - 1.0) * I0 ** (-1.5) * (I0 - 1.0) ** (2.0 - beta)
    b = ksi * (I0 - 1.0) ** (beta - 1.0) + E / 2.0 / np.sqrt(I0)
    In = n0 @ F.T @ F @ n0
    if In - 1.0 < 0.0:
        return np.zeros((3, 3)), np.zeros((3, 3, 3, 3))
    nt = F @ n0 / np.sqrt(In)
    N = np.outer(nt, nt)
    sn = 2.0 * In * ksi * (In - 1.0) ** (beta - 1.0) if In < I0 else 2.0 * b * In - E * np.sqrt(In)
    cn = 4.0 * In * In * ksi * (beta - 1.0) * (In - 1.0) ** (beta - 2.0) if In < I0 else E * np.sqrt(In)
    return N * (sn / J), _dyad1s(N) * (cn / J)


def fiber_pow_linear(F, Q, f, E, lam0, beta):
    """FEElasticFiberPowLinear: Stress and Tangent, with the fiber n0 = Q f."""
    s, c4 = _fiber_pow_linear(F, np.linalg.det(F), Q @ f, E, lam0, beta)
    return s, _voigt(c4)


def fiber_pow_linear_uncoupled(F, Q, f, E, lam0, beta, k):
    """FEUncoupledFiberPowLinear: DevStress and DevTangent (the deviatoric part; k is not used)."""
    J = np.linalg.det(F)
    s, c4 = _fiber_pow_linear(J ** (-1.0 / 3.0) * F, J, Q @ f, E, lam0, beta)
    return _dev(s), _voigt(_dev_tangent(c4, s))


def _exp_linear(lam, c3, c4, c5, lam1):
    """Fiber stress magnitude and modulus of FEFiberExpLinearUC and of
    FECoupledTransIsoMooneyRivlin (which writes the modulus as 4 W44 I4^2)."""
    if lam < lam1:
        return c3 * (np.exp(c4 * (lam - 1.0)) - 1.0), c3 * (2.0 + np.exp(c4 * (lam - 1.0)) * (c4 * lam - 2.0))
    c6 = c3 * (np.exp(c4 * (lam1 - 1.0)) - 1.0) - c5 * lam1
    return c5 * lam + c6, -c5 * lam - 2.0 * c6


def coupled_trans_iso_mooney_rivlin(F, f, c1, c2, c3, c4, c5, lam_max, k):
    """FECoupledTransIsoMooneyRivlin::Stress and ::Tangent; the fiber is f as given."""
    s, c = coupled_mooney_rivlin(F, c1, c2, k)
    a = F @ f
    lam = np.linalg.norm(a)
    if lam > 1.0:
        A = np.outer(a, a) / lam**2
        J = np.linalg.det(F)
        # FEBio: Fl, Fll, W44 = (Fll - Fl/l) / (4 l^2), c += AxA * (4 W44 I4^2 / J).
        if lam < lam_max:
            Fl = c3 * (np.exp(c4 * (lam - 1.0)) - 1.0) / lam
            Fll = -c3 * (np.exp(c4 * (lam - 1.0)) - 1.0) / lam**2 + c3 * c4 * np.exp(c4 * (lam - 1.0)) / lam
        else:
            c6 = c3 * (np.exp(c4 * (lam_max - 1.0)) - 1.0) - c5 * lam_max
            Fl = c5 + c6 / lam
            Fll = -c6 / lam**2
        W44 = (Fll - Fl / lam) / (4.0 * lam**2)
        s = s + A * (Fl * lam / J)
        c = c + _voigt(_dyad1s(A) * (4.0 * W44 * lam**4 / J))
    return s, c


def trans_iso_mooney_rivlin(F, Q, f, c1, c2, c3, c4, c5, lam_max, k):
    """FETransIsoMooneyRivlin::DevStress and ::DevTangent, with
    FEFiberExpLinearUC for the fiber n0 = Q f (the deviatoric part; k is not used)."""
    s, c = _invariant_dev(F, c1, c2, 0.0)
    J = np.linalg.det(F)
    a = F @ (Q @ f)
    lam = np.linalg.norm(a)
    lamd = lam * J ** (-1.0 / 3.0)
    if lamd >= 1.0:
        if c3 == 0:
            c3 = c5 / c4 * np.exp(-c4 * (lam_max - 1.0))
        A = np.outer(a, a) / lam**2
        sn, cn = _exp_linear(lamd, c3, c4, c5, lam_max)
        T = A * (sn / J)
        s = s + _dev(T)
        c = c + _voigt(_dev_tangent(_dyad1s(A) * (cn / J), T))
    return s, c


CLOSED_FORMS = {
    "lee_sacks_isotropic": lee_sacks_isotropic,
    "neo_hookean": neo_hookean,
    "isotropic_elastic": isotropic_elastic,
    "ogden_unconstrained": ogden_unconstrained,
    "ogden_uncoupled": ogden_uncoupled,
    "mooney_rivlin": mooney_rivlin,
    "coupled_mooney_rivlin": coupled_mooney_rivlin,
    "veronda_westmann": veronda_westmann,
    "coupled_veronda_westmann": coupled_veronda_westmann,
    "arruda_boyce": arruda_boyce,
    "yeoh": yeoh,
}


# ---------------------------------------------------------------------------
# Discrete springs (FEBioMech/FENonlinearSpring.cpp, FECore/PointCurve.cpp)
# ---------------------------------------------------------------------------


def point_curve_linear(t, points, extend="extrapolate"):
    """PointCurve::value for LINEAR interpolation, CONSTANT or EXTRAPOLATE extension."""
    pts = np.asarray(points, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    last = len(x) - 1
    if t == x[0]:
        return y[0]
    if t == x[last]:
        return y[last]
    if t < x[0] or t > x[last]:  # PointCurve::ExtendValue
        if extend == "constant":
            return y[0] if t < x[0] else y[last]
        a, b = (0, 1) if t < x[0] else (last - 1, last)
        return y[a] + (y[b] - y[a]) * (t - x[a]) / (x[b] - x[a])
    n = int(np.searchsorted(x, t, side="right"))  # binarySearch in PointCurve.cpp
    return y[n - 1] + (y[n] - y[n - 1]) * (t - x[n - 1]) / (x[n] - x[n - 1])


def point_curve_linear_slope(t, points, extend="extrapolate"):
    """Exact slope of the active segment, with the segment to the right at a knot.

    FEBio's PointCurve::derive uses a finite difference of value() for linear
    curves; this is the slope that difference approximates.
    """
    pts = np.asarray(points, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    last = len(x) - 1
    if extend == "constant" and (t < x[0] or t > x[last]):
        return 0.0
    n = int(np.clip(np.searchsorted(x, t, side="right"), 1, last))
    return (y[n] - y[n - 1]) / (x[n] - x[n - 1])


def febio_point_curve_derive(t, points, extend="extrapolate"):
    """PointCurve::derive for a LINEAR curve: differences of value(), as FEBio does."""
    pts = np.asarray(points, dtype=float)
    span = pts[-1, 0] - pts[0, 0]
    dt = span * 1e-9
    value = lambda s: point_curve_linear(s, points, extend)
    if t >= pts[-1, 0]:
        return (value(t - 2 * dt) - 4 * value(t - dt) + 3 * value(t)) / (2 * dt)
    if t < pts[0, 0]:
        return (-value(t + 2 * dt) + 4 * value(t + dt) - 3 * value(t)) / (2 * dt)
    return (value(t + dt) - value(t - dt)) / (2 * dt)


def nonlinear_spring(r0, rt, scale, points, measure="elongation", extend="extrapolate"):
    """Force vector, 3x3 stiffness and deformation measure of FENonlinearSpringMaterial.

    The stiffness uses the exact slope of the point function (see
    point_curve_linear_slope).
    """
    r0 = np.asarray(r0, dtype=float)
    rt = np.asarray(rt, dtype=float)
    L0 = np.linalg.norm(r0)
    Lt = np.linalg.norm(rt)
    DL = Lt - L0
    s, ds = {
        "elongation": (DL, 1.0),
        "strain": (DL / L0, 1.0 / L0),
        "stretch": (Lt / L0, 1.0 / L0),
    }[measure]
    F = scale * point_curve_linear(s, points, extend)
    E = scale * point_curve_linear_slope(s, points, extend) * ds
    if Lt == 0.0:
        F, Lt, e = 0.0, 1.0, np.ones(3)
    else:
        e = rt / Lt
    K = (E - F / Lt) * np.outer(e, e) + (F / Lt) * np.eye(3)
    return F * e, K, s
