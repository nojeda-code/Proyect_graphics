import numpy as np
from scipy.special import gamma

# =========================================================================
# Main function: Mittag-Leffler with 1, 2 or 3 parameters (OPC method)
# =========================================================================

def ml(z, alpha, beta=1.0, gama=1.0):
    """
    Evaluation of the Mittag-Leffler function using the
    Optimal Parabolic Contour (OPC) algorithm (Garrappa, 2015).

    Computes E_{alpha,beta}^gama(z) with relative accuracy ~1e-15.
    """

    z = np.atleast_1d(z).astype(complex)

    # Check parameters
    if np.real(alpha) <= 0 or np.real(gama) <= 0:
        raise ValueError("Parameters alpha and gama must be real and positive.")
    if not np.isreal(beta):
        raise ValueError("Parameter beta must be real.")

    # Three-parameter case constraints
    if abs(gama - 1.0) > np.finfo(float).eps:
        if alpha >= 1:
            raise ValueError("For 3-parameter ML: 0 < alpha < 1 required.")
        if np.min(np.abs(np.angle(z[np.abs(z) > 1e-15]))) <= alpha*np.pi:
            raise ValueError("|Arg(z)| must be > alpha*pi for 3-parameter ML.")

    log_eps = np.log(1e-15)
    E = np.zeros_like(z, dtype=complex)

    for k, zk in enumerate(z):
        if abs(zk) < 1e-15:
            E[k] = 1.0 / gamma(beta)
        else:
            E[k] = LTInversion(1.0, zk, alpha, beta, gama, log_eps)

    return E if E.size > 1 else E[0]


# =========================================================================
# Laplace Transform Inversion
# =========================================================================

def LTInversion(t, lam, alpha, beta, gama, log_eps):

    theta = np.angle(lam)

    kmin = int(np.ceil(-alpha/2 - theta/(2*np.pi)))
    kmax = int(np.floor(alpha/2 - theta/(2*np.pi)))
    kv = np.arange(kmin, kmax + 1)

    s_star = abs(lam)**(1/alpha) * np.exp(1j*(theta + 2*np.pi*kv)/alpha)
    phi = (np.real(s_star) + np.abs(s_star)) / 2

    idx = phi > 1e-15
    s_star = np.concatenate(([0], s_star[idx]))
    phi = np.concatenate(([0], phi[idx], [np.inf]))

    J = len(s_star) - 1

    p = np.concatenate(([max(0, -2*(alpha*gama - beta + 1))],
                        np.ones(J)*gama))
    q = np.concatenate((np.ones(J)*gama, [np.inf]))

    eps = np.finfo(float).eps
    admissible = np.where(
        (phi[:-1] < (log_eps - np.log(eps))/t) &
        (phi[:-1] < phi[1:])
    )[0]

    mu_v = np.full(len(phi), np.inf)
    h_v  = np.full(len(phi), np.inf)
    N_v  = np.full(len(phi), np.inf)

    find_region = False
    while not find_region:
        for j in admissible:
            if j < J:
                mu, h, N = OptimalParam_RB(
                    t, phi[j], phi[j+1], p[j], q[j], log_eps
                )
            else:
                mu, h, N = OptimalParam_RU(
                    t, phi[j], p[j], log_eps
                )
            mu_v[j], h_v[j], N_v[j] = mu, h, N

        if np.min(N_v) > 200:
            log_eps += np.log(10)
        else:
            find_region = True

    iN = np.argmin(N_v)
    N = int(N_v[iN])
    mu = mu_v[iN]
    h = h_v[iN]

    # Numerical inversion
    k = np.arange(-N, N+1)
    u = h * k
    zc = mu * (1 + 1j*u)**2
    zd = -2*mu*u + 2j*mu

    F = zc**(alpha*gama - beta) / (zc**alpha - lam)**gama * zd
    Integral = h * np.sum(np.exp(zc*t) * F) / (2j*np.pi)

    # Residues
    ss = s_star[iN+1:]
    Residues = np.sum((1/alpha) * ss**(1-beta) * np.exp(ss*t))

    E = Integral + Residues
    return np.real(E) if np.isreal(lam) else E


# =========================================================================
# Optimal parameters: right-bounded region
# =========================================================================

def OptimalParam_RB(t, phi_j, phi_j1, pj, qj, log_eps):

    log_eps_m = np.log(np.finfo(float).eps)
    fac = 1.01
    f_max = np.exp(log_eps - log_eps_m)

    sq_j = np.sqrt(phi_j)
    threshold = 2*np.sqrt((log_eps - log_eps_m)/t)
    sq_j1 = min(np.sqrt(phi_j1), threshold - sq_j)

    adm = False

    if pj < 1e-14 and qj < 1e-14:
        sqb_j, sqb_j1 = sq_j, sq_j1
        adm = True

    elif pj < 1e-14:
        f_min = fac if sq_j == 0 else fac*(sq_j/(sq_j1-sq_j))**qj
        if f_min < f_max:
            f_bar = f_min + f_min/f_max*(f_max-f_min)
            fq = f_bar**(-1/qj)
            sqb_j = sq_j
            sqb_j1 = (2*sq_j1 - fq*sq_j)/(2+fq)
            adm = True

    elif qj < 1e-14:
        f_min = fac*(sq_j1/(sq_j1-sq_j))**pj
        if f_min < f_max:
            f_bar = f_min + f_min/f_max*(f_max-f_min)
            fp = f_bar**(-1/pj)
            sqb_j = (2*sq_j + fp*sq_j1)/(2-fp)
            sqb_j1 = sq_j1
            adm = True

    else:
        f_min = fac*(sq_j+sq_j1)/(sq_j1-sq_j)**max(pj,qj)
        if f_min < f_max:
            f_min = max(f_min, 1.5)
            f_bar = f_min + f_min/f_max*(f_max-f_min)
            fp = f_bar**(-1/pj)
            fq = f_bar**(-1/qj)
            w = -phi_j1*t/log_eps
            den = 2+w - (1+w)*fp + fq
            sqb_j = ((2+w+fq)*sq_j + fp*sq_j1)/den
            sqb_j1 = (-(1+w)*fq*sq_j + (2+w-(1+w)*fp)*sq_j1)/den
            adm = True

    if not adm:
        return 0, 0, np.inf

    log_eps -= np.log(f_bar)
    w = -sqb_j1**2 * t / log_eps

    mu = (((1+w)*sqb_j + sqb_j1)/(2+w))**2
    h = -2*np.pi/log_eps*(sqb_j1-sqb_j)/((1+w)*sqb_j + sqb_j1)
    N = int(np.ceil(np.sqrt(1-log_eps/(t*mu))/h))

    return mu, h, N


# =========================================================================
# Optimal parameters: right-unbounded region
# =========================================================================

def OptimalParam_RU(t, phi_j, pj, log_eps):

    sq_j = np.sqrt(phi_j)
    phibar = phi_j*1.01 if phi_j > 0 else 0.01
    sqb = np.sqrt(phibar)

    f_min, f_max, f_tar = 1, 10, 5
    stop = False

    while not stop:
        phi_t = phibar * t
        log_eps_phi = log_eps / phi_t
        N = int(np.ceil(phi_t/np.pi * (1 - 1.5*log_eps_phi + np.sqrt(1-2*log_eps_phi))))
        A = np.pi*N / phi_t
        sq_mu = sqb * abs(4-A)/abs(7-np.sqrt(1+12*A))
        fbar = ((sqb - sq_j)/sq_mu)**(-pj) if pj != 0 else 1
        stop = (pj < 1e-14) or (f_min < fbar < f_max)
        if not stop:
            sqb = f_tar**(-1/pj)*sq_mu + sq_j
            phibar = sqb**2

    mu = sq_mu**2
    h = (-3*A - 2 + 2*np.sqrt(1+12*A))/(4-A)/N

    return mu, h, N
