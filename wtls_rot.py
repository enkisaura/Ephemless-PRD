"""Single joint estimator for per-column parameters, a common rotation angle and a
common error-free term (e.g. a receiver clock bias), in a partial
errors-in-variables model solved by Weighted Total Least Squares (WTLS).

    y_j = G(a) phi_j + T b + e_j,    G(a) = G M(a),   G noisy,   T error-free.

Replaces the sequence clock_bias_correction -> angle_bias_correction -> final
estimation by one estimator, with one criterion and one covariance matrix.
"""
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError


@dataclass
class RotationWTLSResult:
    """Output of `wtls_rotation`.

    phi          : (k, P') per-column parameters in the rotated design G(a):
                   2 parameters per rotation pair (in pair order), then one per linear
                   column of G (0 where inactive).
    theta        : (k, P) the same parameters expressed on the columns of G,
                   theta_j = M(a) phi_j.
    a            : estimated common rotation angle (rad, in ]-pi, pi]).
    var_a        : variance of a.
    b            : (q,) common parameters of the error-free design T (clock bias).
    cov_b        : (q, q) covariance of b.
    cov          : (n_par, n_par) covariance of all parameters, ordered as
                   psi = [active entries of phi (row-major: column j, then parameter),
                          b, a].
    phi_index    : (k, P') int array, index of phi[j, c] in psi (-1 if inactive).
    b_index      : (q,) indices of b in psi.
    a_index      : index of a in psi.
    G_rotated    : (n, P') observed design expressed with the estimated angle, G M(a_hat).
    E_G          : (n, P) estimated error on G (shared by all columns).
    criterion    : minimum of the WTLS criterion F (a-priori units).
    sigma_2      : a-posteriori variance factor F / dof.
    dof          : degrees of freedom n*k - n_par.
    profile      : (angles, values) of the initial angle search (diagnostic).
    n_iterations, converged, method : iteration diagnostics.
    """
    phi: np.ndarray
    theta: np.ndarray
    a: float
    var_a: float
    b: np.ndarray
    cov_b: np.ndarray
    cov: np.ndarray
    phi_index: np.ndarray
    b_index: np.ndarray
    a_index: int
    G_rotated: np.ndarray
    E_G: np.ndarray
    criterion: float
    sigma_2: float
    dof: int
    profile: Tuple[np.ndarray, np.ndarray]
    n_iterations: int
    converged: bool
    method: str


def wtls_rotation(Y: np.ndarray, Q_y: np.ndarray, G: np.ndarray, Q_g: np.ndarray, T: np.ndarray,
                  rotation_pairs: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]] = (((0, 1), (2, 3)),),
                  a_sign: float = -1.0, active_linear: Optional[np.ndarray] = None,
                  a0: Optional[float] = None, n_grid: int = 72,
                  tol: float = 1e-6, max_iterations: int = 50,
                  variance_factor: str = "posterior", method: str = "auto") -> RotationWTLSResult:
    r"""Joint WTLS estimate of per-column parameters, a common rotation angle and
    common error-free parameters.

    Parameters
    ----------
    Y : (n, k) array
        Observations: n epochs (rows), k columns (e.g. satellites).
    Q_y : array
        Covariance of the errors on Y: (n, k) variances; (k, n, n) covariance of each
        column (columns independent); or (n*k, n*k) covariance of vectorize(Y)
        (columns stacked): Q_y[i + n*j, l + n*m] = Cov(Y[i, j], Y[l, m]).
    G : (n, P) array
        Observed (noisy) design matrix shared by all columns (e.g. g_rover).
    Q_g : array
        Covariance of the errors on G: (n, P) variances, or (n*P, n*P) covariance of
        vec(G): Q_g[i + n*c, l + n*d] = Cov(G[i, c], G[l, d]).
    T : (n, q) array
        Error-free design of the common parameters b (e.g. clock model [1, t, t^2]).
    rotation_pairs : sequence of ((cA0, cA1), (cB0, cB1))
        Column indices of G forming each rotated pair. For each pair, the rotated
        design block is  a_sign * G[:, A] + G[:, B] R(a)^T  and the column has two
        parameters. All pairs share the same angle a. Default: g_rover columns
        (0, 1) and (2, 3), i.e.
            G(a) = [-g0 + cos(a) g2 - sin(a) g3,  -g1 + sin(a) g2 + cos(a) g3].
    a_sign : float
        Sign applied to G[:, A] in every pair (default -1).
    active_linear : (k, L) bool array, optional
        For the L columns of G that are in no pair (they enter linearly with their own
        per-column parameter): active_linear[j, l] is True if column j of Y depends
        on it. Default: all True.
    a0 : float, optional
        Initial angle. If None, a global search over ]-pi, pi] is performed first.
    n_grid : int
        Number of angles of the initial global search.
    tol : float
        Convergence threshold on the largest parameter update, in units of the
        parameter's standard deviation.
    max_iterations : int
        Maximum number of Gauss-Newton iterations.
    variance_factor : {"posterior", "prior"}
        Scale the covariance by the a-posteriori variance factor, or not.
    method : {"auto", "epoch", "dense"}
        "epoch" exploits errors correlated only within a same epoch (row);
        "dense" handles any covariance; "auto" picks "epoch" when possible.

    Returns
    -------
    RotationWTLSResult (see its docstring).

    Mathematical model
    ------------------
    Notation: vec(.) stacks columns, (x) is the Kronecker product, 1_k a vector of k
    ones, R(a) = [[cos a, -sin a], [sin a, cos a]], R'(a) = dR/da = R(a + pi/2).

    1. Rotated design.
       The rotated design is a linear map of the observed one, G(a) = G M(a), with
       M(a) (P x P'):
         - pair p with columns A_p, B_p of G and output block (2 columns):
               M[A_p, block_p] = a_sign * I_2,   M[B_p, block_p] = R(a)^T,
           so that  G(a)[:, block_p] = a_sign G[:, A_p] + G[:, B_p] R(a)^T;
         - every other column l of G is copied: M[l, l'] = 1.
       Equivalently, on the original columns of G, column j has the parameters
           theta_j = M(a) phi_j,
       e.g. for the default pair theta_j = [-u_j ; R(a)^T u_j]: the parameters of
       columns (2, 3) are a rotation of those of columns (0, 1), with the same
       angle for all columns of Y.

    2. Partial errors-in-variables model.
       True quantities satisfy y0_j = G0 M(a) phi_j + T b for every column j. We
       observe Y = Y0 + E_Y and G = G0 + E_G, with e_y = vec(E_Y) ~ (0, Sigma_Y) and
       e_g = vec(E_G) ~ (0, Q_g) independent; T and the angle carry no error. With
       Theta = Phi M(a)^T (k x P, rows theta_j^T) the model condition is
           c = vec(Y - G Theta^T) - (1_k (x) T) b - e_y + (Theta (x) I_n) e_g = 0.  (1)
       E_G is common to all columns (one single estimate of it is made); b and a are
       common parameters; phi_j are column-specific.

    3. Estimator.
       Weighted total least squares:
           min  e_y^T Sigma_Y^{-1} e_y + e_g^T Q_g^{-1} e_g   subject to (1),
       which is the maximum-likelihood estimator for Gaussian errors. For given
       parameters psi = (phi, b, a), (1) is linear in the errors, so the minimum over
       the errors is attained at
           lambda = Q_v^{-1} r,  e_y = Sigma_Y lambda,  e_g = -Q_g (Theta^T (x) I_n) lambda,
           r = vec(Y - G Theta^T) - (1_k (x) T) b,
           Q_v = Sigma_Y + (Theta (x) I_n) Q_g (Theta (x) I_n)^T,               (2)
       and equals F(psi) = r^T Q_v^{-1} r = r^T lambda. The estimator is therefore
           psi_hat = argmin_psi F(psi).                                          (3)
       Q_v is the covariance of the total error v = e_y - (Theta (x) I_n) e_g.

    4. Optimality conditions and Gauss-Newton step.
       Differentiating F (the derivative of Q_v^{-1} contributes through e_g), the
       gradient is  dF/dpsi = -2 A_hat^T lambda,  with the Jacobian
           A_hat = [ (I_k (x) G_hat M(a))[:, active] | 1_k (x) T | vec(G_hat M'(a) Phi^T) ],
       G_hat = G - E_G the predicted true design and M'(a) = dM/da (blocks R'(a)^T).
       The stationarity conditions are
           (G_hat M(a))^T Lambda = 0      (column-specific parameters),
           T^T Lambda 1_k = 0             (common error-free parameters),
           sum_j phi_j^T M'(a)^T G_hat^T lambda_j = 0   (common angle),
       with Lambda = unvec(lambda) (n x k). With N = A_hat^T Q_v^{-1} A_hat, the
       Gauss-Newton step is  delta = N^{-1} A_hat^T lambda, a descent direction of F;
       it is applied with step halving until F decreases. For the parameters that
       enter linearly (phi, b) and a fixed angle, this step reproduces the WTLS
       fixed-point iteration.

    5. Global initialisation (variable projection).
       For a fixed angle the model is linear in (phi, b). On a grid of n_grid angles
       over ]-pi, pi], (phi, b) are solved by generalised least squares (errors on G
       ignored, Q_v = Sigma_Y), giving the profile
           F_0(a) = min_{phi, b} F(phi, b, a) |_{E_G = 0}.
       The Gauss-Newton iteration starts from its minimiser. As the profile depends on
       one scalar only, the search finds the global minimum region without any
       prior knowledge of a, and avoids the local minima of a periodic parameter.

    6. Covariance (first order).
       At the solution, r is affine in delta to first order and Cov(v) = Q_v at the
       true parameters, so  psi_hat - psi0 = N^{-1} A^T Q_v^{-1} v  and
           Cov(psi_hat) = N^{-1}.
       It includes the uncertainty of a and b and their correlations with every phi_j
       (equivalently, Cov(phi, b) = N_ll^{-1} + (d psi_l/da) var(a) (d psi_l/da)^T
       with d psi_l/da = -N_ll^{-1} N_la and var(a) the inverse Schur complement).

    7. Variance factor and model test.
       E[F(psi_hat)] = n*k - n_par to first order, so sigma_2 = F / dof is the
       a-posteriori variance factor. The difference between `criterion` and the
       criterion of the same data fitted without the rotation constraint (4
       parameters per column instead of 2 per pair) follows a chi-square
       distribution with (number of free parameters removed) degrees of freedom
       under the rotation model.

    Identifiability: the angle is defined only if some phi_j are significantly
    non-zero; G M(a), T must be linearly independent. Results are first order: they
    hold when the errors on G are small relative to G.
    """
    if variance_factor not in ("posterior", "prior"):
        raise ValueError("variance_factor must be 'posterior' or 'prior'")
    if method not in ("auto", "epoch", "dense"):
        raise ValueError("method must be 'auto', 'epoch' or 'dense'")

    Y = np.asarray(Y, float)
    G = np.asarray(G, float)
    T = np.asarray(T, float)
    Q_y = np.asarray(Q_y, float)
    Q_g = np.asarray(Q_g, float)
    n, k = Y.shape
    P = G.shape[1]
    if G.shape[0] != n or T.shape[0] != n:
        raise ValueError("Y, G and T must have the same number of rows")
    q = T.shape[1]

    # ---------------------------------------------------------- rotation map M(a)
    pairs = [(tuple(A), tuple(B)) for A, B in rotation_pairs]
    used = [c for A, B in pairs for c in (*A, *B)]
    if len(set(used)) != len(used) or any(c < 0 or c >= P for c in used):
        raise ValueError("rotation_pairs must use distinct, valid column indices of G")
    linear_cols = [c for c in range(P) if c not in used]
    P_out = 2 * len(pairs) + len(linear_cols)

    def rotation_map(a):
        """M(a) and dM/da, (P, P')."""
        c, s = np.cos(a), np.sin(a)
        Rt = np.array([[c, s], [-s, c]])                       # R(a)^T
        dRt = np.array([[-s, c], [-c, -s]])                    # R'(a)^T
        M, dM = np.zeros((P, P_out)), np.zeros((P, P_out))
        for p, (A, B) in enumerate(pairs):
            blk = slice(2 * p, 2 * p + 2)
            M[list(A), blk] = a_sign * np.eye(2)
            M[np.ix_(B, range(2 * p, 2 * p + 2))] = Rt
            dM[np.ix_(B, range(2 * p, 2 * p + 2))] = dRt
        for l, col in enumerate(linear_cols):
            M[col, 2 * len(pairs) + l] = 1.0
        return M, dM

    active = np.ones((k, P_out), bool)
    if active_linear is not None:
        active_linear = np.asarray(active_linear, bool)
        if active_linear.shape != (k, len(linear_cols)):
            raise ValueError(f"active_linear must have shape (k, L) = {(k, len(linear_cols))}")
        active[:, 2 * len(pairs):] = active_linear
    act = np.flatnonzero(active.ravel())
    n_phi = act.size
    n_lin = n_phi + q                                         # parameters entering linearly
    n_par = n_lin + 1
    dof = n * k - n_par
    if dof <= 0:
        raise ValueError(f"Not enough observations: n*k - n_par = {dof}")

    # ------------------------------------------------------------- covariance layout
    q_y_kind = _q_y_kind(Q_y, n, k)
    q_g_kind = _q_g_kind(Q_g, n, P)
    epoch = _epoch_structure(Q_y, q_y_kind, Q_g, q_g_kind, n, k, P)
    if method == "epoch" and epoch is None:
        raise ValueError("method='epoch' requires errors correlated only within a same epoch")
    use_epoch = method == "epoch" or (method == "auto" and epoch is not None)
    if use_epoch:
        Sigma_epoch, Qg_epoch = epoch
    else:
        Sigma_full = _q_y_full(Q_y, q_y_kind, n, k)

    def unpack(psi):
        Phi = np.zeros(k * P_out)
        Phi[act] = psi[:n_phi]
        return Phi.reshape(k, P_out), psi[n_phi:n_lin], psi[n_lin]

    def evaluate(psi):
        Phi, b, a = unpack(psi)
        M, dM = rotation_map(a)
        if use_epoch:
            return _evaluate_epoch(Y, G, T, Phi, b, M, dM, act, Sigma_epoch, Qg_epoch)
        return _evaluate_dense(Y, G, T, Phi, b, M, dM, act, Sigma_full, Q_g, q_g_kind)

    def chol(N_):
        try:
            return cho_factor(N_)
        except LinAlgError:
            raise ValueError("Normal matrix not positive definite: parameters not identifiable "
                             "(check that G M(a) and T are linearly independent and that the "
                             "rotated parameters are not all zero).")

    # ------------------------------------- initial angle: global profile search (5)
    def profile_solution(a):
        psi0 = np.zeros(n_par)
        psi0[n_lin] = a
        ev = evaluate(psi0)                                    # Theta = 0: GLS, E_G = 0
        N_ll, g_l = ev["N"][:n_lin, :n_lin], ev["g"][:n_lin]
        sol = cho_solve(chol(N_ll), g_l)
        psi0[:n_lin] = sol
        return ev["F"] - g_l @ sol, psi0

    if a0 is None:
        angles = np.linspace(-np.pi, np.pi, n_grid, endpoint=False)
        values = np.empty(n_grid)
        for idx, ang in enumerate(angles):
            values[idx], _ = profile_solution(ang)
        a_start = angles[np.argmin(values)]
    else:
        angles, values = np.array([a0], float), np.array([np.nan])
        a_start = float(a0)
    _, psi = profile_solution(a_start)

    # ------------------------------------------------- joint Gauss-Newton (4)
    ev = evaluate(psi)
    converged, n_iterations = False, 0
    for n_iterations in range(1, max_iterations + 1):
        cN = chol(ev["N"])
        delta = cho_solve(cN, ev["g"])
        std = np.sqrt(np.clip(np.diag(cho_solve(cN, np.eye(n_par))), 1e-300, None))
        step, accepted = 1.0, False
        for _ in range(30):
            cand = psi + step * delta
            ev_c = evaluate(cand)
            if ev_c["F"] <= ev["F"] * (1 + 1e-12) + 1e-300:
                accepted = True
                break
            step *= 0.5
        if not accepted:                                       # no further decrease possible
            converged = True
            break
        psi, ev = cand, ev_c
        if np.max(np.abs(step * delta) / std) < tol:
            converged = True
            break
    if not converged:
        warnings.warn(f"wtls_rotation did not converge in {max_iterations} iterations",
                      RuntimeWarning, stacklevel=2)

    # -------------------------------------------------------- covariance (6)-(7)
    a_hat = float(np.angle(np.exp(1j * psi[n_lin])))          # wrap to ]-pi, pi]
    psi[n_lin] = a_hat
    ev = evaluate(psi)
    N_inv = cho_solve(chol(ev["N"]), np.eye(n_par))
    N_inv = 0.5 * (N_inv + N_inv.T)
    sigma_2 = ev["F"] / dof
    cov = (sigma_2 if variance_factor == "posterior" else 1.0) * N_inv

    Phi, b, _ = unpack(psi)
    M, _ = rotation_map(a_hat)
    phi_index = -np.ones(k * P_out, int)
    phi_index[act] = np.arange(n_phi)
    b_index = n_phi + np.arange(q)
    return RotationWTLSResult(phi=Phi, theta=Phi @ M.T, a=a_hat, var_a=float(cov[n_lin, n_lin]),
                              b=b, cov_b=cov[np.ix_(b_index, b_index)], cov=cov,
                              phi_index=phi_index.reshape(k, P_out), b_index=b_index, a_index=n_lin,
                              G_rotated=G @ M, E_G=ev["E_G"], criterion=float(ev["F"]),
                              sigma_2=float(sigma_2), dof=dof, profile=(angles, values),
                              n_iterations=n_iterations, converged=converged,
                              method="epoch" if use_epoch else "dense")


# ----------------------------------------------------------------------------------
# Covariance formats
# ----------------------------------------------------------------------------------
def _q_y_kind(Q_y, n, k):
    if Q_y.shape == (n, k):
        return "diag"
    if Q_y.shape == (k, n, n):
        return "block"
    if Q_y.shape == (n * k, n * k):
        return "full"
    raise TypeError(f"Q_y of shape {Q_y.shape}: expected (n, k)={n, k} variances, (k, n, n) "
                    f"per-column covariances, or (n*k, n*k)={n * k, n * k} covariance of vectorize(Y).")


def _q_g_kind(Q_g, n, P):
    if Q_g.shape == (n, P):
        return "diag"
    if Q_g.shape == (n * P, n * P):
        return "full"
    raise TypeError(f"Q_g of shape {Q_g.shape}: expected (n, P)={n, P} variances "
                    f"or (n*P, n*P)={n * P, n * P} covariance of vec(G).")


def _epoch_structure(Q_y, q_y_kind, Q_g, q_g_kind, n, k, P):
    """Per-epoch covariances (Sigma_i (n, k, k), Q_g,i (n, P, P)) if errors of different
    epochs are uncorrelated (exact zeros), else None."""
    off_epoch = ~np.eye(n, dtype=bool)
    if q_y_kind == "diag":
        Sigma_epoch = np.einsum("ij,jl->ijl", Q_y, np.eye(k))
    elif q_y_kind == "block":
        if np.any(Q_y[:, off_epoch]):
            return None
        Sigma_epoch = np.einsum("jii,jl->ijl", Q_y, np.eye(k))
    else:
        Q4 = Q_y.reshape(k, n, k, n)                            # [j, i, l, i']
        if np.any(Q4.transpose(1, 3, 0, 2)[off_epoch]):
            return None
        Sigma_epoch = np.einsum("jili->ijl", Q4)
    if q_g_kind == "diag":
        Qg_epoch = np.einsum("ia,ab->iab", Q_g, np.eye(P))
    else:
        Q4 = Q_g.reshape(P, n, P, n)                            # [c, i, d, i']
        if np.any(Q4.transpose(1, 3, 0, 2)[off_epoch]):
            return None
        Qg_epoch = np.einsum("cidi->icd", Q4)
    return Sigma_epoch, Qg_epoch


def _q_y_full(Q_y, q_y_kind, n, k):
    """Covariance of vectorize(Y), (n*k, n*k)."""
    if q_y_kind == "full":
        return Q_y
    if q_y_kind == "diag":
        return np.diag(Q_y.flatten(order="F"))
    full = np.zeros((n * k, n * k))
    for j in range(k):
        full[n * j:n * (j + 1), n * j:n * (j + 1)] = Q_y[j]
    return full


# ----------------------------------------------------------------------------------
# Evaluation of F, its Gauss-Newton normal matrix N and A_hat^T lambda at psi
# (parameter order: active phi, b, a)
# ----------------------------------------------------------------------------------
def _evaluate_epoch(Y, G, T, Phi, b, M, dM, act, Sigma_epoch, Qg_epoch):
    k = Y.shape[1]
    Theta = Phi @ M.T                                          # parameters on the columns of G
    R = Y - G @ Theta.T - (T @ b)[:, None]                     # residuals r, (n, k)
    Q_v = Sigma_epoch + np.einsum("jc,icd,ld->ijl", Theta, Qg_epoch, Theta, optimize=True)
    L_inv = np.linalg.inv(np.linalg.cholesky(Q_v))
    W = np.einsum("icj,icl->ijl", L_inv, L_inv)                # Q_v,i^{-1}
    Lam = np.einsum("ijl,il->ij", W, R)                        # lambda_i
    E_G = -np.einsum("icd,jd,ij->ic", Qg_epoch, Theta, Lam, optimize=True)
    G_hat = G - E_G
    Gd = G_hat @ M                                             # design of phi, (n, P')
    Ja = G_hat @ dM @ Phi.T                                    # d y / d a, (n, k)
    W_row = W.sum(axis=2)                                      # sum_l W_i[j, l]
    WJa = np.einsum("ijl,il->ij", W, Ja)
    Pp = Gd.shape[1]
    N_ff = np.einsum("ijl,ia,ib->jalb", W, Gd, Gd, optimize=True).reshape(k * Pp, k * Pp)[np.ix_(act, act)]
    N_fb = np.einsum("ij,ia,iq->jaq", W_row, Gd, T, optimize=True).reshape(k * Pp, -1)[act]
    N_fa = np.einsum("ij,ia->ja", WJa, Gd).ravel()[act]
    N_bb = np.einsum("i,iq,ir->qr", W_row.sum(axis=1), T, T)
    N_ba = T.T @ WJa.sum(axis=1)
    N_aa = np.sum(Ja * WJa)
    N = np.block([[N_ff, N_fb, N_fa[:, None]],
                  [N_fb.T, N_bb, N_ba[:, None]],
                  [N_fa[None, :], N_ba[None, :], np.array([[N_aa]])]])
    g = np.concatenate([(Lam.T @ Gd).ravel()[act], T.T @ Lam.sum(axis=1), [np.sum(Ja * Lam)]])
    return {"N": N, "g": g, "F": float(np.sum(R * Lam)), "E_G": E_G}


def _evaluate_dense(Y, G, T, Phi, b, M, dM, act, Sigma_full, Q_g, q_g_kind):
    n, k = Y.shape
    P = G.shape[1]
    Theta = Phi @ M.T
    r = (Y - G @ Theta.T - (T @ b)[:, None]).flatten(order="F")
    if q_g_kind == "diag":
        Mjl = np.einsum("jc,ic,lc->jli", Theta, Q_g, Theta)    # diagonal of block (j, l)
        Q_v = Sigma_full.copy()
        idx = np.arange(n)
        for j in range(k):
            for l in range(k):
                Q_v[n * j + idx, n * l + idx] += Mjl[j, l]
    else:
        Q4 = Q_g.reshape(P, n, P, n)                            # [c, i, d, i']
        Q_v = Sigma_full + np.einsum("jc,cidm,ld->jilm", Theta, Q4, Theta,
                                     optimize=True).reshape(n * k, n * k)
    cQ = cho_factor(Q_v)
    lam = cho_solve(cQ, r)
    Lam = lam.reshape(k, n).T
    LT = Lam @ Theta
    E_G = -Q_g * LT if q_g_kind == "diag" else -(Q_g @ LT.flatten(order="F")).reshape(P, n).T
    G_hat = G - E_G
    Gd = G_hat @ M
    Ja = G_hat @ dM @ Phi.T
    A = np.hstack([np.kron(np.eye(k), Gd)[:, act], np.tile(T, (k, 1)), Ja.flatten(order="F")[:, None]])
    QinvA = cho_solve(cQ, A)
    return {"N": A.T @ QinvA, "g": A.T @ lam, "F": float(r @ lam), "E_G": E_G}