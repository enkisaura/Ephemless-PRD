import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from dataclasses import dataclass
from typing import Optional



"""Joint Weighted Total Least Squares (WTLS) in a partial Errors-In-Variables (EIV) model.

Estimates, in a single system, column-specific parameters attached to a noisy design
matrix shared by all columns, and parameters common to all columns attached to an
error-free design (typically a receiver clock bias b in Y = G Theta^T + T b 1^T + E).
"""


@dataclass
class PartialEIVResult:
    """Output of `wtls_partial_eiv`.

    theta        : (k, P) column-specific parameters (0 where `active` is False).
    b            : (q,) common parameters of the error-free design T.
    offsets      : dict {group label: (h,) offset} for every non-reference group
                   (empty if no groups were given).
    cov          : (n_par, n_par) covariance of all estimated parameters, ordered as
                   eta = [active entries of theta (row-major: column j, then parameter a),
                          b, offsets of non-reference groups (sorted labels)].
    cov_b        : (q, q) covariance of b.
    theta_index  : (k, P) int array, index of theta[j, a] in eta (-1 if inactive).
    b_index      : (q,) indices of b in eta.
    offset_index : dict {group label: (h,) indices in eta}.
    corrected    : (n, k) observations corrected for the error-free terms,
                   Y - T b 1^T - (group offsets).
    cov_corrected: None, (k, n, n) per-column blocks, or (n*k, n*k) covariance of
                   vectorize(corrected), depending on the `corrected_cov` argument.
    sigma_2      : a-posteriori variance factor.
    dof          : degrees of freedom n*k - n_par.
    E_G          : (n, P) estimated error on G (shared by all columns).
    Lambda       : (n, k) Lagrange multipliers.
    n_iterations, converged, method : iteration diagnostics.
    """
    theta: np.ndarray
    b: np.ndarray
    offsets: dict
    cov: np.ndarray
    cov_b: np.ndarray
    theta_index: np.ndarray
    b_index: np.ndarray
    offset_index: dict
    corrected: np.ndarray
    cov_corrected: Optional[np.ndarray]
    sigma_2: float
    dof: int
    E_G: np.ndarray
    Lambda: np.ndarray
    n_iterations: int
    converged: bool
    method: str


def wtls_partial_eiv(Y: np.ndarray, Q_y: np.ndarray, G: np.ndarray, Q_g: np.ndarray, T: np.ndarray,
                     active: Optional[np.ndarray] = None,
                     groups: Optional[np.ndarray] = None, group_design: Optional[np.ndarray] = None,
                     reference_group=None,
                     threshold: float = 1e-4, max_iterations: int = 20,
                     variance_factor: str = "posterior", method: str = "auto",
                     corrected_cov: Optional[str] = None) -> PartialEIVResult:
    r"""Joint WTLS estimate of  Y = G Theta^T + T b 1^T (+ group offsets) + E,
    where only G is affected by errors (partial errors-in-variables model).

    Parameters
    ----------
    Y : (n, k) array
        Observations: n epochs (rows) for k columns (e.g. satellites).
    Q_y : array
        Covariance of the errors on Y:
          * (n, k)        variance of each element Y[i, j];
          * (k, n, n)     full covariance of each column, columns independent;
          * (n*k, n*k)    full covariance of vectorize(Y) (columns stacked):
                          Q_y[i + n*j, l + n*m] = Cov(Y[i, j], Y[l, m]).
    G : (n, P) array
        Observed (noisy) design matrix, shared by all columns. It may gather columns
        used by only some columns of Y (see `active`), e.g. [g_rover | SV model of
        constellation 1 | SV model of constellation 2 | ...].
    Q_g : array
        Covariance of the errors on G: (n, P) variances, or (n*P, n*P) full covariance
        of vec(G): Q_g[i + n*a, l + n*b] = Cov(G[i, a], G[l, b]). Zero variances are
        allowed (error-free columns of G).
    T : (n, q) array
        Error-free design of the parameters b common to all columns
        (e.g. the receiver clock model [1, t, t^2]).
    active : (k, P) bool array, optional
        active[j, a] is True if column j of Y depends on column a of G. Inactive
        parameters are fixed to zero and not estimated. Default: all True.
    groups : (k,) array, optional
        Group label of each column of Y (e.g. constellation). If given, an offset
        delta_c, attached to the error-free design `group_design`, is estimated for
        every group except the reference one (inter-system biases).
    group_design : (n, h) array, optional
        Error-free design of the group offsets. Default: a column of ones (constant
        offset, h = 1).
    reference_group : optional
        Group without offset. Default: the first sorted label.
    threshold, max_iterations :
        Convergence threshold on the norm of the parameter update, and maximum number
        of iterations after the initial step.
    variance_factor : {"posterior", "prior"}
        "posterior": covariances multiplied by the a-posteriori variance factor
        sigma_2 (one factor for the whole system); "prior": a-priori covariances.
    method : {"auto", "epoch", "dense"}
        "epoch" exploits errors correlated only within a same epoch (row); "dense"
        handles any covariance; "auto" picks "epoch" when possible (exact zeros
        between different epochs in Q_y and Q_g).
    corrected_cov : {None, "blocks", "full"}
        Also compute the covariance of the corrected observations
        Y - T b 1^T - (offsets): per-column blocks (k, n, n), or the full covariance
        of vectorize(corrected), (n*k, n*k), including covariances between columns.

    Returns
    -------
    PartialEIVResult (see its docstring).

    Mathematical model
    ------------------
    Notation: vec(.) stacks the columns of a matrix, (x) is the Kronecker product,
    1_k a vector of k ones, o the element-wise product. Theta is (k, P) with rows
    theta_j^T (zero where inactive); d_j(t) = D_j[i, :] is the error-free design row of
    column j at epoch i, D_j = [T, H 1{c(j)=c} for every non-reference group c]
    (H = group_design), and beta = [b; delta_c ...] gathers all common parameters.
    Identities used: vec(A B C) = (C^T (x) A) vec(B), vec(G Theta^T) = (I_k (x) G) vec(Theta^T),
    vec(E Theta^T) = (Theta (x) I_n) vec(E).

    1. Partial errors-in-variables model.
       True quantities satisfy, for every column j,
           y0_j = G0 theta_j + D_j beta.
       We observe Y = Y0 + E_Y and G = G0 + E_G; the designs D_j (hence T and H) are
       error-free. With e_y = vec(E_Y) ~ (0, Sigma_Y) and e_g = vec(E_G) ~ (0, Q_g)
       independent, eliminating Y0 and G0 gives the condition
           c = vec(Y - G Theta^T) - D beta - e_y + (Theta (x) I_n) e_g = 0,          (1)
       with D = [D_1; ...; D_k] (n*k x q_tot). The error E_G is the SAME for all
       columns: one single estimate of it is made. The common parameters beta appear
       only through error-free designs.

    2. Criterion and optimality conditions.
       The estimate minimises  Phi = e_y^T Sigma_Y^{-1} e_y + e_g^T Q_g^{-1} e_g
       subject to (1). With L = Phi + 2 lambda^T c and Lambda = unvec(lambda) (n, k):
           dL/de_y  = 0  ->  e_y = Sigma_Y lambda                                   (2)
           dL/de_g  = 0  ->  e_g = -Q_g (Theta^T (x) I_n) lambda
                             (Q_g diagonal: E_G = -Q_g o (Lambda Theta))            (3)
           dL/dtheta = 0 ->  G_hat^T Lambda = 0  on the active entries,             (4)
           dL/dbeta  = 0 ->  D^T lambda = sum_j D_j^T lambda_j = 0,                (5)
       where G_hat = G - E_G. Condition (5) states that the weighted residuals of all
       columns, summed, are orthogonal to the common design: this is what replaces
       the a-posteriori median / mean of per-column clock estimates. Inserting (2)
       and (3) into (1):
           lambda = Q_v^{-1} r,  r = vec(Y - G Theta^T) - D beta,
           Q_v = Sigma_Y + (Theta (x) I_n) Q_g (Theta (x) I_n)^T,                   (6)
       Q_v being the covariance of the total error v = e_y - (Theta (x) I_n) e_g.
       The error-free designs D_j do not enter Q_v.

    3. Iteration.
       With eta = [active entries of vec(Theta^T); beta] and the design
           A = [ (I_k (x) G_hat)[:, active] | D ]   (n*k x n_par),
       r = vec(Y - E_G Theta^T) - A eta, so (4)-(6) give the normal equations
           N eta = A^T Q_v^{-1} vec(Y - E_G Theta^T),   N = A^T Q_v^{-1} A.         (7)
       Each iteration evaluates Q_v, lambda, E_G, G_hat at the current estimate and
       solves (7). Starting from Theta = 0 gives Q_v = Sigma_Y, E_G = 0: the first
       step is the joint generalised least-squares (GLS) estimate ignoring the errors
       on G (the best linear unbiased estimator when those errors vanish).

    4. Covariance (first order) and common parameters.
       As r is affine in eta and Cov(v) = Q_v at the true parameters, the first-order
       error is eta_hat - eta0 = N^{-1} A^T Q_v^{-1} v, hence Cov(eta_hat) = N^{-1}.
       Partitioning N into theta and beta blocks, the covariance of the common
       parameters is the inverse of the Schur complement
           Cov(beta_hat) = (N_bb - N_bt N_tt^{-1} N_tb)^{-1}.
       Special case: with independent columns (Q_v block-diagonal per column),
       N_tt is block-diagonal, the Schur complement is sum_j Q_{b_j}^{-1} (Q_{b_j}
       being the covariance of b estimated from column j alone) and
           b_hat = (sum_j Q_{b_j}^{-1})^{-1} sum_j Q_{b_j}^{-1} b_hat_j,
       i.e. the matrix-weighted mean of the per-column estimates. With correlated
       columns (shared noisy G, correlated Y), the joint estimate is the optimal
       combination that the mean or the median only approximate.

    5. Variance factor.
       Phi_min = lambda^T Q_v lambda = r^T lambda and, to first order,
       E[r^T Q_v^{-1} r] = n*k - n_par, so sigma_2 = r^T lambda / (n*k - n_par).
       There are q_tot common parameters instead of q per column: the system keeps
       (k - 1) q more degrees of freedom than per-column estimation.

    6. Corrected observations.
       z = vec(Y) - D beta_hat. To first order beta_hat - beta = H_beta v with
       H_beta the beta rows of N^{-1} A^T Q_v^{-1}, and Cov(v, e_y) = Sigma_Y, so
           Cov(z) = Sigma_Y + D Cov(beta_hat) D^T - D C - C^T D^T,
           C = Cov(beta_hat, e_y) = H_beta Sigma_Y.
       The terms D Cov(beta_hat) D^T and D C couple every pair of columns: the same
       estimated common terms are removed from all of them.

    7. Identifiability.
       N must be positive definite, i.e. A of full column rank: G (on the active
       columns of each column of Y) and the error-free designs must be linearly
       independent. In particular, column-specific parameters must not reproduce
       the common design T (e.g. a per-column constant/drift identical to T).

    Computational structure
    -----------------------
    "epoch": if Sigma_Y and Q_g only correlate errors of a same epoch i, then, epoch
    by epoch, Q_v,i = Sigma_Y,i + Theta Q_g,i Theta^T (k x k), lambda_i = Q_v,i^{-1} r_i,
    E_G[i] = -Q_g,i Theta^T lambda_i, and with W_i = Q_v,i^{-1}, g_i = G_hat[i]:
        N_tt = sum_i W_i (x) g_i g_i^T,  N_tb[(j, a)] = sum_i g_ia sum_l W_i[j, l] d_l(i)^T,
        N_bb = sum_i sum_{j, l} W_i[j, l] d_j(i) d_l(i)^T.
    Cost per iteration O(n k^3 + n k^2 P^2 + n_par^3), memory O(n k^2 + k^2 P^2).
    "dense": full (n*k, n*k) Q_v and Cholesky factorisation, O((n k)^3) per iteration.

    Validity: first-order results; they hold when the errors on G are small relative
    to G and A is well conditioned.
    """
    # ------------------------------------------------------------------ checks
    if variance_factor not in ("posterior", "prior"):
        raise ValueError("variance_factor must be 'posterior' or 'prior'")
    if method not in ("auto", "epoch", "dense"):
        raise ValueError("method must be 'auto', 'epoch' or 'dense'")
    if corrected_cov not in (None, "blocks", "full"):
        raise ValueError("corrected_cov must be None, 'blocks' or 'full'")

    Y = np.asarray(Y, float)
    G = np.asarray(G, float)
    T = np.asarray(T, float)
    Q_y = np.asarray(Q_y, float)
    Q_g = np.asarray(Q_g, float)
    n, k = Y.shape
    P = G.shape[1]
    if G.shape[0] != n or T.shape[0] != n:
        raise ValueError("Y, G and T must have the same number of rows")
    q_b = T.shape[1]

    active = np.ones((k, P), bool) if active is None else np.asarray(active, bool)
    if active.shape != (k, P):
        raise ValueError(f"active must have shape (k, P) = {(k, P)}")
    act = np.flatnonzero(active.ravel())                       # row-major (j, a)
    n_theta = act.size

    # ------------------------------------------- error-free designs D_j (k, n, q_tot)
    offset_labels = []
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (k,):
            raise ValueError("groups must have shape (k,)")
        H = np.ones((n, 1)) if group_design is None else np.asarray(group_design, float)
        if H.shape[0] != n:
            raise ValueError("group_design must have n rows")
        labels = list(np.unique(groups))
        ref = labels[0] if reference_group is None else reference_group
        if ref not in labels:
            raise ValueError(f"reference_group {ref!r} not in groups")
        offset_labels = [g for g in labels if g != ref]
        h = H.shape[1]
    else:
        h = 0
    q_tot = q_b + h * len(offset_labels)
    D = np.zeros((k, n, q_tot))
    D[:, :, :q_b] = T
    for g_idx, label in enumerate(offset_labels):
        D[groups == label, :, q_b + g_idx * h:q_b + (g_idx + 1) * h] = H

    n_par = n_theta + q_tot
    dof = n * k - n_par
    if dof <= 0:
        raise ValueError(f"Not enough observations: n*k - n_par = {dof}")

    # ------------------------------------------------------------ covariance layout
    q_y_kind = _q_y_kind(Q_y, n, k)
    q_g_kind = _q_g_kind(Q_g, n, P)
    epoch = _epoch_structure(Q_y, q_y_kind, Q_g, q_g_kind, n, k, P)
    if method == "epoch" and epoch is None:
        raise ValueError("method='epoch' requires errors correlated only within a same epoch")
    use_epoch = method == "epoch" or (method == "auto" and epoch is not None)
    if use_epoch:
        Sigma_epoch, Qg_epoch = epoch
        evaluate = lambda Th, be: _evaluate_epoch(Y, G, D, Th, be, act, Sigma_epoch, Qg_epoch)
    else:
        Sigma_full = _q_y_full(Q_y, q_y_kind, n, k)
        evaluate = lambda Th, be: _evaluate_dense(Y, G, D, Th, be, act, Sigma_full, Q_g, q_g_kind)

    def solve(ev):
        try:
            cN = cho_factor(ev["N"])
        except LinAlgError:
            raise ValueError("Normal matrix not positive definite: parameters not identifiable "
                             "(check that G, T and the group design are linearly independent).")
        eta = cho_solve(cN, ev["c"])
        Th = np.zeros(k * P)
        Th[act] = eta[:n_theta]
        return Th.reshape(k, P), eta[n_theta:], cN

    # ----------------------------------------------------------------- iterations
    Theta, beta = np.zeros((k, P)), np.zeros(q_tot)
    Theta, beta, _ = solve(evaluate(Theta, beta))              # joint GLS, errors on G ignored

    converged, n_iterations, delta = False, 0, np.inf
    for n_iterations in range(1, max_iterations + 1):
        Theta_new, beta_new, _ = solve(evaluate(Theta, beta))
        delta = np.sqrt(np.sum((Theta_new - Theta) ** 2) + np.sum((beta_new - beta) ** 2))
        Theta, beta = Theta_new, beta_new
        if delta < threshold:
            converged = True
            break
    if not converged:
        warnings.warn(f"wtls_partial_eiv did not converge in {max_iterations} iterations "
                      f"(last update norm {delta:.3e})", RuntimeWarning, stacklevel=2)

    # ------------------------------------------------- covariance at the solution
    ev = evaluate(Theta, beta)
    _, _, cN = solve(ev)
    N_inv = cho_solve(cN, np.eye(n_par))
    N_inv = 0.5 * (N_inv + N_inv.T)
    sigma_2 = ev["r_dot_lambda"] / dof
    factor = sigma_2 if variance_factor == "posterior" else 1.0
    cov = factor * N_inv
    b_index = n_theta + np.arange(q_b)
    cov_b = cov[np.ix_(b_index, b_index)]

    theta_index = -np.ones(k * P, int)
    theta_index[act] = np.arange(n_theta)
    offsets, offset_index = {}, {}
    for g_idx, label in enumerate(offset_labels):
        idx = n_theta + q_b + g_idx * h + np.arange(h)
        offset_index[label] = idx
        offsets[label] = beta[q_b + g_idx * h:q_b + (g_idx + 1) * h]

    corrected = Y - np.einsum("jiq,q->ij", D, beta)
    cov_corr = None
    if corrected_cov is not None:
        P_beta = N_inv[n_theta:, :]                            # beta rows of N^{-1}
        if use_epoch:
            cov_corr = _corrected_cov_epoch(ev, P_beta, D, act, Sigma_epoch, k, P, n, corrected_cov)
        else:
            cov_corr = _corrected_cov_dense(ev, P_beta, D, Sigma_full, k, n, corrected_cov)
        cov_corr = factor * cov_corr

    return PartialEIVResult(theta=Theta, b=beta[:q_b], offsets=offsets, cov=cov, cov_b=cov_b,
                            theta_index=theta_index.reshape(k, P), b_index=b_index,
                            offset_index=offset_index, corrected=corrected, cov_corrected=cov_corr,
                            sigma_2=float(sigma_2), dof=dof, E_G=ev["E_G"], Lambda=ev["Lambda"],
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
        Q4 = Q_g.reshape(P, n, P, n)                            # [a, i, b, i']
        if np.any(Q4.transpose(1, 3, 0, 2)[off_epoch]):
            return None
        Qg_epoch = np.einsum("aibi->iab", Q4)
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
# Evaluation at the current estimate: multipliers, E_G and normal equations (7)
# ----------------------------------------------------------------------------------
def _evaluate_epoch(Y, G, D, Theta, beta, act, Sigma_epoch, Qg_epoch):
    k, P = Theta.shape
    R = Y - G @ Theta.T - np.einsum("jiq,q->ij", D, beta)       # residuals r, (n, k)
    Q_v = Sigma_epoch + np.einsum("ja,iab,lb->ijl", Theta, Qg_epoch, Theta, optimize=True)
    L_inv = np.linalg.inv(np.linalg.cholesky(Q_v))
    W = np.einsum("iaj,ial->ijl", L_inv, L_inv)                 # Q_v,i^{-1}
    Lambda = np.einsum("ijl,il->ij", W, R)
    E_G = -np.einsum("iab,jb,ij->ia", Qg_epoch, Theta, Lambda, optimize=True)
    G_hat = G - E_G
    U = np.einsum("ijl,il->ij", W, Y - E_G @ Theta.T)
    N_tt = np.einsum("ijl,ia,ib->jalb", W, G_hat, G_hat, optimize=True).reshape(k * P, k * P)
    N_tb = np.einsum("ijl,ia,liq->jaq", W, G_hat, D, optimize=True).reshape(k * P, -1)
    N_bb = np.einsum("ijl,jiq,lir->qr", W, D, D, optimize=True)
    N = np.block([[N_tt[np.ix_(act, act)], N_tb[act]], [N_tb[act].T, N_bb]])
    c = np.concatenate([(U.T @ G_hat).ravel()[act], np.einsum("jiq,ij->q", D, U)])
    return {"N": N, "c": c, "Lambda": Lambda, "E_G": E_G, "G_hat": G_hat, "W": W,
            "r_dot_lambda": float(np.sum(R * Lambda))}


def _evaluate_dense(Y, G, D, Theta, beta, act, Sigma_full, Q_g, q_g_kind):
    n, k = Y.shape
    P = Theta.shape[1]
    r = (Y - G @ Theta.T - np.einsum("jiq,q->ij", D, beta)).flatten(order="F")
    if q_g_kind == "diag":
        M = np.einsum("ja,ia,la->jli", Theta, Q_g, Theta)       # diagonal of block (j, l)
        Q_v = Sigma_full.copy()
        idx = np.arange(n)
        for j in range(k):
            for l in range(k):
                Q_v[n * j + idx, n * l + idx] += M[j, l]
    else:
        Q4 = Q_g.reshape(P, n, P, n)                            # [a, i, b, i']
        Q_v = Sigma_full + np.einsum("ja,aibm,lb->jilm", Theta, Q4, Theta,
                                     optimize=True).reshape(n * k, n * k)
    cQ = cho_factor(Q_v)
    lam = cho_solve(cQ, r)
    Lambda = lam.reshape(k, n).T
    LT = Lambda @ Theta
    E_G = -Q_g * LT if q_g_kind == "diag" else -(Q_g @ LT.flatten(order="F")).reshape(P, n).T
    G_hat = G - E_G
    A = np.hstack([np.kron(np.eye(k), G_hat)[:, act], D.reshape(k * n, -1)])
    QinvA = cho_solve(cQ, A)
    w = (Y - E_G @ Theta.T).flatten(order="F")
    return {"N": A.T @ QinvA, "c": QinvA.T @ w, "Lambda": Lambda, "E_G": E_G, "G_hat": G_hat,
            "QinvA": QinvA, "r_dot_lambda": float(r @ lam)}


# ----------------------------------------------------------------------------------
# Covariance of the corrected observations z = vec(Y) - D beta_hat (section 6)
# ----------------------------------------------------------------------------------
def _assemble_corrected(Sigma_block, Dst, cov_beta, C, k, n, layout):
    """Cov(z) = Sigma + D cov_beta D^T - D C - C^T D^T, with C = Cov(beta, e_y) (q, n*k)."""
    if layout == "full":
        DC = Dst @ C
        return Sigma_block(None) + Dst @ cov_beta @ Dst.T - DC - DC.T
    out = np.empty((k, n, n))
    for j in range(k):
        Dj = Dst[n * j:n * (j + 1)]
        DCj = Dj @ C[:, n * j:n * (j + 1)]
        out[j] = Sigma_block(j) + Dj @ cov_beta @ Dj.T - DCj - DCj.T
    return out


def _corrected_cov_epoch(ev, P_beta, D, act, Sigma_epoch, k, P, n, layout):
    n_theta = act.size
    P_theta = np.zeros((P_beta.shape[0], k * P))
    P_theta[:, act] = P_beta[:, :n_theta]
    P_theta = P_theta.reshape(-1, k, P)
    P_bb = P_beta[:, n_theta:]
    M = np.einsum("ijl,ilm->ijm", ev["W"], Sigma_epoch)        # Q_v,i^{-1} Sigma_i
    C = (np.einsum("qja,ia,ijm->qmi", P_theta, ev["G_hat"], M, optimize=True)
         + np.einsum("qr,jir,ijm->qmi", P_bb, D, M, optimize=True)).reshape(-1, k * n)
    cov_beta = P_bb
    Dst = D.reshape(k * n, -1)

    def Sigma_block(j):
        if j is None:
            S = np.zeros((k, n, k, n))
            idx = np.arange(n)
            S[:, idx, :, idx] = Sigma_epoch
            return S.reshape(k * n, k * n)
        return np.diag(Sigma_epoch[:, j, j])
    return _assemble_corrected(Sigma_block, Dst, cov_beta, C, k, n, layout)


def _corrected_cov_dense(ev, P_beta, D, Sigma_full, k, n, layout):
    n_theta = P_beta.shape[1] - P_beta.shape[0]
    C = (P_beta @ ev["QinvA"].T) @ Sigma_full                  # H_beta Sigma_Y
    cov_beta = P_beta[:, n_theta:]
    Dst = D.reshape(k * n, -1)

    def Sigma_block(j):
        if j is None:
            return Sigma_full
        return Sigma_full[n * j:n * (j + 1), n * j:n * (j + 1)]
    return _assemble_corrected(Sigma_block, Dst, cov_beta, C, k, n, layout)