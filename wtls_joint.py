"""Joint Weighted Total Least Squares (WTLS) for a matrix of observations.

Drop-in replacement for `wtls_2D`: all columns of Y are estimated simultaneously,
with a single, shared estimate of the error on the design matrix G and the full
covariance of the estimated parameters.
"""
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from dataclasses import dataclass
from typing import Optional


def wtls_joint(Y: np.ndarray, Q_y: np.ndarray, G: np.ndarray, Q_g: np.ndarray,
               threshold: float = 1e-4, max_iterations: int = 20,
               variance_factor: str = "posterior", method: str = "auto",
               return_internals: bool = False):
    r"""Joint Weighted Total Least Squares (WTLS) estimate of X in  Y = G X^T.

    Parameters
    ----------
    Y : (n, k) array
        Observations. Column j is explained by its own parameter vector x_j (p,)
        through a design matrix G that is common to all columns.
    Q_y : array
        Covariance of the errors on Y, in one of three formats:
          * (n, k)        variance of each element Y[i, j] (all errors independent);
          * (k, n, n)     full covariance of each column, columns independent;
          * (n*k, n*k)    full covariance of vectorize(Y) (columns stacked):
                          Q_y[i + n*j, l + n*q] = Cov(Y[i, j], Y[l, q]).
    G : (n, p) array
        Observed (noisy) design matrix, shared by all columns.
    Q_g : array
        Covariance of the errors on G:
          * (n, p)        variance of each element G[i, a];
          * (n*p, n*p)    full covariance of vec(G) (columns stacked):
                          Q_g[i + n*a, l + n*b] = Cov(G[i, a], G[l, b]).
    threshold : float
        Convergence threshold on the norm of the parameter update.
    max_iterations : int
        Maximum number of fixed-point iterations after the initial step.
    variance_factor : {"posterior", "prior"}
        "posterior": Q_x = sigma_2 * N^{-1}, with the a-posteriori variance factor
        sigma_2 estimated once for the whole system; "prior": Q_x = N^{-1}.
    method : {"auto", "epoch", "dense"}
        "epoch" exploits the case where errors are only correlated within a same
        epoch (row); "dense" handles any covariance; "auto" picks "epoch" when the
        given covariances allow it (exact zeros between different epochs).
    return_internals : bool
        If True, also return a dict with "E_G" (estimated error on G, (n, p)),
        "Lambda" (Lagrange multipliers, (n, k)), "sigma_2", "n_iterations",
        "converged" and "method".

    Returns
    -------
    X : (k, p) array
        X[j] = estimated parameter vector of column j of Y.
    Q_x : (k*p, k*p) array
        Q_x = Cov(vectorize(X)), vectorize stacking the columns of X (order "F"):
        X[j, a] sits at index j + k*a, and Q_x[j + k*a, l + k*b] = Cov(X[j, a], X[l, b]).
        Covariances between different columns of Y (rows of X) are included.

    Mathematical model and proof
    ----------------------------
    Notation: vec(.) stacks the columns of a matrix; (x) is the Kronecker product;
    I_n the n x n identity; X is (k, p) with rows x_j^T; xi = vec(X^T) = [x_1; ...; x_k]
    is the (k*p,) vector of all unknowns. The identities used throughout are
        vec(A B C) = (C^T (x) A) vec(B),   hence
        vec(G X^T) = (I_k (x) G) vec(X^T) = (I_k (x) G) xi,
        vec(E X^T) = (X (x) I_n) vec(E).

    1. Errors-In-Variables (EIV) model.
       True quantities satisfy Y0 = G0 X^T. We observe Y = Y0 + E_Y and G = G0 + E_G,
       with e_y = vec(E_Y) ~ (0, Sigma_Y), e_g = vec(E_G) ~ (0, Q_g), e_y and e_g
       independent. Eliminating Y0 and G0 gives the exact (bilinear) condition
           Y - E_Y = (G - E_G) X^T
       which, vectorized, reads
           c(xi, e_y, e_g) = vec(Y - G X^T) - e_y + (X (x) I_n) e_g = 0.          (1)
       All columns share the SAME E_G: this is what the separate column-by-column
       WTLS ignores (it estimates k different, mutually inconsistent E_G).

    2. Weighted total least squares criterion.
       The joint WTLS estimate minimises the weighted norm of all errors,
           Phi = e_y^T Sigma_Y^{-1} e_y + e_g^T Q_g^{-1} e_g,
       subject to (1). With the Lagrangian  L = Phi + 2 lambda^T c, the stationarity
       conditions are
           dL/de_y = 0  ->  e_y = Sigma_Y lambda,                                 (2)
           dL/de_g = 0  ->  e_g = -Q_g (X^T (x) I_n) lambda,  i.e. in matrix form,
                            for Q_g diagonal: E_G = -Q_g o (Lambda X)            (3)
                            (o = element-wise product, Lambda = unvec(lambda), (n, k)),
           dL/dxi  = 0  ->  (I_k (x) G_hat)^T lambda = 0,  i.e.  G_hat^T Lambda = 0, (4)
       where G_hat = G - E_G is the predicted true design matrix. For (4), note that
       c depends on xi only through -vec((G - E_G) X^T) = -(I_k (x) G_hat) xi.
       Inserting (2) and (3) into (1):
           r - [Sigma_Y + (X (x) I_n) Q_g (X (x) I_n)^T] lambda = 0,  r = vec(Y - G X^T),
       hence
           lambda = Q_v^{-1} r,   Q_v = Sigma_Y + (X (x) I_n) Q_g (X (x) I_n)^T.     (5)
       Q_v is the covariance of the total error v = e_y - (X (x) I_n) e_g. It couples
       every pair of columns (j, l) through the shared G, with block
           Cov(v_j, v_l) = Sigma_jl + (x_j^T (x) I_n) Q_g (x_l (x) I_n).

    3. Fixed-point iteration.
       Write r = vec(Y) - vec(E_G X^T) - (I_k (x) G_hat) xi (since G = G_hat + E_G).
       Condition (4) with (5) becomes the normal equations
           N xi = (I_k (x) G_hat)^T Q_v^{-1} vec(Y - E_G X^T),
           N    = (I_k (x) G_hat)^T Q_v^{-1} (I_k (x) G_hat)   (k*p x k*p).          (6)
       Each iteration evaluates Q_v, lambda, E_G and G_hat at the current X, then
       solves (6) for the new xi; at a fixed point, (2)-(5) all hold, so the result
       is a stationary point of the constrained problem. Starting from X = 0 gives
       Q_v = Sigma_Y, E_G = 0, G_hat = G: the first step is exactly the joint
       generalised least-squares estimate that ignores the errors on G.
       For k = 1 the iteration is identical to the single-column `wtls`.

    4. Covariance of the estimate (first order).
       Let delta = xi_hat - xi0. Since r(xi) = vec(Y) - (I_k (x) G) xi is affine,
           r(xi_hat) = v - (I_k (x) G) delta,   v = e_y - (X0 (x) I_n) e_g.
       Substituting in (4)-(5):
           (I_k (x) G_hat)^T Q_v^{-1} [v - (I_k (x) G) delta] = 0.
       G_hat, G and Q_v(X_hat) differ from G0 and Q_v(X0) by first-order terms, and
       they multiply quantities (v, delta) that are already first order, so to first
       order
           delta = N^{-1} (I_k (x) G0)^T Q_v^{-1} v.
       v is linear in the errors and, for the true X0, Cov(v) = Q_v exactly. Hence
           Cov(xi_hat) = N^{-1} (I (x) G0)^T Q_v^{-1} Q_v Q_v^{-1} (I (x) G0) N^{-1} = N^{-1}.  (7)
       This full (k*p x k*p) matrix contains the covariances between the parameters
       of different columns: no additional "sandwich" propagation is needed.

    5. A-posteriori variance factor.
       From (2)-(3), the minimum of Phi equals
           Phi_min = lambda^T Sigma_Y lambda + lambda^T (X (x) I) Q_g (X (x) I)^T lambda
                   = lambda^T Q_v lambda = r^T lambda.
       To first order r(xi_hat) = (I - P) v with P = (I (x) G0) N^{-1} (I (x) G0)^T Q_v^{-1},
       an oblique projector of rank k*p, so
           E[r^T Q_v^{-1} r] = tr(Q_v^{-1} (I - P) Q_v (I - P)^T) = tr(I - P) = n*k - k*p.
       Therefore sigma_2 = r^T lambda / (n*k - k*p) is an unbiased estimate of the
       variance factor, and the "posterior" covariance is sigma_2 * N^{-1}.
       Unlike the separate WTLS, a single factor is estimated for the whole system.

    6. Reordering.
       xi = vec(X^T) indexes X[j, a] at a + p*j, whereas vectorize(X) indexes it at
       j + k*a. Q_x is the permutation of (7) to the vectorize(X) order.

    Computational structure
    -----------------------
    "epoch": if Sigma_Y and Q_g only correlate errors of a same epoch (row) i, then
    Cov(v_ij, v_lq) = 0 for i != l and, after reordering the errors epoch by epoch,
    Q_v is block-diagonal with n blocks of size (k, k):
        Q_v,i = Sigma_Y,i + X Q_g,i X^T,
    with Sigma_Y,i = Cov(Y[i, :]) (k, k) and Q_g,i = Cov(G[i, :]) (p, p). Then
        lambda_i = Q_v,i^{-1} r_i,   E_G[i, :] = -Q_g,i X^T lambda_i,
        N = sum_i Q_v,i^{-1} (x) (g_hat_i g_hat_i^T),
    where g_hat_i^T is row i of G_hat. Cost per iteration: O(n k^3 + n k^2 p^2 + (k p)^3),
    memory O(n k^2 + n p^2 + k^2 p^2).
    "dense": Q_v is built as a full (n*k, n*k) matrix and factorised by Cholesky.
    Cost per iteration O((n k)^3), memory O((n k)^2).

    Validity: first-order (linearised) results; they hold when the errors on G are
    small relative to G and the extended design is well conditioned.
    """
    if variance_factor not in ("posterior", "prior"):
        raise ValueError("variance_factor must be 'posterior' or 'prior'")
    if method not in ("auto", "epoch", "dense"):
        raise ValueError("method must be 'auto', 'epoch' or 'dense'")

    Y = np.asarray(Y, float)
    G = np.asarray(G, float)
    Q_y = np.asarray(Q_y, float)
    Q_g = np.asarray(Q_g, float)
    n, k = Y.shape
    if G.shape[0] != n:
        raise ValueError(f"G has {G.shape[0]} rows, Y has {n}")
    p = G.shape[1]
    dof = n * k - k * p
    if dof <= 0:
        raise ValueError(f"Not enough observations: n*k - k*p = {dof}")

    q_y_kind = _q_y_kind(Q_y, n, k)
    q_g_kind = _q_g_kind(Q_g, n, p)

    epoch_ok = _epoch_structure(Q_y, q_y_kind, Q_g, q_g_kind, n, k, p)
    if method == "epoch" and epoch_ok is None:
        raise ValueError("method='epoch' requires errors correlated only within a same epoch")
    use_epoch = method == "epoch" or (method == "auto" and epoch_ok is not None)

    if use_epoch:
        Sigma_epoch, Qg_epoch = epoch_ok
        step = lambda X_: _step_epoch(Y, G, X_, Sigma_epoch, Qg_epoch)
    else:
        Sigma_full = _q_y_full(Q_y, q_y_kind, n, k)
        step = lambda X_: _step_dense(Y, G, X_, Sigma_full, Q_g, q_g_kind)

    # Initial step from X = 0: joint generalised least squares ignoring errors on G
    X = np.zeros((k, p))
    X, *_ = step(X)

    converged = False
    n_iterations = 0
    delta = np.inf
    for n_iterations in range(1, max_iterations + 1):
        X_new, *_ = step(X)
        delta = np.linalg.norm(X_new - X)
        X = X_new
        if delta < threshold:
            converged = True
            break
    if not converged:
        warnings.warn(f"wtls_joint did not converge in {max_iterations} iterations "
                      f"(last update norm {delta:.3e})", RuntimeWarning, stacklevel=2)

    # Final evaluation at the converged X: multipliers, E_G and normal matrix N
    _, N, Lambda, E_G, r_dot_lambda = step(X)
    sigma_2 = r_dot_lambda / dof
    Q_xi = cho_solve(cho_factor(N), np.eye(k * p))
    Q_xi = 0.5 * (Q_xi + Q_xi.T)
    if variance_factor == "posterior":
        Q_xi = sigma_2 * Q_xi

    # Reorder from xi = vec(X^T) (index a + p*j) to vectorize(X) (index j + k*a)
    Q_x = Q_xi.reshape(k, p, k, p).transpose(1, 0, 3, 2).reshape(k * p, k * p)

    if return_internals:
        internals = {"E_G": E_G, "Lambda": Lambda, "sigma_2": float(sigma_2),
                     "n_iterations": n_iterations, "converged": converged,
                     "method": "epoch" if use_epoch else "dense"}
        return X, Q_x, internals
    return X, Q_x


# Drop-in replacement
wtls_2D = wtls_joint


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


def _q_g_kind(Q_g, n, p):
    if Q_g.shape == (n, p):
        return "diag"
    if Q_g.shape == (n * p, n * p):
        return "full"
    raise TypeError(f"Q_g of shape {Q_g.shape}: expected (n, p)={n, p} variances "
                    f"or (n*p, n*p)={n * p, n * p} covariance of vec(G).")


def _epoch_structure(Q_y, q_y_kind, Q_g, q_g_kind, n, k, p):
    """Per-epoch covariances (Sigma_i (n, k, k), Q_g,i (n, p, p)) if errors of different
    epochs are uncorrelated (exact zeros), else None."""
    off_epoch = ~np.eye(n, dtype=bool)

    if q_y_kind == "diag":
        Sigma_epoch = np.einsum("ij,jl->ijl", Q_y, np.eye(k))
    elif q_y_kind == "block":
        if np.any(Q_y[:, off_epoch]):
            return None
        Sigma_epoch = np.einsum("jii,jl->ijl", Q_y, np.eye(k))
    else:
        Q4 = Q_y.reshape(k, n, k, n)                    # [j, i, l, i']
        if np.any(Q4.transpose(1, 3, 0, 2)[off_epoch]):
            return None
        Sigma_epoch = np.einsum("jili->ijl", Q4)

    if q_g_kind == "diag":
        Qg_epoch = np.einsum("ia,ab->iab", Q_g, np.eye(p))
    else:
        Q4 = Q_g.reshape(p, n, p, n)                    # [a, i, b, i']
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
# One fixed-point step: returns (X_new, N, Lambda, E_G, r^T lambda), all evaluated at X
# ----------------------------------------------------------------------------------
def _step_epoch(Y, G, X, Sigma_epoch, Qg_epoch):
    k, p = X.shape
    R = Y - G @ X.T                                               # residuals r, (n, k)
    Q_v = Sigma_epoch + np.einsum("ja,iab,lb->ijl", X, Qg_epoch, X)
    L = np.linalg.cholesky(Q_v)                                   # fails if Q_v,i is not positive definite
    L_inv = np.linalg.inv(L)
    Q_v_inv = np.einsum("iaj,ial->ijl", L_inv, L_inv)             # L^{-T} L^{-1}
    Lambda = np.einsum("ijl,il->ij", Q_v_inv, R)                  # lambda_i = Q_v,i^{-1} r_i
    E_G = -np.einsum("iab,jb,ij->ia", Qg_epoch, X, Lambda)        # E_G[i] = -Q_g,i X^T lambda_i
    G_hat = G - E_G
    W = Y - E_G @ X.T                                             # vec(Y - E_G X^T)
    U = np.einsum("ijl,il->ij", Q_v_inv, W)
    N = np.einsum("ijl,ia,ib->jalb", Q_v_inv, G_hat, G_hat).reshape(k * p, k * p)
    rhs = (U.T @ G_hat).ravel()                                   # index a + p*j
    X_new = cho_solve(cho_factor(N), rhs).reshape(k, p)
    return X_new, N, Lambda, E_G, float(np.sum(R * Lambda))


def _step_dense(Y, G, X, Sigma_full, Q_g, q_g_kind):
    n, k = Y.shape
    p = X.shape[1]
    r = (Y - G @ X.T).flatten(order="F")
    if q_g_kind == "diag":
        M = np.einsum("ja,ia,la->jli", X, Q_g, X)                 # diagonal of block (j, l)
        Q_v = Sigma_full.copy()
        idx = np.arange(n)
        for j in range(k):
            for l in range(k):
                Q_v[n * j + idx, n * l + idx] += M[j, l]
    else:
        Q4 = Q_g.reshape(p, n, p, n)                              # [a, i, b, i']
        Q_v = Sigma_full + np.einsum("ja,aibm,lb->jilm", X, Q4, X).reshape(n * k, n * k)
    cQ = cho_factor(Q_v)
    lam = cho_solve(cQ, r)
    Lambda = lam.reshape(k, n).T                                  # (n, k)
    LX = Lambda @ X                                               # unvec((X^T (x) I_n) lambda), (n, p)
    if q_g_kind == "diag":
        E_G = -Q_g * LX
    else:
        E_G = -(Q_g @ LX.flatten(order="F")).reshape(p, n).T
    G_hat = G - E_G
    A = np.kron(np.eye(k), G_hat)                                 # I_k (x) G_hat, (n*k, k*p)
    QinvA = cho_solve(cQ, A)
    N = A.T @ QinvA
    w = (Y - E_G @ X.T).flatten(order="F")
    X_new = cho_solve(cho_factor(N), QinvA.T @ w).reshape(k, p)
    return X_new, N, Lambda, E_G, float(r @ lam)



#####################################################################################################################
