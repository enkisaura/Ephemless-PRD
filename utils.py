from typing import Tuple
import numpy as np
import csv
from scipy.linalg import cho_factor, cho_solve

######################################### Maths #######################################################################
#---------------------------------------- Solvers ---------------------------------------------------------------------
def ols(G:np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Y = G @ X
    X = (G.T @ G)-1 @ G.T @ Y
    Returns: X
    """
    return np.linalg.inv(G.transpose() @ G) @ G.transpose() @ Y


def wtls(Y: np.ndarray, Q_y: np.ndarray, G: np.ndarray, Q_g: np.ndarray,
         threshold: float = 1e-4, max_iterations: int = 20
         ) -> tuple[np.ndarray, np.ndarray]:
    """Q_g : (n, m) variances de chaque élément de G, ou (n*m, n*m) covariance pleine de vec(G)."""
    y = np.asarray(Y, float).ravel()
    G = np.asarray(G, float)
    Q_g = np.asarray(Q_g, float)
    n, m = G.shape
    diag = Q_g.shape == (n, m)
    if not diag:
        Qg4 = Q_g.reshape(m, n, m, n)          # Qg4[j, i, k, l] = Cov(G[i, j], G[l, k])

    def corrections(x):
        r = y - G @ x
        if diag:
            Q = Q_y + np.diag(Q_g @ x**2)
        else:
            T = np.tensordot(Qg4, x, axes=([2], [0]))   # blocs de Q_g X
            Q = Q_y + np.tensordot(x, T, axes=1)         # Xᵀ Q_g X
        cQ = cho_factor(Q)
        lam = cho_solve(cQ, r)
        E_g = -Q_g * np.outer(lam, x) if diag else -(T @ lam).T
        return r, cQ, lam, E_g

    WG = cho_solve(cho_factor(Q_y), G)
    x = np.linalg.solve(G.T @ WG, WG.T @ y)

    for _ in range(max_iterations):
        _, cQ, _, E_g = corrections(x)
        G_hat = G - E_g
        WG = cho_solve(cQ, G_hat)
        x_new = np.linalg.solve(G_hat.T @ WG, WG.T @ (y - E_g @ x))
        converged = np.linalg.norm(x_new - x) < threshold
        x = x_new
        if converged:
            break

    r, cQ, lam, E_g = corrections(x)
    G_hat = G - E_g
    N = G_hat.T @ cho_solve(cQ, G_hat)
    sigma_2 = (r @ lam) / (n - m)
    Q_x = sigma_2 * cho_solve(cho_factor(N), np.eye(m))

    return (x[:, None] if np.ndim(Y) == 2 else x), Q_x


def old_wtls(Y:np.ndarray, Q_y:np.ndarray, G:np.ndarray, Q_g:np.ndarray, threshold=1e-4, max_iterations=20) \
        -> Tuple[np.ndarray, np.ndarray]:
    """
    Optimized with Claude AI.
    
    Weighted Total Least Squares (WTLS).

    Estimates the parameter vector x of the model Y ≈ G·x when both the observations Y **and** the design matrix G are
    subject to uncertainty (errors-in-variables model). Unlike ordinary weighted least squares (WLS), which assumes G is
    exact, this method corrects Y and G simultaneously.

    The solution is iterative (Gauss-Newton-type linearization). At each iteration, the effective residual covariance
    Q = Q_y + Xᵀ Q_g X is computed, then the Lagrange multiplier λ = Q⁻¹ r, then the correction to the design matrix
    (E_g), and finally a WLS problem is solved on the corrected matrix G_hat = G - E_g.

    Notes
    -----
    - The initial guess is the classical WLS solution (G assumed exact).
    - Requires n > m (more observations than parameters); otherwise σ² is undefined (division by n - m).
    - Convergence is not guaranteed if the uncertainties on G are very large relative to the values of G.
    - No warning is raised if the algorithm has not converged after `max_iterations`: the last estimate is returned as
    is.
        
    :param Y: Observation vector, shape (n,) or (n, 1).
    :param Q_y: Covariance matrix of the observations Y (symmetric positive definite), shape (n, n)
    :param G: Design matrix (n observations, m parameters), known with uncertainty, shape (n, m)
    :param Q_g: Uncertainty of G, given in one of two forms:
                - shape (n, m): variance of each element of G (elements assumed uncorrelated);
                - shape (n*m, n*m): full covariance of vec(G), which allows correlations between elements to be modeled.
    :param threshold: Convergence criterion: stop when ‖x_new - x‖ < threshold.
    :param max_iterations: Maximum number of iterations.
    :return: x : Estimated parameters. Shape (m, 1) if Y is 2-D, (m,) otherwise.
             Q_x : A posteriori covariance matrix of the estimated parameters, shape (m, m)
    """
    y = np.asarray(Y, float).ravel()
    G = np.asarray(G, float)
    Q_g = np.asarray(Q_g, float)
    n, m = G.shape
    diag = Q_g.shape == (n, m)
    if not diag:
        Qg4 = Q_g.reshape(m, n, m, n)

    def corrections(x):
        r = y - G @ x
        if diag:
            Q = Q_y + np.diag(Q_g @ x**2)
        else:
            T = np.tensordot(Qg4, x, axes=([2], [0]))
            Q = Q_y + np.tensordot(x, T, axes=1)
        lam = np.linalg.solve(Q, r)
        E_g = -Q_g * np.outer(lam, x) if diag else -(T @ lam).T
        return r, Q, lam, E_g

    WG = np.linalg.solve(Q_y, G)
    x = np.linalg.solve(G.T @ WG, WG.T @ y)

    for _ in range(max_iterations):
        _, Q, _, E_g = corrections(x)
        G_hat = G - E_g
        WG = np.linalg.solve(Q, G_hat)
        x_new = np.linalg.solve(G_hat.T @ WG, WG.T @ (y - E_g @ x))
        converged = np.linalg.norm(x_new - x) < threshold
        x = x_new
        if converged:
            break

    r, Q, lam, E_g = corrections(x)
    G_hat = G - E_g
    N = G_hat.T @ np.linalg.solve(Q, G_hat)
    sigma_2 = (r @ lam) / (n - m)
    Q_x = sigma_2 * np.linalg.inv(N)

    return (x[:, None] if np.ndim(Y) == 2 else x), Q_x


def wtls_2D(Y:np.ndarray, Q_y:np.ndarray, G:np.ndarray, Q_g:np.ndarray, threshold=1e-4, max_iterations=20) \
        -> Tuple[np.ndarray, np.ndarray]:
    X_list = []
    Q_x_list = []
    for i in range(Y.shape[1]):
        if Q_y.ndim == 2: # Q_y contains the variances of Y
            local_Q_y = np.diag(Q_y[:, i])
        elif Q_y.ndim == 3: # Q_y contains the variance-covariances of Y
            local_Q_y = Q_y[i]
        else:
            raise TypeError("Q_y must either be a 2d variance or a 3d variance-covariance matrix.")
        local_Y = Y[:, i].reshape(-1, 1)
        local_X, local_Q_x = wtls(Y=local_Y, Q_y=local_Q_y, G=G, Q_g=Q_g,
                                  threshold=threshold, max_iterations=max_iterations)

        X_list.append(local_X)
        Q_x_list.append(local_Q_x)

    X = np.hstack(X_list).transpose()
    Q_x = np.stack(Q_x_list)

    return X, Q_x

###################################################################################################################

_VARIANCE_FACTORS = ("posterior", "prior")


def new_wtls(Y: np.ndarray, Q_y: np.ndarray, G: np.ndarray, Q_g: np.ndarray,
         threshold: float = 1e-4, max_iterations: int = 20,
         return_internals: bool = False):
    """Q_g : (n, m) variances de chaque élément de G, ou (n*m, n*m) covariance pleine de vec(G).

    return_internals=True renvoie en plus un dict :
        "x"       : estimé convergé (m,)
        "A"       : Q_v^{-1} Ĝ N^{-1} (n, m), tel que x̂ - x ≃ A^T v
        "N_inv"   : N^{-1} (m, m), covariance a priori de x̂
        "sigma_2" : facteur de variance a posteriori
    """
    y = np.asarray(Y, float).ravel()
    G = np.asarray(G, float)
    Q_g = np.asarray(Q_g, float)
    n, m = G.shape
    diag = Q_g.shape == (n, m)
    if not diag:
        Qg4 = Q_g.reshape(m, n, m, n)  # Qg4[j, i, k, l] = Cov(G[i, j], G[l, k])

    def corrections(x):
        r = y - G @ x
        if diag:
            Q = Q_y + np.diag(Q_g @ x ** 2)
        else:
            T = np.tensordot(Qg4, x, axes=([2], [0]))  # blocs de Q_g X
            Q = Q_y + np.tensordot(x, T, axes=1)  # Xᵀ Q_g X
        cQ = cho_factor(Q)
        lam = cho_solve(cQ, r)
        E_g = -Q_g * np.outer(lam, x) if diag else -(T @ lam).T
        return r, cQ, lam, E_g

    WG = cho_solve(cho_factor(Q_y), G)
    x = np.linalg.solve(G.T @ WG, WG.T @ y)

    for _ in range(max_iterations):
        _, cQ, _, E_g = corrections(x)
        G_hat = G - E_g
        WG = cho_solve(cQ, G_hat)
        x_new = np.linalg.solve(G_hat.T @ WG, WG.T @ (y - E_g @ x))
        converged = np.linalg.norm(x_new - x) < threshold
        x = x_new
        if converged:
            break

    r, cQ, lam, E_g = corrections(x)
    G_hat = G - E_g
    QinvG = cho_solve(cQ, G_hat)  # Q_v^{-1} Ĝ
    N = G_hat.T @ QinvG
    N_inv = cho_solve(cho_factor(N), np.eye(m))
    sigma_2 = (r @ lam) / (n - m)
    Q_x = sigma_2 * N_inv

    x_out = x[:, None] if np.ndim(Y) == 2 else x
    if not return_internals:
        return x_out, Q_x
    internals = {"x": x.copy(), "A": QinvG @ N_inv, "N_inv": N_inv, "sigma_2": float(sigma_2)}
    return x_out, Q_x, internals


def shared_g_term(Q_g: np.ndarray, x_j: np.ndarray, x_k: np.ndarray, n: int, p_s: int) -> np.ndarray:
    """(x_j^T ⊗ I_n) Q_g (x_k ⊗ I_n) : covariance entre v_j et v_k due aux erreurs de G.

    Q_g ne porte que sur les p_s PREMIÈRES colonnes de G (colonnes partagées) :
    format (n, p_s) de variances ou (n*p_s, n*p_s) plein, ordre vec (colonne par colonne).
    Renvoie un vecteur (n,) (diagonale) si Q_g est au format variances, sinon une matrice (n, n).
    """
    Q_g = np.asarray(Q_g, float)
    if Q_g.shape == (n, p_s):
        return Q_g @ (x_j[:p_s] * x_k[:p_s])
    if Q_g.shape != (n * p_s, n * p_s):
        raise ValueError(f"Q_g de forme {Q_g.shape} incompatible avec n={n}, p_s={p_s}")
    Qg4 = Q_g.reshape(p_s, n, p_s, n)
    T_k = np.tensordot(Qg4, x_k[:p_s], axes=([2], [0]))  # (p_s, n, n)
    return np.tensordot(x_j[:p_s], T_k, axes=1)  # (n, n)


def wtls_cross_cov(int_j: dict, int_k: dict, Q_g_shared: np.ndarray,
                   n_shared: int|None = None,
                   Sigma_jk: np.ndarray|None = None,
                   params_j=slice(None), params_k=slice(None),
                   variance_factor: str = "posterior") -> np.ndarray:
    """Cov(x̂_j[params_j], x̂_k[params_k]) pour deux colonnes estimées SÉPARÉMENT (j ≠ k).

    int_j, int_k : dicts renvoyés par wtls(..., return_internals=True).
    Q_g_shared   : covariance des erreurs des n_shared colonnes de G communes aux
                   deux estimations (colonnes de tête), voir `shared_g_term`.
    n_shared     : nombre de colonnes partagées (None = toutes, même G des deux côtés).
    Sigma_jk     : Cov(e_j, e_k) entre les mesures (n, n) ; None = mesures indépendantes.
    variance_factor : "posterior" multiplie par sqrt(σ̂_j² σ̂_k²) (cohérent avec Q_x),
                      "prior" n'applique aucun facteur (cohérent avec N^{-1}).
    """
    if variance_factor not in _VARIANCE_FACTORS:
        raise ValueError(f"variance_factor doit valoir {_VARIANCE_FACTORS}")
    A_j = int_j["A"][:, params_j]
    A_k = int_k["A"][:, params_k]
    n = A_j.shape[0]
    p_s = int_j["x"].size if n_shared is None else n_shared
    C = shared_g_term(Q_g_shared, int_j["x"], int_k["x"], n, p_s)
    cov = A_j.T @ (C[:, None] * A_k) if C.ndim == 1 else A_j.T @ C @ A_k
    if Sigma_jk is not None:
        cov = cov + A_j.T @ Sigma_jk @ A_k
    if variance_factor == "posterior":
        cov = cov * np.sqrt(int_j["sigma_2"] * int_k["sigma_2"])
    return cov


def new_wtls_2D(Y: np.ndarray, Q_y: np.ndarray, G: np.ndarray, Q_g: np.ndarray,
            threshold=1e-4, max_iterations=20, full_cov: bool = True,
            variance_factor: str = "posterior", return_internals: bool = False):
    """WTLS colonne par colonne avec une même matrice G bruitée.

    Y est (n, k) : k colonnes estimées séparément ; X renvoyé est (k, m) : X[j] = x̂_j.

    Renvoie (X, Q_x) avec Q_x = Cov(vectorize(X)), de forme (k*m, k*m) :
        vectorize empile les colonnes de X (ordre "F"), donc
        X[j, a] est à l'indice j + k*a de vectorize(X), et
        Q_x[j + k*a, l + k*b] = Cov(X[j, a], X[l, b]).
    full_cov=True  : inclut les covariances entre colonnes de Y dues à la matrice G commune ;
    full_cov=False : covariances entre colonnes de Y mises à zéro (hypothèse de l'ancienne version).
    variance_factor : "posterior" (blocs mis à l'échelle par σ̂_j σ̂_l) ou "prior" (aucun facteur).
    return_internals=True ajoute en 3e sortie la liste des dicts internes de chaque colonne.
    Les mesures de colonnes différentes de Y sont supposées indépendantes.
    """
    if variance_factor not in _VARIANCE_FACTORS:
        raise ValueError(f"variance_factor doit valoir {_VARIANCE_FACTORS}")
    X_list, Q_x_list, int_list = [], [], []
    for i in range(Y.shape[1]):
        if Q_y.ndim == 2:  # Q_y contains the variances of Y
            local_Q_y = np.diag(Q_y[:, i])
        elif Q_y.ndim == 3:  # Q_y contains the variance-covariances of Y
            local_Q_y = Q_y[i]
        else:
            raise TypeError("Q_y must either be a 2d variance or a 3d variance-covariance matrix.")
        local_Y = Y[:, i].reshape(-1, 1)
        local_X, local_Q_x, local_int = new_wtls(Y=local_Y, Q_y=local_Q_y, G=G, Q_g=Q_g,
                                             threshold=threshold, max_iterations=max_iterations,
                                             return_internals=True)
        X_list.append(local_X)
        Q_x_list.append(local_Q_x)
        int_list.append(local_int)

    X = np.hstack(X_list).transpose()
    k, m = X.shape

    # Q_blocks[j, l] = Cov(X[j], X[l]) (m, m)
    Q_blocks = np.zeros((k, k, m, m))
    for j in range(k):
        Q_blocks[j, j] = Q_x_list[j] if variance_factor == "posterior" else int_list[j]["N_inv"]
        if full_cov:
            for l in range(j + 1, k):
                c = wtls_cross_cov(int_list[j], int_list[l], Q_g, variance_factor=variance_factor)
                Q_blocks[j, l] = c
                Q_blocks[l, j] = c.T

    # Réordonnancement vers l'ordre de vectorize(X) : indice j + k*a  <->  (a, j)
    Q_x = Q_blocks.transpose(2, 0, 3, 1).reshape(k * m, k * m)

    if return_internals:
        return X, Q_x, int_list
    return X, Q_x

#---------------------------------------- Covariance ------------------------------------------------------------------
def cov_mediane(Q: list|np.ndarray) -> np.ndarray:
    """Q : liste de N matrices de covariance (p, p), une par vecteur ou matrice (N, p, p)"""
    if type(Q) is list:
        Q = np.stack([np.asarray(S, dtype=float) for S in Q])  # (N, p, p)
    else:
        if type(Q) is not np.ndarray:
            raise TypeError("Q must be a list or numpy array")
        if Q.shape[1] != Q.shape[2]:
            raise ValueError("Q must be of shape (N, p, p)")

    sig = np.sqrt(np.diagonal(Q, axis1=1, axis2=2))             # (N, p)
    rho = Q / (sig[:, :, None] * sig[:, None, :])                # (N, p, p)
    num = np.arcsin(np.clip(rho, -1, 1)).sum(axis=0)                  # (p, p)
    S = (1 / sig).sum(axis=0)                                         # (p,)
    return num / np.outer(S, S)

def cov_arctan2(a, b, var_a, var_b, cov_ab=0.0):
    r2 = a**2 + b**2
    return (b**2 * var_a + a**2 * var_b - 2 * a * b * cov_ab) / r2**2


######################################### Numpy helpers ###############################################################
def vectorize(M:np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Stacks columns one above the other.

    :param M: Matrix to vectorize
    :return: Vectorized matrix, n (shape[0]), m (shape[1])
    """
    return M.flatten(order="F").reshape(-1, 1), M.shape[0], M.shape[1]


def reshape(V:np.ndarray, n:float, m:float) -> np.ndarray:
    """
    Reshape a vector to a matrix of shape (n, m)

    Inverse of vectorize(): M = reshape(*vectorize(M))

    :param V: Vector to reshape
    :param n: shape[0]
    :param m: shape[1]
    :return: Reshaped matrix
    """
    if len(V.shape) == 2:
        if V.shape[1] > 1:
            txt = f"Input vector must be 1-dimensional, got {V.shape}"
            raise ValueError(txt)
    if V.shape[0] != n*m:
        txt = f"Input vector length must be {n*m}, got {V.shape[0]}"
        raise ValueError(txt)
    return V.reshape((n, m), order="F")


def Q3_to_Q2(Q3: np.ndarray) -> np.ndarray:
    """
    X = [[a_x, a_y, a_z],
                ...     ,
         [c_x, c_y, c_z]]
    Q3(X)[0, :, :] = Q(X[0, :]) = [[var_ax, cov_axy, cov_axz],
                                   [cov_axy, var_ay, cov_ayz],
                                   [cov_axz, cov_ayz, var_az]]

    vectorize(X) = [[a_x],
                    [...],
                    [c_x],
                    [a_y],
                    [...],
                    [c_y],
                    [a_z],
                    [...],
                    [c_z]]
    Q2(X) = [[var_ax    , ...   , {cov_axcx}, cov_axy   , ..., {cov_axcy}, cov_axz   , ..., {cov_axcz}],
             [...       , ...   , ...       , ...       , ...,  ...      , ...       , ..., ...       ],
             [{cov_axcx}, ...   , var_cx    , {cov_aycx}, ..., cov_cxy   , {cov_azcx}, ..., cov_cxz   ],
             [cov_axy   , ...   , {cov_aycx}, var_ay    , ..., {cov_aycy}, cov_ayz   , ..., {cov_aycz}],
             [...       , ...   , ...       , ...       , ...,  ...      , ...       , ..., ...       ],
             [{cov_axcy}, ...   , cov_cxy   , {cov_aycy}, ..., var_cy    , {cov_azcy}, ..., cov_cyz   ],
             [cov_axz   , ...   , {cov_azcx}, cov_ayz   , ..., {cov_azcy}, var_az    , ..., {cov_azcz}],
             [...       , ...   , ...       , ...       , ...,  ...      , ...       , ..., ...       ],
             [{cov_axcz}, ...   , cov_cxz   , {cov_aycz}, ..., cov_cyz   , {cov_azcz}, ..., var_cz    ]
             ]
    :return: Q2
    """
    Q3 = np.asarray(Q3, float)
    N = Q3.shape[0]
    k = Q3.shape[1]
    Q2 = np.einsum("icd,ij->cidj", Q3, np.eye(N))  # (k, N, k, N)
    return Q2.reshape(k * N, k * N)


def Q2_to_Q2_transpose(Q2: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """
    Q2    : (N*k, N*k), covariance de vec(X) = X.ravel(order="F")
            (ordre [x_1..x_N, y_1..y_N, ...]).
    shape : (N, k) = X.shape.
    Retourne la covariance de vec(X.T) = X.ravel(order="C")
            (ordre [x_1, y_1, ..., x_2, y_2, ...]).
    """
    N, k = shape
    return (Q2.reshape(k, N, k, N)       # [c, i, d, j]
              .transpose(1, 0, 3, 2)     # [i, c, j, d]
              .reshape(N * k, N * k))


######################################### OS helpers ##################################################################
def save_dict_to_csv(d: dict, filepath: str):
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(d.keys())
        writer.writerows(zip(*d.values()))


def load_dict_from_csv(filepath: str) -> dict:
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        d = {k: [] for k in reader.fieldnames}
        for row in reader:
            for k, v in row.items():
                d[k].append(v)
    return d