from typing import Literal
import pandas as pd
import numpy as np
from tqdm import tqdm
from warnings import warn

import bits

from parse import SENSOR_COL_LIST
import utils
from wtls_rot import wtls_rotation

DEFAULT_GNSS_TABLE = {
    "gal": 29.6e6,
    "gps": 26.56e6,
    "glo": 25.508e6,
    "bei": 27.878e6
}


def get_g_rover(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes the rovers geometry matrix alongside their variance.

    Model
    -----
    - db_x = cos(heading) * displacement
    - db_y = sin(heading) * displacement

    - var_db_x = (sin(heading) * displacement)**2 * Var(heading) + cos(heading)**2 * Var(displacement)
    - var_db_y = (cos(heading) * displacement)**2 * Var(heading) + sin(heading)**2 * Var(displacement)

    :param df: Dataframe containing sensor data
    :return: Dataframe containing g_rover and dataframe containing its corresponding variances
    """
    ## Compute G_rover
    # Get first sensor measurement at each epoch
    sensor_df = df.groupby("time")[["time", "dt", "displacement_m_rx1", "displacement_m_rx2"] + SENSOR_COL_LIST].first()

    # Compute 2D displacement from heading + displacement
    g_rover_df = pd.DataFrame()
    g_rover_df["db_x1"] = np.cos(sensor_df["heading_rad_rx1"]) * sensor_df["displacement_m_rx1"]
    g_rover_df["db_y1"] = np.sin(sensor_df["heading_rad_rx1"]) * sensor_df["displacement_m_rx1"]
    g_rover_df["db_x2"] = np.cos(sensor_df["heading_rad_rx2"]) * sensor_df["displacement_m_rx2"]
    g_rover_df["db_y2"] = np.sin(sensor_df["heading_rad_rx2"]) * sensor_df["displacement_m_rx2"]

    ## Compute variance of G_rover
    # Compute tachometer variance
    sensor_df["var_displacement_m_rx1"] = (
            sensor_df["displacement_quant_m_rx1"]**2
            + sensor_df["displacement_scale_rx1"]**2 * sensor_df["displacement_m_rx1"]**2)
    sensor_df["var_displacement_m_rx2"] = (
            sensor_df["displacement_quant_m_rx2"]**2
            + sensor_df["displacement_scale_rx2"]**2 * sensor_df["displacement_m_rx2"]**2)

    # Compute IMU variance
    sensor_df["var_heading_rad_rx1"] = (
            sensor_df["heading_quant_rad_rx1"]**2
            + sensor_df["heading_arw_rx1"]**2 * sensor_df["dt"]
            + sensor_df["heading_gbi_rx1"]**2 * sensor_df["dt"]**2)
    sensor_df["var_heading_rad_rx2"] = (
            sensor_df["heading_quant_rad_rx2"]**2
            + sensor_df["heading_arw_rx2"]**2 * sensor_df["dt"]
            + sensor_df["heading_gbi_rx2"]**2 * sensor_df["dt"]**2)

    var_g_rover_df = pd.DataFrame()
    var_g_rover_df["var_db_x1"] = (g_rover_df["db_y1"]**2 * sensor_df["var_heading_rad_rx1"]
                               + np.cos(sensor_df["heading_rad_rx1"]) ** 2 * sensor_df["var_displacement_m_rx1"])
    var_g_rover_df["var_db_y1"] = (g_rover_df["db_x1"]**2 * sensor_df["var_heading_rad_rx1"]
                               + np.sin(sensor_df["heading_rad_rx1"]) ** 2 * sensor_df["var_displacement_m_rx1"])
    var_g_rover_df["var_db_x2"] = (g_rover_df["db_y2"]**2 * sensor_df["var_heading_rad_rx2"]
                               + np.cos(sensor_df["heading_rad_rx2"]) ** 2 * sensor_df["var_displacement_m_rx2"])
    var_g_rover_df["var_db_y2"] = (g_rover_df["db_x2"]**2 * sensor_df["var_heading_rad_rx2"]
                               + np.sin(sensor_df["heading_rad_rx2"]) ** 2 * sensor_df["var_displacement_m_rx2"])

    return g_rover_df, var_g_rover_df


def get_between_epoch_prd(df: pd.DataFrame, meas_col: str, sigma_meas_col:str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes between epochs pseudorange differences alongside its variance.

    :param df: Dataframe with GNSS observations
    :param meas_col: Observation to difference
    :param sigma_meas_col: Standard deviation of the observation
    :return: between epoch differences, variance of between epoch differences. Dataframe have epochs as lines, SV ID as
    column.
    """
    # Compute between epoch prd
    prd_pivot = df.pivot_table(index="time", columns="sv_id", values=meas_col, aggfunc="first")
    prd_pivot = prd_pivot.diff()

    # Compute variance of between epoch prd
    var_prd_pivot = df.pivot_table(index="time", columns="sv_id", values=sigma_meas_col, aggfunc="first")
    var_prd_pivot = var_prd_pivot**2
    var_prd_pivot = var_prd_pivot.rolling(2).sum()

    return prd_pivot, var_prd_pivot


def compute_cs(elapsed_time: np.ndarray, semi_major_axis: float) -> tuple[np.ndarray, np.ndarray]:
    # Compute constellation apparent period
    n_sat = np.sqrt(bits.const.NU / (semi_major_axis ** 3))
    n_app = n_sat - bits.const.OMEGA_E

    # Compute c/s coeff
    c_tk = np.cos(n_app * elapsed_time)
    s_tk = np.sin(n_app * elapsed_time)

    return c_tk, s_tk


def add_sv_model(g_rover: np.ndarray, var_g_rover: np.ndarray, elapsed_time: np.ndarray, semi_major_axis: float) \
        -> tuple[np.ndarray, np.ndarray]:
    g_rover = g_rover.copy()
    var_g_rover = var_g_rover.copy()

    c_tk, s_tk = compute_cs(elapsed_time, semi_major_axis)

    # Compute G_rover for rx1
    c_x = g_rover[:, 0] * c_tk
    c_y = g_rover[:, 1] * c_tk
    s_x = g_rover[:, 0] * s_tk
    s_y = g_rover[:, 1] * s_tk

    g_rover_sv_model = np.vstack([c_x, c_y, s_x, s_y])

    # Compute variance of G_rover for rx1
    var_c_x = var_g_rover[:, 0] * (c_tk) ** 2
    var_c_y = var_g_rover[:, 1] * (c_tk) ** 2
    var_s_x = var_g_rover[:, 0] * (s_tk) ** 2
    var_s_y = var_g_rover[:, 1] * (s_tk) ** 2

    var_g_rover_sv_model = np.vstack([var_c_x, var_c_y, var_s_x, var_s_y])

    if g_rover.shape[1] > 2:
        # Compute G_rover for rx2
        c_x_rx2 = g_rover[:, 2] * c_tk
        c_y_rx2 = g_rover[:, 3] * c_tk
        s_x_rx2 = g_rover[:, 2] * s_tk
        s_y_rx2 = g_rover[:, 3] * s_tk

        g_rover_sv_model = np.vstack([g_rover_sv_model, c_x_rx2, c_y_rx2, s_x_rx2, s_y_rx2])

        # Compute variance of G_rover for rx2
        var_c_x_rx2 = var_g_rover[:, 2] * (c_tk) ** 2
        var_c_y_rx2 = var_g_rover[:, 3] * (c_tk) ** 2
        var_s_x_rx2 = var_g_rover[:, 2] * (s_tk) ** 2
        var_s_y_rx2 = var_g_rover[:, 3] * (s_tk) ** 2

        var_g_rover_sv_model = np.vstack([var_g_rover_sv_model, var_c_x_rx2, var_c_y_rx2, var_s_x_rx2, var_s_y_rx2])

    return g_rover_sv_model.transpose(), var_g_rover_sv_model.transpose()


def g_from_sv_model(g_coeff: np.ndarray, Q_g_coeff: np.ndarray, elapsed_time: np.ndarray, semi_major_axis: float) \
        -> tuple[np.ndarray, np.ndarray]:
    c_tk, s_tk = compute_cs(elapsed_time, semi_major_axis)

    # Geometry matrix
    g = c_tk[-1] * g_coeff[:, 0:2] + s_tk[-1] * g_coeff[:, 2:4]

    # Covariance matrix
    q_g_list = []
    for i in range(Q_g_coeff.shape[0]):
        local_q_g = c_tk[-1] ** 2 * Q_g_coeff[i, 0:2, 0:2] + s_tk[-1] ** 2 * Q_g_coeff[i, 2:4, 2:4]
        q_g_list.append(local_q_g)
    Q_g = np.stack(q_g_list)

    return g, Q_g

def new_g_from_sv_model(g_coeff: np.ndarray, Q_g_coeff: np.ndarray, elapsed_time: np.ndarray,
                        semi_major_axis: float) -> tuple[np.ndarray, np.ndarray]:
    """
    g = c * g_coeff[:, 0:2] + s * g_coeff[:, 2:4], with (c, s) the last values of compute_cs.

    :param g_coeff: (k, 4) coefficients, one row per satellite
    :param Q_g_coeff: (4k, 4k) full covariance of vectorize(g_coeff) (columns stacked, order "F"):
                      g_coeff[j, a] is at index j + k*a
    :return: g (k, 2) and Q_g (2k, 2k) = Cov(vectorize(g)), g[j, d] at index j + k*d,
             including covariances between satellites and between the two components
    """
    k = g_coeff.shape[0]
    if Q_g_coeff.shape != (4 * k, 4 * k):
        raise ValueError(f"Q_g_coeff must be (4k, 4k) = {(4 * k, 4 * k)}, got {Q_g_coeff.shape}")

    c_tk, s_tk = compute_cs(elapsed_time, semi_major_axis)
    c, s = c_tk[-1], s_tk[-1]

    # g = g_coeff @ B, hence vec(g) = (B^T ⊗ I_k) vec(g_coeff) and Q_g = (B^T ⊗ I_k) Q (B ⊗ I_k)
    B = np.array([[c, 0], [0, c], [s, 0], [0, s]])
    g = g_coeff @ B

    Q4 = Q_g_coeff.reshape(4, k, 4, k)                          # [a, j, b, l]
    Q_g = np.einsum("ad,be,ajbl->djel", B, B, Q4).reshape(2 * k, 2 * k)
    return g, Q_g


def add_rx_clock_model(g_rover: np.ndarray, var_g_rover: np.ndarray, elapsed_time: np.ndarray) \
        -> tuple[np.ndarray, np.ndarray]:
    g_rover = g_rover.copy()
    var_g_rover = var_g_rover.copy()

    g_rover_clock_bias = np.hstack([g_rover, clock_model(elapsed_time)])

    # Compute variance of G_rover relative clock bias factors
    var_b = np.zeros((var_g_rover.shape[0], 3)) # Variances for b0, b1, b2 are set to 0
    var_g_rover_clock_bias = np.hstack([var_g_rover, var_b])

    return g_rover_clock_bias, var_g_rover_clock_bias


def clock_model(elapsed_time: np.ndarray) -> np.ndarray:
    tho_k = ((elapsed_time[0] - elapsed_time) / (elapsed_time[-1] - elapsed_time[0]))
    clock_model = np.array([np.ones(tho_k.shape[0]), tho_k, tho_k ** 2])
    return clock_model.transpose()


def clock_bias_correction(prd: np.ndarray, var_prd: np.ndarray, g_rover: np.ndarray, var_g_rover: np.ndarray,
                          elapsed_time: np.ndarray, constellation_table: np.ndarray,
                          gnss_table: dict = DEFAULT_GNSS_TABLE, sv_model: bool = False) \
        -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    ## Estimate relative clock biases (b0, b1, b2)
    b_list = []
    var_b_list = []
    for gnss_id in np.unique(constellation_table): # Iterate over each GNSS constellation
        ## Extract GNSS observables
        const_mask = (constellation_table == gnss_id)
        const_prd = prd[:, const_mask]
        const_var_prd = var_prd[:, const_mask]

        # Build G_rover_extended
        if sv_model:
            g_rover_extended, var_g_rover_extended = add_sv_model(g_rover, var_g_rover, elapsed_time, gnss_table[gnss_id])
        else:
            g_rover_extended = g_rover
            var_g_rover_extended = var_g_rover

        g_rover_extended, var_g_rover_extended = add_rx_clock_model(g_rover_extended, var_g_rover_extended, elapsed_time)

        #X, Q_x = utils.new_wtls_2D(Y=const_prd, Q_y=const_var_prd, G=g_rover_extended, Q_g=var_g_rover_extended, full_cov=True)
        X, Q_x = utils.wtls_2D(Y=const_prd, Q_y=const_var_prd, G=g_rover_extended, Q_g=var_g_rover_extended)

        # Keep only the 3 last values that correspond to relative clock bias
        b_list.append(X[:, -3:])
        var_b_list.append(Q_x[:, -3:, -3:])

    ## Merge clock biases coeff estimates into a single clock estimate
    b_all_sv = np.vstack(b_list)
    b = np.median(b_all_sv, axis=0).reshape(-1, 1)

    var_b_all_sv = np.vstack(var_b_list)
    var_b = utils.cov_mediane(var_b_all_sv)

    ## Correct prd with estimated relative clock bias
    tho = clock_model(elapsed_time)
    clock_bias = (tho @ b)
    corr_prd = prd - clock_bias

    cov_clock_bias = tho @ var_b @ tho.transpose()
    Q_corr_prd_list = []
    for i in range(var_prd.shape[1]):
        local_Q_corr_prd = np.diag(var_prd[:, i]) + cov_clock_bias
        Q_corr_prd_list.append(local_Q_corr_prd)
    Q_corr_prd = np.stack(Q_corr_prd_list)

    return corr_prd, Q_corr_prd, clock_bias, cov_clock_bias


def angle_bias_correction(prd: np.ndarray, Q_prd: np.ndarray, g_rover: np.ndarray, var_g_rover: np.ndarray,
                          elapsed_time: np.ndarray, constellation_table: np.ndarray,
                          gnss_table: dict = DEFAULT_GNSS_TABLE, sv_model: bool = False) \
        -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ## G estimation
    G_list = []
    Q_g_list = []
    for gnss_id in np.unique(constellation_table): # Iterate over each GNSS constellation
        # Extract GNSS observables
        const_mask = (constellation_table == gnss_id)
        const_prd = prd[:, const_mask]
        const_Q_prd = Q_prd[const_mask]

        # Build G_rover_extended
        if sv_model:
            g_rover_extended, var_g_rover_extended = add_sv_model(g_rover, var_g_rover, elapsed_time,
                                                                  gnss_table[gnss_id])
        else:
            g_rover_extended = g_rover
            var_g_rover_extended = var_g_rover

        local_G, local_Q_g = utils.wtls_2D(Y=const_prd, Q_y=const_Q_prd, G=g_rover_extended, Q_g=var_g_rover_extended)

        G_list.append(local_G)
        Q_g_list.append(local_Q_g)

    G_all_sv = np.vstack(G_list)
    Q_g_all_sv = np.vstack(Q_g_list)

    ## Angle in G estimation
    if not sv_model:
        m1 = -G_all_sv[:, :2]
        m2 = G_all_sv[:, 2:]
        q_m1 = np.vstack([Q_g_all_sv[:, 0, 0], Q_g_all_sv[:, 1, 1]]).transpose()
        q_m2 = np.vstack([Q_g_all_sv[:, 2, 2], Q_g_all_sv[:, 3, 3]]).transpose()
        cos_a, sin_a, var_cos_a, var_sin_a = compute_angle_between_matrix(m1, m2, q_m1, q_m2)
    else:
        # First angle
        m1 = -G_all_sv[:, 0:2]
        m2 = G_all_sv[:, 4:6]
        q_m1 = np.vstack([Q_g_all_sv[:, 0, 0], Q_g_all_sv[:, 1, 1]]).transpose()
        q_m2 = np.vstack([Q_g_all_sv[:, 4, 4], Q_g_all_sv[:, 5, 5]]).transpose()
        cos_a1, sin_a1, var_cos_a1, var_sin_a1 = compute_angle_between_matrix(m1, m2, q_m1, q_m2)

        # Second angle
        m1 = -G_all_sv[:, 2:4]
        m2 = G_all_sv[:, 6:8]
        q_m1 = np.vstack([Q_g_all_sv[:, 2, 2], Q_g_all_sv[:, 3, 3]]).transpose()
        q_m2 = np.vstack([Q_g_all_sv[:, 6, 6], Q_g_all_sv[:, 7, 7]]).transpose()
        cos_a2, sin_a2, var_cos_a2, var_sin_a2 = compute_angle_between_matrix(m1, m2, q_m1, q_m2)

        # Merge
        cos_a = np.mean([cos_a1, cos_a2])
        sin_a = np.mean([sin_a1, sin_a2])
        var_cos_a = (var_cos_a1 + var_cos_a2)/4
        var_sin_a = (var_sin_a1 + var_sin_a2)/4

    a = np.arctan2(sin_a, cos_a)
    var_a = utils.cov_arctan2(sin_a, cos_a, var_sin_a, var_cos_a)

    ## Correct angle bias
    g_rover_x_corrected = - g_rover[:, 0] + cos_a * g_rover[:, 2] - sin_a * g_rover[:, 3]
    g_rover_y_corrected = - g_rover[:, 1] + cos_a * g_rover[:, 3] + sin_a * g_rover[:, 2]
    g_rover_corrected = np.column_stack([g_rover_x_corrected, g_rover_y_corrected])

    var_g_rover_x_corrected = (var_g_rover[:, 0]
                             + var_cos_a * (g_rover[:, 2]**2) + var_g_rover[:, 2] * cos_a**2 + var_cos_a * var_g_rover[:, 2]
                             + var_sin_a * (g_rover[:, 3]**2) + var_g_rover[:, 3] * sin_a**2 + var_sin_a * var_g_rover[:, 3])
    var_g_rover_y_corrected = (var_g_rover[:, 1]
                             + var_cos_a * (g_rover[:, 3]**2) + var_g_rover[:, 3] * cos_a**2 + var_cos_a * var_g_rover[:, 3]
                             + var_sin_a * (g_rover[:, 2]**2) + var_g_rover[:, 2] * sin_a**2 + var_sin_a * var_g_rover[:, 2])
    var_g_rover_corrected = np.column_stack([var_g_rover_x_corrected, var_g_rover_y_corrected])

    return g_rover_corrected, var_g_rover_corrected, a, var_a


def compute_angle_between_matrix(M1: np.ndarray, M2: np.ndarray, Q_m1:np.ndarray, Q_m2:np.ndarray) \
        -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Mi = [[x_1i, y_1i],
          [x_2i, y_2i],
              ...
          [x_ni, y_ni]]

    M2 = M1 @ [[cos(alpha), -sin(alpha)],
               [sin(alpha), cos(alpha)]]

    :param M1:
    :param M2:
    :param Q_m1:
    :param Q_m2:
    :return:
    """
    angle_matrix, Q_angle_matrix = utils.wtls_2D(Y=M2, Q_y=Q_m2, G=M1, Q_g=Q_m1)

    U, S, Vt = np.linalg.svd(angle_matrix)
    R = U @ Vt
    # Correction pour garantir det(R) = +1 (pas une réflexion)
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt

    cos_angle = R[0, 0]
    sin_angle = R[1, 0]

    var_cos = np.max([Q_angle_matrix[0, 0, 0], Q_angle_matrix[1, 1, 1]])
    var_sin = np.max([Q_angle_matrix[0, 1, 1], Q_angle_matrix[1, 0, 0]])

    return cos_angle, sin_angle, var_cos, var_sin


def reduce_g_rover(prd: np.ndarray, var_prd: np.ndarray, g_rover: np.ndarray, var_g_rover: np.ndarray,
                   elapsed_time: np.ndarray, constellation_table: np.ndarray,
                   gnss_table: dict = DEFAULT_GNSS_TABLE, sv_model: bool = False):
    corr_prd, Q_corr_prd, clock_bias, Q_clock_bias = (
        clock_bias_correction(prd=prd, var_prd=var_prd, g_rover=g_rover, var_g_rover=var_g_rover,
                              elapsed_time=elapsed_time, constellation_table=constellation_table, gnss_table=gnss_table,
                              sv_model=sv_model))

    reduced_g_rover, Q_reduced_g_rover, angle_bias, Q_angle_bias = (
        angle_bias_correction(prd=corr_prd, Q_prd=Q_corr_prd, g_rover=g_rover, var_g_rover=var_g_rover,
                              elapsed_time=elapsed_time, constellation_table=constellation_table, gnss_table=gnss_table,
                              sv_model=sv_model))

    return reduced_g_rover, Q_reduced_g_rover, corr_prd, Q_corr_prd, clock_bias, Q_clock_bias, angle_bias, Q_angle_bias


def find_outliers(prd: np.ndarray, g_rover: np.ndarray, elapsed_time: np.ndarray, constellation_table:np.ndarray,
                  gnss_table: dict = DEFAULT_GNSS_TABLE, sv_model: bool = False, tolerance: float = 10.0) \
        -> np.ndarray:
    g = quick_solve(prd=prd, g_rover=g_rover, elapsed_time=elapsed_time,
                    constellation_table=constellation_table, gnss_table=gnss_table, sv_model=sv_model)

    norm = np.linalg.norm(g, axis=1) # Should be equal to 1

    return norm < tolerance


def quick_solve(prd: np.ndarray, g_rover: np.ndarray, elapsed_time: np.ndarray, constellation_table:np.ndarray,
                gnss_table: dict = DEFAULT_GNSS_TABLE, sv_model: bool = False) -> np.ndarray:
    g_list = []
    for gnss_id in np.unique(constellation_table): # Iterate over each GNSS constellation
        # Get const measurements
        const_mask = (constellation_table == gnss_id)
        const_prd = prd[:, const_mask]

        # Add sv model
        if sv_model:
            g_rover_extended, _ = add_sv_model(g_rover, np.ones_like(g_rover), elapsed_time, gnss_table[gnss_id])

        # Add clock model
        g_rover_extended, _ = add_rx_clock_model(g_rover, np.ones_like(g_rover), elapsed_time)

        # Compute geometry matrix
        const_g = utils.ols(g_rover_extended, const_prd).transpose()

        # Translate sv coeff to geometry matrix
        if sv_model:
            const_g, _ = g_from_sv_model(const_g, np.array([np.eye(const_prd.shape[1])]), elapsed_time, gnss_table[gnss_id])
        else:
            const_g = const_g[:, 0:2]

        # Save result
        g_list.append(const_g)

    geometry_matrix = np.vstack(g_list)

    return geometry_matrix


def old_compute_window(prd: np.ndarray, var_prd: np.ndarray, g_rover: np.ndarray, var_g_rover: np.ndarray,
                   elapsed_time: np.ndarray, constellation_table:np.ndarray,
                   gnss_table: dict = DEFAULT_GNSS_TABLE, sv_model: bool = False) -> tuple:
    ## Check inputs
    if sv_model and constellation_table is None:
        raise ValueError("Constellation table must be provided for SV model computation")

    if g_rover.shape[0] < g_rover.shape[1]:
        txt = f"Not enough measurements, need at least {g_rover.shape[1]}, got {g_rover.shape[0]}"
        warn(txt)
        return None

    if g_rover.shape[0] != prd.shape[0]:
        txt = f"PRD measurements and rover geometry matrix are not the same length ({prd.shape[0]}, {g_rover.shape[0]})"
        warn(txt)
        return None

    # 1. Reduce G_rover
    (reduced_g_rover, Q_reduced_g_rover, _, _,
     clock_bias_step1, Q_clock_bias_step1, angle_bias, Q_angle_bias) = (
        reduce_g_rover(prd=prd, var_prd=var_prd, g_rover=g_rover, var_g_rover=var_g_rover, elapsed_time=elapsed_time,
                       constellation_table=constellation_table, gnss_table=gnss_table, sv_model=sv_model))

    # 2. Compute geometry matrix
    # Correct clock bias
    corr_prd, Q_corr_prd, clock_bias_step2, Q_clock_bias_step2 = (
        clock_bias_correction(prd=prd, var_prd=var_prd, g_rover=reduced_g_rover, var_g_rover=Q_reduced_g_rover,
                              elapsed_time=elapsed_time, constellation_table=constellation_table, gnss_table=gnss_table,
                              sv_model=sv_model))

    geometry_matrix = np.full((prd.shape[1], 2), np.nan)
    Q_geometry_matrix = np.full((prd.shape[1], 2, 2), np.nan)
    for gnss_id in np.unique(constellation_table): # Iterate over each GNSS constellation
        const_mask = (constellation_table == gnss_id)
        const_prd = corr_prd[:, const_mask]
        Q_const_prd = Q_corr_prd[const_mask]
        if sv_model:
            g_rover_extended, var_g_rover_extended = add_sv_model(reduced_g_rover, Q_reduced_g_rover, elapsed_time,
                                                                  gnss_table[gnss_id])
        else:
            g_rover_extended = reduced_g_rover
            var_g_rover_extended = Q_reduced_g_rover

        local_G_coeff, local_Q_g_coeff = utils.wtls_2D(const_prd, Q_const_prd, g_rover_extended, var_g_rover_extended)

        if sv_model:
            local_G, local_Q_g = g_from_sv_model(local_G_coeff, local_Q_g_coeff, elapsed_time, gnss_table[gnss_id])
        else:
            local_G = local_G_coeff
            local_Q_g = local_Q_g_coeff

        geometry_matrix[const_mask] = local_G
        Q_geometry_matrix[const_mask] = local_Q_g

    return (geometry_matrix, Q_geometry_matrix, angle_bias, Q_angle_bias,
            clock_bias_step1, Q_clock_bias_step1, clock_bias_step2, Q_clock_bias_step2)


def compute_window(prd: np.ndarray, var_prd: np.ndarray, g_rover: np.ndarray, var_g_rover: np.ndarray,
                   elapsed_time: np.ndarray, constellation_table:np.ndarray,
                   gnss_table: dict = DEFAULT_GNSS_TABLE, sv_model: bool = False) -> tuple:
    ## Check inputs
    if sv_model and constellation_table is None:
        raise ValueError("Constellation table must be provided for SV model computation")

    if g_rover.shape[0] < g_rover.shape[1]:
        txt = f"Not enough measurements, need at least {g_rover.shape[1]}, got {g_rover.shape[0]}"
        warn(txt)
        return None

    if g_rover.shape[0] != prd.shape[0]:
        txt = f"PRD measurements and rover geometry matrix are not the same length ({prd.shape[0]}, {g_rover.shape[0]})"
        warn(txt)
        return None

    if sv_model:
        K = len(constellation_table)
        geometry_matrix = np.full((K, 2), np.nan)
        Q_geometry_matrix = np.zeros((K*2, K*2))
        b_list = []
        q_b_list = []
        a_list = []
        q_a_list = []
        for gnss_id in np.unique(constellation_table):  # Iterate over each GNSS constellation
            const_mask = (constellation_table == gnss_id)
            const_prd = prd[:, const_mask]
            Q_const_prd = var_prd[:, const_mask]
            g_rover_extended, var_g_rover_extended = add_sv_model(g_rover, var_g_rover, elapsed_time,
                                                                  gnss_table[gnss_id])

            result = wtls_rotation(Y=const_prd, Q_y=Q_const_prd, G=g_rover_extended, Q_g=var_g_rover_extended, T=clock_model(elapsed_time),
                                   rotation_pairs=[((0, 1), (4, 5)), ((2, 3), (6, 7))], a_sign=-1.0, active_linear=None,
                                   a0=None, n_grid=72, tol=1e-6, max_iterations=50, variance_factor="posterior")

            const_geometry_matrix = result.phi
            idx = result.phi_index.flatten(order="F")  # position de vectorize(phi)[m] dans res.cov, -1 si inactif
            ok = idx >= 0
            const_Q_geometry_matrix = np.zeros((idx.size, idx.size))
            const_Q_geometry_matrix[np.ix_(ok, ok)] = result.cov[np.ix_(idx[ok], idx[ok])]

            const_angle_bias = result.a
            const_Q_angle_bias = result.var_a

            const_clock_bias_step = result.b
            const_Q_clock_bias_step = result.cov_b

            local_G, local_Q_g = new_g_from_sv_model(const_geometry_matrix, const_Q_geometry_matrix, elapsed_time, gnss_table[gnss_id])

            geometry_matrix[const_mask] = local_G
            sats = np.flatnonzero(const_mask)
            # indice local j + k_c*d  ->  indice global sats[j] + K*d
            idx = (np.arange(2)[:, None] * K + sats[None, :]).ravel()
            Q_geometry_matrix[np.ix_(idx, idx)] = local_Q_g

            b_list.append(const_clock_bias_step)
            q_b_list.append(const_Q_clock_bias_step)

            a_list.append(const_angle_bias)
            q_a_list.append(const_Q_angle_bias)
        angle_bias = np.mean(a_list)
        Q_angle_bias = np.sum(q_a_list) / len(q_a_list)**2

        clock_bias_step = np.median(b_list, axis=0)
        Q_clock_bias_step = utils.cov_mediane(q_b_list)

    else:
        result = wtls_rotation(Y=prd, Q_y=var_prd, G=g_rover, Q_g=var_g_rover, T=clock_model(elapsed_time),
                               rotation_pairs=[((0, 1), (2, 3))], a_sign=-1.0, active_linear=None, a0=None, n_grid=72,
                               tol=1e-6, max_iterations=50, variance_factor="posterior")

        geometry_matrix = result.phi
        idx = result.phi_index.flatten(order="F")  # position de vectorize(phi)[m] dans res.cov, -1 si inactif
        ok = idx >= 0
        Q_geometry_matrix = np.zeros((idx.size, idx.size))
        Q_geometry_matrix[np.ix_(ok, ok)] = result.cov[np.ix_(idx[ok], idx[ok])]

        angle_bias = result.a
        Q_angle_bias = result.var_a

        clock_bias_step = result.b
        Q_clock_bias_step = result.cov_b


    return geometry_matrix, Q_geometry_matrix, angle_bias, Q_angle_bias, clock_bias_step, Q_clock_bias_step


def compute(df: pd.DataFrame, dt: float, min_sv: int = 4, on_cp: bool = True, sv_model: bool = True,
            gnss_table: dict = DEFAULT_GNSS_TABLE, g_norm_tolerance: float = 10.0) -> pd.DataFrame:
    ## Clean up
    df = df.sort_values(by=["time", "gnss_id_rx1"]).reset_index(drop=True)

    ## Compute G_rover
    g_rover_df, var_g_rover_df = get_g_rover(df)

    ## Compute between epoch differences
    if on_cp:
        meas_col = "sd_cp"
    else:
        meas_col = "sd"

    prd_df, var_prd_df = get_between_epoch_prd(df, meas_col=meas_col, sigma_meas_col="sigma_prd")

    ## Compute geometry matrix for each windows of dt seconds
    report = {"time": [], "error": [], "txt": []} # Initialize report
    all_times = prd_df.index.values
    n_times_total = len(all_times)
    delta = np.timedelta64(dt, "s")
    end_index = 0
    for start_index in tqdm(range(n_times_total), desc="Computing geometry matrix", total=n_times_total - dt):
        t_start = all_times[start_index]
        t_end = t_start + delta

        # Find end of window of size dt seconds
        while end_index < n_times_total and all_times[end_index] < t_end:
            end_index += 1
        if end_index >= n_times_total:
            break

        # Extract window
        window_times = all_times[start_index:end_index]
        if len(window_times) == 0:
            continue

        # Extract GNSS observables
        at_epoch_prd_df = prd_df.iloc[start_index:end_index]
        at_epoch_var_prd_df = var_prd_df.iloc[start_index:end_index]

        # Extract G rover
        at_epoch_g_rover_np = g_rover_df.iloc[start_index:end_index].to_numpy()
        at_epoch_var_g_rover_np = var_g_rover_df.iloc[start_index:end_index].to_numpy()

        # Find SV that are valid along the entirety of the window
        mask_complete = at_epoch_prd_df.notna().all(axis=0)
        sv_list = at_epoch_prd_df.columns[mask_complete].tolist()

        # Extract used GNSS id table for sv model
        constellation_table = []
        for sv_id in sv_list:
            constellation_table.append(sv_id[:3])

        constellation_table = np.array(constellation_table)

        # Check if window is solvable
        if len(sv_list) <= min_sv or len(sv_list) < at_epoch_g_rover_np.shape[1]:
            txt = f"Could not compute geometry matrix at {t_start}-{t_end}: not enough measurements."
            report["time"].append(f"{t_start}-{t_end}")
            report["error"].append("not enough measurements")
            report["txt"].append(txt)
            warn(txt)
            continue

        # Extract PRD matrix with only valid SV
        at_epoch_prd_np = at_epoch_prd_df[sv_list].to_numpy()
        at_epoch_var_prd_np = at_epoch_var_prd_df[sv_list].to_numpy()

        # Extract timestamps in elapsed time format
        elapsed_time_np = bits.convert.time.utc_to_seconds(window_times) / np.timedelta64(1, "s")

        # Get rid of outliers
        if False:
            outliers_mask = find_outliers(prd=at_epoch_prd_np, g_rover=at_epoch_g_rover_np, elapsed_time=elapsed_time_np,
                                          constellation_table=constellation_table, gnss_table=gnss_table, sv_model=sv_model,
                                          tolerance=g_norm_tolerance)

            if outliers_mask.sum() < min_sv:
                txt = f"Could not compute geometry matrix at {t_start}-{t_end}: too many outliers."
                report["time"].append(f"{t_start}-{t_end}")
                report["error"].append("too many outliers")
                report["txt"].append(txt)
                warn(txt)
                continue

            # Delete outliers
            at_epoch_prd_np = at_epoch_prd_np[:, outliers_mask]
            at_epoch_var_prd_np = at_epoch_var_prd_np[:, outliers_mask]
            constellation_table = constellation_table[outliers_mask]
            sv_list = [x for x, m in zip(sv_list, outliers_mask) if m]

        # Compute the window
        try:
            geometry_matrix, Q_geometry_matrix, angle_bias, Q_angle_bias, clock_bias_step, Q_clock_bias_step = (
                compute_window(prd=at_epoch_prd_np, var_prd=at_epoch_var_prd_np,
                               g_rover=at_epoch_g_rover_np, var_g_rover=at_epoch_var_g_rover_np,
                               elapsed_time=elapsed_time_np,
                               constellation_table=constellation_table, gnss_table=gnss_table, sv_model=sv_model))
        except Exception as e:
            txt = f"Could not compute geometry matrix at {t_start}-{t_end}: {e}"
            report["time"].append(f"{t_start}-{t_end}")
            report["error"].append(e)
            report["txt"].append(txt)
            warn(txt)
            continue

        # Save data
        time_mask = df["time"] == window_times[-1]
        window_map = time_mask & (df["sv_id"].isin(sv_list))

        # Map SV line index in the window dataframe with corresponding id from sv_list
        sv_to_col = {sv_name: i for i, sv_name in enumerate(sv_list)} # map sv_name with sv_list id
        col_idx = df.loc[time_mask, "sv_id"].map(sv_to_col) # Map dataframe lines with corresponding id from sv_list
        valid = col_idx.notna() # Find valid SV
        sv_map_idx = col_idx[valid].astype(int) # Keep only valid SV

        # Compute baseline
        #at_epoch_sd_np = df.loc[window_map, "sd"].to_numpy().reshape(-1, 1)
        sd_vals = df.loc[window_map, "sd"].to_numpy()
        at_epoch_sd_np = sd_vals[np.argsort(sv_map_idx.to_numpy())].reshape(-1, 1)
        Q_at_epoch_sd_np = np.diag(df.loc[window_map, "sigma_prd"].to_numpy()**2)

        at_epoch_geometry_matrix = np.hstack((geometry_matrix, np.ones(geometry_matrix.shape[0]).reshape(-1, 1)))
        Q_at_epoch_geometry_matrix = np.hstack((Q_geometry_matrix, np.zeros((Q_geometry_matrix.shape[0], geometry_matrix.shape[0]))))
        Q_at_epoch_geometry_matrix = np.vstack((Q_at_epoch_geometry_matrix, np.zeros((geometry_matrix.shape[0], Q_at_epoch_geometry_matrix.shape[1]))))


        try:
            at_epoch_baseline_np, at_epoch_Q_baseline_np = utils.old_wtls(at_epoch_sd_np, Q_at_epoch_sd_np,
                                                                          at_epoch_geometry_matrix,
                                                                          Q_at_epoch_geometry_matrix)
            baseline_m = np.sqrt(at_epoch_baseline_np[0, 0]**2 + at_epoch_baseline_np[1, 0]**2)
        except:
            print("Could not compute baseline")
            at_epoch_baseline_np = np.array([[np.nan], [np.nan], [np.nan]])
            at_epoch_Q_baseline_np = np.diag(at_epoch_baseline_np.ravel())
        #single_difference = df.loc[window_map, "sd"]
        #G_local_final = np.hstack((geometry_matrix, np.ones(geometry_matrix.shape[0]).reshape(-1, 1)))
        #Q_G_local_final = np.hstack((Q_geometry_matrix, np.ones(geometry_matrix.shape[0]).reshape(-1, 1)))
        #baseline = wtls_partial_eiv(Y=single_difference, Q_y: np.ndarray, G=G_local_final, Q_g: np.ndarray, T: np.ndarray,
        #active: Optional[np.ndarray] = None,
        #groups: Optional[np.ndarray] = None, group_design: Optional[np.ndarray] = None,
        #reference_group = None,
        #threshold: float = 1e-4, max_iterations: int = 20,
        #variance_factor: str = "posterior", method: str = "auto",
        #corrected_cov: Optional[str] = None) -> PartialEIVResult:

        # G
        df.loc[window_map, "e_x"] = geometry_matrix[sv_map_idx.to_numpy(), 0]
        df.loc[window_map, "e_y"] = geometry_matrix[sv_map_idx.to_numpy(), 1]

        # Q_G
        #df.loc[window_map, "var_e_xx"] = Q_geometry_matrix[sv_map_idx.to_numpy(), 0, 0]
        #df.loc[window_map, "var_e_yy"] = Q_geometry_matrix[sv_map_idx.to_numpy(), 1, 1]
        #df.loc[window_map, "var_e_xy"] = Q_geometry_matrix[sv_map_idx.to_numpy(), 0, 1]

        # Clock bias
        df.loc[window_map, "b0"] = clock_bias_step[0]
        df.loc[window_map, "sigma_b0"] = np.sqrt(Q_clock_bias_step[0, 0])
        df.loc[window_map, "b1"] = clock_bias_step[1]
        df.loc[window_map, "sigma_b1"] = np.sqrt(Q_clock_bias_step[1, 1])
        df.loc[window_map, "b2"] = clock_bias_step[2]
        df.loc[window_map, "sigma_b2"] = np.sqrt(Q_clock_bias_step[2, 2])
        #df.loc[window_map, "clock_bias_step1"] = clock_bias_step1[-1, 0]
        #df.loc[window_map, "sigma_clock_bias_step1"] = np.sqrt(Q_clock_bias_step1[-1, -1])
        #df.loc[window_map, "clock_bias_step2"] = clock_bias_step2[-1, 0]
        #df.loc[window_map, "sigma_clock_bias_step2"] = np.sqrt(Q_clock_bias_step2[-1, -1])

        # Angle bias
        df.loc[window_map, "angle_bias"] = angle_bias
        df.loc[window_map, "sigma_angle_bias"] = np.sqrt(Q_angle_bias)

        # Baseline
        df.loc[window_map, "baseline_m"] = baseline_m
        df.loc[window_map, "bx_rx_m"] = at_epoch_baseline_np[0, 0]
        df.loc[window_map, "by_rx_m"] = at_epoch_baseline_np[1, 0]
        df.loc[window_map, "bb_rx_m"] = at_epoch_baseline_np[2, 0]
        df.loc[window_map, "cov_bxx_rx_m"] = at_epoch_Q_baseline_np[0, 0]
        df.loc[window_map, "cov_byy_rx_m"] = at_epoch_Q_baseline_np[1, 1]
        df.loc[window_map, "cov_bbb_rx_m"] = at_epoch_Q_baseline_np[2, 2]
        df.loc[window_map, "cov_bxy_rx_m"] = at_epoch_Q_baseline_np[0, 1]
        df.loc[window_map, "cov_bxb_rx_m"] = at_epoch_Q_baseline_np[0, 2]
        df.loc[window_map, "cov_byb_rx_m"] = at_epoch_Q_baseline_np[1, 2]


    return df, report

