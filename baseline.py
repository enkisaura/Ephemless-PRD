import numpy as np
import pandas as pd
from tqdm import tqdm
from warnings import warn
import os

import utils


def compute_all(folder_path: str):
    for filename in tqdm(os.listdir(folder_path), desc=f"Computing folder {folder_path}"):
        filepath = os.path.join(folder_path, filename)
        if os.path.isfile(filepath) and not filename.startswith("report") and not filename.startswith("baseline"):
            try:
                df = pd.read_csv(filepath, parse_dates=["time"]) # Parse

                baseline = compute(df) # Compute Baseline

                # Save
                out_filename = f"baseline_{filename.split('.')[0]}.csv"
                out_filepath = os.path.join(folder_path, out_filename)
                baseline.to_csv(out_filepath)
            except Exception as e:
                print(f"Could not compute {filename}: {e}")


def compute(df:pd.DataFrame) -> pd.DataFrame:
    # Clean up
    df = df.copy()
    df = df.dropna(subset=["e_x", "e_y"], how="all")
    df = df.sort_values("time").reset_index(drop=True)

    baseline_pd_list = []
    for _, group in tqdm(df.groupby("time"), total=len(df["time"].unique()), desc="Computing baseline", leave=False):
        try:
            baseline_pd = compute_window(group)
        except Exception as e:
            txt = f"Could not compute baseline: {e}"
            warn(txt)
            continue
        baseline_pd_list.append(baseline_pd)

    return pd.concat(baseline_pd_list, ignore_index=True)


def compute_window(group:pd.DataFrame) -> pd.DataFrame:
    # SD measurements
    prd = group["sd"].to_numpy().reshape(-1, 1)
    Q_prd = np.diag(group["sigma_prd"].to_numpy() ** 2)

    # Geometry matrix
    ex = group["e_x"].to_numpy()
    ey = group["e_y"].to_numpy()
    G = np.vstack((ex, ey, np.ones_like(ex))).transpose()

    var_ex = group["var_e_xx"].to_numpy()
    var_ey = group["var_e_yy"].to_numpy()
    var_exy = group["var_e_xy"].to_numpy()
    z = np.zeros_like(var_ex)
    Q3 = np.stack([[var_ex, var_exy, z], [var_exy, var_ey, z], [z, z, z]]).transpose(2, 0, 1)
    Q_g = utils.Q3_to_Q2(Q3)
    #Q_g = np.vstack((var_ex, var_ey, np.zeros_like(var_ex))).transpose()

    baseline_estimate, cov_baseline_estimate = utils.wtls(prd, Q_prd, G, Q_g)

    # Save result
    baseline_dict = {}
    baseline_dict["time"] = [group["time"].iloc[0]]

    baseline_dict["bx_rx_m"] = [float(baseline_estimate[0][0])]
    baseline_dict["by_rx_m"] = [float(baseline_estimate[1][0])]
    baseline_dict["bb_rx_m"] = [float(baseline_estimate[-1][0])]
    baseline_dict["baseline_m"] = [float(np.linalg.norm(baseline_estimate[:2]))]

    baseline_dict["cov_bxx_rx_m"] = [float(cov_baseline_estimate[0][0])]
    baseline_dict["cov_byy_rx_m"] = [float(cov_baseline_estimate[1][1])]
    baseline_dict["cov_bbb_rx_m"] = [float(cov_baseline_estimate[2][2])]
    baseline_dict["cov_bxy_rx_m"] = [float(cov_baseline_estimate[0][1])]
    baseline_dict["cov_bxb_rx_m"] = [float(cov_baseline_estimate[0][2])]
    baseline_dict["cov_byb_rx_m"] = [float(cov_baseline_estimate[1][2])]

    return pd.DataFrame(baseline_dict)


if __name__ == "__main__":
    main_folder = "/home/enki/Ephemless-PRD"
    pickle_directory = "output"
    df_name = "g_df.csv"

    if True:
        compute_all(os.path.join(main_folder, pickle_directory))
    else:
        #df = pd.read_pickle(f"{pickle_directory}/{df_name}")
        df = pd.read_csv(f"{pickle_directory}/{df_name}", parse_dates=["time"])

        df = df.dropna(subset=["e_x", "e_y"], how="all")

        baseline = compute(df)

    print("All done !")