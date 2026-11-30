import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import parse


def full_analysis(main_folder: str, filename: str, gt_filepath: tuple,  dt: int=-18):
    data_filepath = os.path.join(main_folder, filename)
    report_filepath = os.path.join(main_folder, f"report_{filename}")
    baseline_filepath = os.path.join(main_folder, f"baseline_{filename}")

    # Parse
    #baseline_df = pd.read_csv(baseline_filepath)
    baseline_df = pd.read_csv(baseline_filepath)
    baseline_df = baseline_df.drop_duplicates(subset="time", keep="first")
    gt_df = parse.ground_truth(baseline_df, gt_filepath[0], gt_filepath[1], dt=dt)
    meas_df = pd.read_csv(data_filepath, parse_dates=["time"])

    #gt_df["baseline_m"] = 10 * gt_df["baseline_m"]

    print_baseline(gt_df)

    print_g(meas_df)

    report(report_filepath)

    plt.show()


def report(filepath: str):
    report_df = pd.read_csv(filepath)

    # Rebuild timestamps
    stripped_time = report_df["time"].str.split("-")
    report_df["time_start"] = stripped_time.str[:3].str.join("-")
    report_df["time_stop"] = stripped_time.str[-3:].str.join("-")
    report_df["time_start"] = pd.to_datetime(report_df["time_start"])
    report_df["time_stop"] = pd.to_datetime(report_df["time_stop"])

    # Count errors
    error_count = report_df["error"].value_counts()

    # Print analysis
    print("###################")
    print(f"Error report for {filepath}\n")
    print(f"Total error occurrences: {report_df.shape[0]}")
    print(f"Total error types: {error_count.shape[0]}")
    print(error_count)
    print("###################")

    plt.figure("Error reports")
    plt.scatter(report_df["time_stop"], report_df["error"])


def print_baseline(df: pd.DataFrame):
    df["3sigma"] = 3*np.sqrt(df["cov_bxx_rx_m"] + df["cov_byy_rx_m"])

    fig, ax = plt.subplots()
    ax.scatter(df["time"], df["baseline_m"], s=0.5)
    ax.fill_between(df["time"], df["baseline_m"] - df["3sigma"], df["baseline_m"] + df["3sigma"], alpha=0.3)

    if "baseline_m_gt" in df.columns:
        plt.plot(df["time"], df["baseline_m_gt"], linestyle="--")


def print_g(df: pd.DataFrame):
    plt.figure("Geometry matrix (e_x)")
    for sv_id in df["sv_id"].unique():
        mask = df["sv_id"] == sv_id
        plt.plot(df[mask]["time"], df[mask]["e_x"], label=sv_id)
    plt.legend()

    plt.figure("Geometry matrix (e_y)")
    for sv_id in df["sv_id"].unique():
        mask = df["sv_id"] == sv_id
        plt.plot(df[mask]["time"], df[mask]["e_y"], label=sv_id)
    plt.legend()


if __name__ == "__main__":
    main_folder = "output"
    filename = "sv_False_600_('3ms', '10ms').csv"

    gt_main_folder = "/home/enki/Documents/ephemless_data"
    runs = ["3ms", "10ms", "30ms"]
    gt_filename = "nmea_simulator.txt"
    run1 = runs[0]
    run2 = runs[1]
    skydel_dt = -18

    gt_filepath_rx1 = os.path.join(gt_main_folder, run1, gt_filename)
    gt_filepath_rx2 = os.path.join(gt_main_folder, run2, gt_filename)

    full_analysis(main_folder, filename, (gt_filepath_rx1, gt_filepath_rx2), dt=skydel_dt)