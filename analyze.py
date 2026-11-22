import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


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



if __name__ == "__main__":
    main_folder = "output"
    filename = "sv_False_240_('3ms', '10ms').csv"

    data_filepath = os.path.join(main_folder, filename)
    report_filepath = os.path.join(main_folder, f"report_{filename}")

    report(report_filepath)

    plt.show()