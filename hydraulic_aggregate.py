#!/usr/bin/env python3
"""
Run this LOCALLY (on your own computer) after downloading and extracting
the Hydraulic Systems zip from UCI (dataset ID 447).

Usage:
    python hydraulic_aggregate.py /path/to/extracted/folder

It expects the extracted folder to contain the raw sensor .txt files
(PS1.txt ... PS6.txt, EPS1.txt, FS1.txt, FS2.txt, TS1.txt ... TS4.txt,
VS1.txt, CE.txt, CP.txt, SE.txt) and profile.txt (the fault labels).

Output: hydraulic_features.csv in the same folder, with one row per
cycle: aggregated stats (mean/std/min/max/slope) for every sensor,
plus the four fault-type labels from profile.txt. This file is small
(a few hundred KB) and safe to upload back to the chat.
"""
import sys
import os
import numpy as np
import pandas as pd

SENSOR_FILES = [
    "PS1", "PS2", "PS3", "PS4", "PS5", "PS6",  # pressure, 100 Hz
    "EPS1",                                      # motor power, 100 Hz
    "FS1", "FS2",                                # volume flow, 10 Hz
    "TS1", "TS2", "TS3", "TS4",                  # temperature, 1 Hz
    "VS1",                                        # vibration, 1 Hz
    "CE", "CP", "SE",                             # efficiency measures, 1 Hz
]

LABEL_COLS = ["cooler_condition", "valve_condition", "pump_leakage",
              "accumulator_pressure", "stable_flag"]


def load_sensor(path):
    # UCI hydraulic files are tab-separated, no header, one row per cycle
    return pd.read_csv(path, sep="\t", header=None)


def slope(row):
    x = np.arange(len(row))
    y = row.values
    if np.all(y == y[0]):
        return 0.0
    return np.polyfit(x, y, 1)[0]


def aggregate_sensor(df, name):
    stats = pd.DataFrame({
        f"{name}_mean": df.mean(axis=1),
        f"{name}_std": df.std(axis=1),
        f"{name}_min": df.min(axis=1),
        f"{name}_max": df.max(axis=1),
        f"{name}_slope": df.apply(slope, axis=1),
    })
    return stats


def main():
    if len(sys.argv) != 2:
        print("Usage: python hydraulic_aggregate.py /path/to/extracted/folder")
        sys.exit(1)

    folder = sys.argv[1]
    feature_frames = []

    for name in SENSOR_FILES:
        fpath = os.path.join(folder, f"{name}.txt")
        if not os.path.exists(fpath):
            print(f"WARNING: {fpath} not found, skipping {name}")
            continue
        print(f"Loading {name}.txt ...")
        df = load_sensor(fpath)
        feature_frames.append(aggregate_sensor(df, name))

    features = pd.concat(feature_frames, axis=1)

    # Derived differential features mentioned in the proposal
    if "PS1_mean" in features and "PS6_mean" in features:
        features["pressure_diff_PS1_PS6"] = features["PS1_mean"] - features["PS6_mean"]
    if {"TS1_mean", "TS4_mean"}.issubset(features.columns):
        features["temp_diff_TS1_TS4"] = features["TS1_mean"] - features["TS4_mean"]

    # Labels
    profile_path = os.path.join(folder, "profile.txt")
    labels = pd.read_csv(profile_path, sep="\t", header=None)
    labels.columns = LABEL_COLS

    out = pd.concat([features, labels], axis=1)
    out_path = os.path.join(folder, "hydraulic_features.csv")
    out.to_csv(out_path, index=False)
    print(f"\nDone. Wrote {out.shape[0]} rows x {out.shape[1]} columns to:")
    print(out_path)
    print("\nUpload this CSV back to the chat to continue with EDA and modeling.")


if __name__ == "__main__":
    main()
