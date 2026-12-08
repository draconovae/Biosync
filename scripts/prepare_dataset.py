import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loaders import load_bidmc_record, generate_synthetic_coupled_trial


def main():
    parser = argparse.ArgumentParser(description="Prepare BioSync dataset from BIDMC or fallback.")
    parser.add_argument("--bidmc-dir", default=str(ROOT / "data" / "raw" / "bidmc"))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "processed" / "benchmark_summaries"))
    parser.add_argument("--fs", type=float, default=125.0)
    args = parser.parse_args()

    bidmc_path = Path(args.bidmc_dir)
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sig_files = sorted(bidmc_path.glob("bidmc_*_Signals.csv"))
    records = []

    if sig_files:
        for sig_file in sig_files[:10]:
            rec_id = sig_file.name.split("_")[1]
            resp, ref_peaks = load_bidmc_record(str(bidmc_path), rec_id)
            t = np.arange(len(resp)) / args.fs
            # Paired kinematic proxy (0.25 Hz cyclic arm task) for offline coupling tests
            motor_pos = np.sin(2.0 * np.pi * 0.25 * t)
            motor_vel = 2.0 * np.pi * 0.25 * np.cos(2.0 * np.pi * 0.25 * t)
            df_rec = pd.DataFrame({
                "time_s": t,
                "resp": resp,
                "motor_pos": motor_pos,
                "motor_vel": motor_vel,
                "source_type": "physionet_bidmc",
                "record_id": rec_id,
            })
            records.append(df_rec)
        print(f"Prepared {len(records)} real PhysioNet BIDMC records.")
    else:
        for idx, (rf, mf) in enumerate([(0.22, 0.22), (0.25, 0.25), (0.20, 0.40)], start=1):
            t, resp, motor_pos, motor_vel = generate_synthetic_coupled_trial(
                duration_s=60.0, fs=args.fs, resp_freq_hz=rf, motor_freq_hz=mf, seed=100 + idx
            )
            records.append(pd.DataFrame({
                "time_s": t,
                "resp": resp,
                "motor_pos": motor_pos,
                "motor_vel": motor_vel,
                "source_type": "synthetic_fallback",
                "record_id": f"sim_{idx:02d}",
            }))
        print(
            f"No BIDMC CSVs found in {bidmc_path}; generated {len(records)} "
            f"labeled synthetic_fallback sessions for pipeline testing."
        )

    out_csv = out_path / "bio_benchmark_sessions.csv"
    pd.concat(records, ignore_index=True).to_csv(out_csv, index=False)
    print(f"Saved dataset to {out_csv}")


if __name__ == "__main__":
    main()