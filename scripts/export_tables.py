from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    tables_dir = ROOT / "outputs" / "tables"
    sim_csv = tables_dir / "closed_loop_simulation.csv"
    if not sim_csv.exists():
        print("Run simulate_closed_loop.py first.")
        return

    df = pd.read_csv(sim_csv)
    tex_path = tables_dir / "closed_loop_simulation.tex"
    df.to_latex(
        tex_path,
        index=False,
        caption="Simulated respiratory-motor coordination across control modes.",
        label="tab:biosync_sim",
    )
    print(f"Exported LaTeX table to {tex_path}")


if __name__ == "__main__":
    main()