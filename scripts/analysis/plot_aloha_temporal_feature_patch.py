"""Compare the first-eight command changes from pickup and background patches."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


METRICS = {
    "arm": "action_delta_vs_reference_right_arm_mae",
    "gripper": "action_delta_vs_reference_right_gripper_mae",
}
CONDITIONS = ["pre_background_contact", "pre_roi_contact"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    rows = pd.read_csv(args.metrics)
    selected = rows[rows.condition.isin(CONDITIONS)]
    per_path = selected.pivot(index=["source_reset_state_sha256", "case_id", "backbone"],
                              columns="condition", values=list(METRICS.values()))
    if per_path.empty or per_path.isna().any().any():
        raise ValueError("Each source path and backbone needs both patch conditions")

    per_reset = per_path.groupby(level=["source_reset_state_sha256", "backbone"]).mean()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    colors = {"GR00T": "#326c46", "Qwen": "#415b9d"}
    for axis, (name, column) in zip(axes, METRICS.items()):
        for index, (model, color) in enumerate(colors.items()):
            values = per_reset.xs(model, level="backbone")[column][CONDITIONS]
            x = [0 + .14 * index, 1 + .14 * index]
            axis.plot(x, values.to_numpy().T, color=color, alpha=.17, linewidth=.8)
            axis.plot(x, values.median(), "o-", color=color, linewidth=2.4, label=model)
            summaries.append({"model": model, "command": name, "physical_resets": len(values),
                              "background_median": values.iloc[:, 0].median(),
                              "pickup_region_median": values.iloc[:, 1].median(),
                              "pickup_region_larger_count": (values.iloc[:, 1] > values.iloc[:, 0]).sum()})
        axis.set_xticks([.07, 1.07], ["Background patch", "Cube and fingers patch"])
        axis.set_ylabel("Mean absolute command change (" + ("rad" if name == "arm" else "gripper units") + ")")
        axis.set_title(f"Donor {name}")
        if name == "gripper":
            axis.set_yscale("symlog", linthresh=0.001)
            axis.set_title("Donor gripper (log scale above 0.001)")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=.23)
    axes[0].legend(frameon=False)
    figure.suptitle("Changes to the first eight predicted commands\n"
                    "Thin lines show individual resets; thick lines connect medians", fontsize=13)
    figure.savefig(args.output / "pickup_vs_background.png", dpi=180)
    pd.DataFrame(summaries).to_csv(args.output / "reset_summary.csv", index=False)


if __name__ == "__main__":
    main()
