import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams['font.size'] = 15

def read_metrics(file_path, metrics):
    data = pd.read_excel(file_path, sheet_name="Sheet1")
    data.columns = data.columns.str.strip()
    columns = ["Images Domain", *metrics]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(f"{file_path} is missing columns: {', '.join(missing)}")

    data = data.loc[:, columns].dropna(subset=["Images Domain"]).copy()
    data["Images Domain"] = data["Images Domain"].str.strip()
    if data.empty or data["Images Domain"].duplicated().any():
        raise ValueError(f"Expected one row per image domain in {file_path}.")

    for metric in metrics:
        data[metric] = pd.to_numeric(data[metric], errors="coerce")
        if not data[metric].between(0, 1).all():
            raise ValueError(f"{metric} in {file_path} must contain scores from 0 to 1.")

    return data.set_index("Images Domain")


def compare_metrics(before_path, after_path, metrics):
    before = read_metrics(before_path, metrics)
    after = read_metrics(after_path, metrics)
    missing_before = after.index.difference(before.index).tolist()
    missing_after = before.index.difference(after.index).tolist()
    if missing_before or missing_after:
        raise ValueError(
            f"The image domains do not match. Missing at 0.70: {missing_before}. "
            f"Missing at 0.40: {missing_after}."
        )

    after = after.reindex(before.index)
    return before, after


def plot_comparison(before, after, title, save_path, show_plot=True):
    fig = plt.figure(figsize=(7.6, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[1, 0.12])
    axis = fig.add_subplot(grid[0, 0])
    legend_axis = fig.add_subplot(grid[1, 0])

    width = 0.36
    positions = list(range(len(before)))
    bars_before = axis.bar([x - width / 2 for x in positions], before, width=width,
                           color="#123563", label="Before (0.70)")
    bars_after = axis.bar([x + width / 2 for x in positions], after, width=width,
                          color="#8B1E2D", label="After (0.40)")
    axis.bar_label(bars_before, labels=[f"{value:.1%}" for value in before], fontsize=9, padding=4)
    axis.bar_label(bars_after, labels=[f"{value:.1%}" for value in after], fontsize=9, padding=4)

    change_pp = (after - before) * 100
    axis.set_xticks(positions, [f"{domain}\n{change:+.1f} pp"
                                for domain, change in change_pp.items()])
    axis.set_title(title)
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1.10)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)

    handles, labels = axis.get_legend_handles_labels()
    legend_axis.set_axis_off()
    legend_axis.legend(handles, labels, loc="center", ncol=2, frameon=False)
    fig.savefig(save_path, dpi=300)
    if show_plot:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    result_path = os.path.join(os.getcwd(), "matrix_result")
    object_detection_path = os.path.join(result_path, "bbox_matrics")
    rule_auditing_path = os.path.join(result_path, "Rule_matrics")

    object_conf_4 = os.path.join(object_detection_path, "Evaluation_Conf_4.xlsx")
    object_conf_7 = os.path.join(object_detection_path, "Evaluation_Conf_7.xlsx")
    rule_conf_4 = os.path.join(rule_auditing_path, "Evaluation_Conf_4.xlsx")
    rule_conf_7 = os.path.join(rule_auditing_path, "Evaluation_Conf_7.xlsx")

    missing = [path for path in (object_conf_7, object_conf_4, rule_conf_7, rule_conf_4)
               if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError("Missing input workbook(s):\n" + "\n".join(missing))

    object_before, object_after = compare_metrics(object_conf_7, object_conf_4, ["F1-Score"])
    rule_before, rule_after = compare_metrics(rule_conf_7, rule_conf_4, ["F1-Score", "Accuracy"])

    plots = [
        ("Object detection F1", "bbox_f1_adaptation.png",
         object_before["F1-Score"], object_after["F1-Score"]),
        ("Rule auditing F1", "rule_f1_adaptation.png",
         rule_before["F1-Score"], rule_after["F1-Score"]),
        ("Rule auditing accuracy", "rule_accuracy_adaptation.png",
         rule_before["Accuracy"], rule_after["Accuracy"]),
    ]
    for title, filename, before, after in plots:
        save_path = os.path.join(result_path, filename)
        plot_comparison(before, after, title, save_path)
        print(f"Plot saved to {save_path}")
