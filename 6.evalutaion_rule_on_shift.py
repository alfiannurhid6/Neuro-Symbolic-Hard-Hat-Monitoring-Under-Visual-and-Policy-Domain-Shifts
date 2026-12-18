import csv,cv2
import math
import os
import time
from contextlib import ExitStack
from dataclasses import dataclass
from ultralytics import YOLO
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams['font.size'] = 15

@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    box: tuple

    @property
    def kind(self):
        return self.class_name.strip().lower()

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)


def audit_scene(detections, image_shape, same_area_distance=0.20, emergency=False):
    """Apply the dataset policy using center distances as image-diagonal fractions."""
    height, width = image_shape[:2]
    diagonal = math.hypot(width, height)
    if diagonal <= 0 or not 0 < same_area_distance <= 1:
        raise ValueError("Expected a valid image and a same-area distance in (0, 1].")

    # Rules 1 and 2: the detector's two classes supply helmet wearers and bare heads.
    helmets = [i for i, detection in enumerate(detections) if detection.kind == "helmet"]
    heads = [i for i, detection in enumerate(detections) if detection.kind == "head"]

    # Rule 3: any helmet wearer establishes a work area in the image.
    work_area = bool(helmets)
    # Rule 4: find the nearest helmet wearer for each bare head.
    nearest = {}
    if work_area:
        helmet_centers = [(helmet, detections[helmet].center) for helmet in helmets]
        for head in heads:
            head_center = detections[head].center
            distance, helmet = min(
                (math.dist(head_center, center) / diagonal, helmet)
                for helmet, center in helmet_centers
            )
            nearest[head] = (helmet, distance)

    # Rules 5 and 6: distinguish nearby bare heads from those outside the work area.
    nearby = {head for head, (_, distance) in nearest.items() if distance <= same_area_distance}
    far = nearest.keys() - nearby

    # A bare head anywhere is a violation under the emergency policy.
    if emergency:
        violations = {head: detections[head].confidence for head in heads}
    else:
        violations = {
            head: min(detections[head].confidence, detections[nearest[head][0]].confidence)
            for head in nearby
        }

    # Rule 8: any person-level violation makes the image positive.
    safety_violation = int(bool(violations))
    violation_score = max(violations.values(), default=0.0)

    if emergency:
        reason = "bare_head_emergency" if safety_violation else "no_bare_head_detected"
    elif safety_violation:
        reason = "bare_head_near_helmet"
    elif not work_area:
        # Rule 9: without a helmet wearer, the dataset policy assigns label 0.
        reason = "no_helmet_detected"
    else:
        # Rule 10: a work area without a nearby bare head also gets label 0.
        reason = "no_bare_head_near_helmet"

    return {
        "helmet_count": len(helmets),
        "head_count": len(heads),
        "nearby_head_count": len(nearby),
        "far_head_count": len(far),
        "work_area": work_area,
        "nearest": nearest,
        "violations": violations,
        "safety_violation": safety_violation,
        "violation_score": violation_score,
        "reason": reason,
    }


def read_rule_labels(label_dir, image_names):
    label_files = sorted(
        name for name in os.listdir(label_dir)
        if (name.lower().endswith(".txt") or name.lower() == "rules_label.csv")
        and os.path.isfile(os.path.join(label_dir, name))
    )
    if len(label_files) != 1:
        raise ValueError(
            f"Expected one rule label file in {label_dir}, found {len(label_files)}."
        )

    images_by_id = {}
    for name in image_names:
        image_id = os.path.splitext(name)[0]
        if image_id in images_by_id:
            raise ValueError(f"Multiple images have the same ID: {image_id!r}")
        images_by_id[image_id] = name

    labels = {}
    label_path = os.path.join(label_dir, label_files[0])
    with open(label_path, newline="", encoding="utf-8-sig") as label_file:
        for line_number, row in enumerate(csv.reader(label_file), start=1):
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) != 2:
                raise ValueError(f"Line {line_number}: expected label,image_id.")

            token, image_id = (value.strip() for value in row)
            if token not in {"0", "1"}:
                raise ValueError(f"Line {line_number}: label must be 0 or 1.")
            if image_id not in images_by_id:
                raise ValueError(f"Line {line_number}: unknown image ID {image_id!r}.")

            name = images_by_id[image_id]
            if name in labels:
                raise ValueError(f"Line {line_number}: duplicate label for {name!r}.")
            labels[name] = (len(labels) + 1, int(token))

    missing = sorted(name for name in images_by_id.values() if name not in labels)
    if missing:
        examples = ", ".join(missing[:5])
        raise ValueError(f"Missing rule labels for {len(missing)} images: {examples}")

    return labels

def calculate_rule_metrics(actual, predicted):
    counts = {pair: 0 for pair in ((1, 1), (0, 1), (1, 0), (0, 0))}
    for actual_label, predicted_label in zip(actual, predicted):
        counts[actual_label, predicted_label] += 1
    tp, fp, fn, tn = (counts[pair] for pair in ((1, 1), (0, 1), (1, 0), (0, 0)))

    return {
        "images": len(actual),
        "accuracy": (tp + tn) / len(actual),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def calculate_rule_change(normal_labels, emergency_labels):
    images = len(normal_labels)
    normal_violations = sum(normal_labels)
    emergency_violations = sum(emergency_labels)
    flips = [normal == 0 and emergency == 1
             for normal, emergency in zip(normal_labels, emergency_labels)]
    return {
        "normal_violations": normal_violations,
        "emergency_violations": emergency_violations,
        "normal_violation_rate_pct": 100 * normal_violations / images,
        "emergency_violation_rate_pct": 100 * emergency_violations / images,
        "violation_rate_change_pp": 100 * (emergency_violations - normal_violations) / images,
        "flips_0_to_1": sum(flips),
    }, flips


def plot_rule_change(drift_row, save_path, show_plot=True):
    source_confidence = drift_row["source_confidence_threshold"]
    adapted_confidence = drift_row["adapted_confidence_threshold"]
    series = [
        ("source", f"Source ({source_confidence:.2f})", "#456895"),
        ("adapted", f"Adapted ({adapted_confidence:.2f})", "#4C8C74"),
        ("rule_label", "Expected (rule labels)", "#D77635"),
    ]
    fig = plt.figure(figsize=(9.5, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.12])
    rate_axis = fig.add_subplot(grid[0, 0])
    change_axis = fig.add_subplot(grid[0, 1])
    legend_axis = fig.add_subplot(grid[1, :])

    width = 0.24
    for position, policy, shown_series in (
        (0, "normal", [series[0], series[2]]),
        (1, "emergency", series),
    ):
        center = (len(shown_series) - 1) / 2
        for index, (source, label, color) in enumerate(shown_series):
            rate = drift_row[f"{source}_{policy}_violation_rate_pct"]
            bars = rate_axis.bar(
                position + (index - center) * width, rate, width=width, color=color,
                label=label if policy == "emergency" else None,
            )
            rate_axis.bar_label(bars, labels=[f"{rate:.1f}%"], padding=4)

    rate_axis.set_title("Violation rate by policy")
    rate_axis.set_ylabel("Images flagged (%)")
    rate_axis.set_xticks([0, 1], ["Normal", "Emergency"])
    rate_axis.set_ylim(0, 112)

    changes = [drift_row[f"{source}_violation_rate_change_pp"] for source, _, _ in series]
    bars = change_axis.bar([0, 1, 2], changes, width=0.52, color=[color for _, _, color in series])
    change_axis.bar_label(bars, labels=[f"{change:+.1f} pp" for change in changes], padding=4)
    change_axis.axhline(0, color="#555555", linewidth=0.8)
    change_axis.set_title("Change from normal to emergency")
    change_axis.set_ylabel("Percentage points")
    change_axis.set_xticks([0, 1, 2], ["Source", "Adapted", "Expected"])
    change_axis.set_ylim(min(0, *changes) - 10, max(0, *changes) + 14)

    for axis in (rate_axis, change_axis):
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    handles, legend_labels = rate_axis.get_legend_handles_labels()
    legend_axis.set_axis_off()
    legend_axis.legend(handles, legend_labels, loc="center", ncol=3, frameon=False)
    fig.suptitle(
        f"Hard-hat policy shift on {drift_row['images']} test images\n"
        f"Both predicted changes use the normal policy at {source_confidence:.2f} as the baseline"
    )
    fig.savefig(save_path, dpi=300)
    if show_plot:
        plt.show()
    plt.close(fig)


def write_audit(scene_writer, detection_writer, save_path, img_name, img, detections,
                audit, label_row, expected, prediction_ms, rule_ms, policy):
    prediction = audit["safety_violation"]
    scene_writer.writerow([
        img_name, label_row, expected, prediction, audit["violation_score"],
        audit["reason"], int(audit["work_area"]), audit["helmet_count"],
        audit["head_count"], audit["nearby_head_count"], audit["far_head_count"],
        prediction_ms, rule_ms,
    ])

    annotated = img.copy()
    for index, detection in enumerate(detections):
        if detection.kind == "helmet":
            status, color = "helmet", (0, 200, 0)
        elif index in audit["violations"]:
            status, color = "violation", (0, 0, 255)
        elif detection.kind != "head":
            status, color = "outside_rule_classes", (190, 190, 190)
        elif audit["work_area"]:
            status, color = "head_far_from_helmet", (255, 180, 0)
        else:
            status, color = "head_without_work_area", (255, 180, 0)

        helmet_id, distance = audit["nearest"].get(index, ("", ""))
        detection_writer.writerow([
            img_name, index, detection.class_name, detection.confidence,
            *detection.box, status, helmet_id, distance, audit["violations"].get(index, ""),
        ])
        x1, y1, x2, y2 = map(round, detection.box)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated, f"{detection.class_name} {detection.confidence:.2f}",
            (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
        )

    banner_color = (25, 25, 160) if prediction else (30, 105, 30)
    verdict = "SAFETY VIOLATION" if prediction else "NO VIOLATION"
    height = annotated.shape[0]
    annotated = cv2.copyMakeBorder(
        annotated, 0, 32, 0, 0, cv2.BORDER_CONSTANT, value=banner_color
    )
    cv2.putText(
        annotated, f"{policy.upper()}: {verdict}", (8, height + 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
    )
    annotated_path = os.path.join(save_path, img_name)
    if not cv2.imwrite(annotated_path, annotated):
        raise OSError(f"Could not save {annotated_path}")


if __name__ == "__main__":
    confidence_thresholds = {"source": 0.70, "adapted": 0.40}
    same_area_distance = 0.40
    shift_mode = "images"
    home = os.getcwd()
    model_path = os.path.join(home, "best_model", "best.pt")
    data_path = os.path.join(home, "test")
    label_dir = os.path.join(data_path, "rules_label")
    if not os.path.isdir(label_dir):
        label_dir = os.path.join(home, "rules_label")
    audit_root = os.path.join(home, "test_result", "rule_audit")
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

    model = YOLO(model_path)
    model_class_names = model.names
    names = model_class_names.values() if isinstance(model_class_names, dict) else model_class_names
    if not {"helmet", "head"}.issubset({name.strip().lower() for name in names}):
        raise ValueError(f"Expected YOLO classes 'helmet' and 'head', found {model_class_names}")

    source_data_dir = os.path.join(data_path, shift_mode)
    source_data_ls = sorted(
        name for name in os.listdir(source_data_dir)
        if name.lower().endswith(extensions)
        and os.path.isfile(os.path.join(source_data_dir, name))
    )
    if not source_data_ls:
        raise ValueError(f"No images found in {source_data_dir}")

    normal_rule_labels = read_rule_labels(label_dir, source_data_ls)
    emergency_rule_labels = {
        name: (label_row, 1 if label == 0 else label)
        for name, (label_row, label) in normal_rule_labels.items()
    }
    rule_labels = {"normal": normal_rule_labels, "emergency": emergency_rule_labels}

    save_path = os.path.join(audit_root, shift_mode)
    prediction_paths = {"source": save_path, "adapted": os.path.join(save_path, "adapted")}
    run_paths = {
        (prediction, policy): path if policy == "normal" else os.path.join(path, "emergency")
        for prediction, path in prediction_paths.items()
        for policy in rule_labels
    }
    predicted = {run: [] for run in run_paths}
    actual = {policy: [labels[name][1] for name in source_data_ls]
              for policy, labels in rule_labels.items()}
    rule_times = {run: [] for run in run_paths}

    with ExitStack() as stack:
        scene_writers = {}
        detection_writers = {}
        for run, policy_path in run_paths.items():
            os.makedirs(policy_path, exist_ok=True)
            scene_file = stack.enter_context(open(
                os.path.join(policy_path, "rule_predictions.csv"), "w", newline="", encoding="utf-8"
            ))
            detection_file = stack.enter_context(open(
                os.path.join(policy_path, "predictions.csv"), "w", newline="", encoding="utf-8"
            ))
            scene_writers[run] = csv.writer(scene_file)
            scene_writers[run].writerow([
                "image", "label_row", "ground_truth", "safety_violation",
                "violation_score", "reason", "work_area", "helmet_count", "head_count",
                "nearby_head_count", "far_head_count", "prediction_ms", "rule_ms",
            ])
            detection_writers[run] = csv.writer(detection_file)
            detection_writers[run].writerow([
                "image", "box_id", "class", "confidence", "x_min", "y_min",
                "x_max", "y_max", "rule_status", "nearest_helmet_id",
                "distance_diagonal_fraction", "violation_score",
            ])

        for img_name in source_data_ls:
            img_path = os.path.join(source_data_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                raise ValueError(f"Could not read {img_path}")

            start = time.perf_counter()
            result = model.predict(img, imgsz=640, conf=min(confidence_thresholds.values()), verbose=False)[0]
            detections = []
            for box, score, class_id in zip(
                result.boxes.xyxy.cpu().tolist(),
                result.boxes.conf.cpu().tolist(),
                result.boxes.cls.cpu().tolist(),
            ):
                class_name = result.names[int(class_id)]
                detections.append(Detection(class_name, float(score), tuple(box)))
            prediction_ms = (time.perf_counter() - start) * 1000

            # Both cutoffs use the same detector pass and candidate boxes.
            detections_by_threshold = {
                name: [detection for detection in detections if detection.confidence >= cutoff]
                for name, cutoff in confidence_thresholds.items()
            }
            for run, policy_path in run_paths.items():
                prediction, policy = run
                selected = detections_by_threshold[prediction]
                emergency = policy == "emergency"
                label_row, expected = rule_labels[policy][img_name]
                start = time.perf_counter()
                audit = audit_scene(selected, img.shape, same_area_distance, emergency=emergency)
                rule_ms = (time.perf_counter() - start) * 1000

                predicted[run].append(audit["safety_violation"])
                rule_times[run].append(rule_ms)
                write_audit(
                    scene_writers[run], detection_writers[run], policy_path, img_name,
                    img, selected, audit, label_row,
                    expected, prediction_ms, rule_ms, policy,
                )

    for run, policy_path in run_paths.items():
        prediction, policy = run
        metrics = calculate_rule_metrics(actual[policy], predicted[run])
        metrics["prediction"] = prediction
        metrics["policy"] = policy
        metrics["ground_truth_source"] = "flipped_rules_label" if policy == "emergency" else "rules_label"
        metrics["confidence_threshold"] = confidence_thresholds[prediction]
        metrics["same_area_distance_diagonal_fraction"] = same_area_distance
        metrics["mean_rule_ms"] = sum(rule_times[run]) / len(rule_times[run])
        with open(os.path.join(policy_path, "rule_metrics.csv"), "w", newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=list(metrics))
            writer.writeheader()
            writer.writerow(metrics)
        print(f"{prediction.capitalize()} results at {confidence_thresholds[prediction]:.2f} under the {policy} policy")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
        print(f"Results saved in {policy_path}")

    label_change, label_flips = calculate_rule_change(actual["normal"], actual["emergency"])
    drift_row = {
        "domain": shift_mode,
        "images": len(source_data_ls),
        "source_confidence_threshold": confidence_thresholds["source"],
        "adapted_confidence_threshold": confidence_thresholds["adapted"],
        "same_area_distance_diagonal_fraction": same_area_distance,
        **{f"rule_label_{name}": value for name, value in label_change.items()},
    }
    for prediction in confidence_thresholds:
        # Compare each emergency prediction with the same normal source prediction.
        change, predicted_flips = calculate_rule_change(
            predicted["source", "normal"], predicted[prediction, "emergency"]
        )
        drift_row.update({
            f"{prediction}_{name}": value for name, value in change.items()
            if prediction == "source" or not name.startswith("normal_")
        })
        flips = calculate_rule_metrics(label_flips, predicted_flips)
        drift_row[f"{prediction}_correctly_detected_flips"] = flips["tp"]
        drift_row[f"{prediction}_false_flips"] = flips["fp"]
        drift_row[f"{prediction}_missed_flips"] = flips["fn"]
        drift_row[f"{prediction}_flip_f1"] = flips["f1"]
        print(f"{prediction.capitalize()} normal-to-emergency change: "
              f"{change['violation_rate_change_pp']:+.2f} pp")
    drift_row["emergency_adaptation_gain_pp"] = (
        drift_row["adapted_violation_rate_change_pp"] - drift_row["source_violation_rate_change_pp"]
    )
    print(f"Expected normal-to-emergency change: {label_change['violation_rate_change_pp']:+.2f} pp")

    drift_path = os.path.join(audit_root, "rule_drift_summary.csv")
    with open(drift_path, "w", newline="", encoding="utf-8") as drift_file:
        writer = csv.DictWriter(drift_file, fieldnames=list(drift_row))
        writer.writeheader()
        writer.writerow(drift_row)
    print(f"Rule drift summary saved in {drift_path}")
    plot_path = os.path.join(audit_root, "rule_drift_change.png")
    plot_rule_change(drift_row, plot_path)
    print(f"Rule drift plot saved in {plot_path}")
