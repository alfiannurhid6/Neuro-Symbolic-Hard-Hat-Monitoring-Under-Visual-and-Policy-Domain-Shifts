import csv,cv2
import math
import os
import time
from dataclasses import dataclass
from ultralytics import YOLO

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


def audit_scene(detections, image_shape, same_area_distance=0.20):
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

    # Rule 7: only a nearby bare head supports a person-level violation.
    violations = {
        head: min(detections[head].confidence, detections[nearest[head][0]].confidence)
        for head in nearby
    }

    # Rule 8: any person-level violation makes the image positive.
    safety_violation = int(bool(violations))
    violation_score = max(violations.values(), default=0.0)

    if safety_violation:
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


if __name__ == "__main__":
    confidence = 0.7
    same_area_distance = 0.40
    #### the domain shift here is the shift of the RULES WHERE in the case of Work area is AN EMERGENCY CASE
    ###+the emergency cases is defined as when all of the worker or should all uses helmet.
    Domain_list = [False, True]
    for Domain_shift in Domain_list: 
        shift_mode_ls = ['images', 'images_shift_light', 'images_shift_fog', 'images_shift_rain']
        for shift_mode in shift_mode_ls:
            home = os.getcwd()
            model_path = os.path.join(home, "best_model", "best.pt")
            data_path = os.path.join(home, "test")
            source_data_dir = os.path.join(data_path, shift_mode)
            label_dir = os.path.join(data_path, "rules_label")
            if not os.path.isdir(label_dir):
                label_dir = os.path.join(home, "rules_label")
            save_path = os.path.join(home, "test_result", "rule_audit", shift_mode )

            extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
            source_data_ls = sorted(
                name for name in os.listdir(source_data_dir)
                if name.lower().endswith(extensions)
                and os.path.isfile(os.path.join(source_data_dir, name))
            )
            if not source_data_ls:
                raise ValueError(f"No images found in {source_data_dir}")

            rule_labels = read_rule_labels(label_dir, source_data_ls)
            if Domain_shift: 
                for file_name, (idx, label) in rule_labels.items():
                    if label == 0:
                        rule_labels[file_name] = (idx, 1)
            model = YOLO(model_path)
            model_class_names = model.names
            names = model_class_names.values() if isinstance(model_class_names, dict) else model_class_names
            if not {"helmet", "head"}.issubset({name.strip().lower() for name in names}):
                raise ValueError(f"Expected YOLO classes 'helmet' and 'head', found {model_class_names}")

            os.makedirs(save_path, exist_ok=True)
            actual, predicted = [], []
            rule_times = []

            with (
                open(os.path.join(save_path, "rule_predictions.csv"), "w", newline="", encoding="utf-8") as scene_file,
                open(os.path.join(save_path, "predictions.csv"), "w", newline="", encoding="utf-8") as detection_file,
            ):
                scene_writer = csv.writer(scene_file)
                scene_writer.writerow([
                    "image", "label_row", "ground_truth", "safety_violation",
                    "violation_score", "reason", "work_area", "helmet_count", "head_count",
                    "nearby_head_count", "far_head_count", "prediction_ms", "rule_ms",
                ])
                detection_writer = csv.writer(detection_file)
                detection_writer.writerow([
                    "image", "box_id", "class", "confidence", "x_min", "y_min",
                    "x_max", "y_max", "rule_status", "nearest_helmet_id",
                    "distance_diagonal_fraction",
                    "violation_score",
                ])

                for img_name in source_data_ls:
                    img_path = os.path.join(source_data_dir, img_name)
                    img = cv2.imread(img_path)
                    if img is None:
                        raise ValueError(f"Could not read {img_path}")

                    start = time.perf_counter()
                    result = model.predict(img, imgsz=640, conf=confidence, verbose=False)[0]
                    detections = []
                    for box, score, class_id in zip(
                        result.boxes.xyxy.cpu().tolist(),
                        result.boxes.conf.cpu().tolist(),
                        result.boxes.cls.cpu().tolist(),
                    ):
                        class_name = result.names[int(class_id)]
                        detections.append(Detection(class_name, float(score), tuple(box)))
                    prediction_ms = (time.perf_counter() - start) * 1000

                    start = time.perf_counter()
                    audit = audit_scene(detections, img.shape, same_area_distance)
                    rule_ms = (time.perf_counter() - start) * 1000

                    label_row, expected = rule_labels[img_name]
                    prediction = audit["safety_violation"]
                    actual.append(expected)
                    predicted.append(prediction)
                    rule_times.append(rule_ms)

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
                            *detection.box, status, helmet_id, distance,
                            audit["violations"].get(index, ""),
                        ])
                        x1, y1, x2, y2 = map(round, detection.box)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            annotated, f"{detection.class_name} {detection.confidence:.2f}",
                            (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                        )

                    # Append a verdict banner below the original pixels and box coordinates.
                    banner_color = (25, 25, 160) if prediction else (30, 105, 30)
                    verdict = "SAFETY VIOLATION" if prediction else "NO VIOLATION"
                    height = annotated.shape[0]
                    annotated = cv2.copyMakeBorder(
                        annotated, 0, 32, 0, 0, cv2.BORDER_CONSTANT, value=banner_color
                    )
                    cv2.putText(
                        annotated, verdict, (8, height + 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA,
                    )
                    annotated_path = os.path.join(save_path, img_name)
                    if not cv2.imwrite(annotated_path, annotated):
                        raise OSError(f"Could not save {annotated_path}")

            metrics = calculate_rule_metrics(actual, predicted)
            metrics["confidence_threshold"] = confidence
            metrics["same_area_distance_diagonal_fraction"] = same_area_distance
            metrics["mean_rule_ms"] = sum(rule_times) / len(rule_times)
            with open(os.path.join(save_path, "rule_metrics.csv"), "w", newline="", encoding="utf-8") as metrics_file:
                writer = csv.DictWriter(metrics_file, fieldnames=list(metrics))
                writer.writeheader()
                writer.writerow(metrics)
            print('XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX')
            print(f'Evalution result on Domain : {shift_mode}')
            print('XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX')
            for key, value in metrics.items():
                print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
            print(f"Results saved in {save_path}")
