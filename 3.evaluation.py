import os, time, cv2
import numpy as np
import csv

from ultralytics import YOLO

def read_labels(label_path, width, height):
    boxes = []
    with open(label_path, encoding="utf-8") as label_file:
        for line in label_file:
            if line.strip():
                _, x, y, w, h = map(float, line.split())
                boxes.append([
                    (x - w / 2) * width,
                    (y - h / 2) * height,
                    (x + w / 2) * width,
                    (y + h / 2) * height,
                ])
    return np.asarray(boxes, dtype=float).reshape(-1, 4)

def box_iou(box, boxes):
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.maximum(bottom_right - top_left, 0).prod(axis=1)
    box_area = (box[2:] - box[:2]).prod()
    other_areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    union = box_area + other_areas - intersection
    return intersection / np.maximum(union, 1e-12)


def match_predictions(predictions, labels, iou_threshold):
    matched = [np.zeros(len(boxes), dtype=bool) for boxes in labels]
    hits = np.zeros(len(predictions), dtype=bool)

    for rank, (_, image_id, box) in enumerate(predictions):
        available = np.flatnonzero(~matched[image_id])
        if not available.size:
            continue

        overlaps = box_iou(box, labels[image_id][available])
        best = overlaps.argmax()
        if overlaps[best] >= iou_threshold:
            hits[rank] = True
            matched[image_id][available[best]] = True

    return hits

def average_precision(hits, label_count):
    true_positives = np.cumsum(hits)
    recall = true_positives / label_count
    precision = true_positives / np.arange(1, len(hits) + 1)
    return float(np.mean([
        precision[recall >= level].max(initial=0.0)
        for level in np.linspace(0, 1, 101)
    ]))


def calculate_metrics(predictions, labels, confidence, prediction_times):
    label_count = sum(len(boxes) for boxes in labels)
    if label_count == 0:
        raise ValueError("The test labels contain no ground-truth products.")

    ranked = sorted(predictions, key=lambda prediction: prediction[0], reverse=True)
    hits_at_50 = match_predictions(ranked, labels, 0.50)
    keep = np.array([score >= confidence for score, _, _ in ranked], dtype=bool)

    tp = int(hits_at_50[keep].sum())
    fp = int(keep.sum()) - tp
    fn = label_count - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / label_count
    f1 = 2 * tp / (2 * tp + fp + fn)

    label_counts = np.asarray([len(boxes) for boxes in labels])
    prediction_counts = np.bincount(
        [image_id for score, image_id, _ in ranked if score >= confidence],
        minlength=len(labels),
    )

    ap50 = average_precision(hits_at_50, label_count)
    aps = [ap50]
    for iou_threshold in np.linspace(0.55, 0.95, 9):
        hits = match_predictions(ranked, labels, iou_threshold)
        aps.append(average_precision(hits, label_count))

    return {"images": len(labels),"ground_truth_products": label_count,"confidence": confidence,"matching_iou": 0.50,"precision": precision,"recall": recall,"f1": f1,"mAP50": ap50,"mAP50_95": float(np.mean(aps)),"true_positives": tp,"false_positives": fp,"false_negatives": fn,"count_mae": float(np.mean(np.abs(prediction_counts - label_counts))),"mean_prediction_ms": float(np.mean(prediction_times) * 1000),}


if __name__ == "__main__": 
    confidence = 0.4
    model_path = os.path.join(os.getcwd(), "best_model", "best.pt")
    model = YOLO(model_path)
    shift_mode_ls = ['images_shift_fog']
    for shift_mode in shift_mode_ls: 
        save_path = os.path.join(os.getcwd(), "test_result", shift_mode)
        data_path = os.path.join(os.getcwd(), "test")
        source_data_dir = os.path.join(data_path, shift_mode)
        label_dir = os.path.join(data_path, "labels")
        image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
        source_data_ls = sorted(img_name for img_name in os.listdir(source_data_dir)if img_name.lower().endswith(image_extensions)and os.path.isfile(os.path.join(source_data_dir, img_name)))
        color_classes = [(255, 180, 0),(0, 0, 255)]
        if not source_data_ls:
            raise ValueError(f"No images found in {source_data_dir}")
        os.makedirs(save_path, exist_ok=True)
        predictions = []
        labels = []
        prediction_times = []
        with open(os.path.join(save_path, "predictions.csv"), "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["image", "class", "confidence", "x_min", "y_min", "x_max", "y_max"])
            for image_id, img_name in enumerate(source_data_ls):
                img_path = os.path.join(source_data_dir, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    raise ValueError(f"Could not open {img_path}")
                height, width = img.shape[:2]
                label_name = os.path.splitext(img_name)[0] + ".txt"
                labels.append(read_labels(os.path.join(label_dir, label_name), width, height))
                # Collect low-confidence boxes for the ranked mAP calculation.
                start = time.perf_counter()
                result = model.predict(img, imgsz=640, conf=0.001, verbose=False)[0]
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                prediction_times.append(time.perf_counter() - start)
                class_ids = result.boxes.cls.int().cpu().tolist()
                annotated = img.copy()
                for box, score, class_id in zip(boxes, scores, class_ids):
                    score = float(score)
                    predictions.append((score, image_id, box))
                    if score < confidence:
                        continue
                    label = result.names[class_id]
                    color = color_classes[class_id]
                    writer.writerow([img_name, label, score, *map(float, box)])
                    x_min, y_min, x_max, y_max = map(int, np.rint(box))
                    cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), color, 2)
                    cv2.putText(annotated,f"{label} {score:.2f}",(x_min, max(12, y_min - 4)),cv2.FONT_HERSHEY_SIMPLEX,0.45,color,1,cv2.LINE_AA,)
                annotated_path = os.path.join(save_path, img_name)
                if not cv2.imwrite(annotated_path, annotated):
                    raise OSError(f"Could not save {annotated_path}")
        metrics = calculate_metrics(predictions, labels, confidence, prediction_times)
        with open(os.path.join(save_path, "metrics.csv"), "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(metrics))
            writer.writeheader()
            writer.writerow(metrics)
        print('XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX')
        print(f'Evalution result on Domain : {shift_mode}')
        print('XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX')
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")
        print(f"Results saved in {save_path}")
