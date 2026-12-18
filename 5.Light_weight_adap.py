import csv, cv2, os
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams['font.size'] = 15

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


def match_predictions(boxes, labels):
    # The caller sorts boxes by confidence before matching.
    matched = np.zeros(len(labels), dtype=bool)
    hits = np.zeros(len(boxes), dtype=bool)
    for index, box in enumerate(boxes):
        available = np.flatnonzero(~matched)
        if not available.size:
            break
        overlaps = box_iou(box, labels[available])
        best = overlaps.argmax()
        if overlaps[best] >= 0.50:
            matched[available[best]] = True
            hits[index] = True
    return hits


def letterbox(img, imgsz, cv2):
    height, width = img.shape[:2]
    scale = imgsz / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    x = (imgsz - new_width) // 2
    y = (imgsz - new_height) // 2

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[y:y + new_height, x:x + new_width] = cv2.resize(img, (new_width, new_height))
    content = [x, y, x + new_width, y + new_height]
    box_scale = np.array([new_width / width, new_height / height] * 2)
    return canvas, content, box_scale


def pool_features(feature_map, boxes, imgsz):
    # Convert pixel boxes to feature-map regions, then average each channel.
    _, height, width = feature_map.shape
    scale = np.array([width, height, width, height]) / imgsz
    boxes = boxes * scale
    x1 = np.clip(np.floor(boxes[:, 0]).astype(int), 0, width - 1)
    y1 = np.clip(np.floor(boxes[:, 1]).astype(int), 0, height - 1)
    x2 = np.clip(np.ceil(boxes[:, 2]).astype(int), x1 + 1, width)
    y2 = np.clip(np.ceil(boxes[:, 3]).astype(int), y1 + 1, height)

    integral = np.pad(feature_map, ((0, 0), (1, 0), (1, 0)))
    integral = integral.cumsum(axis=1, dtype=np.float64).cumsum(axis=2)
    sums = integral[:, y2, x2] - integral[:, y1, x2]
    sums -= integral[:, y2, x1] - integral[:, y1, x1]
    vectors = (sums / ((y2 - y1) * (x2 - x1))).T
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


def collect_features(
    model, image_dir, image_names, label_dir, thresholds, imgsz, max_det, device, cv2, torch
):
    captured = []

    def capture_features(_layer, inputs):
        maps = inputs[0]
        highest_resolution = max(maps, key=lambda feature: feature.shape[-2] * feature.shape[-1])
        captured.append(highest_resolution[0].detach())

    # Read the input feature map of the native YOLOv8 Detect head.
    detector = model.model
    detector.to(device).float().eval()
    detect_head = detector.model[-1]
    image_features = []
    object_features = []
    confidence_scores = []
    prediction_hits = []
    label_count = 0

    for index, img_name in enumerate(image_names, 1):
        img_path = os.path.join(image_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Could not open {img_path}")

        canvas, content, box_scale = letterbox(img, imgsz, cv2)
        result = model.predict(
            canvas, imgsz=imgsz, conf=0.001, device=device,
            max_det=max_det, verbose=False,
        )[0]
        scores = result.boxes.conf.cpu().numpy()
        order = np.argsort(-scores, kind="stable")
        scores = scores[order]
        boxes = result.boxes.xyxy.cpu().numpy()[order]
        keep = scores >= min(thresholds)
        scores, boxes = scores[keep], boxes[keep]

        rgb = canvas[:, :, ::-1].copy()
        image_tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        image_tensor = image_tensor.to(device=device, dtype=torch.float32) / 255
        hook = detect_head.register_forward_pre_hook(capture_features)
        try:
            with torch.inference_mode():
                detector(image_tensor)
            if len(captured) != 1:
                raise RuntimeError("Could not capture one feature map from the YOLOv8 Detect head.")
            feature_map = captured.pop().float().cpu().numpy()
        finally:
            hook.remove()

        # First vector describes the whole image content. The others describe detections.
        regions = np.vstack((content, boxes))
        features = pool_features(feature_map, regions, imgsz)
        image_features.append(features[0])
        object_features.append(features[1:])
        confidence_scores.append(scores)

        if label_dir is not None:
            height, width = img.shape[:2]
            label_name = os.path.splitext(img_name)[0] + ".txt"
            labels = read_labels(os.path.join(label_dir, label_name), width, height)
            labels = labels * box_scale + np.array(content[:2] * 2)
            prediction_hits.append(match_predictions(boxes, labels))
            label_count += len(labels)

        if index % 25 == 0 or index == len(image_names):
            print(f"{os.path.basename(image_dir)}: {index}/{len(image_names)} images")

    return {
        "image_features": np.stack(image_features),
        "object_features": np.concatenate(object_features),
        "scores": np.concatenate(confidence_scores),
        "hits": np.concatenate(prediction_hits) if prediction_hits else None,
        "label_count": label_count,
    }


def squared_distances(first, second):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    distances = (first ** 2).sum(axis=1)[:, None] + (second ** 2).sum(axis=1)
    distances -= 2 * (first @ second.T)
    return np.maximum(distances, 0.0)


def kernel_bandwidth(features_by_domain, rng):
    # Use one shared kernel per feature type across both cutoffs and all domains.
    samples = []
    for features in features_by_domain.values():
        if len(features):
            indices = rng.permutation(len(features))[:256]
            samples.append(features[indices])
    if not samples:
        return 1.0

    sample = np.concatenate(samples)
    distances = squared_distances(sample, sample)
    distances = distances[np.triu_indices(len(sample), k=1)]
    positive = distances[distances > 1e-12]
    return float(np.sqrt(np.median(positive))) if positive.size else 1.0


def calculate_mmd(first, second, bandwidth):
    # Biased RBF MMD squared, including the within-sample diagonal.
    if not len(first) or not len(second):
        return float("nan")

    scale = 2 * bandwidth ** 2
    first_mean = np.exp(-squared_distances(first, first) / scale).mean()
    second_mean = np.exp(-squared_distances(second, second) / scale).mean()
    cross_mean = np.exp(-squared_distances(first, second) / scale).mean()
    return max(0.0, float(first_mean + second_mean - 2 * cross_mean))


def detection_f1(data, confidence):
    if data["hits"] is None or data["label_count"] == 0:
        return float("nan")
    keep = data["scores"] >= confidence
    true_positives = data["hits"][keep].sum()
    return float(2 * true_positives / (keep.sum() + data["label_count"]))


def compare_domains(data_by_domain, source_domain, thresholds, max_features, seed):
    rng = np.random.default_rng(seed)
    object_features = {name: data["object_features"] for name, data in data_by_domain.items()}
    image_features = {name: data["image_features"] for name, data in data_by_domain.items()}
    object_bandwidth = kernel_bandwidth(object_features, rng)
    image_bandwidth = kernel_bandwidth(image_features, rng)
    shuffled = {name: rng.permutation(len(features)) for name, features in object_features.items()}
    rows = []

    for domain, data in data_by_domain.items():
        if domain == source_domain:
            continue
        image_mmd = calculate_mmd(image_features[source_domain], image_features[domain], image_bandwidth)

        for confidence in thresholds:
            source_order = shuffled[source_domain]
            target_order = shuffled[domain]
            source_keep = data_by_domain[source_domain]["scores"][source_order] >= thresholds[0]
            target_keep = data["scores"][target_order] >= confidence
            # Use equal sample sizes for the biased estimate across target thresholds.
            highest_target = (data["scores"] >= max(thresholds)).sum()
            sample_count = min(max_features, int(source_keep.sum()), int(highest_target))
            # Keep a valid lower-threshold result even if the higher cutoff retains zero boxes.
            if sample_count == 0:
                sample_count = min(max_features, int(source_keep.sum()), int(target_keep.sum()))
            source_sample = object_features[source_domain][source_order[source_keep][:sample_count]]
            target_sample = object_features[domain][target_order[target_keep][:sample_count]]

            rows.append({
                "source_domain": source_domain,
                "target_domain": domain,
                "source_confidence": thresholds[0],
                "target_confidence": confidence,
                "source_retained_boxes": int(source_keep.sum()),
                "target_retained_boxes": int(target_keep.sum()),
                "boxes_sampled_per_domain": sample_count,
                "images_per_domain": len(image_features[domain]),
                "object_mmd_squared": calculate_mmd(source_sample, target_sample, object_bandwidth),
                "image_mmd_squared": image_mmd,
                "target_detection_f1_iou50": detection_f1(data, confidence),
                "object_rbf_bandwidth": object_bandwidth,
                "image_rbf_bandwidth": image_bandwidth,
            })
    return rows


def plot_results(rows, source_domain, thresholds, save_path, show_plot=True):
    domains = list(dict.fromkeys(row["target_domain"] for row in rows))
    labels = [name.removeprefix("images_shift_").replace("_", " ").title() for name in domains]
    has_f1 = any(np.isfinite(row["target_detection_f1_iou50"]) for row in rows)
    panels = 3 if has_f1 else 2
    fig = plt.figure(figsize=(4.4 * panels, 4.5), layout="constrained")
    grid = fig.add_gridspec(2, panels, height_ratios=[1, 0.12])
    axes = [fig.add_subplot(grid[0, index]) for index in range(panels)]
    positions = np.arange(len(domains))
    colors = ["#456895", "#D77635", "#4C8C74"]
    bar_spacing = 0.72 / len(thresholds)
    rows_by_key = {(row["target_domain"], row["target_confidence"]): row for row in rows}

    metrics = [
        ("object_mmd_squared", "Retained detection features", "RBF MMD²"),
        ("image_mmd_squared", "Full-image features (control)", "RBF MMD²"),
    ]
    if has_f1:
        metrics.append(("target_detection_f1_iou50", "Target detection quality", "F1 at IoU 0.50"))

    for axis, (metric, title, ylabel) in zip(axes, metrics):
        for index, confidence in enumerate(thresholds):
            values = [rows_by_key[(domain, confidence)][metric] for domain in domains]
            x = positions + (index - (len(thresholds) - 1) / 2) * bar_spacing
            color = colors[index % len(colors)]
            axis.bar(x, values, width=bar_spacing * 0.94, color=color, label=f"Target {confidence:g}")
            for position, value in zip(x, values):
                label = f"{value:.3g}" if np.isfinite(value) else "N/A"
                axis.annotate(label, (position, value if np.isfinite(value) else 0),
                              xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xticks(positions, labels)
        axis.set_ylim(bottom=0)
        axis.margins(y=0.22)
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    legend_axis = fig.add_subplot(grid[1, :])
    legend_axis.set_axis_off()
    legend_axis.legend(handles, legend_labels, loc="center", ncol=len(thresholds), frameon=False)
    fig.suptitle(f"Frozen YOLOv8 domain comparison  |  Source: {source_domain} at {thresholds[0]:.2f}")
    fig.savefig(save_path, dpi=200)
    if show_plot:
        plt.show()
    plt.close(fig)


def run_mmd_evaluation(
    model_path, data_path, save_path, shift_mode_ls, thresholds,
    imgsz=640, max_det=300, max_features=1000, seed=42, device=None, show_plot=True,
):
    if len(set(shift_mode_ls)) != len(shift_mode_ls) or len(shift_mode_ls) < 2:
        raise ValueError("Provide one source and at least one distinct target folder.")
    if len(thresholds) < 2 or len(set(thresholds)) != len(thresholds):
        raise ValueError("Provide at least two distinct confidence thresholds.")
    if not all(0.001 < confidence < 1 for confidence in thresholds):
        raise ValueError("Each confidence threshold must be greater than 0.001 and less than 1.")
    if max_features < 1 or max_det < 1 or imgsz < 32 or imgsz % 32:
        raise ValueError("Use positive sample limits and an image size divisible by 32.")

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
    source_domain = shift_mode_ls[0]
    source_dir = os.path.join(data_path, source_domain)
    image_names = sorted(
        name for name in os.listdir(source_dir)
        if name.lower().endswith(image_extensions) and os.path.isfile(os.path.join(source_dir, name))
    )
    if not image_names:
        raise ValueError(f"No images found in {source_dir}")

    # Use the same image IDs in each domain since these shifts are image augmentations.
    for domain in shift_mode_ls[1:]:
        domain_dir = os.path.join(data_path, domain)
        missing = [name for name in image_names if not os.path.isfile(os.path.join(domain_dir, name))]
        if missing:
            raise ValueError(f"{domain_dir} is missing {len(missing)} paired images, e.g. {missing[0]}.")

    label_dir = os.path.join(data_path, "labels")
    if not os.path.isdir(label_dir):
        print(f"No label folder at {label_dir}. The detection F1 panel will be skipped.")
        label_dir = None

    model = YOLO(model_path)
    data_by_domain = {}
    for domain in shift_mode_ls:
        data_by_domain[domain] = collect_features(
            model, os.path.join(data_path, domain), image_names, label_dir,
            thresholds, imgsz, max_det, device, cv2, torch,
        )

    rows = compare_domains(data_by_domain, source_domain, thresholds, max_features, seed)
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, "mmd_results.csv"), "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_path = os.path.join(save_path, "mmd_comparison.png")
    plot_results(rows, source_domain, thresholds, plot_path, show_plot=show_plot)
    for row in rows:
        print(f"{row['target_domain']} at {row['target_confidence']:.2f}: "
              f"object MMD² = {row['object_mmd_squared']:.6f}, "
              f"image MMD² = {row['image_mmd_squared']:.6f}, "
              f"retained boxes = {row['target_retained_boxes']}")
    print(f"Results saved in {save_path}")
    return rows



if __name__ == "__main__":
    # Edit these settings in Jupyter. Put the clean image folder first.
    model_path = os.path.join(os.getcwd(), "best_model", "best.pt")
    data_path = os.path.join(os.getcwd(), "eval")
    save_path = os.path.join(os.getcwd(), "test_result", "mmd")
    shift_mode_ls = ["images", "images_shift_light", "images_shift_fog", "images_shift_rain"]
    thresholds = [0.70, 0.40]
    device = None  # Choose automatically, or set "cpu" or "cuda:0".
    mmd_results = run_mmd_evaluation(model_path, data_path, save_path, shift_mode_ls, thresholds, device=device,)
