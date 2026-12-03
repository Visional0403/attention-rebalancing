"""Evaluate the final weights on original images or select a retention fraction."""

import argparse
import csv
from functools import partial
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .attention import rebalanced_attention, temperature_attention
from .models import load_model
from .response import RETENTION_GRID, endpoint_attention, endpoint_output_and_slope, select_retention


PALETTES = {
    "uavid": [(0, 0, 0), (128, 0, 0), (128, 64, 128), (0, 128, 0),
              (128, 128, 0), (64, 0, 128), (192, 0, 192), (64, 64, 0)],
    "deepglobe": [(0, 255, 255), (255, 255, 0), (255, 0, 255), (0, 255, 0),
                  (0, 0, 255), (255, 255, 255)],
}


def load_target(path, dataset):
    if dataset == "ddad":
        with np.load(path) as archive:
            return archive["depth"].astype(np.float32)
    with Image.open(path) as image:
        if dataset == "nyu_depth_v2":
            return np.array(image, dtype=np.float32) / 1000
        rgb = np.array(image.convert("RGB"))
    labels = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    for label, color in enumerate(PALETTES[dataset]):
        labels[(rgb == color).all(axis=-1)] = label
    return labels


def tiles(rgb, segmentation):
    if not segmentation:
        yield np.s_[:, :], rgb
        return
    side = 2048
    height, width = rgb.shape[:2]
    for y in range(0, height, side):
        for x in range(0, width, side):
            region = np.s_[y:min(y + side, height), x:min(x + side, width)]
            tile = rgb[region]
            pad = ((0, side - tile.shape[0]), (0, side - tile.shape[1]), (0, 0))
            yield region, np.pad(tile, pad, mode="reflect")


def image_tensor(rgb, device):
    x = torch.from_numpy(rgb).to(device, dtype=torch.float32).permute(2, 0, 1)[None] / 255
    mean = x.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = x.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (x - mean) / std


def decode(output, segmentation, height, width):
    if segmentation:
        labels = F.interpolate(output.float(), (2048, 2048), mode="bilinear", align_corners=False).argmax(1)
        return labels[:, :height, :width].to(torch.uint8)
    return output[:, 0, :height, :width].float().exp()


class Scores:
    def __init__(self, dataset, device, configurations=1):
        self.classes = len(PALETTES.get(dataset, ()))
        self.depth_limit = 250 if dataset == "ddad" else 10
        if self.classes:
            self.counts = torch.zeros((configurations, self.classes, self.classes), dtype=torch.int64, device=device)
        else:
            self.counts = torch.zeros((configurations, 3), dtype=torch.float64, device=device)

    def add(self, prediction, target, start=0):
        if prediction.ndim == target.ndim:
            prediction = prediction.unsqueeze(0)
        size = prediction.shape[0]
        counts = self.counts[start:start + size]
        if self.classes:
            valid = target < self.classes
            classes = self.classes
            offset = torch.arange(size, device=target.device)[:, None] * classes ** 2
            pair = target[valid].long() * classes + prediction[:, valid].long() + offset
            counts += torch.bincount(pair.flatten(), minlength=size * classes ** 2).reshape_as(counts)
        else:
            valid = torch.isfinite(target) & (target >= 0.1) & (target <= self.depth_limit)
            measured = target[valid].double()
            errors = (prediction[:, valid].double() - measured).abs()
            counts += torch.stack((errors.sum(1), (errors / measured).sum(1), valid.sum().expand(size)), dim=1)

    def _metrics(self, counts):
        if self.classes:
            correct = counts.diagonal()
            union = counts.sum(0) + counts.sum(1) - correct
            valid = union > 0
            return {"mIoU_percent": float(100 * (correct[valid] / union[valid]).mean()),
                    "valid_pixels": int(counts.sum())}
        absolute, relative, pixels = counts
        return {"MAE_m": float(absolute / pixels), "AbsRel": float(relative / pixels), "valid_pixels": int(pixels)}

    def metrics(self):
        return self._metrics(self.counts[0].cpu().numpy())

    def all_metrics(self):
        return [self._metrics(counts) for counts in self.counts.cpu().numpy()]


def sample(row, root, dataset):
    with Image.open(root / row["rgb"]) as image:
        rgb = np.array(image.convert("RGB"))
    return rgb, load_target(root / row["target"], dataset)


def predict_images(model, rows, root, dataset, device, window, strengths, operator):
    segmentation = dataset in PALETTES
    dtype = np.uint8 if segmentation else np.float32
    for row in rows:
        rgb, label = sample(row, root, dataset)
        maps = {name: np.empty(label.shape, dtype=dtype) for name in strengths}
        for region, tile in tiles(rgb, segmentation):
            tensor = image_tensor(tile, device)
            for name, strength in strengths.items():
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    result = model(tensor, strength, window, operator)
                maps[name][region] = decode(result, segmentation, *label[region].shape)[0].cpu().numpy()
        yield row["id"], label, maps


@torch.no_grad()
def evaluate(model, rows, root, dataset, device, window, strength, operator, output):
    scores = Scores(dataset, device)
    segmentation = bool(scores.classes)
    folder = output / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for key, label, maps in predict_images(model, rows, root, dataset, device, window, {"selected": strength}, operator):
        prediction = maps["selected"]
        scores.add(torch.from_numpy(prediction).to(device), torch.from_numpy(label).to(device))
        if segmentation:
            Image.fromarray(prediction).save(folder / f"{key}.png")
        else:
            np.save(folder / f"{key}.npy", prediction)
    return scores.metrics()


@torch.no_grad()
def select(model, rows, root, dataset, device, window, *, endpoint_output=None):
    segmentation = dataset in PALETTES
    scores = Scores(dataset, device, len(RETENTION_GRID))
    t = np.asarray(RETENTION_GRID)
    coeff = torch.as_tensor(np.column_stack((2 * t**3 - 3 * t**2 + 1, -2 * t**3 + 3 * t**2,
                                            t**3 - 2 * t**2 + t, t**3 - t**2)),
                            dtype=torch.float32, device=device)
    if endpoint_output is not None:
        endpoint_output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        rgb, label = sample(row, root, dataset)
        maps = {name: np.empty(label.shape, dtype=np.uint8 if segmentation else np.float32)
                for name in ("local", "full")} if endpoint_output is not None else None
        for region, tile in tiles(rgb, segmentation):
            target = torch.from_numpy(label[region].copy()).to(device)
            tensor = image_tensor(tile, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                predict = lambda endpoint: model(tensor, endpoint, window, endpoint_attention)
                left, left_slope = endpoint_output_and_slope(predict, 0)
                right, right_slope = endpoint_output_and_slope(predict, 1)
            fields = torch.cat((left, right, left_slope, right_slope)).float()
            if segmentation:
                # Bilinear resizing is linear. Resize the four endpoint fields once.
                height, width = target.shape
                fields = F.interpolate(fields, (2048, 2048), mode="bilinear", align_corners=False)
                fields = fields[:, :, :height, :width]
            shape = fields.shape[1:]
            bank = fields.flatten(1)
            batch = 2 if segmentation else 8
            for start in range(0, len(coeff), batch):
                output = (coeff[start:start + batch] @ bank).reshape(-1, *shape)
                prediction = output.argmax(1).to(torch.uint8) if segmentation else decode(output, False, *target.shape)
                scores.add(prediction, target, start)
            if maps is not None:
                for name, output in zip(maps, (left, right)):
                    maps[name][region] = decode(output, segmentation, *target.shape)[0].cpu().numpy()
        if maps is not None:
            np.savez_compressed(endpoint_output / f'{row["id"]}.npz', **maps)
    metric = "mIoU_percent" if segmentation else "MAE_m"
    grid = dict(zip(RETENTION_GRID, scores.all_metrics()))
    return select_retention(lambda fraction: grid[fraction][metric], higher_is_better=segmentation)


def save_curve(path, scores):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("retained_fraction", "predicted_score"))
        writer.writerows(scores.items())


def measure_maps(model, rows, root, dataset, device, window, strengths, folder):
    folder.mkdir(parents=True, exist_ok=True)
    scores = Scores(dataset, device, len(strengths))
    for key, label, maps in predict_images(model, rows, root, dataset, device, window, strengths, rebalanced_attention):
        target = torch.from_numpy(label).to(device)
        for index, prediction in enumerate(maps.values()):
            scores.add(torch.from_numpy(prediction).to(device), target, index)
        np.savez_compressed(folder / f"{key}.npz", **maps)
    return dict(zip(strengths, scores.all_metrics()))


@torch.no_grad()
def benchmark(model, rows, root, dataset, device, window, output):
    """Time selection with verification and an eleven-fraction sweep."""
    output.mkdir(parents=True, exist_ok=False)
    if dataset in PALETTES:
        shape = (2048, 2048)
    else:
        with Image.open(root / rows[0]["rgb"]) as image:
            shape = image.height, image.width
    zero = torch.zeros((1, 3, *shape), device=device)
    torch.manual_seed(42)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def warm(selection):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if selection:
                for end in (0, 1):
                    endpoint_output_and_slope(lambda t: model(zero, t, window, endpoint_attention), end)
            model(zero, 0.5, window)
        synchronize()

    warm(selection=False)
    strengths = {f"scan_{index:02d}": index / 10 for index in range(11)}
    start = perf_counter()
    scan = measure_maps(model, rows, root, dataset, device, window, strengths, output / "scan")
    synchronize()
    scan_seconds = perf_counter() - start

    warm(selection=True)
    start = perf_counter()
    fraction, curve = select(model, rows, root, dataset, device, window, endpoint_output=output / "endpoints")
    save_curve(output / "predicted_scores.csv", curve)
    selected = measure_maps(model, rows, root, dataset, device, window, {"selected": fraction}, output / "selection")["selected"]
    synchronize()
    selection_seconds = perf_counter() - start

    metric = "mIoU_percent" if dataset in PALETTES else "MAE_m"
    best = (max if dataset in PALETTES else min)(scan, key=lambda name: scan[name][metric])
    if any(score["valid_pixels"] != selected["valid_pixels"] for score in scan.values()):
        raise ValueError("The selection and sweep must score the same valid pixels.")
    return dict(images=len(rows), valid_pixels=selected["valid_pixels"], window=window, seed=42,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                pytorch=torch.__version__, cuda=torch.version.cuda if device.type == "cuda" else None,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                retained_fraction=fraction, selected_score=selected, best_scan_fraction=strengths[best],
                best_scan_score=scan[best], scan_scores={str(strengths[name]): score for name, score in scan.items()},
                selection_seconds=selection_seconds, scan_seconds=scan_seconds, scan_divided_by_selection=scan_seconds / selection_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=("segformer_b0", "deit_tiny", "hiera_tiny", "dinov2_l"))
    parser.add_argument("--dataset", required=True, choices=("uavid", "deepglobe", "nyu_depth_v2", "ddad"))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path, help="Dataset directory for the relative paths in the split file.")
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--window", type=int, help="Local window side in input pixels.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--retention", type=float, help="Fraction of the original distant share retained.")
    group.add_argument("--select", action="store_true", help="Select and measure one fraction from the endpoint responses.")
    group.add_argument("--benchmark", action="store_true", help="Time endpoint selection and an 11-point sweep on the same images.")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--cap", type=float, help="Absolute cap on how much weight to transfer back to local features.")
    control.add_argument("--temperature", type=float, help="Apply one softmax temperature at a short or full endpoint.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if (args.select or args.benchmark) and (args.cap is not None or args.temperature is not None):
        parser.error("Endpoint selection uses a query-specific transfer.")
    if args.temperature is not None and args.retention not in (0, 1):
        parser.error("Temperature is applied at retention 0 or 1.")
    window = args.window or (512 if args.dataset in PALETTES else 224)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.benchmark:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_num_threads(2)
    model = load_model(args.backbone, args.dataset, args.weights, device)
    with args.split.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        parser.error("The split contains no images.")
    if args.benchmark:
        result = benchmark(model, rows, args.root, args.dataset, device, window, args.output)
        (args.output / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    operator = rebalanced_attention
    if args.cap is not None:
        operator = partial(operator, cap=args.cap)
    elif args.temperature is not None:
        def operator(query, key, value, local, strength):
            support = local if strength == 0 else None
            return temperature_attention(query, key, value, support, temperature=args.temperature)
    fraction = args.retention
    if args.select:
        fraction, scores = select(model, rows, args.root, args.dataset, device, window)
        args.output.mkdir(parents=True, exist_ok=True)
        save_curve(args.output / "predicted_scores.csv", scores)
    result = evaluate(model, rows, args.root, args.dataset, device, window, fraction, operator, args.output)
    result.update(images=len(rows), window=window, retained_fraction=fraction)
    if args.cap is not None:
        result["absolute_cap"] = args.cap
    if args.temperature is not None:
        result["temperature"] = args.temperature
    (args.output / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
