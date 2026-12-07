"""A learned detector in place of the proposer and the verifier.

Phase 7 found signs with colour masks and shape tests, then kept the
boxes a HOG + SVM verifier liked. The colour masks lost a third of the
test signs on clean photos, and most of them under noise, JPEG or haze.
Here one network does both jobs: Faster R-CNN with a MobileNetV3-Large
FPN backbone (torchvision), pretrained on COCO, fine-tuned on the GTSDB
training photos to find "a sign", whatever its class.

It only finds signs. Naming stays with the Phase 3 small CNN, which got
214 of the 218 boxes it was given right: the 480 training photos hold
680 signs, 1 to 54 per class and none for one class, too few to learn 43
classes inside the detector, while GTSRB has 26,640 crops for that.

GTSDB boxes have inclusive bounds; torchvision boxes are continuous, so
a sign from column 10 to column 19 is (10, ..., 20, ...) here.

Training can damage half the photos with the Phase 4 degradations
(scaled to sign size, see `scene_degrade`), the way Phase 5 adapted the
classifier. Each epoch is scored on the validation photos by average
precision for any sign; the best epoch is kept.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from signs.data.degradations import DEGRADATIONS
from signs.detection import gtsdb, metrics, verify
from signs.detection.scene_degrade import degrade_scene


@dataclass
class DetectorConfig:
    """Everything a detector run depends on; saved as config.json in the run."""

    min_size: int = 1100  # photos are scaled so their short side is this (800 -> 1100)
    max_size: int = 2000
    epochs: int = 6
    batch_size: int = 2
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    warmup_iters: int = 100
    flip: bool = True  # class-agnostic boxes, so a mirrored sign is still a sign
    degrade_prob: float = 0.0  # share of training photos damaged, 0.5 for the adapted detector
    max_severity: int = 5
    score_floor: float = 0.01  # detections below this are dropped; low, to trace the PR curve
    nms_iou: float = 0.3  # the Phase 7 value
    max_detections: int = 100
    seed: int = 0
    threads: int = 8
    workers: int = 1
    pretrained: bool = True

    @classmethod
    def load(cls, path: Path) -> DetectorConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in json.loads(Path(path).read_text()).items() if k in known})


def build_model(config: DetectorConfig):
    """Faster R-CNN, MobileNetV3-Large FPN, with a two-way head: background, sign."""
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1 if config.pretrained else None
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=weights,
        weights_backbone=None,
        min_size=config.min_size,
        max_size=config.max_size,
        box_score_thresh=config.score_floor,
        box_nms_thresh=config.nms_iou,
        box_detections_per_img=config.max_detections,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


def to_target(boxes: list[gtsdb.Box]) -> dict:
    """GTSDB boxes (inclusive pixels) as a torchvision target (continuous coordinates)."""
    rows = [(b.x1, b.y1, b.x2 + 1, b.y2 + 1) for b in boxes]
    return {
        "boxes": torch.tensor(rows, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.ones(len(rows), dtype=torch.int64),
    }


def from_output(box) -> tuple[int, int, int, int]:
    """A torchvision box back to inclusive pixel bounds."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return round(x1), round(y1), max(round(x1), round(x2) - 1), max(round(y1), round(y2) - 1)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).float() / 255.0


# ---------------------------------------------------------------- training data


class TrainPhotos(torch.utils.data.Dataset):
    """Training photos with their boxes; flipped and damaged at random, seeded per epoch."""

    def __init__(self, data_dir: Path, names, boxes, config: DetectorConfig):
        self.data_dir = Path(data_dir)
        self.names = list(names)
        self.boxes = boxes
        self.config = config
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        name = self.names[i]
        rng = np.random.default_rng((self.config.seed, self.epoch, i))
        image = verify.load_image(self.data_dir, name)
        truths = list(self.boxes[name])
        if self.config.degrade_prob and rng.random() < self.config.degrade_prob:
            degradation = str(rng.choice(list(DEGRADATIONS)))
            severity = int(rng.integers(1, self.config.max_severity + 1))
            image = degrade_scene(image, degradation, severity, int(rng.integers(2**31)))
        if self.config.flip and rng.random() < 0.5:
            width = image.shape[1]
            image = image[:, ::-1]
            truths = [
                gtsdb.Box(width - 1 - b.x2, b.y1, width - 1 - b.x1, b.y2, b.class_id)
                for b in truths
            ]
        return to_tensor(image), to_target(truths)


def _collate(batch):
    return tuple(zip(*batch, strict=True))


# ---------------------------------------------------------------- detection


@dataclass(frozen=True)
class Found:
    """One detector box before naming: what `metrics` needs for any-sign AP."""

    image: str
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


@torch.no_grad()
def find(model, image: np.ndarray, name: str) -> list[Found]:
    """Sign boxes in one photo, best score first."""
    model.eval()
    output = model([to_tensor(image)])[0]
    return [
        Found(name, *from_output(box), round(float(score), 4))
        for box, score in zip(output["boxes"], output["scores"], strict=True)
    ]


def name_boxes(image: np.ndarray, found: list[Found], classifier) -> list[verify.Detection]:
    """Cut each box with the GTSRB border and let the classifier name it."""
    crops = [verify.crop(image, f.box) for f in found]
    classes, probabilities = classifier(crops)
    return [
        verify.Detection(f.image, *f.box, f.score, int(c), round(float(p), 4), "learned", "learned")
        for f, c, p in zip(found, classes, probabilities, strict=True)
    ]


class LearnedDetector:
    """A trained detector run, loaded for inference on the CPU."""

    def __init__(self, run_dir: Path, threads: int | None = None):
        self.run_dir = Path(run_dir)
        self.config = DetectorConfig.load(self.run_dir / "config.json")
        self.config.pretrained = False  # the weights come from the run
        if threads:
            torch.set_num_threads(threads)
        self.model = build_model(self.config)
        state = torch.load(self.run_dir / "model.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def __call__(self, image: np.ndarray, name: str) -> list[Found]:
        return find(self.model, image, name)


def any_sign_ap(found: list[Found], boxes, names) -> float:
    truths = {n: boxes[n] for n in names}
    precision, recall, _, _ = metrics.pr_curve(found, truths)
    return metrics.average_precision(precision, recall)


# ---------------------------------------------------------------- training


def train(data_dir: Path, run_dir: Path, config: DetectorConfig, overwrite: bool = False) -> dict:
    """Fine-tune on the training photos, keep the epoch with the best validation AP."""
    from signs.training.seed import seed_everything

    run_dir = Path(run_dir)
    if (run_dir / "metrics.json").is_file() and not overwrite:
        raise FileExistsError(f"{run_dir} is a finished run; pass --overwrite to replace it")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "last.pt"
    saved_config = run_dir / "config.json"
    resume = (
        not overwrite
        and checkpoint.is_file()
        and saved_config.is_file()
        and json.loads(saved_config.read_text()) == asdict(config)
    )
    saved_config.write_text(json.dumps(asdict(config), indent=2) + "\n")
    # Deterministic kernels are slow or missing for some detection ops; the
    # seeds alone keep runs close on a CPU.
    seed_everything(config.seed, deterministic=False)
    torch.set_num_threads(config.threads)

    boxes = gtsdb.parse_ground_truth(Path(data_dir) / "gt.txt")
    split = gtsdb.official_split(boxes)
    dataset = TrainPhotos(data_dir, split["train"], boxes, config)
    generator = torch.Generator().manual_seed(config.seed)
    model = build_model(config)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params, lr=config.lr, momentum=config.momentum, weight_decay=config.weight_decay
    )
    steps_per_epoch = math.ceil(len(dataset) / config.batch_size)
    total = steps_per_epoch * config.epochs

    def lr_factor(step: int) -> float:
        if step < config.warmup_iters:
            return 0.1 + 0.9 * step / config.warmup_iters
        progress = (step - config.warmup_iters) / max(1, total - config.warmup_iters)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    history, best, first = [], (-1.0, 0), 1
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["generator"])
        history, best, first = state["history"], tuple(state["best"]), state["epoch"] + 1
        print(f"resuming {run_dir} after epoch {state['epoch']}", flush=True)
    for epoch in range(first, config.epochs + 1):
        dataset.epoch = epoch
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=_collate,
            num_workers=config.workers,
            generator=generator,
        )
        model.train()
        start, losses, skipped = time.time(), [], 0
        for images, targets in loader:
            loss = sum(model(list(images), list(targets)).values())
            optimizer.zero_grad()
            if torch.isfinite(loss):
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            else:
                # A non-finite loss would put NaN into every weight it reaches.
                skipped += 1
            scheduler.step()
        # Photos are read one at a time: 120 of them would hold 400 MB.
        found = [f for n in split["val"] for f in find(model, verify.load_image(data_dir, n), n)]
        ap = any_sign_ap(found, boxes, split["val"])
        row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)), 4),
            "val_ap_any_sign": round(ap, 4),
            "skipped_batches": skipped,
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "seconds": round(time.time() - start, 1),
        }
        history.append(row)
        print(
            f"epoch {epoch}/{config.epochs}: loss {row['train_loss']:.3f}  "
            f"val AP {ap:.3f}  ({row['seconds']:.0f} s"
            + (f", {skipped} non-finite batches skipped" if skipped else "")
            + ")",
            flush=True,
        )
        if ap > best[0]:
            best = (ap, epoch)
            torch.save(model.state_dict(), run_dir / "model.pt")
        with open(run_dir / "history.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        # Everything needed to go on after an interruption, rewritten each epoch.
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "generator": generator.get_state(),
                "history": history,
                "best": list(best),
                "epoch": epoch,
            },
            checkpoint,
        )
    result = {
        "best_epoch": best[1],
        "val_ap_any_sign": round(best[0], 4),
        "train_photos": len(dataset),
        "val_photos": len(split["val"]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "minutes": round(sum(r["seconds"] for r in history) / 60, 1),
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    checkpoint.unlink()
    print(f"best epoch {best[1]}: validation AP {best[0]:.3f}; saved {run_dir / 'model.pt'}")
    return result


# ---------------------------------------------------------------- whole splits


def detect_split(
    data_dir: Path, names, detector: LearnedDetector, classifier, degrade=None
) -> tuple[list[verify.Detection], dict[str, list[Found]], float]:
    """Named detections and raw boxes on every photo, plus seconds per photo.

    `degrade`, if given, maps (image, photo name) to a damaged image first.
    """
    detections, found, seconds = [], {}, 0.0
    for name in names:
        image = verify.load_image(data_dir, name)
        if degrade is not None:
            image = degrade(image, name)
        start = time.perf_counter()
        found[name] = detector(image, name)
        seconds += time.perf_counter() - start
        detections += name_boxes(image, found[name], classifier)
    return detections, found, seconds / max(len(names), 1)


def save_detections(detections, path: Path) -> None:
    from signs.detection.pipeline import DETECTION_FIELDS

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETECTION_FIELDS)
        writer.writeheader()
        for d in detections:
            writer.writerow({**asdict(d), "category": d.category})


def run_degraded(
    data_dir: Path,
    detector: LearnedDetector,
    classifiers: dict,
    cut: float,
    conditions: list[tuple[str, int]],
    out_csv: Path,
    seed: int = 0,
) -> list[dict]:
    """Phase 7's damaged-photo study with the learned detector; same CSV columns.

    "proposed" is any detector box above the score floor; "kept" is a box
    at or above the cut chosen on clean validation photos.
    """
    from signs.detection import robustness
    from signs.detection.scene_degrade import degrader

    boxes = gtsdb.parse_ground_truth(Path(data_dir) / "gt.txt")
    names = gtsdb.official_split(boxes)["test"]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows, done = [], set()
    if out_csv.is_file():
        with open(out_csv, newline="") as handle:
            rows = list(csv.DictReader(handle))
        done = {(r["degradation"], int(r["severity"])) for r in rows}
    loaded = {tag: verify.Classifier(run) for tag, run in classifiers.items()}
    for degradation, severity in conditions:
        if (degradation, severity) in done:
            continue
        damage = None if degradation == "clean" else degrader(degradation, severity, seed)
        found_all, images = {}, {}
        for name in names:
            image = verify.load_image(data_dir, name)
            if damage is not None:
                image = damage(image, name)
            images[name] = image
            found_all[name] = detector(image, name)
        proposal_boxes = {n: [f.box for f in fs] for n, fs in found_all.items()}
        for tag, classifier in loaded.items():
            detections = [d for n in names for d in name_boxes(images[n], found_all[n], classifier)]
            scores = metrics.category_scores(detections, boxes, names)
            share = robustness.stages(detections, proposal_boxes, boxes, names, cut)
            row = {
                "degradation": degradation,
                "severity": severity,
                "classifier": tag,
                **{f"ap_{k.replace(' ', '_')}": v["average_precision"] for k, v in scores.items()},
                **{f"{k}_share": round(v, 4) for k, v in share.items()},
            }
            rows.append(row)
            print(
                f"{degradation:>14} s{severity} {tag:>18}: AP {row['ap_any_sign']:.3f}  "
                f"found {share['proposed']:.1%} kept {share['kept']:.1%} "
                f"named {share['named']:.1%}",
                flush=True,
            )
        with open(out_csv, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[-1]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def history_figure(run_dirs: dict[str, Path], path: Path) -> None:
    """Validation AP per epoch, one line per run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4))
    for label, run in run_dirs.items():
        with open(Path(run) / "history.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        axis.plot(
            [int(r["epoch"]) for r in rows],
            [float(r["val_ap_any_sign"]) for r in rows],
            marker="o",
            markersize=3,
            label=label,
        )
    axis.set_xlabel("epoch")
    axis.set_ylabel("validation AP, any sign")
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)
