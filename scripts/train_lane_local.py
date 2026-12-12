"""Fine-tune UFLDv2 on original RoadEye images using MPS or CPU."""

import argparse
import hashlib
import math
import signal
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import torch
from filelock import FileLock, Timeout
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import resnet18

if __package__:
    from .prepare_lane_colab import LABEL_CONVERSION_VERSION, atomic_json, select_samples
else:
    from prepare_lane_colab import LABEL_CONVERSION_VERSION, atomic_json, select_samples


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_SHAPES = ((200, 72, 4), (100, 81, 4), (2, 72, 4), (2, 81, 4))
OUTPUT_SIZES = tuple(math.prod(shape) for shape in OUTPUT_SHAPES)
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


class StopTraining(Exception):
    """Stop at a boundary where the model and progress can be saved together."""


class LaneModel(nn.Module):
    """The UFLDv2 CULane ResNet-18 layout used by the training notebooks."""

    def __init__(self):
        super().__init__()
        self.model = resnet18(weights=None)
        self.model.avgpool = nn.Identity()
        self.model.fc = nn.Identity()
        self.pool = nn.Conv2d(512, 8, kernel_size=1)
        self.cls = nn.Sequential(
            nn.LayerNorm(4000), nn.Linear(4000, 2048), nn.ReLU(),
            nn.Linear(2048, sum(OUTPUT_SIZES)),
        )

    def forward(self, image):
        backbone = self.model
        features = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(image))))
        features = backbone.layer4(backbone.layer3(backbone.layer2(backbone.layer1(features))))
        scores = self.cls(self.pool(features).flatten(1))
        return tuple(chunk.reshape(-1, *shape) for chunk, shape in
                     zip(scores.split(OUTPUT_SIZES, dim=1), OUTPUT_SHAPES, strict=True))


class LaneImages(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image = cv2.imread(sample["path"], cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (sample["height"], sample["width"]):
            raise ValueError(f"Cannot read image at expected resolution: {sample['path']}")
        resized = cv2.resize(image, (1600, int(320 / 0.6)), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized[-320:], cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb), torch.from_numpy(sample["row"]), torch.from_numpy(sample["col"])


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))


def load_model(checkpoint, device):
    # Assign the checkpoint storage directly instead of allocating a second 787 MiB model.
    with torch.device("meta"):
        model = LaneModel()
    weights = checkpoint.get("model", checkpoint)
    model.load_state_dict(
        {key.removeprefix("module."): value for key, value in weights.items()}, assign=True,
    )
    return model.to(device)


def dataset_signature(samples):
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(sample["id"].encode("ascii"))
        for axis in ("row", "col"):
            digest.update(sample[axis].tobytes())
    return digest.hexdigest()


def training_device(preference):
    available = torch.backends.mps.is_available()
    if preference == "mps" and not available:
        raise ValueError("PyTorch cannot access MPS in this process. Use --device cpu or --device auto.")
    if preference == "auto":
        return torch.device("mps" if available else "cpu")
    return torch.device(preference)


def save_checkpoint(path, contents):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(contents, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def anchor_loss(model, batch, mean, std):
    rgb, row, col = batch
    image = rgb.to(device=mean.device, dtype=torch.float32).permute(0, 3, 1, 2)
    image = image.div_(255).sub_(mean).div_(std)
    targets = [target.to(device=mean.device, dtype=torch.long) for target in (row, col)]
    prediction = model(image)
    sums = torch.stack([F.cross_entropy(logits, target, ignore_index=-1, reduction="sum")
                        for logits, target in zip(prediction[:2], targets, strict=True)])
    counts = torch.stack([target.ne(-1).sum() for target in targets])
    return sums, counts


def mean_loss(sums, counts):
    return sum(value / max(count, 1) for value, count in zip(sums, counts, strict=True)) / 2


def interruptible_batches(loader, check_stop):
    check_stop()
    try:
        for batch in loader:
            check_stop()
            yield batch
            check_stop()
    except (RuntimeError, KeyboardInterrupt):
        # A terminal interrupt can also stop a spawned DataLoader worker.
        check_stop()
        raise


@torch.inference_mode()
def validate(model, loader, mean, std, check_stop):
    model.eval()
    sums, counts = [0.0, 0.0], [0, 0]
    for batch in interruptible_batches(loader, check_stop):
        batch_sums, batch_counts = anchor_loss(model, batch, mean, std)
        sums = [a + b for a, b in zip(sums, batch_sums.tolist(), strict=True)]
        counts = [a + b for a, b in zip(counts, batch_counts.tolist(), strict=True)]
    value = mean_loss(sums, counts)
    if not math.isfinite(value):
        raise ValueError("Validation loss is not finite.")
    return value


def run(args, device, check_stop):
    latest = args.run_dir / "latest.pt"
    best = args.run_dir / "best.pt"
    if args.resume and not latest.is_file():
        raise ValueError(f"Resume checkpoint not found: {latest}")
    if not args.resume and (latest.exists() or best.exists()):
        raise ValueError(f"Run already exists: {args.run_dir}. Use --resume or a new --run-dir.")
    if not args.resume and not args.weights.is_file():
        raise ValueError(f"Initial weights not found: {args.weights}")

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    print(f"Device {device} | AMP off | reading original images from {args.data}", flush=True)
    with ThreadPoolExecutor(args.index_workers) as pool:
        selected, report, _ = select_samples(
            args.data, pool, args.limit, compact=True, check_stop=check_stop,
        )
    check_stop()
    training = LaneImages(selected["training"])
    validation = LaneImages(selected["validation"])
    signature = {
        "recipe": 1, "conversion": LABEL_CONVERSION_VERSION,
        "training": dataset_signature(training.samples),
        "validation": dataset_signature(validation.samples),
        "seed": args.seed, "batch_size": args.batch_size, "lr": args.learning_rate,
        "freeze_backbone": args.freeze_backbone,
    }
    saved = load_checkpoint(latest if args.resume else args.weights)
    progress = {"epoch": 0, "offset": 0, "steps": 0, "train_sums": [0.0, 0.0],
                "train_counts": [0, 0], "baseline": None, "best": None, "history": []}
    if args.resume:
        if saved["signature"] != signature:
            raise ValueError("Dataset labels or training settings differ from the saved run.")
        progress = saved["progress"]
    atomic_json(args.run_dir / "dataset-report.json", report)
    model = load_model(saved, device)
    if args.freeze_backbone:
        model.model.requires_grad_(False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=args.learning_rate, momentum=0.9,
                                weight_decay=1e-4, foreach=False)
    if args.resume:
        optimizer.load_state_dict(saved["optimizer"])
    del saved

    last_saved = (progress["epoch"], progress["steps"], progress["baseline"]) if args.resume else None
    last_save_time = time.monotonic()

    def save_latest(reason):
        nonlocal last_saved, last_save_time
        position = (progress["epoch"], progress["steps"], progress["baseline"])
        if position == last_saved:
            return False
        save_checkpoint(latest, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "signature": signature, "progress": progress})
        last_saved = position
        last_save_time = time.monotonic()
        print(f"Saved latest.pt | {reason} | step {progress['steps']}", flush=True)
        return True

    def check_timed_save():
        check_stop()
        if args.save_every is None and time.monotonic() - last_save_time >= args.save_minutes * 60:
            save_latest("time interval")

    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers}
    val_loader = DataLoader(validation, **loader_args)
    mean = torch.tensor(RGB_MEAN, device=device).reshape(1, 3, 1, 1)
    std = torch.tensor(RGB_STD, device=device).reshape(1, 3, 1, 1)
    try:
        check_stop()
        if progress["baseline"] is None:
            progress["baseline"] = validate(model, val_loader, mean, std, check_stop)
            print(f"Initial validation loss {progress['baseline']:.4f}", flush=True)
            save_latest("initial validation")
        if progress["epoch"] >= args.epochs:
            print(f"Run already completed {progress['epoch']} epoch(s).", flush=True)

        for epoch in range(progress["epoch"], args.epochs):
            generator = torch.Generator().manual_seed(args.seed + epoch)
            order = torch.randperm(len(training), generator=generator).tolist()
            loader = DataLoader(Subset(training, order[progress["offset"]:]), **loader_args)
            model.train()
            if args.freeze_backbone:
                model.model.eval()
            for batch in interruptible_batches(loader, check_stop):
                optimizer.zero_grad(set_to_none=True)
                sums, counts = anchor_loss(model, batch, mean, std)
                loss = (sums / counts.clamp_min(1)).mean()
                value = loss.item()
                if not math.isfinite(value):
                    raise ValueError(f"Training loss is not finite at step {progress['steps'] + 1}.")
                loss.backward()
                optimizer.step()
                progress["train_sums"] = [a + b for a, b in zip(
                    progress["train_sums"], sums.detach().tolist(), strict=True)]
                progress["train_counts"] = [a + b for a, b in zip(
                    progress["train_counts"], counts.tolist(), strict=True)]
                progress["offset"] += len(batch[0])
                progress["steps"] += 1
                step = progress["steps"]
                if step == 1 or step % args.log_every == 0:
                    print(f"Epoch {epoch + 1} | {progress['offset']}/{len(training)} "
                          f"| step {step} | loss {value:.4f}", flush=True)
                check_timed_save()
                if args.save_every and step % args.save_every == 0:
                    save_latest("step interval")

            train_loss = mean_loss(progress["train_sums"], progress["train_counts"])
            val_loss = validate(model, val_loader, mean, std, check_timed_save)
            if progress["best"] is None or val_loss < progress["best"]:
                progress["best"] = val_loss
                save_checkpoint(best, {"model": model.state_dict()})
            progress["history"].append({"epoch": epoch + 1, "steps": progress["steps"],
                                        "train_loss": train_loss, "val_loss": val_loss})
            progress.update(epoch=epoch + 1, offset=0, train_sums=[0.0, 0.0], train_counts=[0, 0])
            save_latest("epoch complete")
            atomic_json(args.run_dir / "history.json", {
                "baseline": progress["baseline"], "best": progress["best"],
                "epochs": progress["history"],
            })
            print(f"Epoch {epoch + 1} complete | train {train_loss:.4f} | val {val_loss:.4f} "
                  f"| best {progress['best']:.4f}", flush=True)
        check_stop()
        print(f"Run files: {args.run_dir}", flush=True)
    except StopTraining:
        print("Stop requested. Finishing the checkpoint before exit...", flush=True)
        if not save_latest("safe stop"):
            print(f"Latest checkpoint is already current | step {progress['steps']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/lane_original/culane_res18.pth")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/lane-local")
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=1, help="Total target epochs, including resume.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--limit", type=int, help="Limit input candidates per split for a trial run.")
    parser.add_argument("--workers", type=int, default=0, help="Image loader processes.")
    parser.add_argument("--index-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads.")
    parser.add_argument("--seed", type=int, default=71258)
    parser.add_argument("--log-every", type=int, default=100)
    saving = parser.add_mutually_exclusive_group()
    saving.add_argument("--save-minutes", type=float, default=30,
                        help="Checkpoint interval in minutes (default: 30).")
    saving.add_argument("--save-every", type=int,
                        help="Use a step interval instead; 0 disables periodic checkpoints.")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.index_workers, args.log_every) < 1:
        parser.error("Epochs, batch size, threads, index workers and log interval must be positive.")
    if min(args.workers, args.save_every or 0) < 0 or (args.limit is not None and args.limit < 2):
        parser.error("Workers and save interval must be nonnegative; --limit must be at least 2.")
    if not math.isfinite(args.save_minutes * 60) or args.save_minutes <= 0:
        parser.error("Save interval in minutes must be finite and positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    args.data, args.run_dir = args.data.resolve(), args.run_dir.resolve()
    if args.run_dir.is_relative_to(args.data) or args.data.is_relative_to(args.run_dir):
        parser.error("Run directory and source data must be separate.")

    stop_signal = None

    def request_stop(signum, _frame):
        # The signal handler leaves model, optimizer and files alone.
        nonlocal stop_signal
        if stop_signal is None:
            stop_signal = signum

    def check_stop():
        if stop_signal is not None:
            raise StopTraining

    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        device = training_device(args.device)
        args.run_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(args.run_dir / ".train.lock", timeout=0):
            run(args, device, check_stop)
    except StopTraining:
        print("Stopped before the model was ready. Existing checkpoints are unchanged.", flush=True)
    except Timeout:
        parser.error(f"Another trainer is writing to {args.run_dir}.")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return 128 + stop_signal if stop_signal is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
