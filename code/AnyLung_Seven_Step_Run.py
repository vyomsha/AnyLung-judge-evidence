"""One resumable seven-step AnyLung experiment. Uses the existing NIH splits.

Default: DenseNet121 x baseline/generic/acquisition x seeds 7,42,99.
No CheXpert images or labels are used for optimization or checkpoint selection.
Run --self-test first, or --check-only to audit without starting training.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Edema", "Pneumothorax"]
METRICS = ["auroc", "auprc", "f1", "precision", "recall", "specificity"]
ARMS = ["baseline", "generic", "acquisition"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
PHYSICS_OPERATIONS = ["rotation_10deg", "gaussian_blur", "motion_blur", "underexposure",
                      "overexposure", "noise", "low_contrast_haze", "crop_edges",
                      "jpeg_compression", "resolution_loss"]
GENERIC_OPERATIONS = ["affine", "resized_crop", "brightness_contrast", "gaussian_blur"]
SEVERITY = {
    "noise": [{"sigma": 10}, {"sigma": 25}, {"sigma": 40}],
    "underexposure": [{"factor": .8, "noise_sigma": 3}, {"factor": .55, "noise_sigma": 8},
                      {"factor": .3, "noise_sigma": 12}],
    "overexposure": [{"factor": 1.15}, {"factor": 1.45}, {"factor": 1.8}],
    "gaussian_blur": [{"kernel_size": 5}, {"kernel_size": 9}, {"kernel_size": 17}],
    "motion_blur": [{"kernel_size": 7}, {"kernel_size": 15}, {"kernel_size": 25}],
    "resolution_loss": [{"small_size": 168}, {"small_size": 112}, {"small_size": 56}],
}
_DEGRADERS = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def frame_hash(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)
    return frame


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def log(args, stage, status, **details):
    record = {"utc": now(), "stage": stage, "status": status, **details}
    with (args.out / "run_log.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(f"[{stage}] {status} {details or ''}", flush=True)


@contextlib.contextmanager
def exclusive_run(folder):
    path = folder / "run.lock"
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another runner is using this output folder.") from exc
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def item_seed(*parts):
    return int(digest([str(part) for part in parts])[:8], 16)


def validate_scores(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("Expected matching nonempty one-dimensional truth/probability arrays.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid binary truth or probability value.")
    return y, p


def validation_threshold(y, p):
    y, p = validate_scores(y, p)
    if len(np.unique(y)) != 2:
        raise ValueError("Validation threshold selection needs both classes.")
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order]) != 0), len(p) - 1]
    tp = np.cumsum(y[order])[ends]
    f1 = 2 * tp / (ends + 1 + y.sum())
    index = int(np.argmax(f1))
    return float(p[order][ends[index]]), float(f1[index])


class ScoreCache:
    """Exact weighted ROC/AP tie groups, presorted once per prediction vector."""
    def __init__(self, y, p, threshold):
        self.y, self.p = validate_scores(y, p)
        self.order = np.argsort(-self.p, kind="stable")
        self.ends = np.r_[np.flatnonzero(np.diff(self.p[self.order]) != 0), len(p) - 1]
        self.selected = self.p >= threshold

    def score(self, weights=None):
        w = np.ones(len(self.y)) if weights is None else np.asarray(weights, dtype=float)
        positive = w * self.y
        npos, nneg = positive.sum(), (w - positive).sum()
        tp = np.cumsum(positive[self.order])[self.ends]
        fp = np.cumsum((w - positive)[self.order])[self.ends]
        precision_curve = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ap = np.sum(np.diff(np.r_[0, tp / npos]) * precision_curve) if npos else np.nan
        if npos and nneg:
            tpr, fpr = tp / npos, fp / nneg
            auc = np.sum((tpr + np.r_[0, tpr[:-1]]) * np.diff(np.r_[0, fpr])) / 2
        else:
            auc = np.nan
        tp = positive[self.selected].sum()
        fp = (w - positive)[self.selected].sum()
        fn, tn = npos - tp, nneg - fp
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
        return np.array([auc, ap, f1, tp / (tp + fp) if tp + fp else 0.,
                         tp / npos if npos else np.nan, tn / nneg if nneg else np.nan])


def interval(values):
    valid = np.asarray(values)[np.isfinite(values)]
    if len(valid) < 2:
        return np.nan, np.nan, len(valid)
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high), len(valid)


def load_frames(root):
    frames = {}
    for split in ["train", "val", "test"]:
        raw = pd.read_csv(root / "data" / "splits" / f"nih_{split}.csv")
        frame = pd.DataFrame({"image_id": raw["Image Index"].astype(str),
                              "patient_id": raw["Patient ID"].astype(str),
                              "image_path": [str(root / "data" / "raw" / "nih" / value) for value in raw.Path]})
        for label in LABELS:
            frame[f"{label}_true"] = raw[label]
        if raw["Patient ID"].isna().any() or raw["Image Index"].isna().any():
            raise ValueError(f"Missing NIH identifiers: {split}")
        frames[f"nih_{split}"] = frame
    subset = pd.read_csv(root / "data" / "splits" / "chexpert" / "chexpert_external_subset_5000.csv")
    subset["image_id"] = subset.source_zip_path.astype(str)
    subset["patient_id"] = subset.image_id.str.extract(r"/(patient\d+)/")[0]
    frames["chexpert"] = subset
    return frames


def audit(args, frames):
    rows = []
    for name, frame in frames.items():
        if frame.image_id.duplicated().any() or frame.patient_id.isna().any():
            raise ValueError(f"Duplicate image or missing patient identifiers in {name}.")
        if not np.isin(frame[[f"{label}_true" for label in LABELS]].to_numpy(), [0, 1]).all():
            raise ValueError(f"Nonbinary target in {name}.")
        rows.append({"check": "size", "split_a": name, "split_b": "", "images": len(frame),
                     "patients": frame.patient_id.nunique(), "overlap": 0, "status": "pass"})
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        for field in ["patient_id", "image_id"]:
            overlap = set(frames[f"nih_{a}"][field]) & set(frames[f"nih_{b}"][field])
            rows.append({"check": field + "_overlap", "split_a": a, "split_b": b,
                         "overlap": len(overlap), "status": "fail" if overlap else "pass"})
    result = atomic_csv(args.out / "audits" / "patient_overlap.csv", rows)
    if result.status.eq("fail").any():
        raise ValueError("NIH overlap detected; stopped before training. See patient_overlap.csv.")
    raw = pd.read_csv(args.root / "data" / "metadata" / "chexpert" / "train.csv")
    if raw.Path.duplicated().any():
        raise ValueError("CheXpert metadata paths are duplicated.")
    subset = frames["chexpert"]
    if not subset.image_id.isin(raw.Path).all():
        raise ValueError("CheXpert subset cannot be matched to the raw train-source metadata.")
    matched = raw.set_index("Path").loc[subset.image_id].reset_index()
    audit_rows = []
    for label in LABELS:
        column = "Pleural Effusion" if label == "Effusion" else label
        values = matched[column]
        mismatch = int(np.sum(values.eq(1).astype(int).to_numpy() != subset[f"{label}_true"].to_numpy()))
        audit_rows.append({"label": label, "positive": int(values.eq(1).sum()), "negative": int(values.eq(0).sum()),
                           "uncertain": int(values.eq(-1).sum()), "blank": int(values.isna().sum()),
                           "u_zero_blank_negative_mismatches": mismatch})
    atomic_csv(args.out / "audits" / "chexpert_label_handling.csv", audit_rows)
    if any(row["u_zero_blank_negative_mismatches"] for row in audit_rows):
        raise ValueError("Stored CheXpert labels do not match U-zero plus blank-negative handling.")
    if not matched["Frontal/Lateral"].eq("Frontal").all():
        raise ValueError("Nonfrontal image found in the external subset.")
    positive = subset[[f"{label}_true" for label in LABELS]].sum(axis=1).gt(0)
    pool = raw.loc[raw["Frontal/Lateral"].eq("Frontal")].copy()

    def reproduce(candidate_pool):
        columns = ["Pleural Effusion" if label == "Effusion" else label for label in LABELS]
        selected_positive = candidate_pool[columns].eq(1).any(axis=1)
        return pd.concat([candidate_pool[selected_positive].sample(n=2500, random_state=42),
                          candidate_pool[~selected_positive].sample(n=2500, random_state=42)]).sample(frac=1, random_state=42).Path.tolist()

    reconstruction = reproduce(pool)
    reconstruction_source = "frontal raw metadata, seed 42, 2500 positive plus 2500 negative"
    if reconstruction != subset.image_id.tolist():
        archive = args.root / "data" / "raw" / "chexpert" / "CheXpert-v1.0-small.zip"
        if archive.is_file():
            import zipfile
            with zipfile.ZipFile(archive) as compressed:
                members = set(compressed.namelist())
            pool = pool[pool.Path.isin(members)]
            reconstruction = reproduce(pool)
            reconstruction_source += "; filtered to ZIP members, as in original builder"
    reproduced = reconstruction == subset.image_id.tolist()
    atomic_json(args.out / "audits" / "chexpert_construction.json", {
        "images": len(subset), "patients": int(subset.patient_id.nunique()),
        "any_target_positive": int(positive.sum()), "all_target_negative": int((~positive).sum()),
        "exact_subset_order_reproduced": reproduced, "reconstruction_source": reconstruction_source,
        "source": "CheXpert train-source frontal images; not the official held-out benchmark",
        "existing_builder": "seed 42; 2500 any-target-positive plus 2500 all-target-negative images",
        "sampling_warning": "Selected prevalence affects AUPRC and threshold metrics; results are for this subset.",
        "policy": "1 positive; 0, -1 and missing negative",
        "new_training_data": "NIH train only; checkpoint selection and thresholds use NIH val only",
        "historical_training_provenance": "Original scripts reference NIH only; past execution cannot be proven from weights alone"})
    if not reproduced:
        raise ValueError("Could not reproduce the saved CheXpert subset from its original sampling rule. Inspect the audit before training.")
    # Missing files are identified together, before an expensive partial run.
    missing = []
    for name, frame in frames.items():
        for index, path in enumerate(frame.image_path):
            if not Path(path).is_file():
                missing.append({"dataset": name, "image_path": path})
            if (index + 1) % 20000 == 0:
                print(f"Checking {name}: {index + 1}/{len(frame)} files", flush=True)
    atomic_csv(args.out / "audits" / "missing_images.csv", pd.DataFrame(missing, columns=["dataset", "image_path"]))
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files missing; see audits/missing_images.csv.")
    log(args, "audits", "complete", overlap=0, external_rows=len(subset))


def conditions(full):
    result = [{"name": "clean", "family": "clean", "level": 0, "parameters": {}}]
    for family, levels in SEVERITY.items():
        for level in ([2] if full else [1, 2, 3]):
            result.append({"name": f"{family}_s{level}", "family": family,
                           "level": level, "parameters": levels[level - 1]})
    return result


def cohorts(args, frames):
    result = {"nih_full": frames["nih_test"], "chexpert_full": frames["chexpert"]}
    for dataset, key in [("nih", "nih_test"), ("chexpert", "chexpert")]:
        frame = frames[key]
        result[f"{dataset}_severity"] = frame.sample(n=min(args.severity_n, len(frame)), random_state=args.eval_seed).sort_index().reset_index(drop=True)
    return result


def lock_protocol(args, frames):
    source = args.root / "code" / "degradation" / "degradations.py"
    config = {"version": 1, "root": str(args.root), "arms": args.arms, "seeds": args.seeds,
              "epochs": args.epochs, "train_batch": args.batch_size, "eval_batch": args.eval_batch, "amp": args.amp,
              "optimizer": {"name": "AdamW", "lr": .0001, "weight_decay": .0001},
              "architecture": "DenseNet121 ImageNet1K_V1; five outputs; BCEWithLogitsLoss",
              "checkpoint_selection": "minimum unaugmented NIH validation BCE; earlier epoch wins ties",
              "threshold_selection": "maximum NIH validation F1 per label; higher threshold wins ties",
              "shared_preprocessing": {"size": [224, 224], "mean": MEAN, "std": STD, "train_horizontal_flip": .5},
              "augmentation_probability": .65, "operations_per_augmented_image": 1,
              "acquisition_operations": PHYSICS_OPERATIONS,
              "generic_operations": {"affine": "degrees=10, translate=.05,.05, scale=.9,1.1",
                                     "resized_crop": "224x224, scale=.85,1.0, ratio=.9,1.1",
                                     "brightness_contrast": "brightness=.2, contrast=.2",
                                     "gaussian_blur": "kernel=9, sigma=.1,2.0"},
              "severity_settings": SEVERITY, "severity_images_per_dataset": args.severity_n,
              "bootstrap_repetitions": args.bootstrap, "evaluation_seed": args.eval_seed,
              "ci_policy": "95% percentile; paired patient resampling plus separate matched seed+patient resampling",
              "multiple_comparisons": "Pointwise exploratory intervals, not multiplicity-adjusted hypothesis tests",
              "primary_summary": "NIH full-cohort equal-family mean moderate-degradation AUROC drop; acquisition minus comparator robustness benefit",
              "prior_data_use": "Protocol locked before these reruns; historical test results have already been examined",
              "data_hashes": {name: frame_hash(frame) for name, frame in frames.items()},
              "script_sha256": file_hash(__file__), "degradation_code_sha256": file_hash(source)}
    path = args.out / "protocol.json"
    if path.exists() and read_json(path) != config:
        raise ValueError("Protocol/code/data changed. Use a new --out folder; existing results are preserved.")
    atomic_json(path, config)
    args.protocol_hash = digest(config)
    code = args.out / "code"
    code.mkdir(exist_ok=True)
    for original in [Path(__file__), source]:
        target = code / original.name
        if original.resolve() != target.resolve():
            shutil.copy2(original, target)
    args.degrader = code / "degradations.py"
    for name, frame in frames.items():
        atomic_csv(args.out / "inputs" / f"{name}.csv", frame)
    for name, frame in cohorts(args, frames).items():
        atomic_csv(args.out / "inputs" / f"{name}.csv", frame)
    atomic_csv(args.out / "exact_degradation_settings.csv", conditions(False))
    old = []
    for path in (args.root / "models" / "checkpoints").glob("*.pt"):
        old.append({"path": str(path), "sha256": file_hash(path), "role": "historical; training seed unrecorded; not counted toward three controlled seeds"})
    atomic_csv(args.out / "audits" / "historical_checkpoints.csv", old)


def degradations(path):
    key = str(path)
    if key not in _DEGRADERS:
        spec = importlib.util.spec_from_file_location("anylung_frozen_degradations", key)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _DEGRADERS[key] = module
    return _DEGRADERS[key]


def degrade(image, condition, image_id, seed, path):
    if condition["family"] == "clean":
        return image
    functions = {"noise": "add_noise", "underexposure": "underexpose", "overexposure": "overexpose",
                 "gaussian_blur": "gaussian_blur", "motion_blur": "motion_blur", "resolution_loss": "resolution_loss"}
    module = degradations(path)
    previous = np.random.get_state()
    np.random.seed(item_seed(seed, image_id, condition["family"]))
    try:
        return getattr(module, functions[condition["family"]])(image, **condition["parameters"])
    finally:
        np.random.set_state(previous)


def transform():
    from torchvision import transforms
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class Images:
    def __init__(self, frame, args, arm="baseline", seed=0, training=False, condition=None):
        self.paths = frame.image_path.tolist()
        self.ids = frame.image_id.tolist()
        self.targets = frame[[f"{label}_true" for label in LABELS]].to_numpy(dtype=np.float32)
        self.arm, self.seed, self.training, self.epoch = arm, seed, training, 0
        self.condition = condition or conditions(True)[0]
        self.eval_seed, self.degrader = args.eval_seed, args.degrader
        self.transform = transform()
        from torchvision import transforms
        self.generic = [transforms.RandomAffine(10, translate=(.05, .05), scale=(.9, 1.1)),
                        transforms.RandomResizedCrop((224, 224), scale=(.85, 1.), ratio=(.9, 1.1)),
                        transforms.ColorJitter(brightness=.2, contrast=.2),
                        transforms.GaussianBlur(9, sigma=(.1, 2.))]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import torch
        from torchvision.transforms import functional
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
        if self.training:
            seed = item_seed(self.seed, self.epoch, self.ids[index], "augmentation")
            rng = random.Random(seed)
            if self.arm != "baseline" and rng.random() < .65:
                if self.arm == "generic":
                    operation = self.generic[rng.randrange(len(self.generic))]
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(seed)
                        image = operation(image)
                else:
                    names = list(PHYSICS_OPERATIONS)
                    if self.arm.endswith("without_noise"):
                        names.remove("noise")
                    if self.arm.endswith("without_exposure"):
                        names = [name for name in names if name not in ["underexposure", "overexposure"]]
                    previous = np.random.get_state()
                    np.random.seed(seed)
                    try:
                        image = degradations(self.degrader).DEGRADATIONS[rng.choice(names)](image)
                    finally:
                        np.random.set_state(previous)
            if random.Random(item_seed(self.seed, self.epoch, self.ids[index], "flip")).random() < .5:
                image = functional.hflip(image)
        else:
            image = degrade(image, self.condition, self.ids[index], self.eval_seed, self.degrader)
        return self.transform(image), torch.from_numpy(self.targets[index].copy()), index


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    import torch
    import cv2
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def build_model(pretrained):
    import torch
    from torchvision import models
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier = torch.nn.Linear(model.classifier.in_features, len(LABELS))
    return model


def runtime(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torchvision
    import cv2
    import matplotlib
    if not torch.cuda.is_available():
        raise RuntimeError("This full runner requires the working CUDA/RTX AnyLung environment.")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    cv2.setNumThreads(1)
    if args.amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("--amp requires GPU bfloat16 support; omit it for FP32.")
    info = {"utc": now(), "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "opencv": cv2.__version__,
            "matplotlib": matplotlib.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "deterministic_algorithms": True}
    runtime_path = args.out / "runtime.json"
    if runtime_path.exists():
        previous = read_json(runtime_path)
        for key in ["python", "torch", "torchvision", "opencv", "numpy", "pandas"]:
            if previous[key] != info[key]:
                raise ValueError(f"Runtime {key} changed; use a new output folder to avoid mixed environments.")
    atomic_json(args.out / "runtime.json", info)
    seed_everything(args.seeds[0])
    # Confirm forward/backward fits before the nine real training jobs begin.
    model = build_model(False).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
        output = model(torch.zeros(args.batch_size, 3, 224, 224, device="cuda"))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(output, torch.zeros_like(output))
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    del model, optimizer, output, loss
    torch.cuda.empty_cache()
    log(args, "runtime", "CUDA forward/backward verified", gpu=info["gpu"])
    return "cuda"


def save_checkpoint(path, payload):
    import torch
    path = Path(path)
    temporary = path.with_suffix(".tmp.pt")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def job_dir(args, arm, seed):
    return args.out / "training" / f"{arm}_seed{seed}"


def best_path(args, arm, seed):
    return job_dir(args, arm, seed) / "best.pt"


def verify_job(args, arm, seed):
    folder = job_dir(args, arm, seed)
    status = folder / "complete.json"
    if not status.exists():
        return False
    record = read_json(status)
    if record["protocol_hash"] != args.protocol_hash or record["checkpoint_sha256"] != file_hash(folder / "best.pt"):
        raise ValueError(f"Completed checkpoint changed: {folder}")
    return True


def train_one(args, frames, arm, seed, device, model_factory=build_model):
    import torch
    from torch.utils.data import DataLoader
    folder = job_dir(args, arm, seed)
    folder.mkdir(parents=True, exist_ok=True)
    if verify_job(args, arm, seed):
        log(args, "training", "verified cache", arm=arm, seed=seed)
        return
    seed_everything(seed)
    model = model_factory(True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    start, best_loss, history, best_epoch = 1, float("inf"), [], 0
    last = folder / "resume.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["protocol_hash"] != args.protocol_hash or state["arm"] != arm or state["seed"] != seed:
            raise ValueError(f"Resume provenance mismatch: {last}")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start, best_loss, history, best_epoch = state["epoch"] + 1, state["best_val_loss"], state["history"], state["best_epoch"]
    training = Images(frames["nih_train"], args, arm=arm, seed=seed, training=True)
    validation = Images(frames["nih_val"], args)
    val_loader = DataLoader(validation, batch_size=args.eval_batch, shuffle=False, num_workers=args.workers,
                            pin_memory=device == "cuda", worker_init_fn=worker_init)
    for epoch in range(start, args.epochs + 1):
        seed_everything(seed + epoch * 1009)
        training.epoch = epoch
        generator = torch.Generator().manual_seed(seed + epoch * 7919)
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, generator=generator,
                            num_workers=args.workers, pin_memory=device == "cuda", worker_init_fn=worker_init)
        begin = time.monotonic()
        total = 0.
        model.train()
        for batch, (images, targets, _) in enumerate(loader, 1):
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=args.amp):
                logits = model(images)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss: {arm} seed {seed} epoch {epoch}")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(images)
            if batch % 100 == 0 or batch == len(loader):
                print(f"{arm} seed {seed} epoch {epoch}/{args.epochs}: batch {batch}/{len(loader)}", flush=True)
        model.eval()
        val_total = 0.
        with torch.inference_mode():
            for images, targets, _ in val_loader:
                logits = model(images.to(device, non_blocking=True))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets.to(device))
                val_total += float(loss) * len(images)
        val_loss = val_total / len(validation)
        if not np.isfinite(val_loss):
            raise FloatingPointError("Nonfinite validation loss.")
        history.append({"arm": arm, "seed": seed, "epoch": epoch, "train_loss": total / len(training),
                        "validation_loss": val_loss, "seconds": time.monotonic() - begin})
        payload = {"model_state_dict": model.state_dict(), "labels": LABELS, "epoch": epoch,
                   "val_loss": val_loss, "arm": arm, "seed": seed, "protocol_hash": args.protocol_hash,
                   "training_dataset": "nih_train", "selection_dataset": "nih_val"}
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            save_checkpoint(folder / "best.pt", payload)
        save_checkpoint(last, {**payload, "optimizer_state_dict": optimizer.state_dict(),
                                "best_val_loss": best_loss, "best_epoch": best_epoch, "history": history})
        atomic_csv(folder / "history.csv", history)
        log(args, "training", "epoch_complete", **history[-1])
    if not (folder / "best.pt").is_file():
        raise RuntimeError("Training has no best checkpoint.")
    atomic_json(folder / "complete.json", {"completed_utc": now(), "arm": arm, "seed": seed,
                "protocol_hash": args.protocol_hash, "best_epoch": best_epoch, "best_val_loss": best_loss,
                "checkpoint_sha256": file_hash(folder / "best.pt"), "epochs_completed": args.epochs,
                "train_frame_hash": frame_hash(frames["nih_train"]), "val_frame_hash": frame_hash(frames["nih_val"]),
                "chexpert_training_rows": 0})
    del model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()


def load_trained(args, arm, seed, device):
    import torch
    if not verify_job(args, arm, seed):
        raise ValueError(f"Training not complete: {arm} seed {seed}")
    state = torch.load(best_path(args, arm, seed), map_location="cpu", weights_only=True)
    if state["labels"] != LABELS or state["arm"] != arm or state["seed"] != seed:
        raise ValueError("Checkpoint identity/label order mismatch.")
    model = build_model(False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.to(device).eval()


def prediction_path(args, cohort, arm, seed, condition):
    return args.out / "predictions" / cohort / f"{arm}_seed{seed}_{condition['name']}.csv"


def prediction_signature(args, frame, arm, seed, condition):
    return {"protocol_hash": args.protocol_hash, "metadata_sha256": frame_hash(frame),
            "checkpoint_sha256": file_hash(best_path(args, arm, seed)), "condition": condition,
            "arm": arm, "training_seed": seed, "corruption_seed": args.eval_seed}


def read_prediction(path, frame, signature):
    metadata = read_json(path.with_suffix(".json"))
    if metadata["signature"] != signature or metadata["sha256"] != file_hash(path):
        raise ValueError(f"Prediction cache/provenance mismatch: {path}")
    prediction = pd.read_csv(path, dtype={"image_id": str, "patient_id": str})
    if prediction.image_id.duplicated().any() or set(prediction.image_id) != set(frame.image_id):
        raise ValueError(f"Image ID mismatch: {path}")
    prediction = prediction.set_index("image_id").loc[frame.image_id].reset_index()
    if not np.array_equal(prediction.patient_id.astype(str), frame.patient_id.astype(str)):
        raise ValueError(f"Patient ID mismatch: {path}")
    for label in LABELS:
        if not np.array_equal(prediction[f"{label}_true"], frame[f"{label}_true"]):
            raise ValueError(f"Target mismatch: {path}, {label}")
        validate_scores(prediction[f"{label}_true"], prediction[f"{label}_prob"])
    return prediction


def predict(args, model, frame, cohort, arm, seed, condition, device, subset_source=None):
    import torch
    from torch.utils.data import DataLoader
    path = prediction_path(args, cohort, arm, seed, condition)
    signature = prediction_signature(args, frame, arm, seed, condition)
    if path.exists():
        return read_prediction(path, frame, signature)
    output = frame[["image_id", "patient_id"] + [f"{label}_true" for label in LABELS]].copy()
    reused = None
    if subset_source is not None:
        full_path, full_frame = subset_source
        source_signature = prediction_signature(args, full_frame, arm, seed, condition)
        source = read_prediction(full_path, full_frame, source_signature).set_index("image_id").loc[frame.image_id]
        probabilities = source[[f"{label}_prob" for label in LABELS]].to_numpy()
        reused = {"path": str(full_path), "sha256": file_hash(full_path)}
    else:
        dataset = Images(frame, args, condition=condition)
        loader = DataLoader(dataset, batch_size=args.eval_batch, shuffle=False, num_workers=args.workers,
                            pin_memory=device == "cuda", worker_init_fn=worker_init)
        probabilities = np.empty((len(frame), len(LABELS)), dtype=np.float32)
        seen = np.zeros(len(frame), dtype=bool)
        with torch.inference_mode():
            for batch, (images, _, indices) in enumerate(loader, 1):
                scores = torch.sigmoid(model(images.to(device, non_blocking=True))).cpu().numpy()
                probabilities[indices.numpy()] = scores
                seen[indices.numpy()] = True
                if batch % 50 == 0 or batch == len(loader):
                    print(f"{cohort}/{arm}/{seed}/{condition['name']}: batch {batch}/{len(loader)}", flush=True)
        if not seen.all() or not np.isfinite(probabilities).all():
            raise FloatingPointError("Incomplete/nonfinite inference output.")
    for j, label in enumerate(LABELS):
        output[f"{label}_prob"] = probabilities[:, j]
    atomic_csv(path, output)
    atomic_json(path.with_suffix(".json"), {"signature": signature, "sha256": file_hash(path),
                                           "reused_from": reused, "completed_utc": now()})
    return output


def freeze_all_thresholds(args, validation):
    rows, sources = [], []
    clean = conditions(True)[0]
    for arm in args.arms:
        for seed in args.seeds:
            path = prediction_path(args, "nih_val", arm, seed, clean)
            signature = prediction_signature(args, validation, arm, seed, clean)
            frame = read_prediction(path, validation, signature)
            sources.append({"path": str(path), "sha256": file_hash(path)})
            for label in LABELS:
                threshold, f1 = validation_threshold(frame[f"{label}_true"], frame[f"{label}_prob"])
                rows.append({"arm": arm, "seed": seed, "label": label, "threshold": threshold,
                             "validation_f1": f1, "selected_on": "nih_val", "objective": "max_F1_higher_threshold_ties"})
    record = {"protocol_hash": args.protocol_hash, "validation_sources": sources, "thresholds": rows}
    path = args.out / "threshold_lock.json"
    if path.exists():
        if read_json(path)["record"] != record:
            raise ValueError("Frozen validation thresholds changed; choose a new output folder.")
    else:
        atomic_json(path, {"frozen_before_test_inference_utc": now(), "record": record})
    atomic_csv(args.out / "tables" / "thresholds_validation_only.csv", rows)
    log(args, "thresholds", "all frozen", split="nih_val", models=len(args.arms) * len(args.seeds))
    return {(arm, seed): {row["label"]: row["threshold"] for row in rows if row["arm"] == arm and row["seed"] == seed}
            for arm in args.arms for seed in args.seeds}


def inference(args, frames, device):
    import torch
    # All nine threshold sets are frozen before any new test/external inference.
    clean = conditions(True)[0]
    for arm in args.arms:
        for seed in args.seeds:
            model = load_trained(args, arm, seed, device)
            predict(args, model, frames["nih_val"], "nih_val", arm, seed, clean, device)
            del model
    thresholds = freeze_all_thresholds(args, frames["nih_val"])
    datasets = cohorts(args, frames)
    for arm in args.arms:
        for seed in args.seeds:
            model = load_trained(args, arm, seed, device)
            for cohort, frame in datasets.items():
                full = cohort.endswith("_full")
                for condition in conditions(full):
                    reuse = None
                    if not full and condition["level"] in [0, 2]:
                        source_cohort = cohort.replace("_severity", "_full")
                        reuse = (prediction_path(args, source_cohort, arm, seed, condition), datasets[source_cohort])
                    predict(args, model, frame, cohort, arm, seed, condition, device, reuse)
                    log(args, "evaluation", "condition_complete", cohort=cohort, arm=arm, seed=seed, condition=condition["name"])
            del model
            torch.cuda.empty_cache()
    return thresholds


def patient_and_seed_draws(patient_ids, seeds, repetitions, seed):
    groups, inverse = np.unique(np.asarray(patient_ids, dtype=str), return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        counts = np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))
        yield counts[inverse], rng.integers(0, seeds, seeds)


def score_condition(args, cohort, frame, condition, thresholds):
    caches, signatures = [], []
    for arm in args.arms:
        arm_caches = []
        for seed in args.seeds:
            path = prediction_path(args, cohort, arm, seed, condition)
            signature = prediction_signature(args, frame, arm, seed, condition)
            prediction = read_prediction(path, frame, signature)
            signatures.append({"path": str(path), "sha256": file_hash(path), "thresholds": thresholds[(arm, seed)]})
            arm_caches.append([ScoreCache(prediction[f"{label}_true"], prediction[f"{label}_prob"], thresholds[(arm, seed)][label])
                               for label in LABELS])
        caches.append(arm_caches)
    signature = digest({"protocol": args.protocol_hash, "sources": signatures})
    cache_path = args.out / "statistics" / f"{cohort}_{condition['name']}.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as saved:
            if str(saved["signature"].item()) != signature:
                raise ValueError(f"Statistics cache provenance mismatch: {cache_path}")
            return saved["points"].copy(), saved["boot"].copy(), saved["hierarchical"].copy()

    def scores(weights=None):
        values = np.array([[[cache.score(weights) for cache in seed_caches] for seed_caches in arm_caches] for arm_caches in caches])
        return np.concatenate([values, values.mean(axis=2, keepdims=True)], axis=2)

    points = scores()
    boot = np.empty((args.bootstrap, len(args.arms), len(LABELS) + 1, len(METRICS)))
    hierarchical = np.empty_like(boot)
    for rep, (weights, seed_indices) in enumerate(patient_and_seed_draws(frame.patient_id, len(args.seeds), args.bootstrap, args.eval_seed)):
        current = scores(weights)
        # Mean of seed-specific metrics, never AUROC of an averaged-probability ensemble.
        boot[rep] = current.mean(axis=1)
        hierarchical[rep] = current[:, seed_indices].mean(axis=1)
        if (rep + 1) % 100 == 0:
            print(f"Statistics {cohort}/{condition['name']}: {rep + 1}/{args.bootstrap}", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, signature=np.array(signature), points=points, boot=boot, hierarchical=hierarchical)
    os.replace(temporary, cache_path)
    return points, boot, hierarchical


def summarize_cube(args, cohort, frame, condition, cube, clean_cube):
    points, bootstrap, hierarchical = cube
    clean_points, clean_bootstrap, clean_hierarchical = clean_cube
    scopes = LABELS + ["macro"]
    per_seed, estimates, comparisons = [], [], []
    common = {"cohort": cohort, "condition": condition["name"], "family": condition["family"], "severity": condition["level"],
              "images": len(frame), "patients": frame.patient_id.nunique(), "seeds": len(args.seeds)}
    for a, arm in enumerate(args.arms):
        for l, label in enumerate(scopes):
            for m, metric in enumerate(METRICS):
                values = points[a, :, l, m]
                low, high, valid = interval(bootstrap[:, a, l, m])
                hlow, hhigh, hvalid = interval(hierarchical[:, a, l, m])
                estimates.append({**common, "arm": arm, "label": label, "metric": metric,
                                  "mean": values.mean(), "seed_sd": values.std(ddof=1),
                                  "patient_ci_low": low, "patient_ci_high": high, "valid_patient_resamples": valid,
                                  "seed_patient_ci_low": hlow, "seed_patient_ci_high": hhigh, "valid_seed_patient_resamples": hvalid,
                                  "threshold_source": "NIH validation only"})
                for s, seed in enumerate(args.seeds):
                    per_seed.append({**common, "arm": arm, "label": label, "metric": metric, "seed": seed, "value": values[s]})
    contrasts = [("acquisition", "baseline"), ("generic", "baseline"), ("acquisition", "generic")]
    contrasts += [("acquisition", arm) for arm in args.arms if arm not in ARMS]
    for candidate, control in contrasts:
        a, b = args.arms.index(candidate), args.arms.index(control)
        for kind in ["score_difference"] + (["drop_reduction"] if condition["level"] != 0 else []):
            if kind == "score_difference":
                difference = points[a] - points[b]
                boot_difference = bootstrap[:, a] - bootstrap[:, b]
                hierarchical_difference = hierarchical[:, a] - hierarchical[:, b]
            else:
                difference = (clean_points[b] - points[b]) - (clean_points[a] - points[a])
                boot_difference = (clean_bootstrap[:, b] - bootstrap[:, b]) - (clean_bootstrap[:, a] - bootstrap[:, a])
                hierarchical_difference = (clean_hierarchical[:, b] - hierarchical[:, b]) - (clean_hierarchical[:, a] - hierarchical[:, a])
            for l, label in enumerate(scopes):
                for m, metric in enumerate(METRICS):
                    lo, hi, valid = interval(boot_difference[:, l, m])
                    hlo, hhi, hvalid = interval(hierarchical_difference[:, l, m])
                    comparisons.append({**common, "candidate": candidate, "control": control, "comparison": kind,
                                        "label": label, "metric": metric, "mean_difference": difference[:, l, m].mean(),
                                        "seed_sd_difference": difference[:, l, m].std(ddof=1),
                                        "patient_ci_low": lo, "patient_ci_high": hi, "valid_patient_resamples": valid,
                                        "seed_patient_ci_low": hlo, "seed_patient_ci_high": hhi, "valid_seed_patient_resamples": hvalid,
                                        "positive_favors": candidate})
    return per_seed, estimates, comparisons


def analyze(args, frames, thresholds):
    per_seed, estimates, paired = [], [], []
    for cohort, frame in cohorts(args, frames).items():
        clean_condition = conditions(True)[0]
        clean = score_condition(args, cohort, frame, clean_condition, thresholds)
        moderate = []
        for condition in conditions(cohort.endswith("_full")):
            cube = clean if condition["level"] == 0 else score_condition(args, cohort, frame, condition, thresholds)
            one_seed, means, comparisons = summarize_cube(args, cohort, frame, condition, cube, clean)
            per_seed.extend(one_seed)
            estimates.extend(means)
            paired.extend(comparisons)
            if condition["level"] == 2:
                moderate.append(cube)
            atomic_csv(args.out / "tables" / "per_seed_metrics.csv", per_seed)
            atomic_csv(args.out / "tables" / "means_sd_and_cis.csv", estimates)
            atomic_csv(args.out / "tables" / "paired_comparisons.csv", paired)
            log(args, "statistics", "condition_complete", cohort=cohort, condition=condition["name"])
        if cohort.endswith("_full"):
            # Identical draw order across conditions preserves correlations between degradations.
            mean_cube = tuple(np.mean([cube[i] for cube in moderate], axis=0) for i in range(3))
            descriptor = {"name": "mean_six_moderate_families", "family": "mean_six_families", "level": 2}
            one_seed, means, comparisons = summarize_cube(args, cohort, frame, descriptor, mean_cube, clean)
            per_seed.extend(one_seed)
            estimates.extend(means)
            paired.extend(comparisons)
    atomic_csv(args.out / "tables" / "per_seed_metrics.csv", per_seed)
    estimates = atomic_csv(args.out / "tables" / "means_sd_and_cis.csv", estimates)
    paired = atomic_csv(args.out / "tables" / "paired_comparisons.csv", paired)
    macro = estimates[estimates.label == "macro"]
    columns = ["mean", "seed_sd", "patient_ci_low", "patient_ci_high", "seed_patient_ci_low", "seed_patient_ci_high"]
    master = macro.pivot(index=["cohort", "arm", "condition", "family", "severity", "images", "patients", "seeds"],
                         columns="metric", values=columns)
    master.columns = [f"{metric}_{stat}" for stat, metric in master.columns]
    master = master.reset_index()
    master["threshold_source"] = "NIH validation only"
    atomic_csv(args.out / "tables" / "MASTER_RESULTS.csv", master)
    atomic_csv(args.out / "tables" / "PRIMARY_COMPARISON.csv", paired[(paired.cohort == "nih_full") &
        (paired.condition == "mean_six_moderate_families") & (paired.label == "macro") &
        (paired.metric == "auroc") & (paired.comparison == "drop_reduction")])
    make_figures(args, estimates, paired)
    return master, paired


def make_figures(args, estimates, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"baseline": "#315c85", "generic": "#39774f", "acquisition": "#b44742"}
    figures = args.out / "figures"
    figures.mkdir(exist_ok=True)
    macro = estimates[estimates.label == "macro"]
    for cohort in ["nih_severity", "chexpert_severity"]:
        for metric in ["auroc", "auprc", "f1"]:
            fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
            for ax, family in zip(axes.flat, SEVERITY):
                for arm in args.arms:
                    points = macro[(macro.cohort == cohort) & (macro.arm == arm) & (macro.metric == metric)]
                    curve = pd.concat([points[points.condition == "clean"], points[points.family == family]]).sort_values("severity")
                    ax.plot(curve.severity, curve["mean"], "o-", color=colors.get(arm), label=arm)
                    ax.fill_between(curve.severity, curve.seed_patient_ci_low, curve.seed_patient_ci_high,
                                    color=colors.get(arm), alpha=.12)
                ax.set(title=family, xlabel="Severity", ylabel=f"Macro {metric.upper()}")
                ax.set_xticks([0, 1, 2, 3], ["Clean", "Mild", "Moderate", "Severe"])
                ax.grid(axis="y", alpha=.2)
            axes.flat[0].legend(fontsize=8)
            fig.suptitle(f"{cohort}: mean across training seeds; paired seed/patient 95% intervals")
            fig.savefig(figures / f"{cohort}_{metric}.png", dpi=200)
            plt.close(fig)
    for cohort in ["nih_full", "chexpert_full"]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        for ax, metric in zip(axes, ["auroc", "auprc"]):
            data = macro[(macro.cohort == cohort) & (macro.condition == "clean") & (macro.metric == metric)]
            for i, arm in enumerate(args.arms):
                row = data[data.arm == arm].iloc[0]
                ax.scatter(i, row["mean"], color=colors.get(arm))
                ax.vlines(i, row.seed_patient_ci_low, row.seed_patient_ci_high, color=colors.get(arm))
            ax.set_xticks(range(len(args.arms)), args.arms, rotation=20)
            ax.set_ylabel(f"Clean macro {metric.upper()}")
            ax.grid(axis="y", alpha=.2)
        fig.savefig(figures / f"{cohort}_clean_comparison.png", dpi=200)
        plt.close(fig)


def evidence_package(args, status, error=None):
    jobs = []
    for arm in args.arms:
        for seed in args.seeds:
            folder = job_dir(args, arm, seed)
            marker = folder / "complete.json"
            if marker.exists():
                record = read_json(marker)
                jobs.append({"arm": arm, "seed": seed, "state": "completed", "checkpoint": str(folder / "best.pt"),
                             "checkpoint_sha256": record["checkpoint_sha256"], "best_epoch": record["best_epoch"],
                             "best_val_loss": record["best_val_loss"], "chexpert_training_rows": record["chexpert_training_rows"]})
            else:
                jobs.append({"arm": arm, "seed": seed, "state": "incomplete", "checkpoint": str(folder / "best.pt")})
    atomic_csv(args.out / "tables" / "seed_checkpoint_registry.csv", jobs)
    complete = sum(row["state"] == "completed" for row in jobs)
    lines = ["# AnyLung Seven-Step Evidence", "", f"Status: **{status}**", "",
             f"Completed training jobs: {complete}/{len(jobs)}. Seeds: {args.seeds}.", "",
             "NIH -> patient-separated splits -> baseline/generic/acquisition training -> validation-only thresholds",
             "-> clean and severity evaluation -> repeated-seed statistics -> CheXpert external evaluation -> conclusion.", "",
             "Main table: `tables/MASTER_RESULTS.csv`. Primary comparison: `tables/PRIMARY_COMPARISON.csv`.",
             "Individual seeds: `tables/per_seed_metrics.csv`. Paired effects: `tables/paired_comparisons.csv`.",
             "Frozen thresholds: `tables/thresholds_validation_only.csv` and `threshold_lock.json`.",
             "Audits: `audits/`. Raw predictions: `predictions/`. Checkpoints and histories: `training/`.",
             "Settings and data hashes: `protocol.json`. Logs: `run_log.jsonl`. Figures: `figures/`.",
             "Code snapshot: `code/`. File hashes: `evidence_manifest.json`.", "",
             "## Interpretation", "",
             "The baseline includes the original horizontal flip. Generic and acquisition arms each apply one extra operation with probability 0.65.",
             "Full NIH test and the selected 5,000-image CheXpert subset receive clean and moderate-condition evaluation.",
             f"Mild/moderate/severe curves use a fixed, random, label-independent subset of up to {args.severity_n} images per dataset.",
             "Compare clean and corrupted scores within the same cohort. Moderate subset predictions are reused exactly from full-cohort predictions.",
             "All three seeds contribute equally; uncertainty is not computed by pretending seed-repeated images are independent.",
             "No CheXpert data participates in training, checkpoint selection or threshold selection in this runner.",
             "CheXpert uncertainty and blanks are treated as negative, matching the existing project; the subset has selected prevalence.",
             "Historical test results have already been examined. These are controlled retrospective reruns, not a newly untouched test set.",
             "Synthetic degradations are acquisition-inspired proxies. They do not establish clinical readiness.",
             "A confidence interval containing zero does not support a clear directional improvement. Report it even when unfavorable."]
    primary = args.out / "tables" / "PRIMARY_COMPARISON.csv"
    if status == "complete" and primary.exists():
        lines += ["", "## Measured Primary Effects", ""]
        for row in pd.read_csv(primary).itertuples():
            lines.append(f"- {row.candidate} vs {row.control}: mean AUROC-drop reduction {row.mean_difference:.4f}; "
                         f"seed/patient 95% interval [{row.seed_patient_ci_low:.4f}, {row.seed_patient_ci_high:.4f}].")
    else:
        lines += ["", "Results are incomplete. Rerun the same command to resume completed checkpoints and predictions."]
    (args.out / "README_EVIDENCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    inventory = []
    for path in sorted(args.out.rglob("*")):
        if not path.is_file() or path.name in ["evidence_manifest.json", "run.lock"] or ".tmp" in path.name:
            continue
        # Resume optimizer states are recoverability artifacts; best-model counterparts are hashed.
        inventory.append({"path": str(path.relative_to(args.out)), "bytes": path.stat().st_size,
                          "sha256": None if path.name == "resume.pt" else file_hash(path)})
    atomic_json(args.out / "evidence_manifest.json", {
        "updated_utc": now(), "status": status, "error": error, "protocol_hash": getattr(args, "protocol_hash", None),
        "jobs": jobs, "files": inventory, "training_seed_count_per_arm": len(args.seeds),
        "statistics": {"seed_sd": "sample SD across independent training seeds, ddof=1",
                       "patient_CIs": "Resample patients; average seed-specific metrics with seeds fixed",
                       "seed_patient_CIs": "Resample patients and matched seed indices; only three seeds limits tail precision",
                       "paired": "Same images, corruptions, patient draws and seed draws for all arms",
                       "interpretation": "Pointwise percentile intervals; not adjusted for multiple comparisons"},
        "raw_image_files": "Referenced by input CSVs; not duplicated into the evidence package",
        "historical_results": "Existing checkpoints and output folders are preserved separately"})


def self_test(args):
    """CPU-only software tests; all artificial data stays in a temporary folder."""
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
    import torch
    from types import SimpleNamespace
    torch.set_num_threads(2)
    rng = np.random.default_rng(22)
    for _ in range(20):
        y, p, w = rng.integers(0, 2, 100), rng.integers(0, 11, 100) / 10, rng.integers(0, 4, 100)
        predicted = p >= .3
        expected = [roc_auc_score(y, p, sample_weight=w), average_precision_score(y, p, sample_weight=w),
                    f1_score(y, predicted, sample_weight=w), precision_score(y, predicted, sample_weight=w, zero_division=0),
                    recall_score(y, predicted, sample_weight=w), recall_score(1-y, 1-predicted, sample_weight=w)]
        np.testing.assert_allclose(ScoreCache(y, p, .3).score(w), expected, atol=1e-12)
        threshold, best = validation_threshold(y, p)
        reference = max((f1_score(y, p >= t), t) for t in np.unique(p))
        np.testing.assert_allclose([best, threshold], reference)
    for weights, _ in patient_and_seed_draws(["a", "a", "b", "c", "c"], 3, 20, 9):
        assert weights[0] == weights[1] and weights[3] == weights[4]
        assert weights[0] + weights[2] + weights[3] == 3
    assert len(conditions(False)) == 19 and len(conditions(True)) == 7

    def tiny_model(pretrained):
        return torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.ReLU(),
                                   torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 5))

    with tempfile.TemporaryDirectory(prefix="anylung_seven_step_test_") as temporary:
        folder = Path(temporary)
        rows = []
        for index in range(8):
            path = folder / f"image{index}.png"
            Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(path)
            rows.append({"image_id": f"image{index}", "patient_id": f"patient{index // 2}", "image_path": str(path),
                         **{f"{label}_true": (index + j) % 2 for j, label in enumerate(LABELS)}})
        frame = pd.DataFrame(rows)
        synthetic = {"nih_train": frame, "nih_val": frame, "nih_test": frame, "chexpert": frame}
        parameters = dict(root=args.root, epochs=2, batch_size=2, eval_batch=2, workers=0, amp=False,
                          arms=ARMS, seeds=[7, 42, 99], eval_seed=123, protocol_hash="synthetic_test_only",
                          degrader=args.root / "code" / "degradation" / "degradations.py", bootstrap=8, severity_n=8)
        continuous = SimpleNamespace(out=folder / "continuous", **parameters)
        resumed = SimpleNamespace(out=folder / "resumed", **parameters)
        continuous.out.mkdir()
        resumed.out.mkdir()
        train_one(continuous, synthetic, "generic", 7, "cpu", tiny_model)
        resumed.epochs = 1
        train_one(resumed, synthetic, "generic", 7, "cpu", tiny_model)
        (job_dir(resumed, "generic", 7) / "complete.json").unlink()
        resumed.epochs = 2
        train_one(resumed, synthetic, "generic", 7, "cpu", tiny_model)
        a = torch.load(job_dir(continuous, "generic", 7) / "resume.pt", weights_only=True)["model_state_dict"]
        b = torch.load(job_dir(resumed, "generic", 7) / "resume.pt", weights_only=True)["model_state_dict"]
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        assert verify_job(resumed, "generic", 7)
        for condition in conditions(False):
            first = Images(frame, continuous, condition=condition)[0][0]
            second = Images(frame, continuous, condition=condition)[0][0]
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        for arm in ["baseline", "generic", "acquisition", "acquisition_without_noise", "acquisition_without_exposure"]:
            dataset = Images(frame, continuous, arm=arm, seed=7, training=True)
            dataset.epoch = 2
            assert dataset[0][0].shape == (3, 224, 224)
        from torch.utils.data import DataLoader
        spawned = DataLoader(Images(frame, continuous), batch_size=2, num_workers=2, worker_init_fn=worker_init)
        seen = np.concatenate([indices.numpy() for _, _, indices in spawned])
        np.testing.assert_array_equal(seen, np.arange(len(frame)))
        model = tiny_model(False).eval()
        model.load_state_dict(torch.load(best_path(continuous, "generic", 7), weights_only=True)["model_state_dict"])
        clean = conditions(True)[0]
        output = predict(continuous, model, frame, "toy_full", "generic", 7, clean, "cpu")
        cached = predict(continuous, model, frame, "toy_full", "generic", 7, clean, "cpu")
        np.testing.assert_allclose(output[[f"{label}_prob" for label in LABELS]], cached[[f"{label}_prob" for label in LABELS]])
        subset = frame.iloc[[3, 1]].reset_index(drop=True)
        reused = predict(continuous, model, subset, "toy_severity", "generic", 7, clean, "cpu",
                         (prediction_path(continuous, "toy_full", "generic", 7, clean), frame))
        assert reused.image_id.tolist() == subset.image_id.tolist()
        signature = prediction_signature(continuous, frame, "generic", 7, clean)
        bad = dict(signature, arm="wrong")
        try:
            read_prediction(prediction_path(continuous, "toy_full", "generic", 7, clean), frame, bad)
            raise AssertionError("Cache did not reject altered provenance")
        except ValueError:
            pass
        # Exercise the nine-model statistics and every report/plot path using synthetic predictions.
        stats = SimpleNamespace(out=folder / "statistics_test", **parameters)
        stats.out.mkdir()
        thresholds = {(arm, seed): {label: .3 for label in LABELS} for arm in ARMS for seed in stats.seeds}
        for arm in ARMS:
            for seed in stats.seeds:
                target = best_path(stats, arm, seed)
                target.parent.mkdir(parents=True)
                target.write_bytes(b"synthetic checkpoint identity; never loaded")
                for cohort, meta in cohorts(stats, synthetic).items():
                    for condition in conditions(cohort.endswith("_full")):
                        prediction = meta[["image_id", "patient_id"] + [f"{label}_true" for label in LABELS]].copy()
                        for label in LABELS:
                            prediction[f"{label}_prob"] = rng.random(len(meta))
                        path = prediction_path(stats, cohort, arm, seed, condition)
                        atomic_csv(path, prediction)
                        atomic_json(path.with_suffix(".json"), {"signature": prediction_signature(stats, meta, arm, seed, condition),
                                                                "sha256": file_hash(path)})
        master, paired = analyze(stats, synthetic, thresholds)
        assert len(master) == 162  # Two full cohorts x 8 summaries + two severity cohorts x 19, all x 3 arms.
        assert len(list((stats.out / "figures").glob("*.png"))) == 8
        assert set(paired.comparison) == {"score_difference", "drop_reduction"}
        table_path = stats.out / "tables" / "MASTER_RESULTS.csv"
        assert table_path.is_file()
        evidence_package(stats, "synthetic_verification_only")
        manifest = read_json(stats.out / "evidence_manifest.json")
        for entry in manifest["files"]:
            if entry["sha256"] is not None:
                assert file_hash(stats.out / entry["path"]) == entry["sha256"]
    print("SELF-TEST PASSED: reference metrics, threshold selection, patient draws, CPU training/resume, all augmentations, "
          "paired deterministic corruptions, inference/cache/subset reuse, nine-model statistics, tables and figures.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(r"D:\AnyLung-RX"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 99])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--severity-n", type=int, default=2000)
    parser.add_argument("--eval-seed", type=int, default=20261004)
    parser.add_argument("--amp", action="store_true", help="Use bfloat16 training for every arm; inference stays FP32.")
    parser.add_argument("--leave-out", choices=["noise", "exposure"], help="Optional fourth arm at all three seeds; off by default.")
    parser.add_argument("--check-only", action="store_true", help="Audit and lock protocol; do not train or evaluate.")
    parser.add_argument("--self-test", action="store_true", help="CPU-only tests on synthetic data; no real experiment.")
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.out = (args.out or args.root / "results" / "isef_seven_step_v1").resolve()
    args.arms = ARMS + (["acquisition_without_" + args.leave_out] if args.leave_out else [])
    if len(args.seeds) < 3 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use at least three distinct nonnegative training seeds.")
    if args.bootstrap < 1000:
        parser.error("Use at least 1000 bootstrap repetitions for the final experiment.")
    if min(args.epochs, args.batch_size, args.eval_batch, args.severity_n) < 1 or args.workers < 0:
        parser.error("Counts must be positive and workers nonnegative.")
    if args.out == args.root or args.out in args.root.parents:
        parser.error("Use a dedicated output subfolder, not the project root or an ancestor.")
    return args


def main():
    args = parse_args()
    if args.self_test:
        self_test(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with exclusive_run(args.out):
        # Reject an incompatible rerun before changing a previous evidence report.
        frames = load_frames(args.root)
        lock_protocol(args, frames)
        log(args, "run", "started", output=str(args.out), jobs=len(args.arms) * len(args.seeds))
        status, error = "incomplete", None
        try:
            audit(args, frames)
            if args.check_only:
                status = "audits_complete_training_not_started"
                return
            if shutil.disk_usage(args.out).free < 4 * 1024 ** 3:
                raise OSError("Keep at least 4 GiB free on the output drive for checkpoints and predictions.")
            device = runtime(args)
            for seed in args.seeds:
                for arm in args.arms:
                    train_one(args, frames, arm, seed, device)
            thresholds = inference(args, frames, device)
            analyze(args, frames, thresholds)
            status = "complete"
            log(args, "run", status)
        except KeyboardInterrupt:
            status, error = "interrupted_resumable", "User interruption; completed epochs and predictions retained."
            log(args, "run", status)
            raise SystemExit(130)
        except Exception as exc:
            status, error = "failed_resumable", f"{type(exc).__name__}: {exc}"
            log(args, "run", status, error=error)
            (args.out / "failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            evidence_package(args, status, error)
            print(f"Evidence folder: {args.out}\nStatus: {status}", flush=True)


if __name__ == "__main__":
    main()
