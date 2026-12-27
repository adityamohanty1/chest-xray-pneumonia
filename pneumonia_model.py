"""
Pneumonia X-ray model + class-imbalance experiment.

  python pneumonia_model.py demo                      check the install with fake images
  python pneumonia_model.py prepare --data rsna       read the RSNA X-rays once
  python pneumonia_model.py train --quick             small trial on real X-rays
  python pneumonia_model.py train                     train every ratio x seed
  python pneumonia_model.py analyze                   tables, statistics, graph
  python pneumonia_model.py scan --images my_xrays    score a folder of images
  python app.py                                       open the app in your browser

Research tool only. Not for diagnosing anyone.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torchvision import models
from torchvision.transforms import v2

# ---------------------------------------------------------------- settings
# These are the experiment's design decisions. Fix them before the real runs.
RATIOS = [1, 5, 10, 20, 50]     # normal images per 1 pneumonia image
SEEDS = [0, 1, 2]               # repeat runs per ratio
TRAIN_TOTAL = 4000              # training images in EVERY run (held constant)
VAL_PER_CLASS = 500             # validation: same images for every run
TEST_PER_CLASS = 1000           # test: same images for every run
MIN_AGE = 18                    # adults only
IMAGE_SIZE = 224
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
MAX_EPOCHS = 30
PATIENCE = 5                    # stop after this many epochs without improvement
STOP_ON = "loss"                # "loss" (validation loss) or "auroc"
TARGET_SPECIFICITY = 0.90       # for the second, matched cutoff
SPLIT_SEED = 2026               # decides who is in train / val / test
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}


def pick_device():
    if torch.cuda.is_available():
        try:                                                  # some cards are too old or new for this PyTorch
            nn.Conv2d(1, 1, 3).cuda()(torch.zeros(1, 1, 8, 8).cuda()).sum().item()
            return torch.device("cuda")
        except Exception as e:
            print(f"Graphics card found but this PyTorch cannot use it, using the processor instead: {e}")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- images
def to_square_uint8(img, size=None):
    """Grayscale, pad to a square (no stretching), resize."""
    img = img.convert("L")
    side = max(img.size)
    canvas = Image.new("L", (side, side), 0)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    size = size or IMAGE_SIZE
    return np.asarray(canvas.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def read_dicom(path):
    import pydicom
    d = pydicom.dcmread(path)
    px = d.pixel_array
    if px.dtype != np.uint8:
        px = px.astype(np.float32)
        px = ((px - px.min()) / max(float(px.max() - px.min()), 1.0) * 255).astype(np.uint8)
    if d.get("PhotometricInterpretation") == "MONOCHROME1":   # stored inverted
        px = 255 - px
    return Image.fromarray(px), d


def open_any(path):
    """Open a .dcm, .png, .jpg ... as a picture."""
    path = Path(path)
    if path.suffix.lower() == ".dcm":
        return read_dicom(path)[0]
    img = Image.open(path)
    if img.mode.startswith("I"):                              # 16-bit PNG/TIFF
        a = np.asarray(img).astype(np.float32)
        img = Image.fromarray(((a - a.min()) / max(float(a.max() - a.min()), 1.0) * 255).astype(np.uint8))
    img.load()
    return img


def parse_age(value):
    digits = "".join(c for c in str(value) if c.isdigit())
    return int(digits) if digits else -1


# ---------------------------------------------------------------- prepare
def prepare(data, work):
    """Read every Normal / Lung Opacity X-ray once and save small copies."""
    data, work = Path(data), Path(work)
    found = list(data.rglob("stage_2_detailed_class_info.csv"))
    if not found:
        raise SystemExit(f"stage_2_detailed_class_info.csv not found in {data.resolve()}. "
                         "Unzip the Kaggle download into that folder.")
    image_dir = found[0].parent / "stage_2_train_images"
    info = pd.read_csv(found[0]).drop_duplicates("patientId")
    info = info[info["class"].isin(["Normal", "Lung Opacity"])].sort_values("patientId")

    # RSNA's IDs are per image. Its optional mapping file links them back to NIH
    # patients, so one person's X-rays cannot land in both training and test.
    person = {}
    for m in data.rglob("*mapping*.json"):
        for row in json.loads(m.read_text()):
            if "subset_img_id" in row and "img_id" in row:
                person[row["subset_img_id"]] = str(row["img_id"]).split("_")[0]

    images, rows, skipped = [], [], 0
    for n, (pid, label) in enumerate(zip(info["patientId"], info["class"]), 1):
        try:
            img, d = read_dicom(image_dir / f"{pid}.dcm")
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print(f"  could not read {pid}: {e}")
            continue
        age = parse_age(d.get("PatientAge", ""))
        if age >= MIN_AGE:
            images.append(to_square_uint8(img))
            rows.append(dict(image_id=pid, person=person.get(pid, pid),
                             label=int(label == "Lung Opacity"), age=age,
                             sex=str(d.get("PatientSex", "")), view=str(d.get("ViewPosition", ""))))
        if n % 1000 == 0:
            print(f"  read {n} of {len(info)}")
    if not rows:
        raise SystemExit(f"No usable images found in {image_dir}")

    meta = pd.DataFrame(rows)
    meta["split"] = make_splits(meta)
    work.mkdir(parents=True, exist_ok=True)
    np.save(work / "images.npy", np.stack(images))
    meta.to_csv(work / "images.csv", index=False)
    print(f"\nSaved {len(meta)} adult X-rays. Unreadable: {skipped}.")
    print(meta.groupby(["split", "label"]).size().unstack().rename(columns={0: "normal", 1: "pneumonia"}))
    if not person:
        print("\nNOTE: no RSNA-to-NIH mapping file found, so repeat patients could not be checked.")


def make_splits(meta):
    """Fixed test and validation sets, split by person."""
    people = np.random.default_rng(SPLIT_SEED).permutation(np.array(sorted(set(meta["person"])), dtype=object))
    rows_of = {p: g for p, g in meta.groupby("person")["label"]}
    split = pd.Series("train", index=meta.index)
    need = {("test", 0): TEST_PER_CLASS, ("test", 1): TEST_PER_CLASS,
            ("val", 0): VAL_PER_CLASS, ("val", 1): VAL_PER_CLASS}
    for p in people:
        g = rows_of[p]
        for name in ("test", "val"):
            if any(need[name, y] > 0 for y in g):
                for i, y in g.items():
                    if need[name, y] > 0:
                        split[i], need[name, y] = name, need[name, y] - 1
                    else:
                        split[i] = "unused"    # keeps this person out of training
                break
    if any(need.values()):
        raise SystemExit(f"Not enough images to fill validation/test: {need}")
    return split


def sample_training_set(meta, ratio, seed):
    """Same total size every time; only the class mix changes."""
    n_pos = round(TRAIN_TOTAL / (1 + ratio))
    n_neg = TRAIN_TOTAL - n_pos
    pool = meta[meta["split"] == "train"]
    pos, neg = pool.index[pool["label"] == 1], pool.index[pool["label"] == 0]
    if n_pos > len(pos) or n_neg > len(neg):
        raise SystemExit(f"Ratio {ratio}:1 needs {n_pos} pneumonia + {n_neg} normal, but only "
                         f"{len(pos)} + {len(neg)} are available. Lower TRAIN_TOTAL.")
    rng = np.random.default_rng(1000 + seed)
    return np.concatenate([rng.permutation(pos)[:n_pos], rng.permutation(neg)[:n_neg]]), n_pos, n_neg


# ---------------------------------------------------------------- model
def build_model(pretrained=True):
    net = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    net.classifier = nn.Linear(net.classifier.in_features, 1)
    return net


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved.setdefault("size", IMAGE_SIZE)
    net = build_model(pretrained=False)
    net.load_state_dict(saved.pop("state"))
    return net.to(device).eval(), saved


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_batch(arr, device):
    x = torch.from_numpy(np.array(arr)).to(device).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def predict(net, images, device):
    """Probability of pneumonia for each image."""
    net.eval()
    out = []
    for i in range(0, len(images), 64):
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            out.append(net(to_batch(images[i:i + 64], device)).squeeze(1).float().cpu())
    return torch.sigmoid(torch.cat(out)).double().numpy()


@torch.no_grad()
def evidence_map(net, image, device):
    """Class activation map: which areas pushed the score up.

    The model averages its last feature map and applies one weight per feature,
    so weight x feature at each spot is that spot's share of the final score.
    """
    net.eval()
    features = torch.relu(net.features(to_batch(image[None], device)))[0]
    cam = torch.einsum("c,chw->hw", net.classifier.weight[0], features)
    cam = cam.clamp(min=0).float().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def cutoff_for_specificity(y, p):
    """Cutoff that leaves TARGET_SPECIFICITY of normal validation images below it."""
    return float(np.quantile(p[y == 0], TARGET_SPECIFICITY))


def rates(y, p, cutoff):
    flagged = p > cutoff
    return float((~flagged[y == 1]).mean()), float(flagged[y == 0].mean())   # FNR, FPR


def train_one(ratio, seed, images, meta, work, device, pretrained=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    idx, n_pos, n_neg = sample_training_set(meta, ratio, seed)
    y_all = meta["label"].to_numpy()
    val, test = (meta.index[meta["split"] == s].to_numpy() for s in ("val", "test"))
    val_x, test_x = images[val], images[test]

    net = build_model(pretrained).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    # One random flip and angle per image, not per batch.
    augment = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomRotation(10)])
    rng = np.random.default_rng(seed)

    best, best_state, best_epoch, log = np.inf, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        start, total = time.time(), 0.0
        net.train()
        order = rng.permutation(idx)
        steps = range(0, len(order) - len(order) % BATCH_SIZE, BATCH_SIZE)
        for i in steps:
            b = order[i:i + BATCH_SIZE]
            raw = torch.from_numpy(images[np.sort(b)]).unsqueeze(1)
            x = to_batch(torch.stack([augment(im) for im in raw]).squeeze(1).numpy(), device)
            y = torch.tensor(y_all[np.sort(b)], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                loss = loss_fn(net(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        p, yv = predict(net, val_x, device), y_all[val]
        q = np.clip(p, 1e-7, 1 - 1e-7)
        val_loss = float(-(yv * np.log(q) + (1 - yv) * np.log(1 - q)).mean())
        val_auc = float(roc_auc_score(yv, p))
        log.append(dict(epoch=epoch, train_loss=total / len(steps), val_loss=val_loss, val_auroc=val_auc))
        print(f"  epoch {epoch:2d}  train loss {total / len(steps):.4f}  val loss {val_loss:.4f}  "
              f"val AUROC {val_auc:.3f}  {time.time() - start:.0f}s", flush=True)
        score = val_loss if STOP_ON == "loss" else -val_auc
        if score < best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break

    net.load_state_dict(best_state)
    cutoff = cutoff_for_specificity(y_all[val], predict(net, val_x, device))
    p, y = predict(net, test_x, device), y_all[test]
    fnr50, fpr50 = rates(y, p, 0.5)
    fnr_m, fpr_m = rates(y, p, cutoff)

    name = f"ratio{ratio}_seed{seed}"
    torch.save(dict(state=best_state, cutoff=cutoff, ratio=ratio, seed=seed, size=IMAGE_SIZE), work / f"{name}.pt")
    pd.DataFrame(log).to_csv(work / f"{name}_log.csv", index=False)
    pd.DataFrame(dict(image_id=meta.loc[test, "image_id"], view=meta.loc[test, "view"],
                      label=y, probability=p)).to_csv(work / f"{name}_test.csv", index=False)
    return dict(ratio=ratio, seed=seed, n_pneumonia=n_pos, n_normal=n_neg, best_epoch=best_epoch,
                fnr_at_0_5=fnr50, fpr_at_0_5=fpr50, cutoff_90spec=cutoff, fnr_at_90spec=fnr_m,
                fpr_at_90spec=fpr_m, auroc=float(roc_auc_score(y, p)),
                auprc=float(average_precision_score(y, p)))


def train(work, ratios, seeds, pretrained=True, quick=False):
    global TRAIN_TOTAL, MAX_EPOCHS
    work = Path(work)
    if not (work / "images.npy").exists():
        raise SystemExit("Run 'prepare' first.")
    device = pick_device()
    print(f"Running on: {torch.cuda.get_device_name() if device.type == 'cuda' else device.type}")
    images = np.load(work / "images.npy", mmap_mode="r")
    meta = pd.read_csv(work / "images.csv", dtype={"image_id": str, "person": str})
    if quick:                                # small trial, kept apart from the real results
        TRAIN_TOTAL, MAX_EPOCHS, ratios, seeds = 600, 3, [1], [0]
        work = work / "quick"
        work.mkdir(exist_ok=True)
    table = work / "results.csv"
    for seed in seeds:                       # finishes a full set of ratios per seed
        for ratio in ratios:
            done = pd.read_csv(table) if table.exists() else pd.DataFrame(columns=["ratio", "seed"])
            if ((done["ratio"] == ratio) & (done["seed"] == seed)).any():
                print(f"{ratio}:1 seed {seed} already done, skipping")
                continue
            print(f"\n=== {ratio}:1 normal to pneumonia, seed {seed} ===")
            row = train_one(ratio, seed, images, meta, work, device, pretrained)
            pd.concat([done, pd.DataFrame([row])] if len(done) else [pd.DataFrame([row])]).to_csv(table, index=False)
            print(f"  missed {row['fnr_at_0_5']:.1%} of pneumonia at 0.5 cutoff, "
                  f"{row['fnr_at_90spec']:.1%} at the 90%-specificity cutoff")


# ---------------------------------------------------------------- analyze
def analyze(work):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    work = Path(work)
    r = pd.read_csv(work / "results.csv").sort_values(["ratio", "seed"])
    metrics = {"fnr_at_0_5": "0.5 cutoff", "fnr_at_90spec": "90%-specificity cutoff"}
    r.groupby("ratio")[[*metrics, "fpr_at_0_5", "fpr_at_90spec", "auroc", "auprc"]] \
        .agg(["mean", "std"]).round(4).to_csv(work / "summary.csv")

    rng, lines = np.random.default_rng(0), []
    ratios = sorted(r["ratio"].unique())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (col, label), color, marker in zip(metrics.items(), ["#1f5fa8", "#c2571a"], "os"):
        means = r.groupby("ratio")[col].mean()
        lo, hi = [], []
        for ratio in ratios:
            # Bootstrap the test patients (same resample for every seed of this ratio).
            miss = []
            for row in r[r["ratio"] == ratio].itertuples():
                t = pd.read_csv(work / f"ratio{row.ratio}_seed{row.seed}_test.csv")
                cut = 0.5 if col == "fnr_at_0_5" else row.cutoff_90spec
                miss.append((t.loc[t["label"] == 1, "probability"] <= cut).to_numpy())
            per_patient = np.mean(miss, axis=0)
            boot = per_patient[rng.integers(0, len(per_patient), (2000, len(per_patient)))].mean(axis=1)
            a, b = np.quantile(boot, [0.025, 0.975])
            lo.append(a); hi.append(b)
            lines.append(f"{ratio:>3}:1  FNR at {label}: {means[ratio]:.3f}  (95% CI {a:.3f} to {b:.3f})")
        ax.fill_between(ratios, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(ratios, means, color=color, marker=marker, label=label)
        ax.scatter(r["ratio"], r[col], color=color, s=12, alpha=0.5)
        if len(ratios) > 2 and r[col].nunique() > 1:
            rho = stats.spearmanr(r["ratio"], r[col])
            fit = stats.linregress(np.log10(r["ratio"]), r[col])
            lines.append(f"  Spearman rho = {rho.statistic:.3f} (p = {rho.pvalue:.4f}); "
                         f"regression: FNR changes {fit.slope:+.3f} per 10x ratio "
                         f"(R^2 = {fit.rvalue ** 2:.3f}, p = {fit.pvalue:.4f}, n = {len(r)} runs)")
    ax.set_xscale("log")
    ax.set_xticks(ratios, [f"{x}:1" for x in ratios])
    ax.minorticks_off()
    ax.set(xlabel="Normal : pneumonia ratio in training images (log scale)",
           ylabel="False negative rate", ylim=(0, 1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(work / "fnr_by_ratio.png", dpi=200)
    lines.append("CIs cover which test patients were sampled, not run-to-run variation; see std in summary.csv.")
    (work / "statistics.txt").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nSaved summary.csv, statistics.txt and fnr_by_ratio.png in {work.resolve()}")


# ---------------------------------------------------------------- scan
def scan(folder, work, model=None):
    folder, work = Path(folder), Path(work)
    path = Path(model) if model else work / "ratio1_seed0.pt"
    if not model and not path.exists():
        path = work / "quick" / "ratio1_seed0.pt"
    if not path.exists():
        raise SystemExit(f"No trained model at {path}. Train one first.")
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder.resolve()}")
    device = pick_device()
    net, saved = load_model(path, device)
    rows = []
    for f in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_TYPES):
        try:
            p = float(predict(net, to_square_uint8(open_any(f), saved["size"])[None], device)[0])
            rows.append(dict(file=str(f.relative_to(folder)), score=round(p, 4),
                             result="possible pneumonia" if p > saved["cutoff"] else "not flagged"))
        except Exception as e:
            rows.append(dict(file=str(f.relative_to(folder)), score=None, result=f"could not read: {e}"))
    if not rows:
        raise SystemExit(f"No images found in {folder.resolve()}")
    out = pd.DataFrame(rows).sort_values("score", ascending=False, na_position="last")
    out.to_csv(work / "scan_results.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nModel: {path.name}. Flagged when score > {saved['cutoff']:.3f}. Saved scan_results.csv in {work.resolve()}")
    print("Research tool only. It only knows frontal chest X-rays and will score any picture you give it.")


# ---------------------------------------------------------------- demo
def demo():
    """Whole pipeline on fake X-rays. Proves the install works; the numbers mean nothing."""
    import shutil
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
    global TRAIN_TOTAL, VAL_PER_CLASS, TEST_PER_CLASS, MAX_EPOCHS, IMAGE_SIZE
    TRAIN_TOTAL, VAL_PER_CLASS, TEST_PER_CLASS, MAX_EPOCHS, IMAGE_SIZE = 96, 12, 20, 5, 160

    root = Path("demo")
    shutil.rmtree(root, ignore_errors=True)
    folder = root / "data" / "stage_2_train_images"
    folder.mkdir(parents=True)
    samples = root / "sample_images"
    samples.mkdir()
    rng, rows = np.random.default_rng(0), []
    yy, xx = np.mgrid[:128, :128]
    for i in range(240):
        sick = i % 2
        a = 150 + rng.normal(0, 8, (128, 128))
        for cx in (40, 88):
            a -= 90 * (((xx - cx) / 20) ** 2 + ((yy - 64) / 42) ** 2 < 1)
        if sick:
            a += 90 * np.exp(-((xx - rng.choice([40, 88])) ** 2 + (yy - rng.integers(45, 85)) ** 2) / 200)
        px = a.clip(0, 255).astype(np.uint8)
        fm = FileMetaDataset()
        fm.TransferSyntaxUID = ExplicitVRLittleEndian
        fm.MediaStorageSOPClassUID, fm.MediaStorageSOPInstanceUID = SecondaryCaptureImageStorage, generate_uid()
        d = FileDataset(None, {}, file_meta=fm, preamble=b"\0" * 128)
        d.PatientAge, d.PatientSex, d.ViewPosition = "045Y", "F", "PA"
        d.Rows, d.Columns, d.SamplesPerPixel, d.PhotometricInterpretation = 128, 128, 1, "MONOCHROME2"
        d.BitsAllocated = d.BitsStored = 8
        d.HighBit, d.PixelRepresentation, d.PixelData = 7, 0, px.tobytes()
        d.save_as(folder / f"fake{i:03d}.dcm", enforce_file_format=True)
        rows.append((f"fake{i:03d}", "Lung Opacity" if sick else "Normal"))
        if i < 6:
            Image.fromarray(px).save(samples / f"{'sick' if sick else 'normal'}_{i}.png")
    pd.DataFrame(rows, columns=["patientId", "class"]).to_csv(root / "data" / "stage_2_detailed_class_info.csv", index=False)

    prepare(root / "data", root / "work")
    train(root / "work", [1, 5], [0])
    analyze(root / "work")
    scan(samples, root / "work")
    print("\nDEMO PASSED. These were fake images, so ignore the numbers.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("demo")
    p = sub.add_parser("prepare"); p.add_argument("--data", default="rsna")
    t = sub.add_parser("train")
    t.add_argument("--quick", action="store_true", help="small trial run, not for results")
    t.add_argument("--ratios", type=int, nargs="+", default=RATIOS)
    t.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    a = sub.add_parser("analyze")
    s = sub.add_parser("scan"); s.add_argument("--images", required=True); s.add_argument("--model")
    for x in (p, t, a, s):
        x.add_argument("--work", default="work")
    args = ap.parse_args()
    if args.command == "demo":
        demo()
    elif args.command == "prepare":
        prepare(args.data, args.work)
    elif args.command == "train":
        train(args.work, args.ratios, args.seeds, quick=args.quick)
    elif args.command == "analyze":
        analyze(args.work)
    else:
        scan(args.images, args.work, args.model)


if __name__ == "__main__":
    main()
