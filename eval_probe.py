"""Frozen-feature linear probe: the same protocol for every checkpoint.

1. Load an encoder checkpoint (model.safetensors; bf16 or fp32, MAE or JEPA
   -- for JEPA that file is the EMA target encoder).
2. Extract mean-pooled features of the frozen encoder for the ImageNet train
   and val splits (splits.pt), Resize(256) + CenterCrop(224), no
   augmentation.
3. Standardize with the train-feature mean/std (= BatchNorm without affine,
   as in MAE's linear probing) and train a linear classifier on the cached
   features on the GPU (AdamW, cosine LR).
4. Report final val top-1 / top-5 (no checkpoint selection on val).

If <ckpt dir>/../mlflow_run_id exists (pretrain.py writes it into save_dir),
the result is logged into that training run as linprobe/* metrics.

Usage:
  python eval_probe.py --data_dir data/imagenet-540k-1k \\
      --ckpt /path/to/models/checkpoint_final [--ckpt another ...]
Model shape flags must match training (defaults = pretrain.py defaults).
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

from model import Encoder
from pretrain import _load_into
from tracking import DEFAULT_URI
from utils import patchify


def imagenet_eval_sets(data_dir: str) -> tuple[Subset, Subset]:
    """Train/val subsets (splits.pt) with the deterministic eval transform."""
    parent = os.path.dirname(data_dir.rstrip("/"))
    stats_path = os.path.join(parent, "norm_stats.json")
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            st = json.load(f)["imagenet"]
        mean, std = st["mean"], st["std"]
    tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    ds = ImageFolder(data_dir, transform=tf)
    splits = torch.load(os.path.join(data_dir, "splits.pt"))
    return Subset(ds, splits["train"]), Subset(ds, splits["val"])


@torch.no_grad()
def extract(encoder: torch.nn.Module, ds: Subset, args: argparse.Namespace
            ) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.n_workers, pin_memory=True)
    feats, labels = [], []
    for imgs, y in loader:
        imgs = imgs.cuda(non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            out, _ = encoder(patchify(imgs, args.patch_size))
        feats.append(out.float().mean(dim=1))
        labels.append(y.cuda(non_blocking=True))
    return torch.cat(feats), torch.cat(labels)


def train_linear(xtr, ytr, xva, yva, n_classes, args):
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
    xtr, xva = (xtr - mu) / sd, (xva - mu) / sd
    head = torch.nn.Linear(xtr.shape[1], n_classes).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=args.probe_lr,
                            weight_decay=args.probe_wd)
    steps_per_epoch = (len(xtr) + args.probe_batch - 1) // args.probe_batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.probe_epochs * steps_per_epoch)
    g = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(args.probe_epochs):
        perm = torch.randperm(len(xtr), device="cuda", generator=g)
        for i in range(steps_per_epoch):
            idx = perm[i * args.probe_batch:(i + 1) * args.probe_batch]
            loss = F.cross_entropy(head(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        logits = head(xva)
        top1 = (logits.argmax(1) == yva).float().mean().item()
        top5 = (logits.topk(5, 1).indices == yva[:, None]).any(1).float().mean().item()
        train_top1 = (head(xtr[:50_000]).argmax(1) == ytr[:50_000]).float().mean().item()
    return top1, top5, train_top1


def log_to_mlflow(ckpt_dir: str, metrics: dict[str, float], uri: str) -> None:
    id_file = os.path.join(os.path.dirname(ckpt_dir.rstrip("/")), "mlflow_run_id")
    if not (uri and os.path.exists(id_file)):
        return
    try:
        os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow  # pyright: ignore[reportMissingImports]

        mlflow.set_tracking_uri(uri)
        with open(id_file) as f:
            run_id = f.read().strip()
        client = mlflow.tracking.MlflowClient()
        for k, v in metrics.items():
            client.log_metric(run_id, k, v)
        print(f"[mlflow] logged {list(metrics)} to run {run_id}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[mlflow] linprobe logging failed: {e!r}", flush=True)


def main(args: argparse.Namespace) -> None:
    torch.set_float32_matmul_precision("medium")
    t0 = time.time()
    train_ds, val_ds = imagenet_eval_sets(args.data_dir)
    print(f"[data] train {len(train_ds)} val {len(val_ds)}", flush=True)
    for ckpt in args.ckpt:
        path = ckpt if ckpt.endswith(".safetensors") \
            else os.path.join(ckpt, "model.safetensors")
        encoder = Encoder(args)
        if not _load_into(path, encoder, "encoder", True):
            raise SystemExit(f"{path}: encoder did not load fully")
        encoder = encoder.cuda().eval()
        if args.compile:
            encoder.compile()
        t1 = time.time()
        xtr, ytr = extract(encoder, train_ds, args)
        xva, yva = extract(encoder, val_ds, args)
        t2 = time.time()
        top1, top5, tr1 = train_linear(xtr, ytr, xva, yva, args.n_classes, args)
        print(f"[linprobe] {ckpt}: val top1 {top1:.4f} top5 {top5:.4f} "
              f"(train top1 {tr1:.4f}; features {t2 - t1:.0f}s, "
              f"linear {time.time() - t2:.0f}s)", flush=True)
        log_to_mlflow(os.path.dirname(path), {
            "linprobe/val_acc_top1": top1, "linprobe/val_acc_top5": top5,
            "linprobe/train_acc_top1": tr1}, args.mlflow_uri)
        del encoder, xtr, ytr, xva, yva
        torch.cuda.empty_cache()
    print(f"[linprobe] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    p.add_argument("--ckpt", action="append", required=True,
                   help="checkpoint dir (or model.safetensors); repeatable")
    p.add_argument("--data_dir", default="data/imagenet-540k-1k")
    p.add_argument("--n_classes", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--n_workers", type=int, default=12)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--probe_epochs", type=int, default=30)
    p.add_argument("--probe_batch", type=int, default=4096)
    p.add_argument("--probe_lr", type=float, default=1e-3)
    p.add_argument("--probe_wd", type=float, default=0.0)
    p.add_argument("--mlflow_uri", default=DEFAULT_URI,
                   help="log into the training run's MLflow run; empty = off")
    # Model shape: must match the trained checkpoint (pretrain.py defaults).
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--patch_size", type=int, default=16)
    p.add_argument("--in_channels", type=int, default=3)
    p.add_argument("--n_embed", type=int, default=768)
    p.add_argument("--n_heads", type=int, default=12)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--n_experts", type=int, default=8)
    p.add_argument("--n_active_experts", type=int, default=2)
    p.add_argument("--token_mixer", default="MHA")
    p.add_argument("--activation", default="SwiGLU")
    p.add_argument("--dropout", type=float, default=0.0)
    main(p.parse_args())
