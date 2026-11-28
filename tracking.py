"""MLflow experiment tracking (replaces wandb: the IOE compute nodes have no
internet, but every machine reaches the lab MLflow server).

Modelled on simple-vla's logger so both projects look alike in the UI:
- Only the main process logs, and any MLflow error disables logging with a
  warning instead of stopping training.
- The run name stays short (--run_name); the details go in tags (git commit,
  Slurm job, host, GPUs, global batch, model shape) and an auto description
  (+ --notes).
- The run id is kept in <save_dir>/mlflow_run_id, so a job that reuses the
  same save_dir (e.g. a chained Slurm job) continues the same MLflow run.
- Each saved checkpoint becomes an MLflow logged model named
  <run>-epoch<N> (metadata only: the files stay where they were saved), with
  that epoch's val metrics attached, so the Models tab compares checkpoints.

Credentials come from ~/.mlflow/credentials (already set up on the lab PC,
Mriya and IOE).
"""

import argparse
import os
import re
import socket
from contextlib import suppress
from typing import Any

DEFAULT_URI = "http://10.192.30.64:5000"
DEFAULT_EXPERIMENT = "improved-vision-encoders"


def metric_name(key: str) -> str:
    """MLflow metric names allow only alphanumerics and _ - . space : /
    ("val/acc@1" -> "val/acc_top1")."""
    return re.sub(r"[^\w\-. :/]", "_", key.replace("@", "_top"))


def git_commit() -> str:
    """HEAD commit read from .git directly (some IOE nodes have no git)."""
    with suppress(Exception):
        g = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".git")
        with open(os.path.join(g, "HEAD")) as f:
            head = f.read().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        if os.path.exists(os.path.join(g, ref)):
            with open(os.path.join(g, ref)) as f:
                return f.read().strip()
        with open(os.path.join(g, "packed-refs")) as f:
            for line in f:
                if line.rstrip().endswith(" " + ref):
                    return line.split()[0]
    return ""


def run_metadata(args: argparse.Namespace, world: int,
                 dataset: str) -> tuple[dict[str, str], str]:
    """Tags and a one-paragraph description shown beside the run."""
    moe = (f"MoE {args.n_experts}x top-{args.n_active_experts}"
           if args.n_experts > 1 else "dense FFN")
    tags = {
        "dataset": dataset,
        "objective": args.objective,
        "encoder": f"{args.n_layers}L-{args.n_embed}d-{args.n_heads}h",
        "ffn": f"{moe} {args.activation}",
        "token_mixer": args.token_mixer,
        "image_size": str(args.image_size),
        "gpus": str(world),
        "global_batch": str(args.batch_size * world),
        "host": socket.gethostname(),
        "mlflow.source.name": "pretrain.py",
    }
    if os.environ.get("SLURM_JOB_ID"):
        tags["slurm_job"] = os.environ["SLURM_JOB_ID"]
    if args.objective == "jepa":
        tags["jepa_masking"] = (
            f"ctx {args.jepa_ctx_ratio:g} from {args.jepa_ctx_blocks} blocks, "
            f"tgt {args.jepa_tgt_ratio:g} of rest, {args.jepa_n_masks} mask(s)")
    if args.resume:
        tags["init_from"] = args.resume
    commit = git_commit()
    if commit:
        tags["mlflow.source.git.commit"] = commit
    desc = (f"{args.objective.upper()} pretraining on {dataset}: {tags['encoder']} encoder, "
            f"{tags['ffn']}, {args.token_mixer} mixing, {args.image_size}px, "
            f"global batch {args.batch_size * world} on {world} GPUs, "
            f"{args.num_epochs} epochs, lr {args.lr}.")
    if args.resume:
        desc += f" Initialized from {args.resume}."
    if args.notes:
        desc += "\n\n" + args.notes
    return tags, desc


class MLflowLogger:
    """Main-process MLflow logging that never stops training."""

    def __init__(self, args: argparse.Namespace, world: int, dataset: str,
                 enabled: bool) -> None:
        self.ml: Any = None      # set while logging is healthy
        self._mlflow: Any = None  # kept after a failure, to end the run
        self.name = args.run_name
        self.run_id = ""
        self.last_val: tuple[int, dict[str, float]] | None = None
        if not (enabled and args.run_name and args.mlflow_uri):
            return
        try:
            # GitPython otherwise warns when a node has no git binary.
            os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            import mlflow  # pyright: ignore[reportMissingImports]

            mlflow.set_tracking_uri(args.mlflow_uri)
            mlflow.set_experiment(args.mlflow_exp)
            os.makedirs(args.save_dir, exist_ok=True)
            id_file = os.path.join(args.save_dir, "mlflow_run_id")
            run_id = None
            if os.path.exists(id_file):
                with open(id_file) as f:
                    run_id = f.read().strip() or None
            tags, desc = run_metadata(args, world, dataset)
            run = mlflow.start_run(
                run_id=run_id,
                run_name=None if run_id else args.run_name,
                description=None if run_id else desc,
            )
            self.run_id = run.info.run_id
            # Also on resume: the latest job's slurm_job / host / commit.
            mlflow.set_tags(tags)
            if run_id is None:
                with open(id_file, "w") as f:
                    f.write(run.info.run_id)
                mlflow.log_params(
                    {k: str(v)[:500] for k, v in vars(args).items()})
            self.ml = self._mlflow = mlflow
            print(f"[mlflow] {args.mlflow_uri} experiment {args.mlflow_exp!r}"
                  f" run {args.run_name!r} ({self.run_id})", flush=True)
        except Exception as e:  # noqa: BLE001 - tracking must not stop training
            print(f"[mlflow] disabled: {e!r}", flush=True)

    def _disable(self, what: str, e: Exception) -> None:
        print(f"[mlflow] {what} failed, logging disabled: {e!r}", flush=True)
        self.ml = None

    def log(self, metrics: dict[str, float], step: int) -> None:
        if self.ml is None:
            return
        try:
            m = {metric_name(k): float(v) for k, v in metrics.items()}
            self.ml.log_metrics(m, step=step)
            if any(k.startswith("val/") for k in m):
                self.last_val = (step, m)
        except Exception as e:  # noqa: BLE001
            self._disable("log_metrics", e)

    def log_figure(self, fig: Any, artifact_file: str) -> None:
        if self.ml is None:
            return
        try:
            self.ml.log_figure(fig, artifact_file)
        except Exception as e:  # noqa: BLE001
            self._disable("log_figure", e)

    def log_checkpoint(self, path: str, epoch: int) -> None:
        """Register a saved checkpoint dir as a logged model with the latest
        val metrics attached (call after that epoch's validation)."""
        if self.ml is None:
            return
        try:
            lm = self.ml.initialize_logged_model(
                name=f"{self.name}-epoch{epoch}",
                source_run_id=self.run_id,
                model_type="mae-encoder",
                tags={"epoch": str(epoch), "checkpoint": os.path.abspath(path)},
            )
            if self.last_val is not None:
                self.ml.log_metrics(self.last_val[1], step=self.last_val[0],
                                    model_id=lm.model_id)
            self.ml.finalize_logged_model(lm.model_id, "READY")
        except Exception as e:  # noqa: BLE001
            print(f"[mlflow] checkpoint registration failed: {e!r}", flush=True)

    def close(self, status: str = "FINISHED") -> None:
        """End the run, even if logging was disabled by an earlier error."""
        if self._mlflow is None:
            return
        with suppress(Exception):
            self._mlflow.end_run(status=status)
        self.ml = self._mlflow = None
