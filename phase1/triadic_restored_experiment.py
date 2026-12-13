"""Train-only triadic experiment for the isolated TriadicAligner.

This first executable runner intentionally supports within-subject development
only. All splits are concept-disjoint and derived from official TRAINING data.
Checkpoint selection uses tune EEG->caption MRR; locked holdout is evaluated
only after selection. It is not a benchmark submission or SOTA claim.
"""
import argparse
import copy
import csv
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from .core import Standardizer, retrieval_metrics
from .joint_data import load_training, split_three, derangement, digest
from .triadic_model import TriadicAligner
from .triadic_v2 import RoutedTriadicAligner
from .historical_06b import POST17, POST17_INDICES


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def concept_balanced_batches(rows, concepts, batch_size, seed):
    """Shuffle within concepts, then round-robin so a minibatch has no concept majority."""
    rng = np.random.default_rng(seed)
    groups = {}
    for row in rows:
        groups.setdefault(concepts[int(row)], []).append(int(row))
    keys = sorted(groups, key=str)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    ordered = []
    max_rounds = max(len(values) for values in groups.values())
    for round_index in range(max_rounds):
        for key in keys:
            if round_index < len(groups[key]):
                ordered.append(groups[key][round_index])
    return [
        ordered[start:start + batch_size]
        for start in range(0, len(ordered), batch_size)
        if len(ordered[start:start + batch_size]) >= 2
    ]


def caption_metrics(scores, query_ids, gallery_ids):
    """Exact-caption top1/top5/MRR; duplicate strings are all valid positives."""
    if scores.ndim != 2 or tuple(scores.shape) != (len(query_ids), len(gallery_ids)):
        raise ValueError("Caption score/identity shape mismatch")
    if not query_ids or not set(query_ids).issubset(set(gallery_ids)):
        raise ValueError("Every query must have an exact-caption candidate")
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite caption scores")
    order = sorted(range(len(gallery_ids)), key=lambda j: str(gallery_ids[j]))
    ordered_ids = [gallery_ids[j] for j in order]
    ranked = scores[:, order].argsort(dim=1, descending=True, stable=True)
    ranks = []
    for row, query_id in enumerate(query_ids):
        hits = [rank for rank, col in enumerate(ranked[row].tolist(), start=1)
                if ordered_ids[col] == query_id]
        if not hits:
            raise RuntimeError("Caption positive disappeared during ranking")
        ranks.append(hits[0])
    rank_tensor = torch.tensor(ranks, dtype=torch.float64)
    return {
        "text_top1": 100.0 * (rank_tensor == 1).double().mean().item(),
        "text_top5": 100.0 * (rank_tensor <= 5).double().mean().item(),
        "text_mrr": (1.0 / rank_tensor).mean().item(),
    }


@torch.no_grad()
def evaluate(model, eeg, visual, text, rows, image_ids, caption_ids, device, batch):
    model.eval()
    ze_parts, zi_parts = [], []
    for start in range(0, len(rows), batch):
        ix = rows[start:start + batch]
        ze, zi = model.encode(
            eeg[ix].to(device), [v[ix].to(device) for v in visual]
        )
        ze_parts.append(ze)
        zi_parts.append(zi)
    ze, zi = torch.cat(ze_parts), torch.cat(zi_parts)
    candidate_text = text[rows].to(device)
    image_scores = model.image_scores(ze, zi).cpu()
    text_scores = model.student_scores(ze, candidate_text).cpu()
    ids = [image_ids[i] for i in rows]
    tids = [caption_ids[i] for i in rows]
    image = retrieval_metrics(image_scores, ids, ids, len(rows))
    caption = caption_metrics(text_scores, tids, tids)
    return {
        **{"image_" + key: value for key, value in image.items()},
        **caption,
    }, {
        "image_scores": image_scores,
        "text_scores": text_scores,
        "image_ids": ids,
        "caption_ids": tids,
    }


def atomic_save(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def write_csv(records, path):
    if not records:
        return
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def write_json(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run(manifest_path, config_path, output, init_06b_checkpoint=None):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    architecture = cfg.get("architecture", "triadic_v1")
    if architecture not in {"triadic_v1", "routed_triadic_v2"}:
        raise ValueError("Unknown triadic architecture: " + str(architecture))
    ModelClass = RoutedTriadicAligner if architecture == "routed_triadic_v2" else TriadicAligner
    required = {
        "subjects", "seeds", "epochs", "batch", "lr", "weight_decay",
        "device", "max_seconds",
    }
    if not required.issubset(cfg):
        raise ValueError("Incomplete triadic experiment config")
    if cfg.get("setting", "within_subject") != "within_subject":
        raise ValueError("This runner currently supports within_subject only")
    if len(cfg["subjects"]) != 1 or len(set(cfg["subjects"])) != 1:
        raise ValueError("Use exactly one target subject for the bounded first pilot")
    if not cfg["seeds"] or cfg["epochs"] < 1 or cfg["batch"] < 4:
        raise ValueError("Need seeds, positive epochs, and batch >= 4")
    if cfg["lr"] <= 0 or cfg["weight_decay"] < 0 or cfg["max_seconds"] <= 0:
        raise ValueError("Invalid optimizer or wall-time budget")
    arms = cfg.get("arms", ["I", "A", "J", "J_cross", "J_noKD"])
    allowed = {"I", "A", "J", "J_cross", "J_noKD"}
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= allowed:
        raise ValueError("Arms must be a unique subset of I/A/J/J_cross/J_noKD")
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cuda" and cfg.get("require_t4", False):
        name = torch.cuda.get_device_name(device)
        if "T4" not in name:
            raise RuntimeError("Config requires a T4 GPU; found " + name)
    if cfg.get("require_06b_init", False) and init_06b_checkpoint is None:
        raise ValueError("This pilot requires the historical 06b backbone checkpoint")
    checkpoint_path = None
    checkpoint_sha = None
    if init_06b_checkpoint is not None:
        checkpoint_path = Path(init_06b_checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError("Historical 06b checkpoint not found: " + str(checkpoint_path))
        checkpoint_sha = digest(checkpoint_path)
    torch.set_num_threads(int(cfg.get("torch_threads", 1)))

    output = Path(output)
    if output.exists():
        raise FileExistsError("Output directory must be new; choose --output NEW_DIR")
    output.mkdir(parents=True)
    manifest_sha = digest(manifest_path)
    subject = cfg["subjects"][0]
    started = time.monotonic()
    code_paths = [
        "triadic_model.py", "triadic_v2.py", "triadic_restored_experiment.py", "triadic_inference.py",
        "models.py", "historical_06b.py", "joint_data.py", "core.py",
    ]
    code_hashes = {
        name: digest(Path(__file__).parent / name) for name in code_paths
    }
    provenance = {
        "status": "loading",
        "code_sha256": code_hashes,
        "setting": "within_subject",
        "subject": subject,
        "seeds": cfg["seeds"],
        "arms": arms,
        "manifest_sha256": manifest_sha,
        "config": cfg,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "device": str(device),
        "official_test_opened": False,
        "selection_metric": "tune_text_mrr",
        "locked_holdout_opened_after_checkpoint_selection": True,
        "initialization": {
            "loaded": False,
            "source": "historical_06b_plain_Aligner_state_dict" if checkpoint_path else "random",
            "checkpoint_name": checkpoint_path.name if checkpoint_path else None,
            "checkpoint_sha256": checkpoint_sha,
        },
    }
    write_json(provenance, output / "provenance.json")
    records = []
    try:
        manifest, raw_visual, raw_text, raw_eeg, input_hashes = load_training(
            manifest_path, [subject]
        )
        # Match the historical 06b posterior-17 EEG input, in its exact order.
        raw_eeg[subject] = raw_eeg[subject][:, list(POST17_INDICES), :]
        catalog = manifest["catalog"]
        image_ids = catalog["image_ids"]
        caption_ids = catalog["caption_ids"]
        concepts = catalog["concept_ids"]
        fit, tune, hold = split_three(concepts, cfg.get("split_seed", 20261117))

        if checkpoint_path is None:
            raise ValueError("Restored frozen runner requires 06b checkpoint")
        historical = json.loads((checkpoint_path.parent / "run.json").read_text())
        assert historical["layers"] == [20,24,28,32,36]
        class SavedNorm:
            def __init__(self, mean, std):
                self.mean = torch.as_tensor(mean).float()
                self.std = torch.as_tensor(std).float()
            def transform(self, x):
                return (x.float() - self.mean) / self.std
        eeg_norm = SavedNorm(torch.zeros(1,17,1), torch.ones(1,17,1))
        visual_norms = [SavedNorm(m, sd) for m, sd in zip(
            historical["target_mean"], historical["target_std"])]
        text_norm = Standardizer.fit(raw_text[fit])
        eeg = eeg_norm.transform(raw_eeg[subject])
        visual = [norm.transform(x) for norm, x in zip(visual_norms, raw_visual)]
        text_features = text_norm.transform(raw_text)

        dimensions = {
            "n_in": int(eeg[0].numel()),
            "dims": [int(x.shape[1]) for x in visual],
            "text_dim": int(text_features.shape[1]),
            "init_logits": cfg.get("init_logits", [-2.0, -1.0, 0.0, -1.0, -2.0]),
        }
        if architecture == "routed_triadic_v2":
            dimensions.update({"heads": int(cfg.get("heads", 4)),
                               "head_dim": int(cfg.get("head_dim", 16))})
        else:
            dimensions["rank"] = int(cfg.get("rank", 64))
        provenance.update({
            "status": "training",
            "input_sha256": input_hashes,
            "fit_rows": len(fit),
            "tune_rows": len(tune),
            "locked_holdout_rows": len(hold),
            "fit_concepts": sorted(set(concepts[i] for i in fit)),
            "tune_concepts": sorted(set(concepts[i] for i in tune)),
            "holdout_concepts": sorted(set(concepts[i] for i in hold)),
            "dimensions": dimensions,
            "normalization_fit_partition": "historical_06b_saved_visual_stats_and_identity_eeg_text_fit_only",
            "upstream_eeg_normalization": manifest.get("eeg_normalization"),
            "upstream_eeg_preprocessing_provenance": manifest.get("preprocessing_provenance"),
            "upstream_normalization_is_transductive_within_training_split": (
                manifest.get("eeg_normalization")
                == "historical_train_z16_global_train_channel_time"
            ),
            "eeg_channels": list(POST17),
            "eeg_channel_indices_in_63ch_cache": list(POST17_INDICES),
            "visual_route": [20, 24, 28, 32, 36],
            "visual_pool": "mean",
        })
        write_json(provenance, output / "provenance.json")

        fit_concepts = [concepts[i] for i in fit]
        for seed in cfg["seeds"]:
            seed_all(int(seed))
            initial = ModelClass(
                **dimensions,
                gamma=1.0,
                temperature=float(cfg.get("temperature", 2.0)),
            )
            if checkpoint_path is not None:
                # The historical 06b best checkpoint is a plain Aligner state_dict.
                # weights_only=True prevents arbitrary pickle object loading.
                historical_state = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=True
                )
                initial.load_06b_backbone_state(historical_state)
                del historical_state
                provenance["initialization"]["loaded"] = True
                write_json(provenance, output / "provenance.json")
            initial_state = copy.deepcopy(initial.state_dict())
            for arm in arms:
                if time.monotonic() - started >= cfg["max_seconds"]:
                    raise TimeoutError("Wall-time budget exhausted before next arm")
                model = copy.deepcopy(initial).to(device)
                model.load_state_dict(initial_state, strict=True)
                model.gamma = 0.0 if arm in {"I", "A"} else 1.0
                seed_all(int(seed) + 10000)
                model.backbone.requires_grad_(False)
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()), lr=float(cfg["lr"]),
                    weight_decay=float(cfg["weight_decay"]),
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=int(cfg["epochs"])
                )
                rng = np.random.default_rng(int(seed))
                best_mrr = -1.0
                best_epoch = None
                best_state = None
                run_name = f"{subject}_seed{seed}_{arm}"
                epoch_log = []
                for epoch in range(1, int(cfg["epochs"]) + 1):
                    if time.monotonic() - started >= cfg["max_seconds"]:
                        raise TimeoutError("Wall-time budget exhausted during training")
                    model.train()
                    model.backbone.eval()
                    batches = concept_balanced_batches(
                        fit, concepts, int(cfg["batch"]), int(seed) + epoch
                    )
                    losses = []
                    component_losses = {name: [] for name in ("image", "student", "teacher", "distill")}
                    cosine_ab_values = []
                    interaction_ratios = []
                    teacher_student_agreement = []
                    for batch_number, batch_rows in enumerate(batches):
                        if time.monotonic() - started >= cfg["max_seconds"]:
                            raise TimeoutError("Wall-time budget exhausted during optimizer steps")
                        if len(batch_rows) < 4:
                            continue
                        x = eeg[batch_rows].to(device)
                        visual_batch = [v[batch_rows].to(device) for v in visual]
                        ze, zi = model.encode(x, visual_batch)
                        text_batch = text_features[batch_rows].to(device)
                        batch_image_ids = [image_ids[i] for i in batch_rows]
                        batch_caption_ids = [caption_ids[i] for i in batch_rows]
                        interaction_index = None
                        if arm == "J_cross":
                            local_concepts = [concepts[i] for i in batch_rows]
                            interaction_index = derangement(
                                local_concepts, int(seed) + epoch * 100000 + batch_number
                            )
                        use_teacher = arm != "I"
                        use_kd = arm in {"A", "J", "J_cross"}
                        terms = model.loss_terms(
                            ze, zi, text_batch,
                            batch_image_ids, batch_caption_ids,
                            lambda_et=float(cfg.get("lambda_et", 0.1)),
                            lambda_teacher=float(cfg.get("lambda_teacher", 0.1)),
                            lambda_kd=float(cfg.get("lambda_kd", 0.1)),
                            interaction_index=interaction_index,
                            use_teacher=use_teacher,
                            use_kd=use_kd,
                        )
                        if arm == "I":
                            loss = terms["image"]
                        elif arm == "J_noKD":
                            loss = terms["image"] + float(cfg.get("lambda_et", 0.1)) * terms["student"] + float(cfg.get("lambda_teacher", 0.1)) * terms["teacher"]
                        else:
                            loss = terms["total"]
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Nonfinite objective in " + run_name)
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), float(cfg.get("grad_clip", 1.0)),
                            error_if_nonfinite=True,
                        )
                        optimizer.step()
                        losses.append(float(loss.detach().cpu()))
                        for name in component_losses:
                            component_losses[name].append(float(terms[name].detach().cpu()))
                        if terms["teacher_logits"] is not None:
                            a, b, c = model.representations(ze, zi, text_batch)
                            additive = model.scale() * (a @ c.T + b @ c.T)
                            interaction = (
                                model.scale() * model.gamma * np.sqrt(model.rank)
                                * ((a * b) @ c.T)
                            )
                            cosine_ab_values.append(float((a * b).sum(-1).mean().detach().cpu()))
                            interaction_ratios.append(float(
                                (interaction.std(unbiased=False)
                                 / additive.std(unbiased=False).clamp_min(1e-8)).detach().cpu()
                            ))
                            teacher_student_agreement.append(float(
                                (terms["teacher_logits"].argmax(1)
                                 == terms["student_logits"].argmax(1)).float().mean().detach().cpu()
                            ))
                    scheduler.step()
                    tune_metrics, _ = evaluate(
                        model, eeg, visual, text_features, tune,
                        image_ids, caption_ids, device, int(cfg["batch"]),
                    )
                    epoch_record = {
                        "run": run_name,
                        "epoch": epoch,
                        "loss": float(np.mean(losses)) if losses else None,
                        **{
                            "loss_" + name: float(np.mean(values)) if values else None
                            for name, values in component_losses.items()
                        },
                        "mean_cosine_a_b": float(np.mean(cosine_ab_values)) if cosine_ab_values else None,
                        "interaction_to_additive_std_ratio": float(np.mean(interaction_ratios)) if interaction_ratios else None,
                        "teacher_student_top1_agreement": float(np.mean(teacher_student_agreement)) if teacher_student_agreement else None,
                        **tune_metrics,
                    }
                    epoch_log.append(epoch_record)
                    print(json.dumps(epoch_record), flush=True)
                    score = float(tune_metrics["text_mrr"])
                    if score > best_mrr:
                        best_mrr = score
                        best_epoch = epoch
                        best_state = {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        }
                if best_state is None:
                    raise RuntimeError("No tune-selected checkpoint for " + run_name)
                model.load_state_dict(best_state, strict=True)
                for key, value in model.backbone.state_dict().items():
                    assert torch.equal(value.cpu(), initial_state["backbone." + key].cpu()), "Frozen backbone changed: " + key
                model.eval()
                metrics, score_bundle = evaluate(
                    model, eeg, visual, text_features, hold,
                    image_ids, caption_ids, device, int(cfg["batch"]),
                )
                checkpoint = {
                    "model": best_state,
                    "architecture": architecture,
                    "model_dimensions": dimensions,
                    "gamma": float(model.gamma),
                    "temperature": float(model.temperature),
                    "eeg_mean": eeg_norm.mean,
                    "eeg_std": eeg_norm.std,
                    "visual_mean": [n.mean for n in visual_norms],
                    "visual_std": [n.std for n in visual_norms],
                    "text_mean": text_norm.mean,
                    "text_std": text_norm.std,
                    "selected_epoch": best_epoch,
                    "selection_metric": "tune_text_mrr",
                    "selection_value": best_mrr,
                    "subject": subject,
                    "seed": int(seed),
                    "arm": arm,
                    "official_test_opened": False,
                }
                atomic_save(checkpoint, output / (run_name + "_best.pt"))
                atomic_save(score_bundle, output / (run_name + "_locked_development_scores.pt"))
                write_json({"epochs": epoch_log}, output / (run_name + "_epochs.json"))
                row = {
                    "subject": subject,
                    "seed": int(seed),
                    "arm": arm,
                    "selected_epoch": best_epoch,
                    "tune_text_mrr": best_mrr,
                    "role": "locked_development_holdout_from_official_training",
                    "fit_concepts": len(set(concepts[i] for i in fit)),
                    "tune_concepts": len(set(concepts[i] for i in tune)),
                    "holdout_concepts": len(set(concepts[i] for i in hold)),
                    **metrics,
                }
                records.append(row)
                write_csv(records, output / "results.csv")
                provenance["completed_runs"] = [
                    {"subject": r["subject"], "seed": r["seed"], "arm": r["arm"]}
                    for r in records
                ]
                provenance["status"] = "training"
                write_json(provenance, output / "provenance.json")

        provenance["status"] = "complete_development_only"
        provenance["elapsed_seconds"] = time.monotonic() - started
        write_json(provenance, output / "provenance.json")
        return records
    except Exception as error:
        provenance["status"] = "incomplete"
        provenance["error"] = type(error).__name__ + ": " + str(error)
        provenance["elapsed_seconds"] = time.monotonic() - started
        write_json(provenance, output / "provenance.json")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--init-06b-checkpoint", default=None)
    args = parser.parse_args()
    print(json.dumps(run(
        args.manifest, args.config, args.output,
        init_06b_checkpoint=args.init_06b_checkpoint,
    ), indent=2))
