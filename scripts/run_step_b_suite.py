from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tarfile
import zlib
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cmi_phase2"
OUT_DIR = ROOT / "results" / "phase2_cmi"
CFG = "configs/cmi_lora.yaml"

SUITES: Dict[str, Path] = {
    "vstar": DATA_DIR / "eval_vstar_323_609.jsonl",
    "refcocoplus": DATA_DIR / "eval_refcocoplus_mi.jsonl",
    "refl4": DATA_DIR / "eval_refl4_o365.jsonl",
}


def _run(cmd: Sequence[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(list(cmd), cwd=str(ROOT), check=True)


def _zeroshot_tprs() -> Dict[str, float]:
    tprs: Dict[str, float] = {}
    for name in SUITES:
        p = OUT_DIR / f"zeroshot_{name}_summary.json"
        if p.exists():
            tprs[name] = float(json.loads(p.read_text(encoding="utf-8"))["default_tpr_dual"])
    return tprs


def ensure_train(arm: str, seed: int, max_steps: int | None = None) -> Path:
    adapter_dir = OUT_DIR / f"{arm}_s{seed}" / "adapter"
    if (adapter_dir / "adapter_config.json").exists():
        print(f"[SKIP] Adapter already exists: {adapter_dir}", flush=True)
        return adapter_dir
    cmd = [
        sys.executable,
        "scripts/run_cmi_lora.py",
        "--config",
        CFG,
        "--stage",
        "train",
        "--arm",
        arm,
        "--seed",
        str(seed),
        "--manifest",
        str(DATA_DIR / "train_disjoint.jsonl"),
    ]
    if max_steps is not None:
        cmd.extend(["--max_steps", str(max_steps)])
    _run(cmd)
    return adapter_dir


def ensure_eval(
    tag: str,
    suite: str,
    adapter_dir: Path | None,
    target_tpr: float | None,
    direct_grounding: bool = False,
) -> None:
    sum_p = OUT_DIR / f"{tag}_summary.json"
    if sum_p.exists():
        print(f"[SKIP] Eval already exists: {sum_p.name}", flush=True)
        return
    cmd = [
        sys.executable,
        "scripts/run_cmi_lora.py",
        "--config",
        CFG,
        "--stage",
        "eval",
        "--manifest",
        str(SUITES[suite]),
        "--tag",
        tag,
        "--eval_batch_size",
        "4",
    ]
    if adapter_dir is not None:
        cmd.extend(["--adapter", str(adapter_dir)])
    if target_tpr is not None:
        cmd.extend(["--target_tpr", f"{target_tpr:.4f}"])
    if direct_grounding:
        cmd.append("--eval_direct_grounding")
    _run(cmd)


def eval_arm_all_suites(arm: str, seed: int, adapter_dir: Path, prefix: str | None = None) -> None:
    tprs = _zeroshot_tprs()
    base = prefix or f"{arm}_s{seed}"
    for suite in ("vstar", "refcocoplus", "refl4"):
        ensure_eval(f"{base}_{suite}", suite, adapter_dir, tprs.get(suite))


def export_bundle(bundle_name: str) -> None:
    tar_path = OUT_DIR / f"{bundle_name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(OUT_DIR.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(OUT_DIR)
            if p.suffix in (".json", ".sha256") or p.name == "train_steps.jsonl":
                tf.add(p, arcname=str(rel))
    b64 = base64.b64encode(tar_path.read_bytes()).decode("ascii")
    print(f"BUNDLE_START:{bundle_name}.tar.gz", flush=True)
    for i in range(0, len(b64), 120):
        print(b64[i : i + 120], flush=True)
    print(f"BUNDLE_END:{bundle_name}.tar.gz", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        choices=["refresh_refl4", "b1_seed0", "b2_seeds12", "b3_exploratory", "all"],
        required=True,
    )
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--eval_ckpt300", action="store_true")
    args = ap.parse_args()

    if args.phase in ("refresh_refl4", "b1_seed0", "all"):
        zs_r4 = OUT_DIR / "zeroshot_refl4_summary.json"
        need_r4_refresh = not zs_r4.exists()
        if zs_r4.exists():
            d_r4 = json.loads(zs_r4.read_text(encoding="utf-8"))
            lk_r4 = d_r4.get("leakage_dist_vs_gt_matched_tpr") or {}
            if int(lk_r4.get("n_clusters", 0)) < 50:
                need_r4_refresh = True
        if need_r4_refresh:
            _run(
                [
                    sys.executable,
                    "scripts/build_cmi_datasets.py",
                    "--data_dir",
                    "data",
                    "--out_dir",
                    "data/cmi_phase2",
                    "--step_a_manifest",
                    "results/step_a_explicit_exclusion/vstar_323pos_609neg_manifest.jsonl",
                    "--max_train_pools",
                    "2400",
                    "--max_eval_refcocoplus",
                    "300",
                    "--max_eval_refl4",
                    "300",
                ]
            )
            for p in (zs_r4, OUT_DIR / "zeroshot_refl4_boxes.jsonl"):
                if p.exists():
                    p.unlink()
        ensure_eval("zeroshot_vstar", "vstar", None, None, direct_grounding=True)
        ensure_eval("zeroshot_refcocoplus", "refcocoplus", None, None, direct_grounding=True)
        ensure_eval("zeroshot_refl4", "refl4", None, None, direct_grounding=True)

    if args.phase in ("b1_seed0", "all"):
        for arm in ("rank_only", "cmi_hinge"):
            ad = ensure_train(arm, 0, max_steps=args.max_steps)
            eval_arm_all_suites(arm, 0, ad)
            if args.eval_ckpt300:
                c300 = OUT_DIR / f"{arm}_s0" / "ckpt_300"
                if (c300 / "adapter_config.json").exists():
                    eval_arm_all_suites(arm, 0, c300, prefix=f"{arm}_s0_ckpt300")
        for suite in ("vstar", "refcocoplus", "refl4"):
            _run([sys.executable, "scripts/aggregate_cmi_results.py", "--suite", suite, "--seeds", "0"])
        export_bundle("phase2_b1_seed0")

    if args.phase in ("b2_seeds12", "all"):
        for seed in (1, 2):
            for arm in ("rank_only", "cmi_hinge"):
                ad = ensure_train(arm, seed, max_steps=args.max_steps)
                eval_arm_all_suites(arm, seed, ad)
        for suite in ("vstar", "refcocoplus", "refl4"):
            _run([sys.executable, "scripts/aggregate_cmi_results.py", "--suite", suite, "--seeds", "0", "1", "2"])
        export_bundle("phase2_b2_primary3seeds")

    if args.phase in ("b3_exploratory", "all"):
        for arm in ("bce_only", "cmi_l2"):
            ad = ensure_train(arm, 0, max_steps=args.max_steps)
            eval_arm_all_suites(arm, 0, ad)
        export_bundle("phase2_b3_full")


if __name__ == "__main__":
    main()
