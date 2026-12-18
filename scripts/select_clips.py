"""Select the BONES-SEED clips used in this project and split them into train / val / test.

Locomotion set (used for Sprout training and for the G1 reproduction on the same kind of motion):
    category "Basic Locomotion Neutral", standing, no props, no vertical movement,
    movement type in {walking, walking+turning, turning, standing idle, transition}, 2-20 s long.
An original clip and its mirror ("_M") always go to the same split.

Random set (for the G1 reproduction on the dataset's overall mix): random clips from all of
BONES-SEED, used only for evaluation.

Outputs in --out: loco_{train,val,test}.txt and random_eval.txt (motion names), the matching
tar member lists *_g1_members.txt / *_bvh_members.txt, and selection_summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MOVEMENT_TYPES = {"walking", "walking, turning", "turning", "standing idle", "transition"}


def pair_key(df: pd.DataFrame) -> pd.Series:
    return df["move_name"].str.replace(r"_M$", "", regex=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True, help="seed_metadata_v004.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pairs", type=int, default=1200, help="original+mirror pairs in the locomotion set")
    ap.add_argument("--n-random", type=int, default=600, help="clips in the random evaluation set")
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--max-sec", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    df = pd.read_parquet(args.metadata)
    sec = df["move_duration_frames"] / 120.0

    loco = df[
        (df["category"] == "Basic Locomotion Neutral")
        & (df["content_body_position"] == "standing")
        & (df["content_props"].astype(str) == "0")
        & (df["content_vertical_move"] == 0)
        & (df["content_type_of_movement"].isin(MOVEMENT_TYPES))
        & (sec >= args.min_sec) & (sec <= args.max_sec)
    ].copy()
    loco["pair"] = pair_key(loco)
    pairs = loco.groupby("pair").filter(lambda g: len(g) == 2)["pair"].unique()
    pairs = np.sort(pairs)
    chosen = rng.choice(pairs, size=min(args.n_pairs, len(pairs)), replace=False)
    rng.shuffle(chosen)
    n = len(chosen)
    n_val, n_test = n // 10, n // 10
    split_of = {p: "val" for p in chosen[:n_val]}
    split_of.update({p: "test" for p in chosen[n_val:n_val + n_test]})
    split_of.update({p: "train" for p in chosen[n_val + n_test:]})
    loco = loco[loco["pair"].isin(split_of)].copy()
    loco["split"] = loco["pair"].map(split_of)

    rest = df[~df["move_name"].isin(loco["move_name"])]
    rand = rest.iloc[rng.choice(len(rest), size=min(args.n_random, len(rest)), replace=False)]

    summary = {"metadata": str(args.metadata), "seed": args.seed, "filters": {
        "category": "Basic Locomotion Neutral", "body_position": "standing", "props": "none",
        "vertical_move": 0, "movement_types": sorted(MOVEMENT_TYPES),
        "duration_sec": [args.min_sec, args.max_sec]}, "eligible_pairs": int(len(pairs))}
    for split in ("train", "val", "test"):
        part = loco[loco["split"] == split].sort_values("move_name")
        (out / f"loco_{split}.txt").write_text("\n".join(part["move_name"]) + "\n")
        (out / f"loco_{split}_g1_members.txt").write_text("\n".join(part["move_g1_path"]) + "\n")
        (out / f"loco_{split}_bvh_members.txt").write_text("\n".join(part["move_soma_uniform_path"]) + "\n")
        summary[f"loco_{split}"] = {
            "clips": int(len(part)), "hours": round(float(part["move_duration_frames"].sum() / 120 / 3600), 3),
            "movement_types": part["content_type_of_movement"].value_counts().to_dict()}
    rand = rand.sort_values("move_name")
    (out / "random_eval.txt").write_text("\n".join(rand["move_name"]) + "\n")
    (out / "random_eval_g1_members.txt").write_text("\n".join(rand["move_g1_path"]) + "\n")
    summary["random_eval"] = {"clips": int(len(rand)), "categories": rand["category"].value_counts().to_dict()}
    loco[["move_name", "split", "content_type_of_movement", "content_name", "move_duration_frames",
          "take_actor", "actor_height_cm"]].sort_values("move_name").to_csv(out / "loco_clips.csv", index=False)
    (out / "selection_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
