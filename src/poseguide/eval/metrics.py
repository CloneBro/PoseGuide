"""Evaluation metrics: hit@k, precision, recall, MRR, and pose-family confusion."""

from __future__ import annotations

from typing import Optional

from poseguide.data.loader import list_scene_files, load_scene, list_pose_files, load_pose
from poseguide.models.toy import ToyPoseRanker


def evaluate_scenes(top_k: int = 3) -> dict:
    """Original scene-level hit/precision/recall report (preserved)."""
    ranker = ToyPoseRanker()
    scenes = [load_scene(p) for p in list_scene_files()]
    hits = 0
    labeled = 0
    precision_sum = 0.0
    recall_sum = 0.0
    rows = []
    for scene in scenes:
        expected = {str(x).lower() for x in (scene.get("expected_poses") or [])}
        recs = ranker.recommend(scene, top_k=top_k)
        top_ids = {str(r["pose_id"]).lower() for r in recs}
        inter = top_ids & expected
        hit = bool(expected and inter)
        if expected:
            labeled += 1
            if hit:
                hits += 1
            precision_sum += len(inter) / max(1, len(top_ids))
            recall_sum += len(inter) / max(1, len(expected))
        rows.append(
            {
                "scene": scene.get("id"),
                "expected": sorted(expected),
                "top": [r["pose_id"] for r in recs],
                "hit": hit,
                "overlap": sorted(inter),
            }
        )
    return {
        "top_k": top_k,
        "n_scenes": len(scenes),
        "n_labeled": labeled,
        "hit_at_k": round(hits / labeled, 4) if labeled else None,
        "precision_at_k": round(precision_sum / labeled, 4) if labeled else None,
        "recall_at_k": round(recall_sum / labeled, 4) if labeled else None,
        "rows": rows,
    }


def _get_relevance(scene: dict, recs: list, pose_id: str) -> float:
    """Return binary relevance: 1 if pose_id is in expected_poses, else 0."""
    expected = {str(x).lower() for x in (scene.get("expected_poses") or [])}
    return 1.0 if str(pose_id).lower() in expected else 0.0


def compute_mrr(relevances: list[float]) -> float:
    """Mean Reciprocal Rank: 1/rank of first relevant item; 0 if none relevant."""
    for i, rel in enumerate(relevances, 1):
        if rel > 0:
            return 1.0 / i
    return 0.0


def compute_hit_at_k(relevances: list[float], k: int) -> float:
    """Fraction of queries with at least one relevant item in top-k."""
    hits = sum(1 for rel in relevances[:k] if rel > 0)
    return float(hits > 0)


def _pose_family(pose_id: str, poses: dict[str, dict]) -> str:
    """Infer a rough family for a pose from its tags; fallback to 'unknown'."""
    pose = poses.get(str(pose_id).lower())
    if not pose:
        return "unknown"
    tags = [str(t).lower() for t in (pose.get("tags") or [])]
    # Group by first meaningful tag as proxy family
    for tag in tags:
        if tag not in ("standing", "outdoor", "indoor", "portrait", "group"):
            return tag
    return tags[0] if tags else "unknown"


def _confusion_matrix(
    recs_per_scene: list[dict],
    poses: dict[str, dict],
    families: list[str],
) -> dict:
    """
    Build a confusion-style matrix: true_family vs predicted_family.
    Predicted = family of top-1 recommended pose.
    True     = family of the first expected pose (if any), else 'unknown'.
    """
    matrix: dict[str, dict[str, int]] = {f: {ff: 0 for ff in families} for f in families}
    for row in recs_per_scene:
        recs = row["recs"]
        expected_ids = {str(x).lower() for x in (row.get("expected") or [])}
        if not expected_ids:
            continue
        true_id = list(expected_ids)[0]
        true_family = _pose_family(true_id, poses)
        pred_family = "unknown"
        if recs:
            pred_family = _pose_family(recs[0], poses)
        if true_family not in matrix:
            matrix[true_family] = {ff: 0 for ff in families}
        if pred_family not in matrix[true_family]:
            matrix[true_family][pred_family] = 0
        matrix[true_family][pred_family] += 1
    return matrix


def ranking_report(top_k: int = 3) -> dict:
    """
    Compute hit@k, MRR, and family confusion matrix over all labeled scenes.

    Returns
    -------
    dict with keys:
        - top_k, n_scenes, n_labeled
        - hit_at_k
        - mrr (Mean Reciprocal Rank)
        - confusion_matrix: {true_family: {pred_family: count}}
        - families: ordered list of family labels
        - rows: per-scene detail with recs and relevances
    """
    ranker = ToyPoseRanker()
    scenes = [load_scene(p) for p in list_scene_files()]
    poses = {str(p.get("id", "")).lower(): p for p in (load_pose(fp) for fp in list_pose_files())}

    mrr_scores: list[float] = []
    hit_flags: list[int] = []
    rows: list[dict] = []
    labeled = 0

    for scene in scenes:
        expected = {str(x).lower() for x in (scene.get("expected_poses") or [])}
        if not expected:
            continue
        labeled += 1
        recs = ranker.recommend(scene, top_k=top_k)
        top_ids = [r["pose_id"] for r in recs]

        # Relevance vector for MRR
        relevances = [_get_relevance(scene, recs, pid) for pid in top_ids]
        mrr_scores.append(compute_mrr(relevances))
        hit_flags.append(1 if any(r > 0 for r in relevances) else 0)

        rows.append({
            "scene": scene.get("id"),
            "expected": sorted(expected),
            "recs": top_ids,
            "relevances": relevances,
            "mrr": mrr_scores[-1],
            "hit": hit_flags[-1],
        })

    # Collect all families seen
    all_families = sorted({_pose_family(pid, poses) for pid in poses})
    if "unknown" not in all_families:
        all_families.append("unknown")
    all_families.sort()

    conf = _confusion_matrix(rows, poses, all_families)

    n = labeled or 1
    return {
        "top_k": top_k,
        "n_scenes": len(scenes),
        "n_labeled": labeled,
        "hit_at_k": round(sum(hit_flags) / n, 4),
        "mrr": round(sum(mrr_scores) / n, 4),
        "confusion_matrix": conf,
        "families": all_families,
        "rows": rows,
    }