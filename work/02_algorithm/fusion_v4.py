"""Geometry-gated fusion and joint candidate assignment; no truth columns used."""

from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def overlaps(a, b):
    return (a["platform"] == b["platform"]
            and min(a["end"], b["end"]) - max(a["start"], b["start"]) > 2)


def geometry_compatible(a, b):
    """Require waveform agreement plus a jointly supported bearing trajectory."""
    if a["band"] != b["band"] or np.dot(a["scores"], b["scores"]) < .45:
        return False
    if a["platform"] == b["platform"]:
        if overlaps(a, b):
            return False
        first, second = sorted((a, b), key=lambda c: c["start"])
        gap = second["start"] - first["end"]
        angle = abs((second["segments"][0].angle - first["segments"][-1].angle + 180) % 360 - 180)
        return 0 <= gap <= 15 and angle <= 5
    start, end = max(a["start"], b["start"]), min(a["end"], b["end"])
    if end - start < 2:
        return False
    sampled = []
    for chain in (a, b):
        items = [s for s in chain["segments"] if start <= s.time <= end]
        if len(items) < 4:
            return False
        sampled.extend(items[i] for i in np.unique(np.linspace(0, len(items) - 1, 20).astype(int)))
    t, angle, lon, lat = np.array([[s.time, s.angle, s.lon, s.lat] for s in sampled]).T
    x = (lon - lon.mean()) * 111320 * np.cos(np.deg2rad(lat.mean()))
    y = (lat - lat.mean()) * 111320
    t = (t - t.mean()) / max(end - start, 1)
    rad = np.deg2rad(angle)
    nx, ny = np.cos(rad), -np.sin(rad)
    design = np.column_stack((nx, ny, nx * t, ny * t))
    fit, _, rank, _ = np.linalg.lstsq(design, nx * x + ny * y, rcond=None)
    if rank < 4:
        return False
    dx, dy = fit[0] + fit[2] * t - x, fit[1] + fit[3] * t - y
    forward = dx * np.sin(rad) + dy * np.cos(rad)
    residual = np.abs(np.rad2deg(np.arctan2(nx * dx + ny * dy, forward)))
    speed = np.hypot(fit[2], fit[3]) / max(end - start, 1)
    # Broad plausibility gates, evaluated on training-only time blocks.
    return bool((forward > 0).mean() >= .95 and np.quantile(residual, .9) <= 2.5 and speed <= 300)


def group_unlinked(chains):
    groups = []
    for chain in sorted(chains, key=lambda c: (-len(c["rows"]), c["id"])):
        choices = [group for group in groups
                   if all(not overlaps(chain, member) for member in group)
                   and all(geometry_compatible(chain, member) for member in group)]
        if choices:
            max(choices, key=lambda g: sum(len(m["rows"]) for m in g)).append(chain)
        else:
            groups.append([chain])
    return {"free_" + group[0]["id"]: group for group in groups}


def assign_joint(descriptions, error_scale=2.0):
    """Jointly assign alternatives under per-platform temporal exclusion constraints."""
    edges, scores = [], []
    for i, chain in enumerate(descriptions):
        for candidate in chain["candidates"]:
            if candidate["support"] < .55 or candidate["support_windows"] < 3:
                continue
            # Continuous error distinguishes candidates whose support has saturated at 100%.
            utility = candidate["support"] * np.exp(-candidate["median_error_deg"] / error_scale) - .35
            if utility > 0:
                edges.append((i, candidate["track_id"]))
                scores.append(utility * np.sqrt(len(chain["rows"])))
    groups = defaultdict(list)
    chosen = set()
    if edges:
        by_chain, by_slot = defaultdict(list), defaultdict(list)
        for j, (i, track) in enumerate(edges):
            by_chain[i].append(j)
            by_slot[descriptions[i]["platform"], track].append(j)
        constraints = list(by_chain.values())
        for indices in by_slot.values():
            for k, left in enumerate(indices):
                for right in indices[k + 1:]:
                    if overlaps(descriptions[edges[left][0]], descriptions[edges[right][0]]):
                        constraints.append([left, right])
        matrix = lil_matrix((len(constraints), len(edges)))
        for row, indices in enumerate(constraints):
            matrix[row, indices] = 1
        solution = milp(-np.array(scores), integrality=np.ones(len(edges)),
                        bounds=Bounds(0, 1), constraints=LinearConstraint(matrix.tocsr(), 0, 1),
                        options={"time_limit": 20, "mip_rel_gap": .001})
        if solution.x is None:
            raise RuntimeError(f"Joint association failed: {solution.message}")
        for j in np.flatnonzero(solution.x > .5):
            i, track = edges[j]
            groups["track_" + track].append(descriptions[i])
            chosen.add(i)
    groups.update(group_unlinked([c for i, c in enumerate(descriptions) if i not in chosen]))
    return dict(sorted(groups.items()))


def guard_existing(descriptions, original):
    """Ablation: enforce overlap gates in both passes and replace class-only fallback."""
    groups, remaining = {}, []
    for key, members in original.items():
        if not key.startswith("track_"):
            remaining.extend(members)
            continue
        kept = []
        for chain in sorted(members, key=lambda c: -len(c["rows"])):
            if any(overlaps(chain, former) for former in kept):
                remaining.append(chain)
            else:
                kept.append(chain)
        groups[key] = kept
    groups.update(group_unlinked(remaining))
    return dict(sorted(groups.items()))
