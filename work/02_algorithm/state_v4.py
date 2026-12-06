"""State recognition with identical observation-only grouping at train and inference."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold


def chain_codes(data, descriptions=None, waveform_labels=None):
    from b04_pipeline import link_local, segment_observations
    groups = np.full(len(data), -1, dtype=np.int32)
    if descriptions is None:
        members = [np.concatenate([s.rows for s in segments])
                   for _, _, segments in link_local(segment_observations(data, waveform_labels))]
    else:
        members = [c["rows"] for c in descriptions]
    for i, rows in enumerate(members):
        groups[rows] = i
    if (groups < 0).any():
        raise ValueError("State grouping failed to cover every pulse")
    return groups


def features(data, groups, mode):
    from b04_pipeline import context_features
    base = context_features(data, groups)
    if mode == "aligned":
        return base
    order = np.lexsort((data.toa.to_numpy(), groups))
    dt = np.empty(len(data), dtype=np.float32)
    delta = np.diff(data.toa.to_numpy()[order], prepend=data.toa.iloc[order[0]])
    delta[np.r_[True, groups[order][1:] != groups[order][:-1]]] = np.nan
    dt[order] = delta
    frame = pd.DataFrame({"group": groups, "dt": np.log1p(dt),
                          "width": data.param2.to_numpy(), "strength": data.param3.to_numpy(),
                          "frequency": data.param1.to_numpy()})
    extra = []
    for width in (.02, .1, 1.0):
        frame["window"] = np.floor(data.time.to_numpy() / width).astype(np.int64)
        grouped = frame.groupby(["group", "window"], sort=False)
        extra.extend([np.log1p(grouped.strength.transform("size").to_numpy()),
                      grouped.dt.transform("median").to_numpy(),
                      grouped.dt.transform("std").to_numpy(),
                      grouped.width.transform("mean").to_numpy(),
                      grouped.width.transform("std").to_numpy(),
                      grouped.strength.transform("std").to_numpy(),
                      grouped.frequency.transform("std").to_numpy()])
    return np.column_stack([base, *extra]).astype(np.float32)


@dataclass
class AlignedStateClassifier:
    classifier: object
    feature_mode: str
    category: object
    state_one_weight: float = 1.0

    def probabilities(self, data, descriptions=None):
        from b04_pipeline import waveform_probabilities
        labels = self.category.classes_[waveform_probabilities(self.category, data).argmax(axis=1)]
        groups = chain_codes(data, waveform_labels=labels)
        matrix = features(data, groups, self.feature_mode)
        return self.classifier.predict_proba(matrix).astype(np.float32)

    def labels(self, probabilities):
        probabilities = probabilities.copy()
        probabilities[:, self.classifier.classes_ == "1"] *= self.state_one_weight
        return self.classifier.classes_[probabilities.argmax(axis=1)]

    def predict_observations(self, data, descriptions=None):
        return self.labels(self.probabilities(data, descriptions))


def oof_waveform_labels(data):
    from b04_pipeline import training_sample
    labels = np.empty(len(data), dtype=object)
    blocks = np.floor(data.time.to_numpy() / 40).astype(np.int64)
    for i, (train, check) in enumerate(GroupKFold(n_splits=3).split(data, groups=blocks)):
        fit = data.iloc[train].reset_index(drop=True)
        sample = training_sample(fit)
        category = HistGradientBoostingClassifier(max_iter=65, random_state=42)
        category.fit(fit[["param1", "param2"]].iloc[sample], fit.target_class.iloc[sample])
        for start in range(0, len(check), 250_000):
            rows = check[start:start + 250_000]
            labels[rows] = category.predict(data[["param1", "param2"]].iloc[rows])
        print("training-only cross-fit", i + 1, "held-out rows", len(check), flush=True)
    return labels


def fit_candidates(data, category, modes=("aligned", "multiscale", "multiscale_prior")):
    from b04_pipeline import training_sample
    # Labels are isolated before observation-only grouping and feature extraction.
    obs = data.drop(columns=["target_id", "target_class", "target_state"])
    labels_oof = oof_waveform_labels(data)
    groups = chain_codes(obs, waveform_labels=labels_oof)
    sample = training_sample(data)
    labels = data.target_state.iloc[sample]
    prior = data.groupby(["target_class", "target_state"]).target_state.transform("size").to_numpy()
    sample_counts = data.iloc[sample].groupby(["target_class", "target_state"]).target_state.transform("size").to_numpy()
    weights = np.sqrt(prior[sample] / sample_counts)
    weights /= weights.mean()
    candidates = {}
    matrix = None
    previous = None
    for mode in modes:
        feature_mode = "aligned" if mode == "aligned" else "multiscale"
        if feature_mode != previous:
            matrix = features(obs, groups, feature_mode)[sample]
            previous = feature_mode
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, max_bins=128,
                                                l2_regularization=1.0, random_state=42)
        model.fit(matrix, labels, sample_weight=weights if mode.endswith("prior") else None)
        candidates[mode] = AlignedStateClassifier(model, feature_mode, category)
        print("trained state", mode, "sample", len(sample), "features", matrix.shape[1], flush=True)
    return candidates
