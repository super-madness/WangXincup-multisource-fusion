"""State classifier with bounded per-platform feature memory and OOF grouping."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from state_v4 import chain_codes, features, oof_waveform_labels


def extended_features(data, groups, predicted_labels, classes):
    matrix = features(data, groups, 'multiscale')
    frame = pd.DataFrame({'group': groups, 'time': np.floor(data.time.to_numpy() / .1),
                          'p1': data.param1.to_numpy(), 'p2': data.param2.to_numpy(),
                          'p3': data.param3.to_numpy()})
    grouped = frame.groupby(['group', 'time'], sort=False)
    extra = [(frame[key] - grouped[key].transform('median')).to_numpy() for key in ('p1','p2','p3')]
    one_hot = np.column_stack([predicted_labels == label for label in classes])
    return np.column_stack([matrix, one_hot, *extra]).astype(np.float32)


@dataclass
class StateV5:
    classifier: object
    category: object
    state_one_weight: float = 1.0
    feature_mode: str = "extended"

    def probabilities(self, data, descriptions=None):
        from b04_pipeline import waveform_probabilities
        result = np.empty((len(data), len(self.classifier.classes_)), dtype=np.float32)
        for rows in data.groupby('platform_id', sort=True).indices.values():
            obs = data.iloc[rows].reset_index(drop=True)
            probability = waveform_probabilities(self.category, obs)
            labels = self.category.classes_[probability.argmax(axis=1)]
            groups = chain_codes(obs, waveform_labels=labels)
            matrix = extended_features(obs, groups, labels, self.category.classes_)
            if self.feature_mode == "multiscale":
                matrix = matrix[:, :33]
            result[rows] = self.classifier.predict_proba(matrix).astype(np.float32)
        return result

    def labels(self, probabilities):
        adjusted = probabilities.copy()
        adjusted[:, self.classifier.classes_ == '1'] *= self.state_one_weight
        return self.classifier.classes_[adjusted.argmax(axis=1)]

    def predict_observations(self, data, descriptions=None):
        return self.labels(self.probabilities(data))


def fit_states(data, category, modes=("multiscale", "extended")):
    from b04_pipeline import training_sample
    # All observations provide context. Only the final estimator fit is stratified.
    oof_labels = oof_waveform_labels(data)
    selected = training_sample(data)
    lookup = np.full(len(data), -1, dtype=np.int32)
    lookup[selected] = np.arange(len(selected))
    training = None
    for rows in data.groupby('platform_id', sort=True).indices.values():
        obs = data.iloc[rows].drop(columns=['target_id','target_class','target_state']).reset_index(drop=True)
        groups = chain_codes(obs, waveform_labels=oof_labels[rows])
        # Category probability feature uses OOF hard predictions, avoiding in-fit confidence leakage.
        matrix = extended_features(obs, groups, oof_labels[rows], category.classes_)
        if training is None:
            training = np.empty((len(selected), matrix.shape[1]), dtype=np.float32)
        keep = lookup[rows] >= 0
        training[lookup[rows[keep]]] = matrix[keep]
        print('state v5 feature platform',obs.platform_id.iloc[0],len(obs),flush=True)
    strata = data.groupby(['target_class','target_state'])
    full_counts = strata.target_state.transform('size').to_numpy()
    sample_counts = data.iloc[selected].groupby(['target_class','target_state']).target_state.transform('size').to_numpy()
    weight = np.sqrt(full_counts[selected] / sample_counts)
    weight /= weight.mean()
    result = {}
    for mode in modes:
        is_extended = mode == 'extended'
        model = HistGradientBoostingClassifier(max_iter=150 if is_extended else 100,
                    max_leaf_nodes=31, max_bins=128, l2_regularization=3. if is_extended else 1., random_state=42)
        model.fit(training if is_extended else training[:, :33], data.target_state.iloc[selected], sample_weight=weight)
        result[mode] = StateV5(model, category, feature_mode=mode)
    print('trained state', len(data), 'context rows', len(selected), 'fit rows', flush=True)
    return result
