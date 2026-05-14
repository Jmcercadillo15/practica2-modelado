
import numpy as np
import pandas as pd


class Practica2Model:
    def __init__(
        self,
        point_model,
        interval_models,
        model_name,
        selected_point_model_name,
        classification_threshold=0.5,
        uncertainty_threshold=0.2,
        lower_percentile=10,
        upper_percentile=90
    ):
        self.point_model = point_model
        self.interval_models = interval_models
        self.model_name = model_name
        self.selected_point_model_name = selected_point_model_name
        self.classification_threshold = classification_threshold
        self.uncertainty_threshold = uncertainty_threshold
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile

    def predict_proba(self, X):
        return self.point_model.predict_proba(X)

    def predict(self, X):
        p_default = self.predict_proba(X)[:, 1]
        return (p_default >= self.classification_threshold).astype(int)

    def predict_interval(self, X):
        p_default = self.predict_proba(X)[:, 1]

        if self.interval_models is None or len(self.interval_models) == 0:
            return p_default, p_default, p_default

        bootstrap_probs = []

        for model in self.interval_models:
            p = model.predict_proba(X)[:, 1]
            bootstrap_probs.append(p)

        bootstrap_probs = np.vstack(bootstrap_probs)

        p_low = np.percentile(
            bootstrap_probs,
            self.lower_percentile,
            axis=0
        )

        p_high = np.percentile(
            bootstrap_probs,
            self.upper_percentile,
            axis=0
        )

        p_low = np.minimum(p_low, p_default)
        p_high = np.maximum(p_high, p_default)

        p_low = np.clip(p_low, 0, 1)
        p_high = np.clip(p_high, 0, 1)

        return p_default, p_low, p_high

    def predict_with_decision(self, X):
        p_default, p_low, p_high = self.predict_interval(X)

        width = p_high - p_low

        decision = np.where(
            width > self.uncertainty_threshold,
            "agent",
            "auto"
        )

        reason = np.where(
            width > self.uncertainty_threshold,
            "p_high - p_low > 0.2",
            "p_high - p_low <= 0.2"
        )

        return pd.DataFrame({
            "p_default": p_default,
            "p_low": p_low,
            "p_high": p_high,
            "decision": decision,
            "reason": reason
        })
