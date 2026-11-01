"""
Production Medical AI Uncertainty Estimation & Calibration Engine
===================================================================
Implements:
1. Monte-Carlo Dropout (MC-Dropout) for Bayesian epistemic uncertainty.
2. Deep Ensembles across heterogeneous foundation architectures.
3. Temperature Scaling for post-hoc confidence calibration.
4. Expected Calibration Error (ECE) with reliability diagram computation.
5. Multi-Class Brier Score for probabilistic scoring accuracy.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MCDropoutSampler:
    """
    Monte-Carlo Dropout Bayesian Uncertainty Estimator.
    Executes T stochastic forward passes with active dropout layers
    while freezing normalization statistics (BatchNorm / LayerNorm).
    """

    def __init__(self, model: nn.Module, num_samples: int = 20):
        self.model = model
        self.num_samples = num_samples

    def _enable_dropout(self):
        """Enable dropout layers while keeping batchnorm/layernorm in eval mode."""
        self.model.eval()
        for m in self.model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                m.train()

    @torch.no_grad()
    def sample(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        Run T stochastic forward passes.

        Args:
            x: Input tensor (B, C, H, W).

        Returns:
            Dictionary containing:
                - 'mean_probs': (B, num_classes)
                - 'std_probs': (B, num_classes)
                - 'epistemic_variance': (B, num_classes)
                - 'ci_95_lower': (B, num_classes)
                - 'ci_95_upper': (B, num_classes)
                - 'predictive_entropy': (B,) in nats
                - 'all_samples': (T, B, num_classes)
        """
        self._enable_dropout()
        samples = []

        for _ in range(self.num_samples):
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1)
            samples.append(probs)

        # Shape: (T, B, num_classes)
        stacked = torch.stack(samples, dim=0)

        mean_probs = torch.mean(stacked, dim=0)
        std_probs = torch.std(stacked, dim=0)
        variance = torch.var(stacked, dim=0)

        # 95% Confidence Intervals
        ci_lower = torch.clamp(mean_probs - 1.96 * std_probs, min=0.0, max=1.0)
        ci_upper = torch.clamp(mean_probs + 1.96 * std_probs, min=0.0, max=1.0)

        # Shannon Predictive Entropy: H(p) = -sum(p * log(p))
        eps = 1e-8
        entropy = -torch.sum(mean_probs * torch.log(mean_probs + eps), dim=-1)

        return {
            "mean_probs": mean_probs.cpu().numpy(),
            "std_probs": std_probs.cpu().numpy(),
            "epistemic_variance": variance.cpu().numpy(),
            "ci_95_lower": ci_lower.cpu().numpy(),
            "ci_95_upper": ci_upper.cpu().numpy(),
            "predictive_entropy": entropy.cpu().numpy(),
            "all_samples": stacked.cpu().numpy(),
        }


class DeepEnsemble:
    """
    Heterogeneous Deep Ensemble Aggregator.
    Combines predictions from multiple diverse foundation architectures
    (e.g., RETFound ViT, DenseNet121, EfficientNetV2, ConvNeXtV2).
    """

    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None):
        self.models = models
        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            w_sum = sum(weights)
            self.weights = [w / w_sum for w in weights]

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Dict[str, Any]:
        """
        Ensemble prediction across all member backbones.

        Args:
            x: Input tensor (B, C, H, W).

        Returns:
            Dictionary containing ensemble consensus, variance, and model disagreement.
        """
        member_probs = []
        for model in self.models:
            model.eval()
            logits = model(x)
            probs = F.softmax(logits, dim=-1)
            member_probs.append(probs)

        # Weighted Average Probabilities
        weighted_probs = torch.zeros_like(member_probs[0])
        for p, w in zip(member_probs, self.weights):
            weighted_probs += p * w

        stacked = torch.stack(member_probs, dim=0)  # (M, B, num_classes)
        ensemble_var = torch.var(stacked, dim=0)    # (B, num_classes)

        # Inter-model disagreement (Average Jensen-Shannon Divergence or Pairwise Variance)
        disagreement = torch.mean(ensemble_var, dim=-1)  # (B,)

        top_conf, top_class = torch.max(weighted_probs, dim=-1)

        return {
            "ensemble_probs": weighted_probs.cpu().numpy(),
            "predicted_classes": top_class.cpu().numpy(),
            "confidence": top_conf.cpu().numpy(),
            "ensemble_variance": ensemble_var.cpu().numpy(),
            "model_disagreement": disagreement.cpu().numpy(),
            "member_probs": [p.cpu().numpy() for p in member_probs],
        }


class TemperatureScaler(nn.Module):
    """
    Temperature Scaling Confidence Calibrator (Guo et al., ICML 2017).
    Calibrates model logits using a single learned scalar parameter T > 0.
    Prevents overconfident probability clipping (resolves 100% confidence bug).
    """

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by learned temperature."""
        temp = self.temperature.clamp(min=0.01)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, lr: float = 0.01, max_iter: int = 100) -> float:
        """
        Fit temperature parameter using L-BFGS or Adam on validation set logits.

        Args:
            val_logits: Tensor of unnormalized validation logits (N, num_classes).
            val_labels: Ground truth labels (N,).

        Returns:
            Optimal temperature value.
        """
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def eval_loss():
            optimizer.zero_grad()
            scaled_logits = self.forward(val_logits)
            loss = nll_criterion(scaled_logits, val_labels)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        return float(self.temperature.item())


class ExpectedCalibrationError:
    """
    Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).
    Partitions predictions into M equal-width confidence bins and calculates
    the weighted calibration gap between confidence and empirical accuracy.
    """

    def __init__(self, num_bins: int = 15):
        self.num_bins = num_bins

    def compute(self, probs: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """
        Compute ECE, MCE, and reliability diagram bin points.

        Args:
            probs: Predicted probabilities (N, num_classes).
            labels: Ground truth class integers (N,).

        Returns:
            Dictionary containing:
                - 'ece': Expected Calibration Error in [0, 1]
                - 'mce': Maximum Calibration Error in [0, 1]
                - 'bin_confidences': Mean confidence per bin
                - 'bin_accuracies': Empirical accuracy per bin
                - 'bin_counts': Number of samples per bin
        """
        confidences = np.max(probs, axis=-1)
        predictions = np.argmax(probs, axis=-1)
        accuracies = (predictions == labels).astype(float)

        bin_boundaries = np.linspace(0.0, 1.0, self.num_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = 0.0
        mce = 0.0
        bin_conf_list = []
        bin_acc_list = []
        bin_count_list = []

        total_samples = len(labels)

        for lower, upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > lower) & (confidences <= upper)
            bin_size = np.sum(in_bin)

            if bin_size > 0:
                bin_acc = np.mean(accuracies[in_bin])
                bin_conf = np.mean(confidences[in_bin])
                gap = np.abs(bin_acc - bin_conf)

                ece += (bin_size / total_samples) * gap
                mce = max(mce, gap)

                bin_conf_list.append(float(bin_conf))
                bin_acc_list.append(float(bin_acc))
                bin_count_list.append(int(bin_size))
            else:
                bin_conf_list.append(float((lower + upper) / 2.0))
                bin_acc_list.append(0.0)
                bin_count_list.append(0)

        return {
            "ece": float(ece),
            "mce": float(mce),
            "bin_confidences": bin_conf_list,
            "bin_accuracies": bin_acc_list,
            "bin_counts": bin_count_list,
        }


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    Multi-Class Brier Score: Mean squared error between predicted probabilities
    and one-hot encoded ground truth labels. Range: [0, 2]. Lower is better.

    Args:
        probs: Array of predicted probabilities (N, num_classes).
        labels: Array of ground-truth integer labels (N,).

    Returns:
        Scalar Brier Score.
    """
    num_classes = probs.shape[1]
    one_hot = np.zeros_like(probs)
    for i, label in enumerate(labels):
        one_hot[i, label] = 1.0

    brier = np.mean(np.sum((probs - one_hot) ** 2, axis=1))
    return float(brier)
