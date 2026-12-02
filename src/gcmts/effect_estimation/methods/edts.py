# Adapted-source provenance:
# Paper: EDTS -- encoder-decoder treatment-effect estimation with a twofold
# selection network.
# Official implementation: ynorimat/EDTS; not wired in this tree.
# Status: paper-faithful `ad` adapter.

"""EDTS: encoder--decoder treatment-effect estimator with selection balancing.

Reference: EDTS — BibTeX ``edtsEstimatingTreatmentEffects`` (CTEE II.B.1).

An LSTM encoder summarises the factual history; a treatment-selection head
models the propensity, and an adversarial domain head removes treatment
information from the representation.  A decoder rolls the representation
forward under the intended treatment sequence.  The objective combines factual
reconstruction, the propensity likelihood, the adversarial balance term and a
linear MMD between treated and control representations.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.core.backbones import MLP, GradientReversal, gaussian_reconstruction_nll
from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import (
    actions,
    expand_action,
    lagged_actions,
)
from gcmts.typing import Batch, CounterfactualOutput

__all__ = ["EDTS"]


class EDTS(BaseEffectEstimator):
    """Encoder--decoder CTEE with propensity and adversarial selection balancing."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        latent_dim: int = 16,
        hidden_dim: int = 64,
        horizon: int = 24,
        obs_noise: float = 0.1,
        balance_weight: float = 0.1,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.state_dim = int(latent_dim)
        self.horizon = int(horizon)
        self.balance_weight = float(balance_weight)
        self.encoder = nn.LSTM(observed_dim + treatment_dim, hidden_dim, batch_first=True)
        self.representation = MLP(hidden_dim, latent_dim)
        self.decoder = nn.LSTM(latent_dim + treatment_dim, hidden_dim, batch_first=True)
        self.decoder_head = MLP(hidden_dim, observed_dim)
        self.outcome_head = MLP(latent_dim, observed_dim)
        self.propensity_head = MLP(latent_dim, treatment_dim)
        self.domain_head = MLP(latent_dim, treatment_dim)
        self.reversal = GradientReversal(scale=1.0)
        self.register_buffer(
            "obs_logvar", torch.log(torch.tensor(obs_noise**2)).expand(1).clone()
        )

    def _encode(self, x: Tensor, action: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        inputs = torch.cat([x, lagged_actions(action)], dim=-1)
        hidden, state = self.encoder(inputs)
        return self.representation(hidden), state

    def _decode(
        self, state: tuple[Tensor, Tensor], phi: Tensor, action: Tensor
    ) -> Tensor:
        outputs = []
        hidden_state = state
        current = phi
        for step in range(action.shape[1]):
            inp = torch.cat([current, action[:, step]], dim=-1).unsqueeze(1)
            hidden, hidden_state = self.decoder(inp, hidden_state)
            outputs.append(self.decoder_head(hidden[:, 0]))
            current = self.representation(hidden[:, 0])
        return torch.stack(outputs, dim=1)

    def abduction(self, batch: Batch) -> dict[str, Tensor]:
        action = actions(batch, self.treatment_dim)
        time = batch.x.shape[1]
        split = 1 if time <= 1 else max(1, time // 4)
        phi, state = self._encode(batch.x[:, :split], action[:, :split])
        return {
            "state_h": state[0],
            "state_c": state[1],
            "phi": phi[:, -1],
            "split": torch.tensor(split, device=batch.x.device),
            "horizon": torch.tensor(time, device=batch.x.device),
            "action": action,
            "prefix": batch.x[:, :split],
        }

    def action(
        self, noise: dict[str, Tensor], intervention: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        horizon = int(noise["horizon"].item())
        return {**noise, "action": expand_action(intervention["A"], horizon)}

    def prediction(self, context: dict[str, Tensor], horizon: int) -> Tensor:
        split = int(context["split"].item())
        if horizon <= split:
            return context["prefix"]
        action = context["action"][:, split - 1 : horizon - 1]
        generated = self._decode(
            (context["state_h"], context["state_c"]), context["phi"], action
        )
        return torch.cat([context["prefix"], generated], dim=1)

    def intervene(self, batch: Batch, intervention: dict[str, Tensor]) -> Tensor:
        context = self.action(self.abduction(batch), intervention)
        return self.prediction(context, batch.x.shape[1])

    def counterfactual(
        self, batch: Batch, counterfactual_action: dict[str, Tensor]
    ) -> CounterfactualOutput:
        return CounterfactualOutput(
            factual=batch.x,
            counterfactual=self.intervene(batch, counterfactual_action),
            noise=self.abduction(batch),
            intervention=counterfactual_action,
        )

    def forward(self, batch: Batch) -> dict[str, Tensor]:
        action = actions(batch, self.treatment_dim)
        phi, state = self._encode(batch.x, action)
        recon = self.outcome_head(phi)
        propensity = self.propensity_head(phi)
        domain = self.domain_head(self.reversal(phi.reshape(-1, phi.shape[-1])))
        time = batch.x.shape[1]
        split = max(1, time // 4)
        decoded = None
        if time > split:
            phi_prefix, state_prefix = self._encode(batch.x[:, :split], action[:, :split])
            decoded = self._decode(
                state_prefix, phi_prefix[:, -1], action[:, split - 1 : time - 1]
            )
        return {
            "phi": phi,
            "recon": recon,
            "decoded": decoded,
            "propensity": propensity,
            "domain": domain,
            "action": action,
        }

    @staticmethod
    def _linear_mmd(first: Tensor, second: Tensor) -> Tensor:
        if first.shape[0] < 2 or second.shape[0] < 2:
            return torch.zeros((), device=first.device)
        return (first.mean(0) - second.mean(0)).pow(2).mean()

    def loss(self, outputs: dict[str, Tensor], batch: Batch) -> dict[str, Tensor]:
        target = batch.target if batch.target is not None else batch.x
        recon = gaussian_reconstruction_nll(outputs["recon"], target, self.obs_logvar)
        action_target = outputs["action"].reshape(-1, self.treatment_dim)
        propensity = F.binary_cross_entropy_with_logits(
            outputs["propensity"].reshape(-1, self.treatment_dim), action_target
        )
        adversarial = F.binary_cross_entropy_with_logits(
            outputs["domain"], action_target
        )
        phi = outputs["phi"].reshape(-1, self.state_dim)
        # For multi-dimensional treatments use the first (primary) treatment
        # component for the treated/control balancing split; using the flattened
        # multi-label vector would misalign the mask with the trajectory rows.
        primary = action_target[:, 0] if action_target.shape[1] > 1 else action_target.reshape(-1)
        treated = phi[primary > 0.5]
        control = phi[primary <= 0.5]
        balance = self._linear_mmd(treated, control)
        decoded = torch.zeros((), device=batch.x.device)
        if outputs["decoded"] is not None:
            split = max(1, batch.x.shape[1] // 4)
            decoded = gaussian_reconstruction_nll(
                outputs["decoded"], target[:, split:], self.obs_logvar
            )
        total = recon + decoded + propensity + adversarial + self.balance_weight * balance
        return {
            "loss": total,
            "recon": recon,
            "decoded": decoded,
            "propensity": propensity,
            "adversarial": adversarial,
            "balance": balance,
        }

    def identifiability_statement(self) -> str:
        return (
            "EDTS: a factual encoder, a propensity/selection head and an "
            "adversarially balanced representation; counterfactuals assume "
            "sequential ignorability and positivity."
        )
