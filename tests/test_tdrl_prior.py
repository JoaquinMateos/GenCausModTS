"""Correctness and performance safeguards for the TDRL transition prior."""

from __future__ import annotations

import torch
from torch.autograd.functional import jacobian

from gcmts.vendor.tdrl.modules.components.transition import NPChangeTransitionPrior


def _manual_reference(prior: NPChangeTransitionPrior, x: torch.Tensor, embeddings: torch.Tensor):
    """Old full-Jacobian computation, kept as the reference definition."""

    batch_size, length, input_dim = x.shape
    lag = prior.L
    emb = prior.fc(embeddings)
    emb = emb.unsqueeze(1).expand(-1, length - lag, -1).reshape(-1, emb.shape[-1])
    unfolded = x.unfold(dimension=1, size=lag + 1, step=1)
    unfolded = torch.swapaxes(unfolded, 2, 3).reshape(-1, lag + 1, input_dim)
    xx, yy = unfolded[:, -1:], unfolded[:, :-1]
    yy = yy.reshape(-1, lag * input_dim)
    residuals = []
    logdet = 0
    for index in range(input_dim):
        inputs = torch.cat((emb, yy, xx[:, :, index]), dim=-1)
        residual = prior.gs[index](inputs)
        pdd = jacobian(prior.gs[index], inputs, create_graph=True, vectorize=True)
        logdet = logdet + torch.log(torch.abs(torch.diag(pdd[:, 0, :, -1])))
        residuals.append(residual)
    residuals = torch.cat(residuals, dim=-1).reshape(batch_size, -1, input_dim)
    logdet = torch.sum(logdet.reshape(batch_size, length - lag), dim=1)
    return residuals, logdet


def test_np_change_prior_vjp_matches_full_jacobian() -> None:
    torch.manual_seed(0)
    prior = NPChangeTransitionPrior(
        lags=1, latent_size=2, embedding_dim=3, num_layers=2, hidden_dim=16
    )
    x = torch.randn(4, 6, 2)
    embeddings = torch.randn(4, 3)
    residuals, logdet = prior(x, embeddings)
    reference_residuals, reference_logdet = _manual_reference(prior, x, embeddings)
    assert torch.allclose(residuals, reference_residuals, atol=1e-6, rtol=1e-5)
    assert torch.allclose(logdet, reference_logdet, atol=1e-6, rtol=1e-5)


def test_np_change_prior_gradients_are_finite() -> None:
    torch.manual_seed(1)
    prior = NPChangeTransitionPrior(
        lags=1, latent_size=2, embedding_dim=3, num_layers=2, hidden_dim=16
    )
    x = torch.randn(3, 5, 2, requires_grad=True)
    embeddings = torch.randn(3, 3, requires_grad=True)
    _, logdet = prior(x, embeddings)
    loss = logdet.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in prior.parameters()
    )
