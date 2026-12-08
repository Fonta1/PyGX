import itertools
from math import factorial

import torch
from torch_geometric.data import Data

from explain.kernelShap import KernelShap
from explain.masking import build_masked_batch
from explain.kernelShap import kernel_shap_fit, sample_coalitions


def exact_shapley(model, x, edge_index, target_class):
    """Brute-force Shapley values over all 2^n node subsets (absent nodes: features zeroed)."""
    n = x.shape[0]
    subsets = list(itertools.product([0, 1], repeat=n))
    z = torch.tensor(subsets, dtype=torch.float64)
    with torch.no_grad():
        values = model(*build_masked_batch(x, edge_index, z))[:, target_class]
    v = dict(zip(subsets, values.tolist(), strict=True))

    phi = torch.zeros(n, dtype=torch.float64)
    for subset in subsets:
        size = sum(subset)
        if size == n:
            continue
        weight = factorial(size) * factorial(n - size - 1) / factorial(n)
        for i in range(n):
            if subset[i] == 0:                      # S doesn't contain i: add i
                with_i = subset[:i] + (1,) + subset[i + 1 :]
                phi[i] += weight * (v[with_i] - v[subset])
    return phi


def test_kernel_shap_matches_exact_shapley_values(small_model, small_graph):
    x, edge_index = small_graph
    exact = exact_shapley(small_model, x, edge_index, target_class=1)

    explainer = KernelShap(small_model, torch.device("cpu"), num_samples=20_000, max_batch_size=4096)
    explanation = explainer.compute_explanation(Data(x=x, edge_index=edge_index), target_class=1, num_classes=2)
    
    # Observed max error ~0.004 with 20,000 samples on phi values of size 0.05-0.37.
    torch.testing.assert_close(explanation.node_relevance.double(), exact, atol=0.01, rtol=0)



def test_kernel_shap_fit_recovers_exact_shapley_values_on_toy_game():
    z_matrix = torch.tensor(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=torch.float64
    )
    y_targets = torch.tensor([2.0, 1.0, 0.0, 4.0, 1.0, 2.0], dtype=torch.float64)

    shapley_values = kernel_shap_fit(z_matrix, y_targets, empty_subset_y=0.0, full_subset_y=5.0)

    torch.testing.assert_close(
        shapley_values, torch.tensor([17 / 6, 11 / 6, 2 / 6], dtype=torch.float64)
    )


def test_kernel_shap_fit_satisfies_efficiency():
    generator = torch.Generator().manual_seed(0)
    z_matrix = torch.randint(0, 2, (50, 6), generator=generator).double()
    y_targets = torch.randn(50, generator=generator, dtype=torch.float64)

    shapley_values = kernel_shap_fit(z_matrix, y_targets, empty_subset_y=0.5, full_subset_y=3.0)

    torch.testing.assert_close(shapley_values.sum(), torch.tensor(3.0 - 0.5, dtype=torch.float64))


def test_kernel_shap_fit_gives_whole_budget_to_a_single_player():
    z_matrix = torch.empty((0, 1), dtype=torch.float64)
    y_targets = torch.empty(0, dtype=torch.float64)

    shapley_values = kernel_shap_fit(z_matrix, y_targets, empty_subset_y=0.0, full_subset_y=5.0)

    torch.testing.assert_close(shapley_values, torch.tensor([5.0 - 0.0], dtype=torch.float64))


def test_sample_coalitions_returns_expected_shape_and_values():
    generator = torch.Generator().manual_seed(0)
    num_players = 5
    num_samples = 16

    samples = sample_coalitions(num_players, num_samples, generator)

    assert samples.shape == (num_samples, num_players)
    assert samples.dtype == torch.float64
    assert torch.all((samples == 0) | (samples == 1))


def test_sample_coalitions_excludes_empty_and_full_subsets():
    generator = torch.Generator().manual_seed(0)
    num_players = 5
    num_samples = 1000

    samples = sample_coalitions(num_players, num_samples, generator)

    sizes = samples.sum(dim=1)
    assert torch.all((sizes >= 1) & (sizes <= num_players - 1))


def test_sample_coalitions_depend_only_on_the_seed():
    generator_1 = torch.Generator().manual_seed(0)
    generator_2 = torch.Generator().manual_seed(0)
    generator_3 = torch.Generator().manual_seed(2)
    num_players = 5
    num_samples = 1000

    samples_1 = sample_coalitions(num_players, num_samples, generator_1)
    samples_2 = sample_coalitions(num_players, num_samples, generator_2)
    samples_3 = sample_coalitions(num_players, num_samples, generator_3)

    assert torch.equal(samples_1, samples_2)
    assert not torch.equal(samples_1, samples_3)


def test_sample_coalitions_sizes_follow_the_shapley_kernel():
    num_players, num_samples = 6, 20_000
    generator = torch.Generator().manual_seed(0)

    samples = sample_coalitions(num_players, num_samples, generator)
    sizes = samples.sum(dim=1)

    possible_sizes = range(1, num_players)
    weights = [(num_players - 1) / (k * (num_players - k)) for k in possible_sizes]
    expected = [w / sum(weights) for w in weights]

    for k, p in zip(possible_sizes, expected, strict=True):
        observed = (sizes == k).double().mean().item()
        standard_error = (p * (1 - p) / num_samples) ** 0.5
        assert abs(observed - p) < 4 * standard_error, f"size {k}: {observed:.4f} vs {p:.4f}"
