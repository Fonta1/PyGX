import torch

from explain.masking import build_masked_batch
from explain.explanations import Explanation
from explain.base import LocalExplainer


def kernel_shap_fit(
    z_matrix: torch.Tensor,
    y_targets: torch.Tensor,
    empty_subset_y: float,
    full_subset_y: float,
) -> torch.Tensor:
    """Solve the constrained KernelSHAP regression for Shapley values.

    Args:
        z_matrix: (m, n) 0/1 float64 matrix; each row is a sampled subset of the n players.
            Rows are assumed to be drawn from the Shapley kernel, so all rows count equally.
        y_targets: (m,) model output for each subset.
        empty_subset_y: model output with every player absent.
        full_subset_y: model output with every player present.

    Returns:
        (n,) Shapley values; they sum exactly to full_subset_y - empty_subset_y.
    """

    # One player game guard
    if z_matrix.shape[1] == 1:
        return torch.tensor([full_subset_y - empty_subset_y], dtype=torch.float64)

    delta = full_subset_y - empty_subset_y
    y_prime = y_targets - empty_subset_y
    z_last = z_matrix[:, -1]
    targets = y_prime - delta * z_last
    features = z_matrix[:, :-1] - z_last.unsqueeze(1)
    solution = torch.linalg.lstsq(features, targets.unsqueeze(1)).solution
    shapley_values_minus_last = solution.squeeze(1)
    shapley_last = delta - shapley_values_minus_last.sum()
    shapley_values = torch.cat([shapley_values_minus_last, shapley_last.unsqueeze(0)])
    return shapley_values


def sample_coalitions(
    num_players: int, num_samples: int, generator: torch.Generator
) -> torch.Tensor:
    """Draw subsets of players from the Shapley kernel distribution.

    Returns a (num_samples, num_players) float64 0/1 matrix. Each row has between 1 and
    num_players - 1 ones. Sizes k are drawn with probability proportional to
    (n - 1) / (k (n - k)), the total kernel weight of all subsets of size k; the players
    are then chosen uniformly (probability 1 / C(n, k)), so each subset S is drawn with
    probability proportional to the Shapley kernel pi(S).
    """
    if num_players == 1:
        return torch.empty((0, 1), dtype=torch.float64)

    possible_sizes = range(1, num_players)
    weights = [(num_players - 1) / (k * (num_players - k)) for k in possible_sizes]
    probabilities = torch.tensor([w / sum(weights) for w in weights], dtype=torch.float64)
    sizes = torch.multinomial(probabilities, num_samples, replacement=True, generator=generator) + 1

    scores = torch.rand(num_samples, num_players, generator=generator, dtype=torch.float64)
    ranks = scores.argsort(dim=1).argsort(dim=1)
    samples = (ranks < sizes.unsqueeze(1)).double()

    return samples


class KernelShap(LocalExplainer):
    """Node-level KernelSHAP explainer.

    Players are nodes; absent nodes have their features set to zero, and the graph
    structure is unchanged.
    """

    def __init__(self, model, device, num_samples=2048, max_batch_size=256, seed=0, **kwargs):
        super().__init__(model, device, **kwargs)
        self.num_samples = num_samples
        self.max_batch_size = max_batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def _evaluate(self, x, edge_index, subsets, target_class, edge_weight=None, edge_attr=None):
        """Model output for target_class on each masked copy of the graph, one value per subset."""
        outputs = []
        with torch.no_grad():
            for subset in subsets.split(self.max_batch_size):
                batch = build_masked_batch(x, edge_index, subset, edge_weight, edge_attr)
                outputs.append(self.model(*batch)[:, target_class])
        return torch.cat(outputs)

    def compute_explanation(self, target_graph, target_class, num_classes):
        """Return node-level Shapley values for target_class (absent nodes: features set to zero)."""
        graph = target_graph.to(self.device)
        num_nodes = graph.x.shape[0]
        graph_inputs = dict(edge_weight=graph.edge_weight, edge_attr=graph.edge_attr)

        subsets = sample_coalitions(num_nodes, self.num_samples, self.generator)
        y = self._evaluate(graph.x, graph.edge_index, subsets, target_class, **graph_inputs)

        extremes = torch.stack([torch.zeros(num_nodes), torch.ones(num_nodes)])
        v_empty, v_full = self._evaluate(
            graph.x, graph.edge_index, extremes, target_class, **graph_inputs
        ).tolist()

        shapley_values = kernel_shap_fit(subsets, y.double().cpu(), v_empty, v_full)
        return Explanation(
            explained_class=target_class, node_relevance=shapley_values.float(), edge_relevance=None
        )