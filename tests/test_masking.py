import torch

from explain.kernelShap import sample_coalitions
from explain.masking import build_masked_batch


def test_masked_batch_matches_masking_each_subset_separately(small_model, small_graph):
    x, edge_index = small_graph
    z = sample_coalitions(x.shape[0], 10, torch.Generator().manual_seed(0))

    batch_x, batch_edge_index, graph_index, _, _ = build_masked_batch(x, edge_index, z)
    batched = small_model(batch_x, batch_edge_index, graph_index)[:, 1]

    single_graph_index = torch.zeros(x.shape[0], dtype=torch.long)
    for i, row in enumerate(z):
        masked_x = x * row.float().unsqueeze(1)
        single = small_model(masked_x, edge_index, single_graph_index)[0, 1]
        torch.testing.assert_close(batched[i], single)
