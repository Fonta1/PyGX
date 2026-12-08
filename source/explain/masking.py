import torch


def build_masked_batch(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    z: torch.Tensor,
    edge_weight: torch.Tensor | None = None,
    edge_attr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Stack one copy of a graph per row of z, zeroing the features of absent nodes.

    z is an (m, n) 0/1 matrix: z[k, i] = 1 keeps node i in copy k, 0 zeroes its features.
    The edges are unchanged. Returns (x, edge_index, graph_index, edge_weight, edge_attr)
    for the m disjoint copies, in PyG's batch layout.
    """
    m, n = z.shape
    num_edges = edge_index.shape[1]

    mask = z.to(device=x.device, dtype=x.dtype)
    batch_x = (x.unsqueeze(0) * mask.unsqueeze(2)).reshape(m * n, -1)  # (m*n, F)

    offsets = torch.arange(m, device=x.device) * n  # (m,)
    shifted = edge_index.unsqueeze(0) + offsets.view(m, 1, 1)  # (m, 2, E)
    batch_edge_index = shifted.permute(1, 0, 2).reshape(2, m * num_edges)  # (2, m*E)

    graph_index = torch.arange(m, device=x.device).repeat_interleave(n)  # (m*n,)

    batch_edge_weight = edge_weight.repeat(m) if edge_weight is not None else None
    batch_edge_attr = edge_attr.repeat(m, 1) if edge_attr is not None else None

    return batch_x, batch_edge_index, graph_index, batch_edge_weight, batch_edge_attr
