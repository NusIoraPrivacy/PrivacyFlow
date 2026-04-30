from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

from dp_accountant.layerDP import ProLAAccountant
from dp_accountant.linearDP import LineAdaptiveAccountant
from dp_accountant.polyDP import PropDynDPAccountant
from dp_accountant.exactDP import GridDynDPAccountant

@dataclass(frozen=True)
class DPGuarantee:
    epsilon: float
    delta: float


def make_random_graph_fixed_nodes(
    num_nodes: int,
    edge_prob: float,
    epsilon: float = 0.1,
    delta: float = 1e-9,
    seed: Optional[int] = None,
) -> Tuple[List[int], List[Tuple[int, int]], Dict[int, DPGuarantee]]:
    """
    Generate a fixed-size random DAG with pairwise Bernoulli edges.

    Nodes are ordered by id: 0, 1, ..., num_nodes - 1.
    For each pair i < j, add directed edge i -> j with probability edge_prob.
    """
    if num_nodes < 1:
        raise ValueError("num_nodes must be at least 1.")
    if not (0.0 <= edge_prob <= 1.0):
        raise ValueError("edge_prob must be in [0, 1].")

    rng = random.Random(seed)
    nodes = list(range(num_nodes))
    edges: List[Tuple[int, int]] = []

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if rng.random() < edge_prob:
                edges.append((i, j))

    local_guarantees = {
        v: DPGuarantee(epsilon=epsilon, delta=delta)
        for v in nodes
    }

    return nodes, edges, local_guarantees
