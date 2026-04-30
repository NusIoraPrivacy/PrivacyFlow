from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import time

from dp_accountant.layerDP import ProLAAccountant
from dp_accountant.linearDP import LineAdaptiveAccountant
from dp_accountant.polyDP import PropDynDPAccountant
from dp_accountant.exactDP import GridDynDPAccountant

@dataclass(frozen=True)
class DPGuarantee:
    epsilon: float
    delta: float


def make_spine_graph(
    num_layers: int,
    layer_width: int,
    epsilon: float = 0.1,
    delta: float = 1e-9,
) -> Tuple[List[int], List[Tuple[int, int]], Dict[int, DPGuarantee], List[List[int]], List[int]]:
    """
    Generate a layered spine DAG.

    The graph has `num_layers` layers and `layer_width` nodes per layer.
    In each layer, one distinguished node is the spine node (chosen as the
    first node in that layer). For every layer i < num_layers - 1, the spine
    node in layer i points to every node in layer i + 1. No other edges exist.

    Returns
    -------
    nodes:
        Flat list of all node ids.
    edges:
        Directed edge list (u, v).
    local_guarantees:
        Mapping node -> DPGuarantee(epsilon, delta).
    layers:
        Layered node ids, i.e., layers[i] is the list of nodes in layer i.
    spine_nodes:
        spine_nodes[i] is the distinguished spine node in layer i.
    """
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1.")
    if layer_width < 1:
        raise ValueError("layer_width must be at least 1.")

    layers: List[List[int]] = []
    spine_nodes: List[int] = []
    nodes: List[int] = []
    edges: List[Tuple[int, int]] = []

    next_id = 0
    for _ in range(num_layers):
        layer: List[int] = []
        for _ in range(layer_width):
            layer.append(next_id)
            nodes.append(next_id)
            next_id += 1
        layers.append(layer)
        spine_nodes.append(layer[0])

    for i in range(num_layers - 1):
        spine = spine_nodes[i]
        for v in layers[i + 1]:
            edges.append((spine, v))

    local_guarantees = {
        v: DPGuarantee(epsilon=epsilon, delta=delta)
        for v in nodes
    }

    return nodes, edges, local_guarantees, layers, spine_nodes
