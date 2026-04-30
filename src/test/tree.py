from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import random
import time
from dp_accountant.polyDP import PropDynDPAccountant
from dp_accountant.layerDP import ProLAAccountant
from dp_accountant.linearDP import LineAdaptiveAccountant
from dp_accountant.exactDP import GridDynDPAccountant

@dataclass(frozen=True)
class DPGuarantee:
    epsilon: float
    delta: float


def make_balanced_tree(
    branching_factor: int,
    depth: int,
    epsilon: float = 0.1,
    delta: float = 1e-9,
) -> Tuple[List[int], List[Tuple[int, int]], Dict[int, DPGuarantee]]:
    """
    Generate a balanced rooted tree DAG.

    Root is node 0.
    Edges point from parent to child.

    Parameters
    ----------
    branching_factor:
        Number of children per non-leaf node.
    depth:
        Number of edge levels below the root.
        depth=0 gives only the root.
    epsilon, delta:
        Local DP guarantee assigned to every node.

    Returns
    -------
    nodes, edges, local_guarantees
    """
    if branching_factor < 1:
        raise ValueError("branching_factor must be at least 1.")
    if depth < 0:
        raise ValueError("depth must be nonnegative.")

    nodes: List[int] = [0]
    edges: List[Tuple[int, int]] = []

    current_level = [0]
    next_id = 1

    for _ in range(depth):
        next_level = []
        for parent in current_level:
            for _ in range(branching_factor):
                child = next_id
                next_id += 1

                nodes.append(child)
                edges.append((parent, child))
                next_level.append(child)

        current_level = next_level

    local_guarantees = {
        v: DPGuarantee(epsilon=epsilon, delta=delta)
        for v in nodes
    }

    return nodes, edges, local_guarantees