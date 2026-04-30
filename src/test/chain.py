from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from dp_accountant.layerDP import ProLAAccountant
from dp_accountant.linearDP import LineAdaptiveAccountant
from dp_accountant.polyDP import PropDynDPAccountant
from dp_accountant.exactDP import GridDynDPAccountant
import time

@dataclass(frozen=True)
class DPGuarantee:
    epsilon: float
    delta: float


def make_parallel_chains(
    num_chains: int,
    chain_length: int,
    epsilon: float = 0.1,
    delta: float = 1e-9,
) -> Tuple[List[int], List[Tuple[int, int]], Dict[int, DPGuarantee]]:
    """
    Generate a DAG with one shared source and multiple parallel chains.

    Graph shape:
        source -> chain_1 (length = chain_length)
               -> chain_2 (length = chain_length)
               ...
               -> chain_num_chains (length = chain_length)
    """
    if num_chains < 1:
        raise ValueError("num_chains must be at least 1.")
    if chain_length < 1:
        raise ValueError("chain_length must be at least 1.")

    source = 0
    nodes: List[int] = [source]
    edges: List[Tuple[int, int]] = []
    next_id = 1

    for _ in range(num_chains):
        prev = source
        for _ in range(chain_length):
            curr = next_id
            next_id += 1
            nodes.append(curr)
            edges.append((prev, curr))
            prev = curr

    local_guarantees = {
        v: DPGuarantee(epsilon=epsilon, delta=delta)
        for v in nodes
    }

    return nodes, edges, local_guarantees