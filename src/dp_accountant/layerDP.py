from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, sqrt
from typing import Any, Dict, FrozenSet, Iterable, List, Sequence, Set, Tuple
from dp_accountant.utils import fully_adaptive_comp, kairouz_parallel_comp
import math

Node = Any


@dataclass(frozen=True)
class DPGuarantee:
    epsilon: float
    delta: float


class ProLAAccountant:
    """
    ProLA layered accountant.

    Input:
        - provenance graph G=(V,E)
        - local DP guarantee (epsilon_v, delta_v) for each mechanism/node v
        - total extra slack budget theta

    Accounting:
        1. Stratify G into topological layers P_1,...,P_L.
        2. Set alpha = theta / (L+1).
        3. In each layer, use parallel composition with extra slack alpha.
        4. Across layers, use adaptive composition with delta_prime = alpha.

    Total extra slack usage:
        L * alpha for L intra-layer parallel compositions
        + alpha for inter-layer adaptive composition
        = theta.
    """

    def __init__(
        self,
        nodes: Iterable[Node],
        edges: Iterable[Tuple[Node, Node]],
        local_guarantees: Dict[Node, DPGuarantee],
        theta: float,
    ) -> None:
        self.nodes: Tuple[Node, ...] = tuple(nodes)
        self.V: FrozenSet[Node] = frozenset(self.nodes)
        self.edges: List[Tuple[Node, Node]] = list(edges)
        self.local_guarantees = local_guarantees
        self.theta = float(theta)

        if self.theta < 0:
            raise ValueError("theta must be nonnegative.")

        missing = [v for v in self.nodes if v not in self.local_guarantees]
        if missing:
            raise ValueError(f"Missing local guarantee for nodes: {missing}")

        self.succ: Dict[Node, Set[Node]] = {v: set() for v in self.nodes}
        self.pred: Dict[Node, Set[Node]] = {v: set() for v in self.nodes}

        for u, v in self.edges:
            if u not in self.V or v not in self.V:
                raise ValueError(f"Edge ({u}, {v}) contains node outside graph.")
            self.succ[u].add(v)
            self.pred[v].add(u)

        self._check_dag()

    # ------------------------------------------------------------------
    # Accountants
    # ------------------------------------------------------------------

    def parallel_accountant(
        self,
        guarantees: Sequence[DPGuarantee],
        alpha: float,
    ) -> DPGuarantee:
        """
        Intra-layer parallel accountant with local slack alpha.
        """
        epsilons = [g.epsilon for g in guarantees]
        deltas = [g.delta for g in guarantees]

        log_prod = 0.0
        for d in deltas:
            # log(1 - d) is safe since d < 1
            log_prod += math.log1p(-d)
        prod = math.exp(log_prod)
        tilde_delta = alpha/prod if prod > 0 else 1.0

        epsilon, delta = kairouz_parallel_comp(epsilons, deltas, tilde_delta)
        return DPGuarantee(
            epsilon=epsilon,
            delta=delta,
        )

    def adaptive_accountant_advanced(
        self,
        guarantees: Sequence[DPGuarantee],
        delta_prime: float,
    ) -> DPGuarantee:
        """
        Inter-layer adaptive accountant.

        Advanced-composition-style heterogeneous bound:
            epsilon =
                sum_i epsilon_i (exp(epsilon_i)-1)
                + sqrt(2 log(1/delta_prime) sum_i epsilon_i^2)

            delta =
                delta_prime + sum_i delta_i

        If delta_prime <= 0, falls back to basic adaptive composition.
        """
        epsilons = [g.epsilon for g in guarantees]
        deltas = [g.delta for g in guarantees]
        epsilon, delta = fully_adaptive_comp(epsilons, deltas, delta_prime)
        return DPGuarantee(
            epsilon=epsilon,
            delta=delta,
        )

    # ------------------------------------------------------------------
    # Main accounting procedure
    # ------------------------------------------------------------------

    def compose(self) -> DPGuarantee:
        """
        Compute the final ProLA privacy guarantee.
        """
        layers = self.stratify_graph()
        L = len(layers)

        if L == 0:
            return DPGuarantee(0.0, 0.0)

        alpha = self.theta / (L + 1)

        layer_budgets: List[DPGuarantee] = []

        for layer in layers:
            guarantees = [self.local_guarantees[v] for v in layer]
            layer_budget = self.parallel_accountant(guarantees, alpha=alpha)
            layer_budgets.append(layer_budget)

        final_budget = self.adaptive_accountant_advanced(
            layer_budgets,
            delta_prime=alpha,
        )

        return final_budget

    def layer_budget_details(self) -> List[Tuple[int, List[Node], float, DPGuarantee]]:
        """
        Return details:
            [(layer_index, nodes_in_layer, alpha, layer_budget), ...]
        """
        layers = self.stratify_graph()
        L = len(layers)

        if L == 0:
            return []

        alpha = self.theta / (L + 1)

        details: List[Tuple[int, List[Node], float, DPGuarantee]] = []

        for idx, layer in enumerate(layers, start=1):
            guarantees = [self.local_guarantees[v] for v in layer]
            layer_budget = self.parallel_accountant(guarantees, alpha=alpha)
            details.append((idx, layer, alpha, layer_budget))

        return details

    def slack_allocation(self) -> Tuple[int, float]:
        """
        Return:
            L, alpha
        where alpha = theta / (L+1).
        """
        L = len(self.stratify_graph())
        if L == 0:
            return 0, 0.0
        return L, self.theta / (L + 1)

    # ------------------------------------------------------------------
    # Graph utilities
    # ------------------------------------------------------------------

    def stratify_graph(self) -> List[List[Node]]:
        """
        Compute topological layers P_1,...,P_L using:
            ell(v) = 1 + max_{u -> v} ell(u),
        with ell(v)=1 for source nodes.
        """
        topo = self.topological_order()
        ell: Dict[Node, int] = {}

        for v in topo:
            if not self.pred[v]:
                ell[v] = 1
            else:
                ell[v] = 1 + max(ell[u] for u in self.pred[v])

        L = max(ell.values()) if ell else 0
        layers: List[List[Node]] = [[] for _ in range(L)]

        for v in topo:
            layers[ell[v] - 1].append(v)

        return layers

    def topological_order(self) -> List[Node]:
        """
        Kahn-style topological ordering.
        """
        indeg = {v: len(self.pred[v]) for v in self.nodes}
        queue = [v for v in self.nodes if indeg[v] == 0]
        order: List[Node] = []

        while queue:
            u = queue.pop(0)
            order.append(u)

            for v in self.succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)

        if len(order) != len(self.nodes):
            raise ValueError("Input graph must be a DAG.")

        return order

    def _check_dag(self) -> None:
        _ = self.topological_order()


# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Example provenance graph:
    #
    # a -> c -> e
    # b -> d -> e
    # e -> f
    #
    L = 6
    nodes = list(range(L))
    edges = [(0, i) for i in range(1,L)]

    esp_per_m = 0.000001
    local_guarantees = {
        i: DPGuarantee(esp_per_m, 0.0) for i in range(L)
    }

    theta = 1e-4

    accountant = ProLAAccountant(
        nodes=nodes,
        edges=edges,
        local_guarantees=local_guarantees,
        theta=theta,
    )

    L, alpha = accountant.slack_allocation()
    print(f"Number of layers L = {L}")
    print(f"alpha = theta / (L+1) = {alpha:.3e}")

    print("\nLayer budgets:")
    for idx, layer, alpha_l, budget in accountant.layer_budget_details():
        print(f"P_{idx}: nodes={layer}, alpha={alpha_l:.3e}, budget={budget}")

    final_budget = accountant.compose()
    print("\nFinal ProLA budget:")
    print(final_budget)