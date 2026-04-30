from __future__ import annotations

from dataclasses import dataclass, field
from math import inf
import math
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple
from dp_accountant.utils import fully_adaptive_comp, kairouz_parallel_comp

Node = Any
NodeSet = FrozenSet[Node]


@dataclass(frozen=True)
class DPGuarantee:
    epsilon: float
    delta: float


@dataclass
class TreeNode:
    kind: str  # "LEAF", "PAR", or "AD"
    nodes: NodeSet
    alpha: float = 0.0
    leaf: Optional[Node] = None
    children: List["TreeNode"] = field(default_factory=list)


def default_ad_comp(children: Sequence[DPGuarantee], alpha: float) -> DPGuarantee:
    """
    Default AD composer.
    """
    epsilons = [c.epsilon for c in children]
    deltas = [c.delta for c in children]
    epsilon, delta = fully_adaptive_comp(epsilons, deltas, alpha)
    return DPGuarantee(
        epsilon=epsilon,
        delta=delta,
    )


def default_par_comp(children: Sequence[DPGuarantee], alpha: float) -> DPGuarantee:
    """
    Default PAR composer.
    """
    epsilons = [c.epsilon for c in children]
    deltas = [c.delta for c in children]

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


class PropDynDPAccountant:
    """
    Polynomial approximate dynamic-programming DP accountant.

    Approximation:
        1. AD splits are restricted to topological layer boundaries.
        2. Slack budgets are allocated proportionally by d_hat(H)=max(|V(H)|-1,0).

    The returned guarantee is still valid because every evaluated tree is valid.
    The approximation only affects optimality, not soundness.
    """

    def __init__(
        self,
        nodes: Iterable[Node],
        edges: Iterable[Tuple[Node, Node]],
        local_guarantees: Dict[Node, DPGuarantee],
        delta_max: float,
        par_comp: Callable[[Sequence[DPGuarantee], float], DPGuarantee] = default_par_comp,
        ad_comp: Callable[[Sequence[DPGuarantee], float], DPGuarantee] = default_ad_comp,
        use_memo: bool = True,
    ) -> None:
        self.nodes: Tuple[Node, ...] = tuple(nodes)
        self.V: NodeSet = frozenset(self.nodes)
        self.edges: List[Tuple[Node, Node]] = list(edges)
        self.local_guarantees = local_guarantees
        self.delta_max = float(delta_max)

        if self.delta_max < 0:
            raise ValueError("delta_max must be nonnegative.")

        missing = [v for v in self.nodes if v not in self.local_guarantees]
        if missing:
            raise ValueError(f"Missing local guarantees for nodes: {missing}")

        self.par_comp = par_comp
        self.ad_comp = ad_comp
        self.use_memo = use_memo

        self.succ: Dict[Node, set[Node]] = {v: set() for v in self.nodes}
        self.pred: Dict[Node, set[Node]] = {v: set() for v in self.nodes}

        for u, v in self.edges:
            if u not in self.V or v not in self.V:
                raise ValueError(f"Edge ({u}, {v}) contains node not in nodes.")
            self.succ[u].add(v)
            self.pred[v].add(u)

        self._check_dag()

        self.layer: Dict[Node, int] = self._compute_layers()
        self.layers: Dict[int, List[Node]] = {}
        for v, ell in self.layer.items():
            self.layers.setdefault(ell, []).append(v)

        self.memo: Dict[Tuple[NodeSet, float], Tuple[DPGuarantee, TreeNode]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self) -> Tuple[float, DPGuarantee, TreeNode]:
        """
        Return:
            approximate epsilon,
            root DP guarantee,
            approximate decomposition tree.
        """
        phi, T = self._solve_poly(self.V, self.delta_max)

        # Fallback: fully adaptive composition over any topological order.
        top_order = self._topological_order(self.V)
        fallback_children = [self.local_guarantees[v] for v in top_order]
        phi_fall = self.ad_comp(fallback_children, self.delta_max)
        T_fall = TreeNode(
            kind="AD",
            nodes=self.V,
            alpha=self.delta_max,
            children=[TreeNode(kind="LEAF", nodes=frozenset({v}), leaf=v) for v in top_order],
        )

        if phi_fall.epsilon < phi.epsilon:
            phi, T = phi_fall, T_fall

        return phi.epsilon, phi, T

    def print_tree(self, tree: TreeNode, indent: str = "") -> None:
        """
        Pretty-print the returned decomposition tree.
        """
        if tree.kind == "LEAF":
            print(f"{indent}LEAF({tree.leaf})")
            return

        node_list = sorted(tree.nodes, key=lambda x: str(x))
        print(
            f"{indent}{tree.kind}(alpha={tree.alpha:.3e}, "
            f"|V|={len(tree.nodes)}, nodes={node_list})"
        )
        for child in tree.children:
            self.print_tree(child, indent + "  ")

    # ------------------------------------------------------------------
    # Recursive polynomial solver
    # ------------------------------------------------------------------

    def _solve_poly(self, H: NodeSet, B: float) -> Tuple[DPGuarantee, TreeNode]:
        if not H:
            raise ValueError("Empty subgraph should not be solved.")

        key = (H, round(B, 18))
        if self.use_memo and key in self.memo:
            return self.memo[key]

        if len(H) == 1:
            v = next(iter(H))
            phi = self.local_guarantees[v]
            T = TreeNode(kind="LEAF", nodes=H, leaf=v)
            self._maybe_store(key, phi, T)
            return phi, T

        # Case 1: PAR root over disconnected components.
        comps = self._indep_decomp(H)
        if len(comps) >= 2:
            phi, T = self._solve_par_components(comps, B)
            self._maybe_store(key, phi, T)
            return phi, T

        # Case 2: AD layer-boundary search.
        a = min(self.layer[v] for v in H)
        b = max(self.layer[v] for v in H)

        best_phi = DPGuarantee(inf, inf)
        best_tree: Optional[TreeNode] = None

        for s in range(a, b):
            V_plus = frozenset(v for v in H if a <= self.layer[v] <= s)
            V_minus = frozenset(v for v in H if s + 1 <= self.layer[v] <= b)

            if not V_plus or not V_minus:
                continue

            H_plus = V_plus
            H_minus = V_minus

            d_plus = self._d_hat(H_plus)
            d_minus = self._d_hat(H_minus)
            Z = 1.0 + d_plus + d_minus

            alpha = B / Z
            B_plus = B * d_plus / Z
            B_minus = B * d_minus / Z

            phi_plus, T_plus = self._solve_poly(H_plus, B_plus)
            phi_minus, T_minus = self._solve_poly(H_minus, B_minus)

            phi = self.ad_comp([phi_plus, phi_minus], alpha)
            T = TreeNode(
                kind="AD",
                nodes=H,
                alpha=alpha,
                children=[T_plus, T_minus],
            )

            if phi.epsilon < best_phi.epsilon:
                best_phi = phi
                best_tree = T

        # Fallback inside residual subgraph if no layer split exists.
        if best_tree is None:
            top_order = self._topological_order(H)
            child_phis = [self.local_guarantees[v] for v in top_order]
            best_phi = self.ad_comp(child_phis, B)
            best_tree = TreeNode(
                kind="AD",
                nodes=H,
                alpha=B,
                children=[TreeNode(kind="LEAF", nodes=frozenset({v}), leaf=v) for v in top_order],
            )

        self._maybe_store(key, best_phi, best_tree)
        return best_phi, best_tree

    def _solve_par_components(self, comps: Sequence[NodeSet], B: float) -> Tuple[DPGuarantee, TreeNode]:
        ds = [self._d_hat(C) for C in comps]
        Z = 1.0 + sum(ds)

        alpha = B / Z
        child_budgets = [B * d / Z for d in ds]

        child_phis: List[DPGuarantee] = []
        child_trees: List[TreeNode] = []

        for C, B_child in zip(comps, child_budgets):
            phi_child, T_child = self._solve_poly(C, B_child)
            child_phis.append(phi_child)
            child_trees.append(T_child)

        phi = self.par_comp(child_phis, alpha)
        T = TreeNode(kind="PAR", nodes=frozenset().union(*comps), alpha=alpha, children=child_trees)
        return phi, T

    def _maybe_store(self, key: Tuple[NodeSet, float], phi: DPGuarantee, T: TreeNode) -> None:
        if self.use_memo:
            self.memo[key] = (phi, T)

    # ------------------------------------------------------------------
    # Graph utilities
    # ------------------------------------------------------------------

    def _d_hat(self, H: NodeSet) -> int:
        return max(len(H) - 1, 0)

    def _indep_decomp(self, H: NodeSet) -> List[NodeSet]:
        """
        Connected components of the underlying undirected residual graph.
        """
        unvisited = set(H)
        comps: List[NodeSet] = []

        while unvisited:
            start = next(iter(unvisited))
            stack = [start]
            seen = {start}
            unvisited.remove(start)

            while stack:
                u = stack.pop()
                neighbors = (self.succ[u] | self.pred[u]) & H
                for v in neighbors:
                    if v not in seen:
                        seen.add(v)
                        unvisited.remove(v)
                        stack.append(v)

            comps.append(frozenset(seen))

        return comps

    def _check_dag(self) -> None:
        indeg = {v: len(self.pred[v]) for v in self.nodes}
        stack = [v for v in self.nodes if indeg[v] == 0]
        visited = 0

        while stack:
            u = stack.pop()
            visited += 1
            for v in self.succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    stack.append(v)

        if visited != len(self.nodes):
            raise ValueError("Input graph must be a DAG.")

    def _topological_order(self, H: NodeSet) -> List[Node]:
        indeg = {v: len(self.pred[v] & H) for v in H}
        stack = [v for v in H if indeg[v] == 0]
        order: List[Node] = []

        while stack:
            u = stack.pop()
            order.append(u)
            for v in self.succ[u] & H:
                indeg[v] -= 1
                if indeg[v] == 0:
                    stack.append(v)

        if len(order) != len(H):
            raise ValueError("Residual subgraph is not a DAG.")
        return order

    def _compute_layers(self) -> Dict[Node, int]:
        """
        Compute ell(v)=1+max_{u->v} ell(u), with ell(v)=1 for sources.
        """
        order = self._topological_order(self.V)
        ell: Dict[Node, int] = {}

        for v in order:
            parents = self.pred[v]
            if not parents:
                ell[v] = 1
            else:
                ell[v] = 1 + max(ell[u] for u in parents)

        return ell


# ----------------------------------------------------------------------
# Example: 100-node layered DAG
# ----------------------------------------------------------------------

if __name__ == "__main__":
    L = 100
    nodes = list(range(L))
    # edges = [("a", "b"), ("c", "d"), ("b", "e"), ("d", "e")]
    edges = [(0, i) for i in range(1,L)]

    # Pure-DP local guarantees.
    eps_per_node = 0.1
    theta = {
        i: DPGuarantee(eps_per_node, 0.0) for i in range(L)
    }

    accountant = PropDynDPAccountant(
        nodes=nodes,
        edges=edges,
        local_guarantees=theta,
        delta_max=1e-4,
        par_comp=default_par_comp,
        ad_comp=default_ad_comp,
    )

    eps, phi, tree = accountant.solve()
    print("Approx epsilon:", eps)
    print("Root guarantee:", phi)
    print("\nBest tree:")
    accountant.print_tree(tree)