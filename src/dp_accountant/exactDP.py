from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from math import inf
import math
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple
from dp_accountant.utils import fully_adaptive_comp, kairouz_parallel_comp

Node = Any
NodeSet = FrozenSet[Node]


@dataclass(frozen=True)
class DPGuarantee:
    """A scalar (epsilon, delta) DP guarantee."""
    epsilon: float
    delta: float


@dataclass
class TreeNode:
    """
    Decomposition tree node.

    kind:
        "LEAF", "PAR", or "AD".
    nodes:
        The induced subgraph node set represented by this tree node.
    alpha:
        Local composition slack used at this internal node.
        For leaves, alpha = 0.
    children:
        List of triples (child_nodes, child_budget_index, child_tree).
        The child budget index points to the grid index used for that child.
    """
    kind: str
    nodes: NodeSet
    alpha: float = 0.0
    leaf: Optional[Node] = None
    children: List[Tuple[NodeSet, int, "TreeNode"]] = field(default_factory=list)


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


class GridDynDPAccountant:
    """
    Grid-search implementation of the decomposition-tree DP accountant.

    Parameters
    ----------
    nodes:
        Iterable of graph nodes.
    edges:
        Iterable of directed edges (u, v), representing u -> v.
    local_guarantees:
        Dict mapping each node v to DPGuarantee(epsilon_v, delta_v).
    delta_grid:
        Increasing grid [Delta_0, ..., Delta_M], with Delta_0 = 0 and Delta_M = delta_max.
    par_comp:
        Callable implementing ParComp_alpha(children).
    ad_comp:
        Callable implementing AdComp_alpha(children).

    Notes
    -----
    This is exact over the chosen delta grid and over all order ideals.
    It is exponential in the worst case because order ideals can be exponential.
    """

    def __init__(
        self,
        nodes: Iterable[Node],
        edges: Iterable[Tuple[Node, Node]],
        local_guarantees: Dict[Node, DPGuarantee],
        delta_grid: Sequence[float],
        par_comp: Callable[[Sequence[DPGuarantee], float], DPGuarantee] = default_par_comp,
        ad_comp: Callable[[Sequence[DPGuarantee], float], DPGuarantee] = default_ad_comp,
    ) -> None:
        self.nodes: Tuple[Node, ...] = tuple(nodes)
        self.V: NodeSet = frozenset(self.nodes)
        self.edges: List[Tuple[Node, Node]] = list(edges)

        self.local_guarantees = local_guarantees
        self.delta_grid = list(delta_grid)
        self.M = len(self.delta_grid) - 1

        if self.M < 0:
            raise ValueError("delta_grid must be nonempty.")
        if any(self.delta_grid[i] > self.delta_grid[i + 1] for i in range(self.M)):
            raise ValueError("delta_grid must be nondecreasing.")
        if self.delta_grid[0] != 0:
            raise ValueError("delta_grid[0] must be 0.")

        missing = [v for v in self.nodes if v not in self.local_guarantees]
        if missing:
            raise ValueError(f"Missing local guarantees for nodes: {missing}")

        self.par_comp = par_comp
        self.ad_comp = ad_comp

        self.succ: Dict[Node, set[Node]] = {v: set() for v in self.nodes}
        self.pred: Dict[Node, set[Node]] = {v: set() for v in self.nodes}
        for u, v in self.edges:
            if u not in self.V or v not in self.V:
                raise ValueError(f"Edge ({u}, {v}) contains node not in nodes.")
            self.succ[u].add(v)
            self.pred[v].add(u)

        self._check_dag()

        # Memo tables indexed by (frozenset(nodes), grid_index).
        self.val: Dict[Tuple[NodeSet, int], float] = {}
        self.eval: Dict[Tuple[NodeSet, int], DPGuarantee] = {}
        self.tree: Dict[Tuple[NodeSet, int], Optional[TreeNode]] = {}
        self.seen: set[Tuple[NodeSet, int]] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self) -> Tuple[float, DPGuarantee, Optional[TreeNode]]:
        """Return (F(G, M), Phi(G, M), Tree(G, M))."""
        return self._solve_state(self.V, self.M)

    # ------------------------------------------------------------------
    # Core DP
    # ------------------------------------------------------------------

    def _solve_state(self, H: NodeSet, m: int) -> Tuple[float, DPGuarantee, Optional[TreeNode]]:
        key = (H, m)
        if key in self.seen:
            return self.val[key], self.eval[key], self.tree[key]

        if not H:
            raise ValueError("Empty residual subgraph should not be solved as a state.")

        if len(H) == 1:
            v = next(iter(H))
            local = self.local_guarantees[v]
            if local.delta <= self.delta_grid[m]:
                value = local.epsilon
                phi = local
                T = TreeNode(kind="LEAF", nodes=H, leaf=v)
            else:
                value = inf
                phi = DPGuarantee(inf, inf)
                T = None

            self._store(key, value, phi, T)
            return value, phi, T

        best_val = inf
        best_eval = DPGuarantee(inf, inf)
        best_tree: Optional[TreeNode] = None

        # Case 1: PAR root over disconnected components.
        comps = self._indep_decomp(H)
        if len(comps) >= 2:
            L, a = self._grid_optimize_par_budget(comps, m)
            if L is not None:
                phi, T = self._grid_compose_flat("PAR", a, L)
                if phi.epsilon < best_val:
                    best_val, best_eval, best_tree = phi.epsilon, phi, T

        # Case 2: AD root by ideal peeling.
        for I in self._order_ideals(H):
            H_plus = frozenset(I)
            H_minus = frozenset(H.difference(I))
            # I is nonempty and proper, so both are nonempty.
            L, a = self._grid_optimize_ad_budget(H_plus, H_minus, m)
            if L is None:
                continue

            phi, T = self._grid_compose_flat("AD", a, L)
            if phi.epsilon < best_val:
                best_val, best_eval, best_tree = phi.epsilon, phi, T

        self._store(key, best_val, best_eval, best_tree)
        return best_val, best_eval, best_tree

    def _store(
        self,
        key: Tuple[NodeSet, int],
        value: float,
        phi: DPGuarantee,
        T: Optional[TreeNode],
    ) -> None:
        self.val[key] = value
        self.eval[key] = phi
        self.tree[key] = T
        self.seen.add(key)

    # ------------------------------------------------------------------
    # Budget optimization over the grid
    # ------------------------------------------------------------------

    def _grid_optimize_par_budget(
        self,
        components: Sequence[NodeSet],
        m: int,
    ) -> Tuple[Optional[List[Tuple[NodeSet, int, TreeNode]]], int]:
        r = len(components)
        best_val = inf
        best_list: Optional[List[Tuple[NodeSet, int, TreeNode]]] = None
        best_a = 0

        # Enumerate (a, m_1, ..., m_r).
        for alloc in product(range(self.M + 1), repeat=r + 1):
            a = alloc[0]
            child_ms = alloc[1:]
            if not self._grid_budget_feasible((a, *child_ms), m):
                continue

            child_entries: List[Tuple[NodeSet, int, TreeNode]] = []
            feasible = True
            for H_t, m_t in zip(components, child_ms):
                _, phi_t, T_t = self._solve_state(H_t, m_t)
                if T_t is None or phi_t.epsilon == inf:
                    feasible = False
                    break
                child_entries.append((H_t, m_t, T_t))

            if not feasible:
                continue

            phi, _ = self._grid_compose_flat("PAR", a, child_entries)
            if phi.epsilon < best_val:
                best_val = phi.epsilon
                best_list = child_entries
                best_a = a

        return best_list, best_a

    def _grid_optimize_ad_budget(
        self,
        H_plus: NodeSet,
        H_minus: NodeSet,
        m: int,
    ) -> Tuple[Optional[List[Tuple[NodeSet, int, TreeNode]]], int]:
        best_val = inf
        best_list: Optional[List[Tuple[NodeSet, int, TreeNode]]] = None
        best_a = 0

        # Enumerate (a, m_plus, m_minus).
        for a, m_plus, m_minus in product(range(self.M + 1), repeat=3):
            if not self._grid_budget_feasible((a, m_plus, m_minus), m):
                continue

            _, phi_plus, T_plus = self._solve_state(H_plus, m_plus)
            if T_plus is None or phi_plus.epsilon == inf:
                continue

            _, phi_minus, T_minus = self._solve_state(H_minus, m_minus)
            if T_minus is None or phi_minus.epsilon == inf:
                continue

            child_entries = [(H_plus, m_plus, T_plus), (H_minus, m_minus, T_minus)]
            phi, _ = self._grid_compose_flat("AD", a, child_entries)

            if phi.epsilon < best_val:
                best_val = phi.epsilon
                best_list = child_entries
                best_a = a

        return best_list, best_a

    def _grid_budget_feasible(self, indices: Sequence[int], parent_m: int) -> bool:
        total = sum(self.delta_grid[i] for i in indices)
        return total <= self.delta_grid[parent_m] + 1e-15

    # ------------------------------------------------------------------
    # Composition and flattening
    # ------------------------------------------------------------------

    def _grid_compose_flat(
        self,
        kind: str,
        alpha_index: int,
        child_entries: Sequence[Tuple[NodeSet, int, TreeNode]],
    ) -> Tuple[DPGuarantee, TreeNode]:
        """
        Compose child entries while flattening same-type child roots.

        If a child tree has the same kind as the parent, remove that
        intermediate child root and lift its children to the current level.
        The child root's local slack is added to the current local slack.
        """
        if kind not in {"PAR", "AD"}:
            raise ValueError("kind must be 'PAR' or 'AD'.")

        local_alpha = self.delta_grid[alpha_index]
        flat_entries: List[Tuple[NodeSet, int, TreeNode]] = []

        for H_child, m_child, T_child in child_entries:
            if T_child.kind == kind:
                # Same-type flattening.
                local_alpha += T_child.alpha
                flat_entries.extend(T_child.children)
            else:
                flat_entries.append((H_child, m_child, T_child))

        child_phis: List[DPGuarantee] = []
        for H_child, m_child, _ in flat_entries:
            key = (H_child, m_child)
            if key not in self.eval:
                # This should not happen if child states were solved before composition.
                self._solve_state(H_child, m_child)
            child_phis.append(self.eval[key])

        if kind == "PAR":
            phi = self.par_comp(child_phis, local_alpha)
        else:
            phi = self.ad_comp(child_phis, local_alpha)

        H_all = frozenset().union(*(entry[0] for entry in flat_entries)) if flat_entries else frozenset()
        T = TreeNode(kind=kind, nodes=H_all, alpha=local_alpha, children=list(flat_entries))
        return phi, T

    # ------------------------------------------------------------------
    # Graph routines
    # ------------------------------------------------------------------

    def _indep_decomp(self, H: NodeSet) -> List[NodeSet]:
        """
        Return connected components of the underlying undirected graph H^und.

        If the graph is connected, returns a single component [H].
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

    def _order_ideals(self, H: NodeSet) -> List[NodeSet]:
        """
        Enumerate all nonempty proper order ideals of the residual DAG H.

        This implementation is exact but exponential. It checks downward closure
        using immediate predecessors; for a DAG, closure under immediate
        predecessors implies closure under all ancestors.
        """
        H_list = list(H)
        n = len(H_list)
        ideals: List[NodeSet] = []

        # Map local index to node for bitmask enumeration.
        for mask in range(1, (1 << n) - 1):
            I = frozenset(H_list[i] for i in range(n) if (mask >> i) & 1)
            if self._is_order_ideal(I, H):
                ideals.append(I)

        return ideals

    def _is_order_ideal(self, I: NodeSet, H: NodeSet) -> bool:
        """Check if I is downward-closed inside H."""
        for v in I:
            # Every immediate predecessor of v inside H must also be in I.
            if not ((self.pred[v] & H) <= I):
                return False
        return True

    def _check_dag(self) -> None:
        """Raise ValueError if the input graph contains a directed cycle."""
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

def format_nodes(nodes) -> str:
    """Pretty-format a frozenset of graph nodes."""
    return "{" + ", ".join(map(str, sorted(nodes))) + "}"


def print_tree(
    tree: Optional[TreeNode],
    eval_table: Optional[Dict[Tuple[NodeSet, int], DPGuarantee]] = None,
    indent: str = "",
    is_last: bool = True,
) -> None:
    """
    Recursively print the decomposition tree.

    Parameters
    ----------
    tree:
        The TreeNode returned by accountant.solve().
    eval_table:
        Optional accountant.eval table, used to print child DP guarantees.
    indent:
        Internal indentation prefix.
    is_last:
        Whether this node is the last child of its parent.
    """
    if tree is None:
        print(indent + "None")
        return

    branch = "└── " if is_last else "├── "

    if tree.kind == "LEAF":
        print(
            indent
            + branch
            + f"LEAF({tree.leaf}) nodes={format_nodes(tree.nodes)}"
        )
        return

    print(
        indent
        + branch
        + f"{tree.kind} nodes={format_nodes(tree.nodes)}, alpha={tree.alpha:.3e}"
    )

    child_indent = indent + ("    " if is_last else "│   ")

    for idx, (child_nodes, child_m, child_tree) in enumerate(tree.children):
        last_child = idx == len(tree.children) - 1

        if eval_table is not None:
            phi = eval_table.get((child_nodes, child_m))
            if phi is not None:
                print(
                    child_indent
                    + ("└── " if last_child else "├── ")
                    + f"[budget_index={child_m}, nodes={format_nodes(child_nodes)}, "
                      f"eval=(eps={phi.epsilon:.6g}, delta={phi.delta:.3e})]"
                )
                next_indent = child_indent + ("    " if last_child else "│   ")
                print_tree(child_tree, eval_table, next_indent, True)
            else:
                print_tree(child_tree, eval_table, child_indent, last_child)
        else:
            print(
                child_indent
                + ("└── " if last_child else "├── ")
                + f"[budget_index={child_m}, nodes={format_nodes(child_nodes)}]"
            )
            next_indent = child_indent + ("    " if last_child else "│   ")
            print_tree(child_tree, eval_table, next_indent, True)
# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Example DAG:
    # a -> b
    # c -> d
    # b -> e
    # d -> e
    # nodes = ["a", "b", "c", "d", "e"]
    L = 6
    nodes = list(range(L))
    # edges = [("a", "b"), ("c", "d"), ("b", "e"), ("d", "e")]
    edges = [(0, i) for i in range(1,L)]

    # Pure-DP local guarantees.
    eps_per_node = 0.00001
    theta = {
        i: DPGuarantee(eps_per_node, 0.0) for i in range(L)
    }

    # Grid for additional slack.
    # delta_grid = [0.0, 1e-8, 2e-8, 5e-8, 1e-7]
    delta_grid = [0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]

    accountant = GridDynDPAccountant(
        nodes=nodes,
        edges=edges,
        local_guarantees=theta,
        delta_grid=delta_grid,
        par_comp=default_par_comp,
        ad_comp=default_ad_comp,
    )

    value, root_eval, tree = accountant.solve()
    print("Optimal grid epsilon:", value)
    print("Root evaluation:", root_eval)
    print("Root tree kind:", tree.kind if tree else None)
    print_tree(tree, accountant.eval)