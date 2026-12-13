"""Chromatic Blitz solver: exact chromatic numbers for a batch of graphs.

Reads the single case file in /input (falling back to stdin for local
runs) and writes one chromatic number per graph to /output/<id>.out.

Method, per connected component:
  * bipartite components answer 2 at once,
  * a greedy-colouring maximum-clique search gives a lower bound,
  * DSATUR greedy colourings give an upper bound,
  * when the bounds differ, a DSATUR branch-and-bound seeded with the
    maximum clique proves the exact optimum.
Components whose upper bound cannot beat the best component so far are
not solved exactly, since only the maximum over components is needed.
Hot loops keep everything in locals and use bit tricks instead of
dictionaries, since CPU time net of the interpreter start is scored.
"""

import os
import sys


def parse_graphs(data):
    """Yield (n, adjacency bitmask list) for each graph in the batch."""
    nums = data.split()
    if not nums:
        return
    vals = list(map(int, nums))
    pos = 1
    total = len(vals)
    for _ in range(vals[0]):
        if pos + 1 >= total:
            return
        n = vals[pos]
        m = vals[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = vals[pos]
            v = vals[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        yield n, adj


def components(n, adj):
    """Split into connected components as local adjacency lists."""
    full = (1 << n) - 1
    unseen = full
    parts = []
    while unseen:
        seed = unseen & -unseen
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nxt & unseen & ~comp
            comp |= frontier
        unseen &= ~comp
        if comp == full:
            return [adj]
        verts = []
        c = comp
        while c:
            b = c & -c
            verts.append(b.bit_length() - 1)
            c ^= b
        index = {v: i for i, v in enumerate(verts)}
        local = []
        for v in verts:
            mask = 0
            nb = adj[v] & comp
            while nb:
                b = nb & -nb
                mask |= 1 << index[b.bit_length() - 1]
                nb ^= b
            local.append(mask)
        parts.append(local)
    return parts


def max_clique(adj):
    """Exact maximum clique, Tomita-style with greedy colour bounds."""
    n = len(adj)
    best = []

    def expand(clique, cands):
        # Greedy colouring of the candidates: order[i] got colour
        # bounds[i], so no clique inside order[:i+1] beats bounds[i].
        order = []
        bounds = []
        rest = cands
        colour = 0
        while rest:
            colour += 1
            avail = rest
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                order.append(v)
                bounds.append(colour)
                rest ^= b
                avail &= ~adj[v] & ~b
        for i in range(len(order) - 1, -1, -1):
            if len(clique) + bounds[i] <= len(best):
                return
            v = order[i]
            clique.append(v)
            new_cands = cands & adj[v]
            if new_cands:
                expand(clique, new_cands)
            elif len(clique) > len(best):
                best[:] = clique[:]
            clique.pop()
            cands &= ~(1 << v)

    expand([], (1 << n) - 1)
    return best


def dsatur_greedy(adj, clique=()):
    """DSATUR greedy colouring, optionally with a precoloured clique.

    Vertices are picked by saturation, then degree.  Returns the
    number of colours used.
    """
    n = len(adj)
    colour = [-1] * n
    forbidden = [0] * n
    sat = [0] * n
    degree = [a.bit_count() for a in adj]
    used = 0
    for v in clique:
        colour[v] = used
        bit = 1 << used
        nb = adj[v]
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            if not forbidden[u] & bit:
                forbidden[u] |= bit
                sat[u] += 1
            nb ^= b
        used += 1
    left = n - used
    while left:
        pick = -1
        pick_sat = -1
        pick_deg = -1
        for v in range(n):
            if colour[v] < 0:
                s = sat[v]
                if s > pick_sat or (s == pick_sat and degree[v] > pick_deg):
                    pick_sat = s
                    pick_deg = degree[v]
                    pick = v
        fb = forbidden[pick]
        c = 0
        while (fb >> c) & 1:
            c += 1
        colour[pick] = c
        if c == used:
            used += 1
        bit = 1 << c
        nb = adj[pick]
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            if not forbidden[u] & bit:
                forbidden[u] |= bit
                sat[u] += 1
            nb ^= b
        left -= 1
    return used


def is_bipartite(adj):
    """Two-colouring test by bitset breadth-first search."""
    n = len(adj)
    side = [0, 0]
    seen = 0
    for start in range(n):
        if (seen >> start) & 1:
            continue
        side[0] |= 1 << start
        seen |= 1 << start
        frontier = 1 << start
        parity = 0
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            if nxt & side[parity]:
                return False
            nxt &= ~seen
            side[parity ^ 1] |= nxt
            seen |= nxt
            frontier = nxt
            parity ^= 1
    return True


def dsatur_branch_and_bound(adj, clique, upper):
    """Exact chromatic number: DSATUR search seeded with a max clique.

    The clique vertices take colours 0..w-1 up front, which removes
    colour symmetry.  Each step branches on the uncoloured vertex
    touching the most distinct colours (ties: degree into the
    uncoloured set); a new colour opens only while it can still
    beat the incumbent.
    """
    n = len(adj)
    colour = [-1] * n
    forbidden = [0] * n
    sat = [0] * n
    best = upper

    def assign(v, c):
        colour[v] = c
        bit = 1 << c
        changed = 0
        nb = adj[v]
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            if not forbidden[u] & bit:
                forbidden[u] |= bit
                sat[u] += 1
                changed |= b
            nb ^= b
        return changed

    def unassign(v, c, changed):
        colour[v] = -1
        clear = ~(1 << c)
        while changed:
            b = changed & -changed
            u = b.bit_length() - 1
            forbidden[u] &= clear
            sat[u] -= 1
            changed ^= b

    used = 0
    seeded = 0
    for v in clique:
        assign(v, used)
        seeded |= 1 << v
        used += 1
    start_uncoloured = ((1 << n) - 1) & ~seeded

    def search(used, uncoloured):
        nonlocal best
        if used >= best:
            return
        if not uncoloured:
            best = used
            return
        pick = -1
        pick_sat = -1
        pick_deg = -1
        rest = uncoloured
        while rest:
            b = rest & -rest
            v = b.bit_length() - 1
            s = sat[v]
            if s > pick_sat:
                pick_sat = s
                pick_deg = (adj[v] & uncoloured).bit_count()
                pick = v
            elif s == pick_sat:
                deg = (adj[v] & uncoloured).bit_count()
                if deg > pick_deg:
                    pick_deg = deg
                    pick = v
            rest ^= b
        rest = uncoloured & ~(1 << pick)
        fb = forbidden[pick]
        for c in range(used):
            if not (fb >> c) & 1:
                changed = assign(pick, c)
                search(used, rest)
                unassign(pick, c, changed)
                if used >= best:
                    return
        if used + 1 < best:
            changed = assign(pick, used)
            search(used + 1, rest)
            unassign(pick, used, changed)

    search(used, start_uncoloured)
    return best


def component_bounds(adj):
    """(lower, upper, clique) for one connected component."""
    n = len(adj)
    if n == 1:
        return 1, 1, [0]
    if is_bipartite(adj):
        return 2, 2, None
    clique = max_clique(adj)
    lower = len(clique)
    upper = dsatur_greedy(adj, clique)
    if upper > lower:
        other = dsatur_greedy(adj)
        if other < upper:
            upper = other
    return lower, upper, clique


def solve_graph(n, adj, cache):
    key = (n, tuple(adj))
    hit = cache.get(key)
    if hit is not None:
        return hit
    parts = []
    for local in components(n, adj):
        lower, upper, clique = component_bounds(local)
        parts.append((lower, upper, clique, local))
    parts.sort(key=lambda p: -p[0])
    answer = 1
    for lower, upper, clique, local in parts:
        if upper <= answer:
            continue
        if lower == upper:
            answer = upper
        else:
            exact = dsatur_branch_and_bound(local, clique, upper)
            if exact > answer:
                answer = exact
    cache[key] = answer
    return answer


def solve(data):
    cache = {}
    out = []
    for n, adj in parse_graphs(data):
        out.append(str(solve_graph(n, adj, cache)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = sorted(os.listdir(in_dir))
        if names:
            name = names[0]
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            os.makedirs("/output", exist_ok=True)
            out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
            with open(os.path.join("/output", out_name), "w") as fh:
                fh.write(solve(data))
            return
    sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
