"""Chromatic Blitz solver v5: exact chromatic numbers for a batch of graphs.

Per connected component, cheapest decisive test first: complete and
complement-structure recognition, a greedy-clique lower bound and a
clique-seeded DSATUR greedy upper bound settle most components. Hard
components get an exact clique bound, a second upper-bound pass and
low-degree peeling, then an exact search chosen by density: DSATUR
branch and bound for dense components, colour-class (maximal
independent set) branching for sparse ones. Components are bounded
cheaply first and solved exactly only while they can still beat the
best component found so far.
"""

import os
import sys


def parse_graphs(data):
    nums = data.split()
    if not nums:
        return
    vals = list(map(int, nums))
    pos = 1
    for _ in range(vals[0]):
        n = vals[pos]
        m = vals[pos + 1]
        pos += 2
        adj = [0] * n
        nbrs = [[] for _ in range(n)]
        apps = [x.append for x in nbrs]
        end = pos + 2 * m
        for u, v in zip(vals[pos:end:2], vals[pos + 1:end:2]):
            if not (adj[u] >> v) & 1:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
                apps[u](v)
                apps[v](u)
        pos = end
        yield n, adj, nbrs


def components(n, adj, nbrs):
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
            return [(adj, nbrs)]
        verts = []
        c = comp
        while c:
            b = c & -c
            verts.append(b.bit_length() - 1)
            c ^= b
        index = {v: i for i, v in enumerate(verts)}
        local_adj = []
        local_nbrs = []
        for v in verts:
            mask = 0
            lst = []
            for u in nbrs[v]:
                if (comp >> u) & 1:
                    mask |= 1 << index[u]
                    lst.append(index[u])
            local_adj.append(mask)
            local_nbrs.append(lst)
        parts.append((local_adj, local_nbrs))
    return parts


def greedy_clique(adj, degree):
    """Best clique from two cheap bitset sweeps."""
    n = len(adj)
    order = sorted(range(n), key=lambda v: -degree[v])
    cmask = 0
    clique = []
    for v in order:
        if adj[v] & cmask == cmask:
            clique.append(v)
            cmask |= 1 << v
    best = clique
    start = order[0]
    clique = [start]
    cands = adj[start]
    while cands:
        bv, bd = -1, -1
        c = cands
        while c:
            b = c & -c
            u = b.bit_length() - 1
            d = (adj[u] & cands).bit_count()
            if d > bd:
                bd, bv = d, u
            c ^= b
        clique.append(bv)
        cands &= adj[bv]
    if len(clique) > len(best):
        best = clique
    return best


def max_clique(adj, degree, node_cap=1500):
    """Exact maximum clique (Tomita colour-bound search), node-capped.

    Returns the best clique found; exact unless the cap is hit, in
    which case the clique is still a valid lower bound.
    """
    n = len(adj)
    order = sorted(range(n), key=lambda v: -degree[v])
    remap = [0] * n
    for i, v in enumerate(order):
        remap[v] = i
    radj = [0] * n
    for i, v in enumerate(order):
        m = 0
        a = adj[v]
        while a:
            b = a & -a
            m |= 1 << remap[b.bit_length() - 1]
            a ^= b
        radj[i] = m
    best = []
    nodes = [0]

    def expand(clique, cands):
        nodes[0] += 1
        if nodes[0] > node_cap:
            return
        order_ = []
        bounds = []
        rest = cands
        colour = 0
        while rest:
            colour += 1
            avail = rest
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                order_.append(v)
                bounds.append(colour)
                rest ^= b
                avail &= ~radj[v] & ~b
        for i in range(len(order_) - 1, -1, -1):
            if len(clique) + bounds[i] <= len(best):
                return
            v = order_[i]
            clique.append(v)
            new_cands = cands & radj[v]
            if new_cands:
                expand(clique, new_cands)
            elif len(clique) > len(best):
                best[:] = clique[:]
            clique.pop()
            cands &= ~(1 << v)

    expand([], (1 << n) - 1)
    return [order[v] for v in best]


def dsatur_ub(nbrs, degree, clique):
    """DSATUR greedy colouring with the clique precoloured."""
    n = len(nbrs)
    colour = [-1] * n
    forbidden = [0] * n
    sat = [0] * n
    used = 0
    for v in clique:
        colour[v] = used
        bit = 1 << used
        for u in nbrs[v]:
            if not forbidden[u] & bit:
                forbidden[u] |= bit
                sat[u] += 1
        used += 1
    left = n - used
    while left:
        pick, pick_sat, pick_deg = -1, -1, -1
        for v in range(n):
            if colour[v] < 0:
                s = sat[v]
                if s > pick_sat or (s == pick_sat and degree[v] > pick_deg):
                    pick_sat, pick_deg, pick = s, degree[v], v
        fb = forbidden[pick]
        c = 0
        while (fb >> c) & 1:
            c += 1
        colour[pick] = c
        if c == used:
            used += 1
        bit = 1 << c
        for u in nbrs[pick]:
            if not forbidden[u] & bit:
                forbidden[u] |= bit
                sat[u] += 1
        left -= 1
    return used


def is_bipartite(adj):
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


def complement_structure(adj):
    """Exact answers from the complement graph, or None."""
    n = len(adj)
    full = (1 << n) - 1
    comp_adj = [full & ~adj[v] & ~(1 << v) for v in range(n)]
    unseen = full
    comps = []
    while unseen:
        seed = unseen & -unseen
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= comp_adj[b.bit_length() - 1]
                f ^= b
            frontier = nxt & unseen & ~comp
            comp |= frontier
        unseen &= ~comp
        comps.append(comp)
    if len(comps) > 1:
        multipartite = True
        for comp in comps:
            c = comp
            while c:
                b = c & -c
                v = b.bit_length() - 1
                if comp_adj[v] & comp != comp ^ b:
                    multipartite = False
                    break
                c ^= b
            if not multipartite:
                break
        if multipartite:
            return len(comps)
    total = 0
    for comp in comps:
        size = comp.bit_count()
        c = comp
        edge_ends = 0
        while c:
            b = c & -c
            v = b.bit_length() - 1
            d = (comp_adj[v] & comp).bit_count()
            if d > 2:
                return None
            edge_ends += d
            c ^= b
        total += 1 if size == 3 and edge_ends == 6 else (size + 1) // 2
    return total


def peel(adj, nbrs, degree, lower, clique):
    """Drop vertices of degree < lower (clique members protected)."""
    n = len(adj)
    protected = 0
    for v in clique:
        protected |= 1 << v
    alive = (1 << n) - 1
    changed = True
    while changed:
        changed = False
        rest = alive & ~protected
        while rest:
            b = rest & -rest
            v = b.bit_length() - 1
            if (adj[v] & alive).bit_count() < lower:
                alive ^= b
                changed = True
            rest ^= b
    if alive == (1 << n) - 1:
        return adj, nbrs, degree, clique
    verts = []
    c = alive
    while c:
        b = c & -c
        verts.append(b.bit_length() - 1)
        c ^= b
    index = {v: i for i, v in enumerate(verts)}
    new_adj = []
    new_nbrs = []
    for v in verts:
        mask = 0
        lst = []
        for u in nbrs[v]:
            if (alive >> u) & 1:
                mask |= 1 << index[u]
                lst.append(index[u])
        new_adj.append(mask)
        new_nbrs.append(lst)
    new_degree = [a.bit_count() for a in new_adj]
    new_clique = [index[v] for v in clique]
    return new_adj, new_nbrs, new_degree, new_clique


def dsatur_bb(adj, nbrs, degree, clique, upper):
    """Exact chromatic number by DSATUR branch and bound."""
    n = len(adj)
    colour = [-1] * n
    forbidden = [0] * n
    sat = [0] * n
    best = [upper]

    used = 0
    uncoloured = []
    seeded = [False] * n
    for v in clique:
        seeded[v] = True
    for v in clique:
        colour[v] = used
        bit = 1 << used
        for u in nbrs[v]:
            if colour[u] < 0 and not forbidden[u] & bit:
                forbidden[u] |= bit
                sat[u] += 1
        used += 1
    for v in range(n):
        if not seeded[v]:
            uncoloured.append(v)

    def search(used, left):
        if used >= best[0]:
            return
        if left == 0:
            best[0] = used
            return
        pick_i, pick_sat, pick_deg = -1, -1, -1
        for i in range(left):
            v = uncoloured[i]
            s = sat[v]
            if s == used:
                pick_i, pick_sat = i, s
                break
            if s > pick_sat or (s == pick_sat and degree[v] > pick_deg):
                pick_sat, pick_deg, pick_i = s, degree[v], i
        if pick_sat >= used and used + 1 >= best[0]:
            return
        pick = uncoloured[pick_i]
        last = left - 1
        uncoloured[pick_i], uncoloured[last] = uncoloured[last], uncoloured[pick_i]
        fb = forbidden[pick]
        nbr = nbrs[pick]
        allowed = ((1 << used) - 1) & ~fb
        while allowed:
            b = allowed & -allowed
            c = b.bit_length() - 1
            colour[pick] = c
            changed = 0
            for u in nbr:
                if colour[u] < 0 and not forbidden[u] & b:
                    forbidden[u] |= b
                    sat[u] += 1
                    changed |= 1 << u
            search(used, left - 1)
            while changed:
                bit = changed & -changed
                u = bit.bit_length() - 1
                forbidden[u] &= ~b
                sat[u] -= 1
                changed ^= bit
            colour[pick] = -1
            if used >= best[0]:
                break
            allowed ^= b
        else:
            if used + 1 < best[0]:
                bit = 1 << used
                colour[pick] = used
                changed = 0
                for u in nbr:
                    if colour[u] < 0 and not forbidden[u] & bit:
                        forbidden[u] |= bit
                        sat[u] += 1
                        changed |= 1 << u
                search(used + 1, left - 1)
                while changed:
                    b2 = changed & -changed
                    u = b2.bit_length() - 1
                    forbidden[u] &= ~bit
                    sat[u] -= 1
                    changed ^= b2
                colour[pick] = -1
        uncoloured[pick_i], uncoloured[last] = uncoloured[last], uncoloured[pick_i]

    search(used, len(uncoloured))
    return best[0]


def clique_lb_mask(adj, mask):
    verts = []
    m = mask
    while m:
        b = m & -m
        verts.append(b.bit_length() - 1)
        m ^= b
    verts.sort(key=lambda v: -(adj[v] & mask).bit_count())
    cmask, size = 0, 0
    for v in verts:
        if adj[v] & cmask == cmask:
            cmask |= 1 << v
            size += 1
    return size


def mis_bb(adj, upper):
    """Exact chromatic number by colour-class branching.

    Each branch fixes one colour class to a maximal independent set
    containing the highest-degree remaining vertex; a greedy clique
    bound on the remainder prunes.
    """
    n = len(adj)
    best = [upper]

    def maximal_sets(mask, v):
        results = []

        def expand(chosen, cands, excluded):
            if not cands and not excluded:
                results.append(chosen)
                return
            pivot, pscore = -1, -1
            e = cands | excluded
            while e:
                b = e & -e
                u = b.bit_length() - 1
                s = (adj[u] & cands).bit_count()
                if s > pscore:
                    pscore, pivot = s, u
                e ^= b
            todo = cands & ~adj[pivot] if pivot >= 0 else cands
            while todo:
                b = todo & -todo
                u = b.bit_length() - 1
                expand(chosen | b, cands & ~adj[u] & ~b, excluded & ~adj[u])
                cands &= ~b
                excluded |= b
                todo &= ~b

        expand(1 << v, mask & ~adj[v] & ~(1 << v), 0)
        return results

    def rec(mask, used):
        if used >= best[0]:
            return
        if not mask:
            best[0] = used
            return
        if used + clique_lb_mask(adj, mask) >= best[0]:
            return
        v, vd = -1, -1
        m = mask
        while m:
            b = m & -m
            u = b.bit_length() - 1
            d = (adj[u] & mask).bit_count()
            if d > vd:
                vd, v = d, u
            m ^= b
        for iset in maximal_sets(mask, v):
            rec(mask & ~iset, used + 1)
            if used + 1 >= best[0]:
                return

    rec((1 << n) - 1, 0)
    return best[0]


def has_triangle(adj):
    n = len(adj)
    for v in range(n):
        higher = adj[v] & ~((1 << (v + 1)) - 1)
        h = higher
        while h:
            b = h & -h
            if adj[b.bit_length() - 1] & higher:
                return True
            h ^= b
    return False


def component_exact(adj, nbrs, degree, lower, upper, clique):
    if upper == 3:
        return 2 if is_bipartite(adj) else 3
    if upper - lower >= 2:
        n0 = len(adj)
        if sum(degree) >= 0.3 * n0 * (n0 - 1):
            exact_clique = max_clique(adj, degree)
            if len(exact_clique) > lower:
                lower = len(exact_clique)
                clique = exact_clique
                if lower == upper:
                    return upper
        other = dsatur_ub(nbrs, degree, ())
        if other < upper:
            upper = other
            if lower == upper:
                return upper
    adj, nbrs, degree, clique = peel(adj, nbrs, degree, lower, clique)
    n = len(adj)
    density = sum(degree) / (n * (n - 1)) if n > 1 else 1.0
    # Colour-class branching wins on sparse graphs with triangles;
    # triangle-free graphs have too many maximal independent sets.
    if density < 0.35 and has_triangle(adj):
        return mis_bb(adj, upper)
    return dsatur_bb(adj, nbrs, degree, clique, upper)


def solve_graph(n, adj, nbrs, cache):
    key = (n, tuple(adj))
    hit = cache.get(key)
    if hit is not None:
        return hit
    parts = []
    for local_adj, local_nbrs in components(n, adj, nbrs):
        ln = len(local_adj)
        if ln == 1:
            parts.append((1, 1, None, local_adj, local_nbrs, None))
            continue
        degree = [a.bit_count() for a in local_adj]
        if min(degree) == ln - 1:
            parts.append((ln, ln, None, local_adj, local_nbrs, degree))
            continue
        clique = greedy_clique(local_adj, degree)
        lower = len(clique)
        upper = dsatur_ub(local_nbrs, degree, clique)
        if upper > lower:
            structured = complement_structure(local_adj)
            if structured is not None:
                lower = upper = structured
        parts.append((lower, upper, clique, local_adj, local_nbrs, degree))
    parts.sort(key=lambda p: -p[1])
    answer = 1
    for lower, upper, clique, local_adj, local_nbrs, degree in parts:
        if upper <= answer:
            continue
        if lower == upper:
            answer = upper
        else:
            exact = component_exact(local_adj, local_nbrs, degree,
                                    lower, upper, clique)
            if exact > answer:
                answer = exact
    cache[key] = answer
    return answer


def solve(data):
    cache = {}
    out = []
    for n, adj, nbrs in parse_graphs(data):
        out.append(str(solve_graph(n, adj, nbrs, cache)))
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
