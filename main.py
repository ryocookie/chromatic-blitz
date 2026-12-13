"""Chromatic Blitz solver v10: exact chromatic numbers for a batch of graphs.

Per connected component, cheapest decisive test first: complete and
complement-structure recognition, a greedy-clique lower bound and a
bit-plane DSATUR greedy upper bound settle most components. Hard
components get a second upper-bound pass, a clique-seeded exact clique
bound and low-degree peeling, then an exact descending decision search:
bit-plane saturation counters with batch-forced propagation test
k-colourability for k = upper-1, upper-2, ... until one fails.
Components are bounded cheaply first and solved exactly only while
they can still beat the best component found so far. Adjacency is kept
as bitmasks throughout; no neighbour lists are built.
"""

import os
import sys

BITS = [1 << i for i in range(64)]
BL = int.bit_length


def parse_graphs(data):
    nums = data.split()
    if not nums:
        return
    vals = list(map(int, nums))
    pos = 1
    B = BITS
    for _ in range(vals[0]):
        n = vals[pos]
        m = vals[pos + 1]
        pos += 2
        adj = [0] * n
        it = iter(vals[pos:pos + 2 * m])
        for u in it:
            v = next(it)
            adj[u] |= B[v]
            adj[v] |= B[u]
        pos += 2 * m
        yield n, adj


def components(n, adj):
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
                nxt |= adj[BL(b) - 1]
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
            verts.append(BL(b) - 1)
            c ^= b
        index = [-1] * n
        for i, v in enumerate(verts):
            index[v] = i
        local_adj = []
        for v in verts:
            mask = 0
            a = adj[v] & comp
            while a:
                b = a & -a
                mask |= 1 << index[BL(b) - 1]
                a ^= b
            local_adj.append(mask)
        parts.append(local_adj)
    return parts


def greedy_clique(adj, degree):
    """Best clique from two cheap bitset sweeps."""
    n = len(adj)
    order = sorted(range(n), key=degree.__getitem__, reverse=True)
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
            u = BL(b) - 1
            d = (adj[u] & cands).bit_count()
            if d > bd:
                bd, bv = d, u
            c ^= b
        clique.append(bv)
        cands &= adj[bv]
    if len(clique) > len(best):
        best = clique
    return best


def max_clique(adj, degree, seed_clique, node_cap=1500):
    """Exact maximum clique (Tomita colour-bound search), node-capped.

    Seeded with the greedy clique so the bound prunes from the start.
    Returns the best clique found; exact unless the cap is hit, in
    which case the clique is still a valid lower bound.
    """
    n = len(adj)
    order = sorted(range(n), key=degree.__getitem__, reverse=True)
    remap = [0] * n
    for i, v in enumerate(order):
        remap[v] = i
    radj = [0] * n
    for i, v in enumerate(order):
        m = 0
        a = adj[v]
        while a:
            b = a & -a
            m |= 1 << remap[BL(b) - 1]
            a ^= b
        radj[i] = m
    best = [remap[v] for v in seed_clique]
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
                v = BL(b) - 1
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


def dsatur_ub(adj, clique):
    """Bit-plane DSATUR greedy colouring with the clique precoloured.

    Saturation counters live in six bitplanes over the vertex set;
    colouring a vertex updates them with a few big-int operations.
    Picks maximise saturation, tie-broken by dynamic degree.
    """
    n = len(adj)
    full = (1 << n) - 1
    blocked = []
    P0 = P1 = P2 = P3 = P4 = P5 = 0
    unc = full
    used = 0
    for v in clique:
        bit = 1 << v
        unc &= ~bit
        while len(blocked) <= used:
            blocked.append(0)
        newly = adj[v] & ~blocked[used] & unc
        blocked[used] |= adj[v]
        carry = newly
        if carry:
            P0, carry = P0 ^ carry, P0 & carry
            if carry:
                P1, carry = P1 ^ carry, P1 & carry
                if carry:
                    P2, carry = P2 ^ carry, P2 & carry
                    if carry:
                        P3, carry = P3 ^ carry, P3 & carry
                        if carry:
                            P4, carry = P4 ^ carry, P4 & carry
                            if carry:
                                P5 ^= carry
        used += 1
    while unc:
        pick, pick_key = -1, -1
        wide = used >= 16
        t = used
        while t >= 0:
            m = full
            m &= P0 if t & 1 else ~P0
            m &= P1 if t & 2 else ~P1
            m &= P2 if t & 4 else ~P2
            m &= P3 if t & 8 else ~P3
            if wide:
                m &= P4 if t & 16 else ~P4
                m &= P5 if t & 32 else ~P5
            cand = m & unc
            if cand:
                if cand & (cand - 1) == 0:
                    pick = BL(cand) - 1
                else:
                    mm = cand
                    while mm:
                        b = mm & -mm
                        v = BL(b) - 1
                        key = (adj[v] & unc).bit_count()
                        if key > pick_key:
                            pick_key, pick = key, v
                        mm ^= b
                break
            t -= 1
        bit = 1 << pick
        c = 0
        while c < len(blocked) and blocked[c] & bit:
            c += 1
        unc &= ~bit
        while len(blocked) <= c:
            blocked.append(0)
        newly = adj[pick] & ~blocked[c] & unc
        blocked[c] |= adj[pick]
        carry = newly
        if carry:
            P0, carry = P0 ^ carry, P0 & carry
            if carry:
                P1, carry = P1 ^ carry, P1 & carry
                if carry:
                    P2, carry = P2 ^ carry, P2 & carry
                    if carry:
                        P3, carry = P3 ^ carry, P3 & carry
                        if carry:
                            P4, carry = P4 ^ carry, P4 & carry
                            if carry:
                                P5 ^= carry
        if c == used:
            used += 1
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
                nxt |= adj[BL(b) - 1]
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
                nxt |= comp_adj[BL(b) - 1]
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
                v = BL(b) - 1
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
            v = BL(b) - 1
            d = (comp_adj[v] & comp).bit_count()
            if d > 2:
                return None
            edge_ends += d
            c ^= b
        total += 1 if size == 3 and edge_ends == 6 else (size + 1) // 2
    return total


def peel(adj, degree, lower, clique):
    """Drop vertices of degree < lower (clique members protected)."""
    n = len(adj)
    protected = [False] * n
    for v in clique:
        protected[v] = True
    deg = degree[:]
    alive = [True] * n
    queue = [v for v in range(n) if not protected[v] and deg[v] < lower]
    while queue:
        v = queue.pop()
        if not alive[v]:
            continue
        alive[v] = False
        a = adj[v]
        while a:
            b = a & -a
            u = BL(b) - 1
            if alive[u]:
                deg[u] -= 1
                if not protected[u] and deg[u] < lower:
                    queue.append(u)
            a ^= b
    if all(alive):
        return adj, degree, clique
    verts = [v for v in range(n) if alive[v]]
    index = [-1] * n
    for i, v in enumerate(verts):
        index[v] = i
    alive_mask = 0
    for v in verts:
        alive_mask |= 1 << v
    new_adj = []
    for v in verts:
        mask = 0
        a = adj[v] & alive_mask
        while a:
            b = a & -a
            mask |= 1 << index[BL(b) - 1]
            a ^= b
        new_adj.append(mask)
    new_degree = [a.bit_count() for a in new_adj]
    new_clique = [index[v] for v in clique]
    return new_adj, new_degree, new_clique


def decision(adj, clique, k):
    """Is the graph k-colourable? Clique precoloured 0..len(clique)-1.

    Bit-parallel state: per-colour blocked masks plus saturation
    bitplanes. Batch-forced propagation assigns every vertex with a
    single remaining colour at once; branching picks a maximum-
    saturation vertex (dynamic-degree tie-break), tries colours in
    least-blocking order, and copies the small state instead of
    undoing. Failed states are memoised up to colour permutation.
    """
    n = len(adj)
    full = (1 << n) - 1
    if k < len(clique):
        return False
    memo = set()
    wide = k >= 16

    def search(blocked, classmask, P0, P1, P2, P3, P4, P5, unc, adj=adj):
        while True:
            if not unc:
                return True
            m = full
            m &= P0 if k & 1 else ~P0
            m &= P1 if k & 2 else ~P1
            m &= P2 if k & 4 else ~P2
            m &= P3 if k & 8 else ~P3
            if wide:
                m &= P4 if k & 16 else ~P4
                m &= P5 if k & 32 else ~P5
            if m & unc:
                return False
            t = k - 1
            m = full
            m &= P0 if t & 1 else ~P0
            m &= P1 if t & 2 else ~P1
            m &= P2 if t & 4 else ~P2
            m &= P3 if t & 8 else ~P3
            if wide:
                m &= P4 if t & 16 else ~P4
                m &= P5 if t & 32 else ~P5
            forced = m & unc
            if not forced:
                break
            groups = {}
            mm = forced
            while mm:
                b = mm & -mm
                v = BL(b) - 1
                c = 0
                while blocked[c] & b:
                    c += 1
                prev = groups.get(c, 0)
                if prev & adj[v]:
                    return False
                groups[c] = prev | b
                mm ^= b
            for c, vmask in groups.items():
                unc &= ~vmask
                classmask[c] |= vmask
                union = 0
                mm = vmask
                while mm:
                    b = mm & -mm
                    union |= adj[BL(b) - 1]
                    mm ^= b
                newly = union & ~blocked[c] & unc
                blocked[c] |= union
                carry = newly
                if carry:
                    P0, carry = P0 ^ carry, P0 & carry
                    if carry:
                        P1, carry = P1 ^ carry, P1 & carry
                        if carry:
                            P2, carry = P2 ^ carry, P2 & carry
                            if carry:
                                P3, carry = P3 ^ carry, P3 & carry
                                if carry:
                                    P4, carry = P4 ^ carry, P4 & carry
                                    if carry:
                                        P5 ^= carry
        key = (unc, tuple(sorted(blocked)))
        if key in memo:
            return False
        pick, pick_key = -1, -1
        t = k - 2
        while t >= 0:
            m = full
            m &= P0 if t & 1 else ~P0
            m &= P1 if t & 2 else ~P1
            m &= P2 if t & 4 else ~P2
            m &= P3 if t & 8 else ~P3
            if wide:
                m &= P4 if t & 16 else ~P4
                m &= P5 if t & 32 else ~P5
            cand = m & unc
            if cand:
                if cand & (cand - 1) == 0:
                    pick = BL(cand) - 1
                else:
                    mm = cand
                    while mm:
                        b = mm & -mm
                        v = BL(b) - 1
                        key2 = (adj[v] & unc).bit_count()
                        if key2 > pick_key:
                            pick_key, pick = key2, v
                        mm ^= b
                break
            t -= 1
        bit = 1 << pick
        ap = adj[pick]
        cands = [c for c in range(k) if not blocked[c] & bit]
        if len(cands) > 1:
            cands.sort(key=lambda c: (ap & ~blocked[c] & unc).bit_count())
        tried_unused = False
        for c in cands:
            if not classmask[c]:
                if tried_unused:
                    continue
                tried_unused = True
            b2 = blocked[:]
            cm2 = classmask[:]
            unc2 = unc & ~bit
            cm2[c] |= bit
            newly = ap & ~b2[c] & unc2
            b2[c] |= ap
            q0, q1, q2, q3, q4, q5 = P0, P1, P2, P3, P4, P5
            carry = newly
            if carry:
                q0, carry = q0 ^ carry, q0 & carry
                if carry:
                    q1, carry = q1 ^ carry, q1 & carry
                    if carry:
                        q2, carry = q2 ^ carry, q2 & carry
                        if carry:
                            q3, carry = q3 ^ carry, q3 & carry
                            if carry:
                                q4, carry = q4 ^ carry, q4 & carry
                                if carry:
                                    q5 ^= carry
            if search(b2, cm2, q0, q1, q2, q3, q4, q5, unc2):
                return True
        memo.add(key)
        return False

    blocked = [0] * k
    classmask = [0] * k
    P0 = P1 = P2 = P3 = P4 = P5 = 0
    unc = full
    for c, v in enumerate(clique):
        bit = 1 << v
        unc &= ~bit
        classmask[c] |= bit
        newly = adj[v] & ~blocked[c] & unc
        blocked[c] |= adj[v]
        carry = newly
        if carry:
            P0, carry = P0 ^ carry, P0 & carry
            if carry:
                P1, carry = P1 ^ carry, P1 & carry
                if carry:
                    P2, carry = P2 ^ carry, P2 & carry
                    if carry:
                        P3, carry = P3 ^ carry, P3 & carry
                        if carry:
                            P4, carry = P4 ^ carry, P4 & carry
                            if carry:
                                P5 ^= carry
    return search(blocked, classmask, P0, P1, P2, P3, P4, P5, unc)


def component_exact(adj, degree, deg_sum, lower, upper, clique):
    if upper == 3:
        return 2 if is_bipartite(adj) else 3
    lo, up, cq = lower, upper, clique
    if up - lo >= 2:
        other = dsatur_ub(adj, ())
        if other < up:
            up = other
            if lo == up:
                return up
    if up - lo >= 2:
        n0 = len(adj)
        if deg_sum >= 0.3 * n0 * (n0 - 1):
            ec = max_clique(adj, degree, cq)
            if len(ec) > lo:
                lo, cq = len(ec), ec
                if lo == up:
                    return up
                other = dsatur_ub(adj, cq)
                if other < up:
                    up = other
                    if lo == up:
                        return up
    adj, degree, cq = peel(adj, degree, lo, cq)
    while up > lo:
        if decision(adj, cq, up - 1):
            up -= 1
        else:
            break
    return up


def solve_graph(n, adj, cache):
    key = (n, tuple(adj))
    hit = cache.get(key)
    if hit is not None:
        return hit
    parts = []
    for local_adj in components(n, adj):
        ln = len(local_adj)
        if ln == 1:
            parts.append((1, 1, None, local_adj, None, 0))
            continue
        degree = [a.bit_count() for a in local_adj]
        deg_sum = sum(degree)
        if min(degree) == ln - 1:
            parts.append((ln, ln, None, local_adj, degree, deg_sum))
            continue
        clique = greedy_clique(local_adj, degree)
        lower = len(clique)
        upper = dsatur_ub(local_adj, clique)
        if upper > lower and deg_sum >= 0.4 * ln * (ln - 1):
            structured = complement_structure(local_adj)
            if structured is not None:
                lower = upper = structured
        parts.append((lower, upper, clique, local_adj, degree, deg_sum))
    parts.sort(key=lambda p: -p[1])
    answer = 1
    for lower, upper, clique, local_adj, degree, deg_sum in parts:
        if upper <= answer:
            continue
        if lower == upper:
            answer = upper
        else:
            exact = component_exact(local_adj, degree, deg_sum,
                                    lower, upper, clique)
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
