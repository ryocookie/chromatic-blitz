"""Chromatic Blitz solver v12: exact chromatic numbers for a batch of graphs.

Per connected component, cheapest decisive test first: complete and
complement-structure recognition, a greedy-clique lower bound and
cheap degree-order greedy upper bounds settle many components. The
rest go to an exact DSATUR branch-and-bound over bit-plane
saturation counters with batch-forced propagation, seeded with the
clique and the greedy incumbent after low-degree peeling. If the
branch-and-bound exceeds a small node budget, the lower bound is
strengthened first (multi-start greedy clique, a capped exact
clique search, a DSATUR upper bound) and the search retries with a
larger budget, with a descending decision search as the last
resort. Components are bounded cheaply first and solved exactly
only while they can still beat the best component found so far.
Adjacency is kept as bitmasks throughout; no neighbour lists are
built.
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
    bl = BL
    while unseen:
        seed = unseen & -unseen
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[bl(b) - 1]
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
            verts.append(bl(b) - 1)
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
                mask |= 1 << index[bl(b) - 1]
                a ^= b
            local_adj.append(mask)
        parts.append(local_adj)
    return parts


def greedy_clique(adj, degree, order, starts=1):
    """Best clique from cheap bitset sweeps (degree order given).

    One sweep walks the degree order; further sweeps grow a clique
    from each of the first `starts` vertices, always extending with
    the candidate of maximum dynamic degree.
    """
    cmask = 0
    clique = []
    for v in order:
        if adj[v] & cmask == cmask:
            clique.append(v)
            cmask |= 1 << v
    best = clique
    bl = BL
    for start in order[:starts]:
        clique = [start]
        cands = adj[start]
        while cands:
            if len(clique) + cands.bit_count() <= len(best):
                break
            bv, bd = -1, -1
            c = cands
            while c:
                b = c & -c
                u = bl(b) - 1
                d = (adj[u] & cands).bit_count()
                if d > bd:
                    bd, bv = d, u
                c ^= b
            clique.append(bv)
            cands &= adj[bv]
        if len(clique) > len(best):
            best = clique
    return best


def greedy_clique_static(adj, order):
    cmask = 0
    clique = []
    for v in order:
        if adj[v] & cmask == cmask:
            clique.append(v)
            cmask |= 1 << v
    return clique


def greedy_clique_grow(adj, order, best, starts=1):
    bl = BL
    for start in order[:starts]:
        clique = [start]
        cands = adj[start]
        while cands:
            if len(clique) + cands.bit_count() <= len(best):
                break
            bv, bd = -1, -1
            c = cands
            while c:
                b = c & -c
                u = bl(b) - 1
                d = (adj[u] & cands).bit_count()
                if d > bd:
                    bd, bv = d, u
                c ^= b
            clique.append(bv)
            cands &= adj[bv]
        if len(clique) > len(best):
            best = clique
    return best


def wp_ub(adj, order, clique):
    """Degree-order greedy colouring with the clique precoloured.

    Much cheaper than DSATUR; settles every component where it meets
    the clique lower bound.
    """
    n = len(adj)
    blocked = [0] * n
    in_clique = 0
    used = 0
    for v in clique:
        blocked[used] = adj[v]
        in_clique |= 1 << v
        used += 1
    for v in order:
        bit = 1 << v
        if in_clique & bit:
            continue
        c = 0
        while blocked[c] & bit:
            c += 1
        blocked[c] |= adj[v]
        if c == used:
            used += 1
    return used


def max_clique(adj, degree, order, seed_clique, node_cap=1500):
    """Exact maximum clique (Tomita colour-bound search), node-capped.

    Seeded with the greedy clique so the bound prunes from the start.
    Returns the best clique found; exact unless the cap is hit, in
    which case the clique is still a valid lower bound.
    """
    n = len(adj)
    remap = [0] * n
    for i, v in enumerate(order):
        remap[v] = i
    radj = [0] * n
    bl = BL
    for i, v in enumerate(order):
        m = 0
        a = adj[v]
        while a:
            b = a & -a
            m |= 1 << remap[bl(b) - 1]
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
                v = bl(b) - 1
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
    The maximum-saturation group is found by filtering the planes
    from the top bit down; ties break by dynamic degree.
    """
    n = len(adj)
    full = (1 << n) - 1
    blocked = [0] * n
    P0 = P1 = P2 = P3 = P4 = P5 = 0
    unc = full
    used = 0
    bl = BL
    for v in clique:
        bit = 1 << v
        unc &= ~bit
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
        cand = unc
        if used >= 16:
            ones = cand & P5
            cand = ones if ones else cand & ~P5
            ones = cand & P4
            cand = ones if ones else cand & ~P4
        ones = cand & P3
        cand = ones if ones else cand & ~P3
        ones = cand & P2
        cand = ones if ones else cand & ~P2
        ones = cand & P1
        cand = ones if ones else cand & ~P1
        ones = cand & P0
        cand = ones if ones else cand & ~P0
        if cand & (cand - 1) == 0:
            pick = bl(cand) - 1
        else:
            pick, pick_key = -1, -1
            mm = cand
            while mm:
                b = mm & -mm
                v = bl(b) - 1
                key = (adj[v] & unc).bit_count()
                if key > pick_key:
                    pick_key, pick = key, v
                mm ^= b
        bit = 1 << pick
        c = 0
        while blocked[c] & bit:
            c += 1
        unc &= ~bit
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
    bl = BL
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
                nxt |= adj[bl(b) - 1]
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
    bl = BL
    while unseen:
        seed = unseen & -unseen
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= comp_adj[bl(b) - 1]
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
                v = bl(b) - 1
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
            v = bl(b) - 1
            d = (comp_adj[v] & comp).bit_count()
            if d > 2:
                return None
            edge_ends += d
            c ^= b
        total += 1 if size == 3 and edge_ends == 6 else (size + 1) // 2
    return total


def peel(adj, degree, lower, clique):
    """Drop vertices of degree < lower (clique members protected)."""
    if min(degree) >= lower:
        return adj, degree, clique
    n = len(adj)
    protected = [False] * n
    for v in clique:
        protected[v] = True
    deg = degree[:]
    alive = [True] * n
    queue = [v for v in range(n) if not protected[v] and deg[v] < lower]
    bl = BL
    while queue:
        v = queue.pop()
        if not alive[v]:
            continue
        alive[v] = False
        a = adj[v]
        while a:
            b = a & -a
            u = bl(b) - 1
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
            mask |= 1 << index[bl(b) - 1]
            a ^= b
        new_adj.append(mask)
    new_degree = [a.bit_count() for a in new_adj]
    new_clique = [index[v] for v in clique]
    return new_adj, new_degree, new_clique


def decision(adj, clique, k):
    """Is the graph k-colourable? Clique precoloured 0..len(clique)-1.

    Bit-parallel state: per-colour blocked masks plus saturation
    bitplanes. One top-down plane filter per node yields the
    maximum-saturation group, which serves as the dead-end test
    (saturation == k), the batch-forced set (== k-1) and the
    branching candidates. Branching picks a maximum-saturation
    vertex (dynamic-degree tie-break), tries colours in
    least-blocking order, and copies the small state instead of
    undoing. Failed states are memoised up to colour permutation.
    """
    n = len(adj)
    full = (1 << n) - 1
    if k < len(clique):
        return False
    memo = set()
    wide = k >= 16
    bl = BL

    def search(blocked, classmask, P0, P1, P2, P3, P4, P5, unc, adj=adj):
        while True:
            if not unc:
                return True
            cand = unc
            if wide:
                ones = cand & P5
                cand = ones if ones else cand & ~P5
                ones = cand & P4
                cand = ones if ones else cand & ~P4
            ones = cand & P3
            cand = ones if ones else cand & ~P3
            ones = cand & P2
            cand = ones if ones else cand & ~P2
            ones = cand & P1
            cand = ones if ones else cand & ~P1
            ones = cand & P0
            cand = ones if ones else cand & ~P0
            v0 = bl(cand & -cand) - 1
            sat = ((P0 >> v0) & 1) | (((P1 >> v0) & 1) << 1) | \
                (((P2 >> v0) & 1) << 2) | (((P3 >> v0) & 1) << 3)
            if wide:
                sat |= (((P4 >> v0) & 1) << 4) | (((P5 >> v0) & 1) << 5)
            if sat == k:
                return False
            if sat < k - 1:
                break
            groups = {}
            mm = cand
            while mm:
                b = mm & -mm
                v = bl(b) - 1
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
                    union |= adj[bl(b) - 1]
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
        if cand & (cand - 1) == 0:
            pick = bl(cand) - 1
        else:
            pick, pick_key = -1, -1
            mm = cand
            while mm:
                b = mm & -mm
                v = bl(b) - 1
                key2 = (adj[v] & unc).bit_count()
                if key2 > pick_key:
                    pick_key, pick = key2, v
                mm ^= b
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


class _NodeCap(Exception):
    pass


def bb_exact(adj, clique, lower, upper, degree, node_cap=30000):
    """Exact DSATUR branch-and-bound; returns the chromatic number,
    or None if the node cap is exceeded (caller falls back).

    The clique is precoloured and `upper` is the incumbent. One
    top-down plane filter per node gives the maximum-saturation
    group: saturation == used forces the whole group into a new
    colour, and when no new colour may open, saturation == used-1
    forces each vertex into its unique remaining colour. Branching
    picks a maximum-saturation vertex (static-degree tie-break) and
    tries existing colours before opening a new one.
    """
    n = len(adj)
    full = (1 << n) - 1
    best = upper
    nodes = 0
    bl = BL

    def search(blocked, P0, P1, P2, P3, P4, P5, unc, used, adj=adj, degree=degree, bl=bl):
        nonlocal nodes, best
        nodes += 1
        if nodes > node_cap:
            raise _NodeCap
        while True:
            if not unc:
                if used < best:
                    best = used
                return
            if used >= best:
                return
            cand = unc
            sat = 0
            wide = used >= 16
            if wide:
                ones = cand & P5
                if ones:
                    cand = ones
                    sat |= 32
                else:
                    cand &= ~P5
                ones = cand & P4
                if ones:
                    cand = ones
                    sat |= 16
                else:
                    cand &= ~P4
            if used >= 8:
                ones = cand & P3
                if ones:
                    cand = ones
                    sat |= 8
                else:
                    cand &= ~P3
            if used >= 4:
                ones = cand & P2
                if ones:
                    cand = ones
                    sat |= 4
                else:
                    cand &= ~P2
            ones = cand & P1
            if ones:
                cand = ones
                sat |= 2
            else:
                cand &= ~P1
            ones = cand & P0
            if ones:
                cand = ones
                sat |= 1
            else:
                cand &= ~P0
            if sat == used:
                if used + 1 >= best:
                    return
                mm = cand
                seen = 0
                union = 0
                while mm:
                    b = mm & -mm
                    av = adj[bl(b) - 1]
                    if seen & av:
                        return
                    seen |= b
                    union |= av
                    mm ^= b
                unc &= ~cand
                newly = union & unc
                blocked.append(union)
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
                continue
            if sat == used - 1 and used + 1 >= best:
                for c in range(used):
                    vmask = cand & ~blocked[c]
                    if not vmask:
                        continue
                    unc &= ~vmask
                    union = 0
                    seen = 0
                    mm = vmask
                    while mm:
                        b = mm & -mm
                        av = adj[bl(b) - 1]
                        if seen & av:
                            return
                        seen |= b
                        union |= av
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
                continue
            break
        if cand & (cand - 1) == 0:
            pick = bl(cand) - 1
        else:
            pick, pick_key = -1, -1
            mm = cand
            while mm:
                b = mm & -mm
                v = bl(b) - 1
                key = degree[v]
                if key > pick_key:
                    pick_key, pick = key, v
                mm ^= b
        bit = 1 << pick
        ap = adj[pick]
        unc2 = unc & ~bit
        for c in range(used + 1):
            if c < used:
                if blocked[c] & bit:
                    continue
                b2 = blocked[:]
                newly = ap & ~b2[c] & unc2
                b2[c] |= ap
            elif used + 1 >= best:
                break
            else:
                b2 = blocked + [ap]
                newly = ap & unc2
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
            search(b2, q0, q1, q2, q3, q4, q5, unc2,
                   used + (1 if c == used else 0))
            if best == lower:
                return

    blocked = []
    P0 = P1 = P2 = P3 = P4 = P5 = 0
    unc = full
    used = 0
    for v in clique:
        bit = 1 << v
        unc &= ~bit
        newly = adj[v] & unc
        blocked.append(adj[v])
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
    try:
        search(blocked, P0, P1, P2, P3, P4, P5, unc, used)
    except _NodeCap:
        return None
    return best


def component_exact(adj, degree, order, deg_sum, lower, upper, clique):
    if upper == 3:
        return 2 if is_bipartite(adj) else 3
    lo, up, cq = lower, upper, clique
    grown = greedy_clique_grow(adj, order, cq, starts=1)
    if len(grown) > lo:
        lo, cq = len(grown), grown
        if lo == up:
            return up
        other = wp_ub(adj, order, cq)
        if other < up:
            up = other
            if lo == up:
                return up
    adj, degree, cq = peel(adj, degree, lo, cq)
    exact = bb_exact(adj, cq, lo, up, degree, node_cap=400)
    if exact is not None:
        return exact
    # The branch-and-bound is struggling: strengthen the lower bound
    # first (multi-start greedy clique, then a capped exact clique
    # on denser components), then retry with a larger budget.
    n0 = len(adj)
    porder = sorted(range(n0), key=degree.__getitem__, reverse=True)
    stronger = greedy_clique(adj, degree, porder, starts=8)
    if len(stronger) > lo:
        lo, cq = len(stronger), stronger
        if lo == up:
            return up
    if up - lo >= 2 and sum(degree) >= 0.3 * n0 * (n0 - 1):
        ec = max_clique(adj, degree, porder, cq, node_cap=400)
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
    exact = bb_exact(adj, cq, lo, up, degree, node_cap=20000)
    if exact is not None:
        return exact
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
            parts.append((1, 1, None, local_adj, None, None, 0))
            continue
        if ln == 2:
            parts.append((2, 2, None, local_adj, None, None, 2))
            continue
        degree = [a.bit_count() for a in local_adj]
        deg_sum = sum(degree)
        if deg_sum == ln * (ln - 1):
            parts.append((ln, ln, None, local_adj, degree, None, deg_sum))
            continue
        order = sorted(range(ln), key=degree.__getitem__, reverse=True)
        clique = greedy_clique_static(local_adj, order)
        lower = len(clique)
        upper = wp_ub(local_adj, order, clique)

        if upper > lower and min(degree) >= ln - 3:
            structured = complement_structure(local_adj)
            if structured is not None:
                lower = upper = structured
        parts.append((lower, upper, clique, local_adj, degree, order, deg_sum))
    parts.sort(key=lambda p: -p[1])
    answer = 1
    for lower, upper, clique, local_adj, degree, order, deg_sum in parts:
        if upper <= answer:
            continue
        if lower == upper:
            answer = upper
        else:
            exact = component_exact(local_adj, degree, order, deg_sum,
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
