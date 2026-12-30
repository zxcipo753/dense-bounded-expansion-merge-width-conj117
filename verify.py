"""Deterministic finite checks for main.tex, using only the standard library.

Bounds for arbitrary orders are proved in the accompanying text.
"""
from collections import Counter
from fractions import Fraction
from random import Random
from functools import lru_cache
from itertools import combinations, product

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
N = 4
V = tuple(range(N))
pairs = tuple(combinations(V, 2))
last = (1 << len(pairs))-1
start = tuple(1 << u for u in V)


def merges(p):
    for a, b in combinations(p, 2):
        yield tuple(sorted([x for x in p if x not in (a, b)]+[a | b]))


def coarser(p):
    states = {p}
    stack = [p]
    while stack:
        for q in merges(stack.pop()):
            if q not in states:
                states.add(q)
                stack.append(q)
    return tuple(sorted(states-{p}))


parts = (start,)+coarser(start)
bigger = {p: coarser(p) for p in parts}
owner = {p: [next(j for j, a in enumerate(p) if a >> u & 1) for u in V] for p in parts}


@lru_cache(None)
def cells(p):
    data = {}
    for i, (x, y) in enumerate(pairs):
        z = tuple(sorted((owner[p][x], owner[p][y])))
        data[z] = data.get(z, 0) | 1 << i
    return tuple(data.values())


@lru_cache(None)
def widths(p, R, radius):
    adj = [set() for _ in V]
    for i, (u, v) in enumerate(pairs):
        if R >> i & 1:
            adj[u].add(v)
            adj[v].add(u)
    hit = []
    for x in V:
        reached = {x}
        for _ in range(radius):
            reached |= set().union(*(adj[u] for u in reached))
        hit.append(len({owner[p][y] for y in reached}))
    return max(hit)


def minimal(E, q, R):
    choices = []
    for cell in cells(q):
        ones = cell & ~R & E
        zeros = cell & ~R & ~E
        if ones and zeros:
            choices.append((ones, zeros))
    return [R | sum(bits) for bits in product(*choices)]


def admissible(E, q, S):
    for A in q:
        for B in q:
            seen = set()
            for i, (x, y) in enumerate(pairs):
                if not S >> i & 1 and ((A >> x & 1 and B >> y & 1) or
                                      (A >> y & 1 and B >> x & 1)):
                    seen.add(E >> i & 1)
            if len(seen) > 1:
                return False
    return True


def game(E, r):
    legal = {q: [S for S in range(last+1) if admissible(E, q, S)] for q in parts}
    for q in parts:
        for R in range(last + 1):
            opts = minimal(E, q, R)
            valid = [S for S in legal[q] if S & R == R]
            assert set(opts) == {s for s in valid if not any(t != s and t & s == t for t in valid)}

    @lru_cache(None)
    def brute(p, R):
        if len(p) == 1:
            return 1
        return min(max(widths(p, S, r), brute(q, S))
                   for q in bigger[p] for S in legal[q] if S & R == R)

    @lru_cache(None)
    def solve(p, R):
        if len(p) == 1:
            return 1
        return min(max(widths(p, S, r), solve(q, S))
                   for q in merges(p) for S in minimal(E, q, R))

    # Replay the complete losing cut for every smaller budget.
    @lru_cache(None)
    def lose(p, R, w):
        if len(p) == 1:
            return False
        for q in merges(p):
            for S in minimal(E, q, R):
                if widths(p, S, r) <= w and not lose(q, S, w):
                    return False
        return True

    # The first forced disagreements are a pair of disjoint stars.
    for x, y in combinations(V, 2):
        bit = lambda a, b: (E >> pairs.index(tuple(sorted((a, b))))) & 1
        diff = sum(bit(x, z) != bit(y, z) for z in V if z not in (x, y))
        q = tuple(sorted([1 << z for z in V if z not in (x, y)]+[(1 << x) | (1 << y)]))
        assert min(widths(start, S, r) for S in minimal(E, q, 0)) == 1+(diff+1)//2
    opt = solve(start, 0)
    assert opt == brute(start, 0)
    assert all(lose(start, 0, w) == (w < opt) for w in range(1, N+1))
    return opt


def history_controls():
    # Four distinct path vertices. Erasing one edge collapses radius two.
    S = sum(1 << pairs.index(e) for e in [(0, 1), (1, 2), (2, 3)])
    assert widths(start, S, 2) == 4
    assert widths(start, S ^ (1 << pairs.index((1, 2))), 2) == 2
    assert widths((15,), S, 2) == 1
    # A resolved negative pair costs just as much as a positive pair.
    mask = 1 << pairs.index((0, 2))
    assert widths(start, mask, 1) == 2 and widths(start, 0, 1) == 1
    # Re-choosing a default can erase a mandatory earlier exception.
    E = 1
    p = (1, 4, 10)
    prior = 1 << pairs.index((0, 3))
    assert prior in minimal(E, p, 0) and admissible(E, p, prior)
    assert all(x & prior for x in minimal(E, (15,), prior))
    assert any(not x & prior for x in minimal(E, (15,), 0))


def sparse_trap(m):
    # Two star forests have an FO image of unbounded degeneracy in their union.
    rows = set(range(m))
    cols = set(range(m, 2*m))
    cells_ = {(i, j): 2*m+i*m+j for i in rows for j in range(m)}
    A = {(i, x) for (i, j), x in cells_.items()}
    B = {(j+m, x) for (i, j), x in cells_.items()}
    for layer in (A, B):
        assert len({x for _, x in layer}) == len(layer)
    H = A | B
    joined = {(i, j) for i in rows for j in cols
              if any((i, x) in H and (j, x) in H for x in cells_.values())}
    assert joined == set(product(rows, cols))
    # Raw K_m,m is not weakly sparse. Match diagonal cells, then retain
    # arbitrary off-diagonal witnesses by a single unary color.
    mate = {(i, j) for i, j in joined if (i, cells_[i, i]) in H and (j, cells_[i, i]) in H}
    assert mate == {(i, i+m) for i in rows}
    for bits in range(1 << len(list(combinations(rows, 2)))):
        edges = {e for k, e in enumerate(combinations(sorted(rows), 2)) if bits >> k & 1}
        marked = {cells_[u, v] for u, v in edges}
        decoded = {(u, v) for u in rows for v, j in mate
                   if any((u, x) in H and (j, x) in H for x in marked)}
        assert decoded == edges


def marked_lines(p):
    # In a grid of two star forests, one unary mark selects incidences.
    rows = list(product(range(p), repeat=2))
    marked = {(line, point) for line in rows for point in rows
              if (line[0]*point[0]+line[1]-point[1]) % p == 0}
    spaces = [{y for x, y in marked if x == a} for a in rows]
    points = [{x for x, y in marked if y == a} for a in rows]
    assert all(len(n) == p for n in spaces+points)
    assert all(len(x & y) <= 1 for x, y in combinations(spaces, 2))
    assert len(marked) == p**3


history_controls()
sparse_trap(4)
for prime in (2, 3, 5, 7):
    marked_lines(prime)
results = [[game(e, r) for e in range(last+1)] for r in (1, 2, 3)]
assert all(a <= b <= c for a, b, c in zip(*results))
assert all(row == row[::-1] and min(row) == 1 < max(row) for row in results)
assert [[row.count(w) for w in range(1, N+1)] for row in results] == [[52, 12, 0, 0]] * 3
print('OK 192 exact games, 64 marked graph images, 4 biclique-free tests, widths',
      [[row.count(w) for w in range(1, N+1)] for row in results])


def pop(bits):
    return bin(bits).count("1")


def indices(bits):
    while bits:
        lowest = bits & -bits
        yield lowest.bit_length() - 1
        bits -= lowest


def subsets(bits):
    sub = bits
    while True:
        yield sub
        if not sub:
            return
        sub = (sub - 1) & bits


def check_maps():
    maps = list(product(range(3), repeat=3))
    cases = [(a, b) for a in maps for b in maps]
    # Both orientations of each edge on the same three branch vertices.
    arcs = [(i, j) for i in range(3) for j in range(3) if i != j]
    cases.append((tuple(i for i, j in arcs), tuple(j for i, j in arcs)))
    cases.append((tuple(range(3)) + tuple(i for i, j in arcs),
                  tuple(range(3)) + tuple(j for i, j in arcs)))
    doubled = False
    for f, g in cases:
        U, Z = set(f), set(g)
        witness = {(f[v], g[v]): v for v in range(len(f))}
        good = [(a, b, v) for (a, b), v in witness.items()
                if v not in U | Z and a != b]
        assert len(witness) - len(good) <= len(U) + len(Z)
        keep = {frozenset((a, b)): v for a, b, v in good}
        assert len(good) <= 2*len(keep)
        doubled |= len(good) == 2*len(keep) > 0
        W = set(keep.values())
        assert W.isdisjoint(U | Z)
        spaces = [{a for a in U | Z if f[v] == a or g[v] == a} for v in W]
        assert all(len(q) == 2 for q in spaces)
        assert all(len(p & q) < 2 for p, q in combinations(spaces, 2))
        assert set(map(frozenset, spaces)) == set(keep)
    assert doubled
    # Lemma 2, choosing columns that are themselves possible row witnesses.
    for order in (2, 3, 4):
        columns = set(range(order))
        for i, j in combinations(columns, 2):
            rows = [z for z in range(1 << (2 * order))
                    if {a for a in columns if z >> a & 1} == {i, j}]
            assert len(rows) == 1 << order and set(rows) - columns


def vc(rows, mask):
    return max([0] + [pop(s) for s in subsets(mask)
                      if len({x & s for x in rows}) == (1 << pop(s))])


def check_projection():
    # All families on a 3-element ground set. Independently check the
    # retained-edge expectation and the dimension decrease, with each
    # choice of marked centers and each possible leaf bit.
    cube = range(8)
    edge_total = 0
    table = []
    for family in range(256):
        rows = list(indices(family))
        e = vc(rows, 7)
        adj = {x: sum(1 << y for y in rows if pop(x ^ y) == 1)
               for x in rows}
        u = sum(pop(a) for a in adj.values()) // 2
        edge_total += u
        assert u <= e * len(rows)
        # Exact center probabilities with denominator (8e)^|rows|.
        den = 8*max(1, e)
        weighted = 0
        for centers in subsets(family):
            grouped = {}
            for x in indices(family ^ centers):
                nbrs = adj[x] & centers
                if pop(nbrs) != 1:
                    continue
                y = nbrs.bit_length() - 1
                changed = x ^ y
                key = (bool(x & changed), changed)
                grouped.setdefault(key, []).append(x)
                assert y in rows and pop(changed) == 1
            for (bit, change), group in grouped.items():
                assert vc(group, 7) < e
                assert all((x ^ change) in rows for x in group)
                weighted += len(group) * (den-1)**(len(rows)-pop(centers))
        assert 32*e*weighted >= u*den**len(rows)
        sizes = [len({x & b for x in rows}) for b in cube]
        edges = []
        for b in cube:
            projected = {x & b for x in rows}
            a = 0
            for z in indices(b):
                directed = sum((x ^ (1 << z)) in projected for x in projected)
                assert directed == 2 * (sizes[b] - sizes[b ^ (1 << z)])
                a += directed // 2
            edges.append(a)
        table.append((sizes, edges))
    assert edge_total == 12 * 64
    # Actual total loss of the truncated sum and a minimum-loss deletion.
    # Count edges separately from projected family sizes.
    costs = []
    for sizes, edges in table:
        row = []
        for h in range(1, 9):
            g = [max(x-h, 0) for x in sizes]
            for b in range(1, 8):
                drops = [g[b]-g[b ^ (1 << z)] for z in indices(b)]
                assert min(drops) >= 0
                assert sum(drops) <= edges[b] * (sizes[b] > h)
            if h == 2:
                row = g
        costs.append(row)
    for f, g in product(range(256), repeat=2):
        phi = [x+y for x, y in zip(costs[f], costs[g])]
        b = 7
        total = 0
        while b:
            drops = [(phi[b]-phi[b ^ (1 << z)], z) for z in indices(b)]
            cap = sum(table[i][1][b] for i in (f, g) if costs[i][b])
            loss, z = min(drops)
            assert pop(b)*loss <= sum(d for d, j in drops) <= cap
            total += loss
            b ^= 1 << z
        assert total == phi[7]
    print('OK unordered maps, 256 cube families, 65536 grouped deletions')


check_maps()
check_projection()


def matrix_rows(word, h, w):
    return tuple((word >> (w*i)) & ((1 << w)-1) for i in range(h))


def transpose(rows, w):
    return tuple(sum(((a >> j) & 1) << i for i, a in enumerate(rows))
                 for j in range(w))


def three_steps(rows, cols, bit):
    # Boolean incidence products, independent of the elimination rule.
    mask = (1 << len(cols))-1
    r = [a if bit else mask ^ a for a in rows]
    out = []
    for a in r:
        reached = 0
        for other in r:
            if a & other:
                reached |= other
        out.append(reached)
    return out


def eliminate(rows, U, Z, c, d):
    bit = lambda i, j: (rows[i] >> j) & 1
    candidates = [[], []]
    for x, y in product(U, Z):
        candidates[bit(x, y)].append((x, y))
    while all(candidates):
        x, y = candidates[0][-1]
        u, v = candidates[1][-1]
        a, b = bit(x, v), bit(u, y)
        if a == b:
            win = a
        elif a:
            assert bit(c, y) == bit(c, v)
            win = bit(c, y)
        else:
            assert bit(x, d) == bit(u, d)
            win = bit(x, d)
        candidates[1-win].pop()
    return int(bool(candidates[1]))


def matrix_audit():
    # Each choice of representatives, with the coarsest agreement groups.
    tested = 0
    for word in range(1 << 16):
        rows = matrix_rows(word, 4, 4)
        cols = transpose(rows, 4)
        paths = [three_steps(rows, cols, b) for b in (0, 1)]
        groups = {mask: tuple(indices(mask)) for mask in set(rows+cols)}
        for c, d in product(range(4), repeat=2):
            for rm in (cols[d], 15 ^ cols[d]):
                if not rm:
                    continue
                U = groups.get(rm) or tuple(indices(rm))
                for cm in (rows[c], 15 ^ rows[c]):
                    if not cm:
                        continue
                    Z = groups.get(cm) or tuple(indices(cm))
                    b = eliminate(rows, U, Z, c, d)
                    assert all(paths[b][x] & cm == cm for x in U)
                    tested += 1
    print('OK 65536 rectangles, representative cells', tested)


matrix_audit()


# Partitions are tuples of positive bit masks. Adjacency is a tuple of masks.
def single(x):
    return (x & -x).bit_length() - 1


def partition(domain, key):
    out = {}
    for x in indices(domain):
        label = key(x)
        out[label] = out.get(label, 0) | (1 << x)
    return tuple(sorted(out.values()))


def ordinary(G, A):
    return partition((1 << len(G))-1,
                     lambda x: (x, 0) if A >> x & 1 else (-1, G[x] & A))


def refines(P, Q):
    return all(any(U & D == U for D in Q) for U in P)


@lru_cache(10000)
def types(G, A, R):
    levels = [ordinary(G, A)]
    for _ in range(R):
        T = levels[-1]
        def label(x):
            return tuple((bool(D >> x & 1), bool(G[x] & D),
                          bool(~G[x] & D)) for D in T)
        new = partition((1 << len(G))-1, label)
        assert refines(new, T)
        levels.append(new)
        if T == new:
            levels += [new] * (R + 1 - len(levels))
            break
    return tuple(levels)


def hits(T, a):
    return sum(bool(z & a) for z in T)


def splits(T, a):
    return sum(bool(z & a) and bool(z & ~a) for z in T)


def matrix(G, C, D):
    return tuple(sum(((G[x] >> y) & 1) << j for j, y in enumerate(indices(D)))
                 for x in indices(C))


def ball(H, x, radius):
    seen = 1 << x
    for _ in range(radius):
        old = seen
        for v in indices(old):
            seen |= H[v]
        if old == seen:
            break
    return seen


def check_layer(G, A, S, B, k, log, radius=1):
    n = len(G)
    assert B & S == B and S & A == S
    R = 3*radius-1
    levels = types(G, A, R)
    P, Q, T = ordinary(G, B), ordinary(G, S), levels[-1]
    assert refines(T, Q) and refines(Q, P) and all(C & S for C in P)
    H = [0]*n
    assigned = [[None]*n for _ in G]
    for x, a in enumerate(G):
        assert splits(P, a) < k
        for D in P:
            assert min(hits(T, D & a), hits(T, D & ~a)) < k
    for C in P:
        c = single(C & S)
        for D in P:
            if single(C) > single(D):
                continue
            d = single(D & S)
            rows = matrix(G, C, D)
            cols = transpose(rows, pop(D))
            paths = [three_steps(rows, cols, b) for b in (0, 1)]
            choices = set()
            for X, Y in ((C, D), (D, C)):
                if hits(T, Y) >= 4*k:
                    major = {int(hits(T, Y & G[x]) >= k) for x in indices(X)}
                    assert len(major) == 1
                    choices.update(major)
                    log['large'] += 1
            assert len(choices) <= 1
            xx = {x: j for j, x in enumerate(indices(C))}
            yy = {y: j for j, y in enumerate(indices(D))}
            for U in Q:
                if not C & U:
                    continue
                for Z in Q:
                    if not D & Z or (C == D and single(U) > single(Z)):
                        continue
                    forced = {int(bool(G[x] & D)) for x in indices(U)
                              if G[x] & D in (0, D)}
                    forced.update(int(bool(G[y] & C)) for y in indices(Z)
                                  if G[y] & C in (0, C))
                    assert len(forced) <= 1
                    if forced:
                        b = forced.pop()
                        if choices and b not in choices:
                            log['override'] += 1
                    elif choices:
                        b = next(iter(choices))
                    else:
                        b = eliminate(G, tuple(indices(U)), tuple(indices(Z)), c, d)
                    for x, y in product(indices(U), indices(Z)):
                        assert assigned[x][y] in (None, b)
                        assigned[x][y] = assigned[y][x] = b
                        if (G[x] >> y & 1) != b:
                            assert paths[b][xx[x]] >> yy[y] & 1
                            H[x] |= 1 << y
                            H[y] |= 1 << x
                            log['walks'] += 1
    assert all(None not in a for a in assigned)
    W = (k-1)*(4*k-1)
    assert all(hits(T, a) <= W for a in H)
    for low, high in zip(levels, levels[1:]):
        for U in high:
            options = {tuple(D for D in low if D & H[x]) for x in indices(U)}
            assert len(options) == 1 and len(options.pop()) <= W
    for x in range(n):
        assert hits(levels[0], ball(H, x, R+1)) <= sum(W**j for j in range(R+2))
    return tuple(h & ~(1 << x) for x, h in enumerate(H)), assigned


def graph_of(n, edges):
    G = [0]*n
    for x, y in edges:
        assert x != y
        G[x] |= 1 << y
        G[y] |= 1 << x
    return tuple(G)


def layer_enumeration():
    log = Counter()
    # Every legal triple of landmark sets, then every allowed next S.
    # For each old disagreement check every possible reversed default
    # in a future containing rectangle, independent of the chosen sequence.
    for word in range(64):
        G = graph_of(4, [pairs[i] for i in indices(word)])
        for A in range(1, 16):
            L = types(G, A, 2)
            for S in subsets(A):
                if not S:
                    continue
                assert all(refines(a, b) for a, b in zip(L, types(G, S, 2)))
                for B in subsets(S):
                    if not all(C & S for C in ordinary(G, B)):
                        continue
                    H, defaults = check_layer(G, A, S, B, 5, log)
                    log['layers'] += 1
                    for future in subsets(B):
                        later = ordinary(G, future)
                        for x, a in enumerate(H):
                            for y in indices(a):
                                C = next(D for D in later if D >> x & 1)
                                D = next(D for D in later if D >> y & 1)
                                alt = 1 - defaults[x][y]
                                forced = graph_of(4, ((u, v) for u in indices(C)
                                    for v in indices(D) if u != v and (G[u] >> v & 1) != alt))
                                assert ball(forced, x, 3) >> y & 1
                                log['reversals'] += 1
    # Stress both large sides without astronomical bounding constants.
    # Two cliques joined by a matching, so a vertex has one minority
    # on each side. Landmark groups exclude the two special representatives.
    n = 48
    G = graph_of(n, [(i, j) for i, j in combinations(range(n), 2)
                    if i // 24 == j // 24 or j-i == 24])
    A = (1 << n)-1
    assert G[1] & 1 == G[24] & 1 and pop(G[1] ^ G[24]) > 4
    B = 1 | (1 << 24)
    S = sum(1 << single(D) for D in ordinary(G, B))
    check_layer(G, A, S, B, 5, log)
    assert min(log[v] for v in ('large', 'layers', 'reversals', 'walks')) > 0
    print('OK partitions and walks', dict(sorted(log.items())))


layer_enumeration()


def sample(G, D, T, k, shrink):
    points = [single(U) for U in T if U & D][:4*k]
    assert len(points) == 4*k
    batch = sum(1 << x for x in points)
    traces = {a & batch for a in G}
    target = {a ^ b for a, b in combinations(traces, 2) if pop(a ^ b) >= k}
    left = set(target)
    out = 0
    while left:
        z = max(points, key=lambda x: sum(a >> x & 1 for a in left))
        out |= 1 << z
        unhit = {a for a in left if not a & out}
        assert len(unhit)*4 <= 3*len(left)
        left = unhit
    if shrink > 2:
        # Equal-size alternatives do not improve the greedy answer.
        candidates = (sum(1 << x for x in chosen) for j in range(pop(out))
                      for chosen in combinations(points, j))
        for number, choice in enumerate(candidates):
            if number.bit_length() > shrink:
                break
            if all(choice & a for a in target):
                out = choice
                break
    assert all(a & out for a in target)
    return batch, out


def trial(G, k, radius, log, shrink=2):
    # Recompute directly on small graphs, with no access to a growth bound.
    n = len(G)
    p = (n-1).bit_length()
    A = [(1 << n)-1] + [0]*(p+2)
    B = [0]*(p+1)
    R = 3*radius-1
    live = [[] for _ in B]
    started = [0 for _ in B]
    spent = [Counter() for _ in B]
    seen = [None for _ in B]
    while True:
        for i in range(p, -1, -1):
            B[i] |= A[i+2]
            A[i+1] |= B[i]
            A[i] |= A[i+1]
        if sum(map(pop, A)) > 2*n:
            log['abort'] += 1
            return None
        for i in range(p+1):
            if pop(A[i]) < k:
                break
            sig = (A[i], A[i+1], B[i])
            if sig == seen[i]:
                continue
            P = ordinary(G, B[i])
            T = types(G, A[i], R)[-1]
            assert refines(T, P)
            live[i], expired = track_batches(live[i], P, T, k)
            log['expiry'] += expired
            assert (started[i]-len(live[i]))*k <= len(T)
            assert 3*k*len(live[i]) <= len(T)
            assert spent[i]['split']*k <= len(P)
            assert spent[i]['support']*k <= sum(min(k, hits(T, D)) for D in P)
            row = next((x for x, a in enumerate(G) if splits(P, a) >= k), None)
            if row is not None:
                assert not B[i] >> row & 1
                B[i] |= 1 << row
                spent[i]['split'] += 1
                log['split'] += 1
                break
            row = next((x for x, a in enumerate(G)
                        if any(min(hits(T, D & a), hits(T, D & ~a)) >= k for D in P)), None)
            if row is not None:
                assert not B[i] >> row & 1
                B[i] |= 1 << row
                spent[i]['support'] += 1
                log['support'] += 1
                break
            D = next((D for D in P if hits(T, D) >= 4*k and
                      any(len({hits(T, D & G[x]) >= k for x in indices(C)}) > 1
                          for C in P)), None)
            if D is not None:
                assert all(parent != D for parent, _ in live[i])
                batch, marks = sample(G, D, T, k, shrink)
                assert marks & ~B[i]
                live[i].append((D, batch))
                started[i] += 1
                B[i] |= marks
                log['batch'] += 1
                assert 3*k*started[i] <= 4*len(T)
                break
            D = next((D for D in P if not D & A[i+1]), None)
            if D is not None:
                A[i+1] |= D & -D
                log['representative'] += 1
                break
            seen[i] = sig
        else:
            log['all active'] += 1
            return None
        if pop(A[i]) < k:
            m = i
            break
    if any(shrink*pop(A[i+1]) > pop(A[i]) for i in range(m)):
        log['nonhalving'] += 1
        return None
    history = (0,)*n
    for i in range(m):
        assert A[i+2] & B[i] == A[i+2]
        assert pop(A[i+1]) <= len(ordinary(G, B[i]))
        H, default = check_layer(G, A[i], A[i+1], B[i], k, log, radius)
        history = tuple(a | b for a, b in zip(history, H))
        for x in range(n):
            assert not (history[x] & ~ball(H, x, 3))
            assert not (ball(history, x, radius) & ~ball(H, x, 3*radius))
            for y in range(x):
                if not history[x] >> y & 1:
                    assert (G[x] >> y & 1) == default[x][y]
    assert pop(A[m]) < k
    log['accepted'] += 1
    log['multi'] += int(m >= 2)
    return tuple(pop(a) for a in A[:m+1])


def track_batches(live, P, T, k):
    current = []
    for parent, batch in live:
        best = max((D for D in P if D & parent), key=lambda D: pop(D & batch))
        assert best & parent == best
        assert hits(T, batch) == pop(batch)
        if pop(best & batch) >= 3*k:
            current.append((best, batch))
    assert len({D for D, _ in current}) == len(current)
    return current, len(live)-len(current)


def construct(G, radius, log, shrink=2):
    if len(G) <= 1:
        return (len(G),)
    k = 2
    while True:
        result = trial(G, k, min(radius, len(G)), log, shrink)
        if result is not None:
            assert all(shrink*y <= x for x, y in zip(result, result[1:]))
            assert len(result) == 1 or shrink**(len(result)-2) < len(G)
            return result
        assert k <= len(G)
        k *= 2


def stress_construction():
    log = Counter()
    rng = Random(18065)
    for n in range(6):
        pairs_n = list(combinations(range(n), 2))
        for word in range(1 << len(pairs_n)):
            G = graph_of(n, (pairs_n[j] for j in indices(word)))
            for radius in (1, 2):
                construct(G, radius, log)
    assert trial(graph_of(4, [(0, 1), (0, 2)]), 2, 1, log) is None
    for n in (12, 20, 32):
        half = n//2
        examples = [[(i, j+half) for i in range(half) for j in range(half) if i <= j],
                    [((i-1)//2, i) for i in range(1, n)],
                    [(i, j) for i, j in combinations(range(n), 2) if rng.randrange(2)],
                    [(i, j) for i, j in combinations(range(n), 2) if i < 2 or j == i+1]]
        for edges_ in examples:
            for factor in (2, 3, 5):
                construct(graph_of(n, edges_), 2, log, factor)
    # A row of ones off the diagonal and isolated rows on the other side
    # of a nearly complete component create opposite majorities.
    G = graph_of(20, combinations(range(19), 2))
    construct(G, 2, log)
    # A large target with a pure exceptional column opposite its majority.
    G = graph_of(16, [(0, i) for i in range(1, 4)] +
                 [(i, j) for i in range(1, 4) for j in range(5, 16) if (i, j) != (1, 5)])
    check_layer(G, (1 << 16)-1, 67, 1, 3, log)
    # An independent expiration test splitting eight fine parts evenly.
    active, expired = track_batches([(255, 255)], (15, 240), tuple(1 << j for j in range(8)), 2)
    assert not active and expired == 1
    # For Z of size 8 the budget 2**8 includes every possible subset.
    basis = tuple(1 << i for i in range(8))
    G = graph_of(8, [(i, i+1) for i in range(7)])
    _, chosen = sample(G, 255, basis, 2, 8)
    assert sample(G, 255, basis, 2, 64)[1] == chosen
    diffs = [x ^ y for x, y in combinations(G, 2) if pop(x ^ y) >= 2]
    assert pop(chosen) == min(pop(M) for M in range(256) if all(d & M for d in diffs))
    assert all(log[x] for x in ('batch', 'expiry', 'abort', 'support', 'multi', 'override'))
    print('OK greedy samples and threshold trials', dict(sorted(log.items())))


stress_construction()


def witnesses_and_falsifiers():
    # Same optimal first cost, different feasibility at budget one.
    @lru_cache(None)
    def at_one(G, P):
        if len(P) == 1:
            return True
        for Q in merges(P):
            # Width one forbids resolutions between distinct old parts.
            # In the merged part use the bit across its two children and
            # resolve any remaining conflicts inside the children.
            if all(len({G[x] >> y & 1 for x in indices(C)
                        for y in indices(D)}) == 1 for C, D in combinations(Q, 2)):
                if at_one(G, Q):
                    return True
        return False

    # Merge the endpoints first. The final merge can resolve their edge.
    assert at_one(graph_of(3, [(0, 1)]), (1, 2, 4))
    # Compare each labeled graph with the exact game at all three radii.
    feasible = [at_one(graph_of(N, (pairs[i] for i in indices(e))), start)
                for e in range(last+1)]
    assert sum(feasible) == 52
    for row in results:
        assert feasible == [width == 1 for width in row]
    print('OK edge plus isolate, 52/64 at width one, all 64 agree with game at radii 1, 2, 3')

    start6 = tuple(1 << v for v in range(6))
    path = graph_of(6, [(0, 1), (1, 2), (2, 3)])
    empty = (0,) * 6
    assert path[4:] == empty[4:] and not at_one(path, start6) and at_one(empty, start6)
    assert all((path[i] ^ path[j]) & ~(1 << i | 1 << j)
               for i, j in combinations(range(4), 2))
    # A path plus an isolate. One old exceptional nonedge needs all three
    # steps after the change of default. Keeping 3 instead of 0 loses it.
    log = Counter()
    G = graph_of(5, [(1, 2), (1, 3), (3, 4)])
    H, _ = check_layer(G, 31, 9, 1, 3, log)
    F, _ = check_layer(G, 9, 1, 0, 3, log)
    assert H == (0, 0, 16, 0, 4) and F == G
    assert not ball(F, 2, 2) & 16 and ball(F, 2, 3) & 16
    F, _ = check_layer(G, 9, 8, 0, 3, log)
    assert F == (0, 4, 2, 0, 0) and ball(F, 4, 5) == 16
    # Mixed cells of the fine partition and coarse split tests. Exhaust all
    # binary insertions on four vertices, including the extra singleton.
    counters = Counter()
    for w in range(64):
        G = graph_of(4, [pairs[i] for i in indices(w)])
        for A in range(16):
            for B in subsets(A):
                for x, a in enumerate(G):
                    if B >> x & 1:
                        continue
                    P, Q = ordinary(G, B), ordinary(G, B | (1 << x))
                    assert len(Q) >= len(P)+splits(P, a)
                    for q in (0, 2):
                        T = types(G, A, q)[-1]
                        U = types(G, A | (1 << x), q)[-1]
                        assert len(U) >= len(T)+splits(T, a)
                        counters['T'] += int(splits(T, a) > 0)
                        counters['P'] += int(splits(P, a) > 0)
                        for k in (1, 2, 3):
                            before = sum(min(k, hits(T, d)) for d in P)
                            after = sum(min(k, hits(U, d)) for d in Q)
                            both = [d for d in P
                                    if min(hits(T, a & d), hits(T, ~a & d)) >= k]
                            counters['cap'] += len(both)
                            counters['three'] += sum(hits(Q, d) == 3 for d in both)
                            assert after >= before+k*len(both)
    assert all(counters[v] > 0 for v in ('cap', 'T', 'P', 'three'))
    print('OK history, containment and threshold falsifiers, potential gains',
          dict(sorted(counters.items())))


def further_controls():
    # On a path, each binary column can alter a prescription on one
    # vertex or two consecutive vertices. Enumerate all such columns.
    n = 6
    path = graph_of(n, [(i, i+1) for i in range(n-1)])
    exceptions = [0] + [1 << i for i in range(n)] + [3 << i for i in range(n-1)]
    count = recovered = different = 0
    far_pairs = [(i, j) for i, j in combinations(range(n), 2) if j-i > 2]
    for colors in (1, 2):
        columns = []
        for mask in range(1 << colors):
            prescription = sum(((mask >> (i % colors)) & 1) << i for i in range(n))
            columns.extend((prescription ^ delta, mask, delta) for delta in exceptions)
        for triple in product(columns, repeat=3):
            words = [sum(((actual >> i) & 1) << t for t, (actual, _, _) in enumerate(triple))
                     for i in range(n)]
            predicted = [sum(((mask >> c) & 1) << t for t, (_, mask, _) in enumerate(triple))
                         for c in range(colors)]
            far = set()
            for i, j in far_pairs:
                if words[i] != words[j]:
                    continue
                far.add(words[i])
                a, b = predicted[i % colors], predicted[j % colors]
                if a != b:
                    witness = triple[single(a ^ b)][2]
                    assert ((witness >> i) ^ (witness >> j)) & 1
                    if witness >> j & 1:
                        a, b = b, a
                    touch = sum(bool(delta & witness) << t for t, (_, _, delta) in enumerate(triple))
                    a = (a & ~touch) | (b & touch)
                    different += 1
                assert a == words[i]
                recovered += 1
            assert len(far) <= 2*colors**2
            count += 1
    assert recovered > different > 0

    # Directly evaluate the two half-graph adversaries. The cross-shore
    # table is enough to compute all the degrees used in the game proof.
    m = 4
    G = graph_of(2*m, [(i, j+m) for i in range(m) for j in range(i, m)])
    X, Y = (1 << m)-1, ((1 << m)-1) << m
    for U in subsets(X):
        if pop(U) >= 2:
            j = list(indices(U))[pop(U)//2-1]
            assert pop(G[m+j] & U) == pop(U)//2
            for default in (0, 1):
                forced = U & (G[m+j] ^ (X if default else 0))
                assert pop(forced) >= pop(U)//2
    moves = 0
    for K in (1, 2):
        for cmap in product(range(K), repeat=2*m):
            for bits in range(1 << (K*(K+1)//2)):
                rows = list(G)
                table = list(combinations(range(K), 2)) + [(i, i) for i in range(K)]
                for i, j in product(range(m), range(m, 2*m)):
                    if bits >> table.index(tuple(sorted((cmap[i], cmap[j])))) & 1:
                        rows[i] ^= 1 << j
                        rows[j] ^= 1 << i
                for side, other in ((X, Y), (Y, X)):
                    for U in subsets(side):
                        if pop(U) < 2*K:
                            continue
                        group = max(partition(U, lambda i: cmap[i]), key=pop)
                        ends = (single(group), group.bit_length()-1)
                        assert 3*K*max(pop(rows[i] & other) for i in ends) >= pop(U)
                        moves += 1
    assert moves and count
    print('OK path word matrices', count,
          'reconstructions', recovered, 'different prescriptions', different,
          'half-graph moves', moves)


def numerical_controls():
    for d in range(6):
        D = 1+d
        e = 2*d+3
        assert 2*(d+2) == e+1 and d+2-1 > d
        t = [2]*(e+1)
        for j in range(e, 0, -1):
            t[j-1] = 2*64*j*t[j]
        c = 1
        for j in range(1, e+1):
            K = 64*j*(D+1)*c
            h = D*(1+2*t[j]*K)
            assert h >= K and Fraction(D*K, h-D) + Fraction(64*j, t[j-1]) == Fraction(1, t[j])
            c = h
        for R in (2, 5, 8, 59):
            b0, b1 = 2*R+4, max(2*R+3*e+10, 10*e+21)
            assert b1 >= max(b0, 2*R+3*e+10, 10*e+21)
    for L in list(range(2, 31)) + [10**3, 10**9]:
        k = 2
        while True:
            s = 1
            while (4*k*L)**2 * 3**s >= 4**s:
                s += 1
            H = 2*L
            C = (1+Fraction(4*s, 3))*L
            if k >= max(2*L, 4*H*H*C):
                break
            k *= 2
        eta = Fraction(1, 2*H)
        assert Fraction(L, 1) / (1-Fraction(L, k)) <= H
        assert (H*C/k) / (1-H*eta) <= eta <= Fraction(1, 2)
    # Test the local cap inequality for all three-way losses, including
    # the case where no child receives as many as k batch points.
    for k in range(2, 10):
        for a, b, c in product(range(4*k+1), repeat=3):
            if not 3*k <= a+b+c <= 4*k:
                continue
            gain = sum(min(k, i) for i in (a, b, c))-k
            assert gain >= min(k, a+b+c-max(a, b, c))
    print('OK deletion constants, threshold, backward induction and batch loss')


witnesses_and_falsifiers()
further_controls()
numerical_controls()
print('PASS all finite controls')
