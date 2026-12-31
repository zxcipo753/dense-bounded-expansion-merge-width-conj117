"""Deterministic finite checks for main.tex, using only the standard library.

Bounds for arbitrary orders are proved in the accompanying text.
All enumerations and game checks below use exact integer or rational arithmetic.
"""
from collections import Counter
from fractions import Fraction
from random import Random
from functools import lru_cache
from itertools import combinations, product, islice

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
    # The full family of K_m,m is not weakly sparse. Match diagonal cells, then retain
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
print('OK 192 exact merge optima, 64 marked graph images, 4 biclique-free tests, widths',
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
    assert tested == 3686400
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


def check_layer(G, A, S, B, k, log, radius=1, ell=None, direct=False):
    ell = k if ell is None else ell
    n = len(G)
    assert B & S == B and S & A == S
    R = 3*radius-3
    levels = types(G, A, R)
    P, Q, T = ordinary(G, B), ordinary(G, S), levels[-1]
    assert refines(T, Q) and refines(Q, P) and all(C & S for C in P)
    H = [0]*n
    assigned = [[None]*n for _ in G]
    for x, a in enumerate(G):
        assert splits(P, a) < ell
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
                        b = 0 if direct else eliminate(G, tuple(indices(U)), tuple(indices(Z)), c, d)
                    for x, y in product(indices(U), indices(Z)):
                        assert assigned[x][y] in (None, b)
                        assigned[x][y] = assigned[y][x] = b
                        if (G[x] >> y & 1) != b:
                            if not direct:
                                assert paths[b][xx[x]] >> yy[y] & 1
                            H[x] |= 1 << y
                            H[y] |= 1 << x
                            log['game disagreements' if direct else 'walks'] += 1
    assert all(None not in a for a in assigned)
    W = (ell-1)*(4*k-1)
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
    # Local triples with the required transversal, without activation.
    # Try every permitted future subset of the auxiliary set.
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



def power_up(a):
    assert a >= 1
    return 1 << (a-1).bit_length()


def greedy(points, target):
    left, out = set(target), 0
    while left:
        z = max(points, key=lambda x: sum(a >> x & 1 for a in left))
        out |= 1 << z
        unhit = {a for a in left if not a & out}
        assert 4*len(unhit) <= 3*len(left)
        left = unhit
    return out


def capped_sample(points, target, k, log):
    # Recompute the scaled objective for every point, including exact checks
    # of the mean before taking a minimizer. Masks use original vertex indices.
    N = len(target)
    assert len(points) == 4*k and power_up(k) == k
    assert all(pop(x) >= k for x in target)
    if N == 0:
        log['empty'] += 1
        return 0
    m = power_up(256*N.bit_length())
    assert N+1 <= 1 << (m//256)
    if m > 4*k:
        log['small fallback'] += 1
        return greedy(points, target)
    size = 4*k//m
    assert size*m == 4*k
    blocks = [points[i:i+size] for i in range(0, 4*k, size)]
    masks = [sum(1 << z for z in block) for block in blocks]
    good = {a: [8*pop(a & b) >= size for b in masks] for a in target}
    v = {a: sum(good[a]) for a in target}
    u = dict.fromkeys(target, 0)
    assert all(7*f >= m for f in v.values())
    scale = 16**m

    @lru_cache(None)
    def weight(h, left):
        assert h >= 0 and left >= 0 and h+left <= m
        num = 15**left << (4*(m-left)-h)
        assert 0 < num <= scale
        assert (num << h)*16**left == scale*15**left
        return num

    total = sum(weight(0, v[a]) for a in target)
    chosen = []
    for j, block in enumerate(blocks):
        active = [a for a in target if good[a][j]]
        for a in active:
            v[a] -= 1
        miss = sum(weight(u[a], v[a]) for a in target)
        saving = {a: weight(u[a]+1, v[a]) for a in active}
        scores = []
        for z in block:
            value = miss - sum(saving[a] for a in active if a >> z & 1)
            assert value == sum(weight(u[a]+(good[a][j] and (a >> z & 1)), v[a])
                                for a in target)
            scores.append((value, z))
        assert sum(x for x, z in scores) <= size*total
        best, z = min(scores)
        assert best <= total
        chosen.append(z)
        for a in active:
            u[a] += a >> z & 1
        total = best
    assert not any(v.values()) and (total << (m//256)) < scale
    assert 2*15**16 < 16**16
    selected = sum(1 << z for z in chosen)
    assert all(256*pop(a & selected) >= 256*u[a] > m for a in target)
    log['blocks'] += len(chosen)
    cap = k//m
    tested = 0
    candidates = (c for size in range(m+1) for c in combinations(chosen, size))
    for c in islice(candidates, cap):
        tested += 1
        mask = sum(1 << z for z in c)
        log['candidates'] += 1
        assert tested <= cap
        if all(mask & a for a in target):
            log['short success'] += 1
            return mask
    log['cap fallback'] += 1
    assert tested == min(cap, 1 << m)
    return greedy(points, target)


def sample(G, D, T, k, separated, log):
    points = sorted(single(U) for U in T if U & D)[:4*k]
    assert len(points) == 4*k
    batch = sum(1 << x for x in points)
    traces = {a & batch for a in G}
    target = {a ^ b for a, b in combinations(traces, 2) if pop(a ^ b) >= k}
    out = capped_sample(points, target, k, log) if separated else greedy(points, target)
    assert not out & ~batch and all(a & out for a in target)
    return batch, out


def sample_controls():
    log = Counter()
    basis = tuple(1 << i for i in range(8))
    G = graph_of(8, [(i, i+1) for i in range(7)])
    _, chosen = sample(G, 255, basis, 2, True, log)
    diffs = [x ^ y for x, y in combinations(G, 2) if pop(x ^ y) >= 2]
    assert pop(chosen) == min(pop(M) for M in range(256) if all(d & M for d in diffs))
    assert capped_sample(list(range(8)), set(), 2, log) == 0
    # Both list successes and failures, including cap zero, a target at
    # exactly 1/4 density and blocks at the good-block threshold.
    for k, count in ((64, 1), (512, 1), (1024, 3), (2048, 3), (4096, 7)):
        pts = list(range(4*k))
        size = 4*k//power_up(256*count.bit_length())
        masks = {sum(1 << i for i in pts if (i+j) % 4 == 0) for j in range(min(3, count))}
        if count == 3 and k == 2048:
            masks = {((1 << k)-1) << d for d in (0, 1, 2)}
        if count == 7:
            masks.update(sum(1 << i for i in pts if
                             i % size == j or i % size == j+4 or i < k)
                         for j in range(4))
        assert len(masks) == count
        hit = capped_sample(pts, masks, k, log)
        assert all(hit & a for a in masks)
    assert all(log[x] for x in ('small fallback', 'cap fallback', 'short success'))
    assert log['candidates'] <= 2+2+4+4
    # Arithmetic in double sampling, and the eventual prefix-size test.
    for L in (2, 17, 1024):
        h = 2048
        while 2*(2*L*h)**2 >= 2**(h//512):
            h *= 2
        assert 4*256*2 <= h and 2*(2*L*h)**2 < 2**(h//512)
        # For k=2^e, m <= 512 * (2(e+2+ceil(log2 L))+1).
        # Checking the bit-length inequality avoids materializing 2^e.
        e = 1 << 30
        upper = 512*(2*(e+2+(L-1).bit_length())+1)
        assert (h+1)*(upper+1).bit_length() <= e
    print('OK integer thinning and capped search', dict(sorted(log.items())))



def encode(part, added):
    labels = tuple(next(j for j, D in enumerate(part) if D >> x & 1)
                   for x in range(len(added)))
    edges = tuple((x, y) for x, row in enumerate(added) for y in indices(row) if x < y)
    return labels, edges


def replay(G, radius, records, W, log):
    # Decode from scratch, checking both bits in every unresolved cell.
    n = len(G)
    full = (1 << n)-1
    old = tuple(1 << j for j in range(n))
    resolved = [0]*n
    for i, (labels, edges) in enumerate(records):
        assert len(labels) == n and set(labels) == set(range(max(labels)+1))
        new = partition(full, labels.__getitem__)
        assert refines(old, new)
        for x, y in edges:
            assert 0 <= x < y < n and not resolved[x] >> y & 1
            resolved[x] |= 1 << y
            resolved[y] |= 1 << x
        bits = {}
        for x, y in combinations(range(n), 2):
            if not (resolved[x] >> y & 1):
                cell = tuple(sorted((labels[x], labels[y])))
                assert bits.setdefault(cell, G[x] >> y & 1) == G[x] >> y & 1
        price = max(hits(old, ball(resolved, x, radius)) for x in range(n))
        if i == len(records)-1:
            assert price == len(old) and new == (full,)
            assert all(v == full ^ (1 << x) for x, v in enumerate(resolved))
            log['terminal'] += 1
        else:
            assert price <= 1+2*W*sum(W**j for j in range(3*radius-2))
            log['active'] += 1
        old = new
    assert records and old == (full,)


def last_edge(G, A, history, current, older, R, W, log):
    levels = types(G, A, R)
    old = levels[0]
    for relation in (current, older):
        assert all(hits(levels[-1], row) <= W for row in relation)
        for low, high in zip(levels, levels[1:]):
            for U in high:
                lists = {tuple(D for D in low if D & relation[x]) for x in indices(U)}
                assert len(lists) == 1 and len(lists.pop()) <= W
    for x, row in enumerate(history):
        for D in old:
            if row & D:
                assert D & (current[x] | older[x])
                log['last part'] += 1
                if not D & current[x]:
                    log['older needed'] += 1
        # Count the genuinely distinct old parts needed after each prefix.
        assert hits(old, row) <= 2*W


def counted(G, table):
    return tuple(a ^ sum(bit << y for y, bit in enumerate(row))
                 for a, row in zip(G, table))


def verify_vectors(G, S, B, table, selected, ell, log):
    # Test the data determining the default vector, independently of
    # the partition used by the flipper. No asymptotic constant is assumed.
    P, Q = ordinary(G, B), ordinary(G, S)
    assert set(selected).issubset(Q)
    samples = tuple(single(U) for U in selected)
    sources = [C for C in P if any(C >> x & 1 for x in samples)]
    reps = sum(1 << single(C & S) for C in sources)
    exc = [D for D in P if any(0 < (D & G[x]) < D for x in samples)]
    assert len(exc) <= (ell-1)*len(samples)
    data = {}
    for Z in Q:
        D = next(D for D in P if Z & D)
        no_pure = tuple(C for C in sources if all(G[y] & C not in (0, C)
                                                  for y in indices(Z)))
        for y in indices(Z):
            vector = tuple(table[x][y] for x in samples)
            if D not in exc:
                assert vector == tuple(G[y] >> x & 1 for x in samples)
                continue
            split = tuple(C for C in sources if G[y] & C not in (0, C))
            assert set(no_pure).issubset(split) and len(split) < ell
            key = D, G[y] & reps, split, no_pure
            assert data.setdefault(key, vector) == vector
            log['vector records'] += 1


def game_step(G, A, radius, now, before, table, W, log, source=None):
    n = len(G)
    old = ordinary(G, A)
    bound = sum(W**(a+c) for a in range(radius+1) for c in range(radius))
    for v in range(n):
        first = ball(now, v, radius)
        region = 0
        for z in indices(first):
            region |= ball(before, z, radius-1)
        separate = tuple(D for D in old if D & region)
        assert 1 <= len(separate) <= bound
        if source is not None:
            B, ell = source
            verify_vectors(G, A, B, table, separate, ell, log)
        # Build one symmetric toggle table on actual color classes.
        palette = {}
        for D in old:
            label = (0, D) if D & region else (1, tuple(table[single(D)][single(U)]
                                                        for U in separate))
            palette[label] = palette.get(label, 0) | D
        announcement = list(G)
        for (s, U), (t, Z) in product(palette.items(), repeat=2):
            if s[0] and t[0]:
                continue
            bit = table[single(U)][single(Z)]
            for x in indices(U):
                assert all(table[x][y] == bit for y in indices(Z))
                if bit:
                    announcement[x] ^= Z & ~(1 << x)
        for z in indices(first):
            assert not ball(announcement, z, radius) & ~ball(before, z, radius)
            log['moves'] += 1
        log['announcements'] += 1


def check_output(G, A, B, m, k, ell, radius, log):
    n = len(G)
    full = (1 << n)-1
    W = (ell-1)*(4*k-1)
    history = older = previous_game = (0,)*n
    previous_table = [[a >> y & 1 for y in range(n)] for a in G]
    records = []
    for i in range(m):
        assert A[i+2] & B[i] == A[i+2]
        assert pop(A[i+1]) <= len(ordinary(G, B[i]))
        args = (G, A[i], A[i+1], B[i], k, log, radius, ell)
        H, default = check_layer(*args)
        added = tuple(a & ~b for a, b in zip(H, history))
        history = tuple(a | b for a, b in zip(history, H))
        for x in range(n):
            assert not (history[x] & ~ball(H, x, 3))
            assert not (ball(history, x, radius) & ~ball(H, x, 3*radius))
            for y in range(x):
                if not history[x] >> y & 1:
                    assert (G[x] >> y & 1) == default[x][y]
        records.append(encode(ordinary(G, A[i+1]), added))
        current = counted(G, default)
        last_edge(G, A[i], history, current, older, 3*radius-3, W, log)
        older = current
        game_graph, table = check_layer(*args, direct=True)
        game_step(G, A[i], radius, game_graph, previous_game, previous_table, W, log,
                  (B[i-1], ell) if i else None)
        previous_game, previous_table = game_graph, table
    assert pop(A[m]) < k
    # The first announcement uses the final ordinary partition, also for m=0.
    final_parts = ordinary(G, A[m])
    for U, Z in product(final_parts, repeat=2):
        assert len({previous_table[x][y] for x in indices(U) for y in indices(Z)}) == 1
    assert tuple(a & ~(1 << x) for x, a in enumerate(counted(G, previous_table))) == previous_game
    if not m:
        assert previous_game == (0,)*n and len(final_parts) == n
        log['terminal only'] += 1
    delta = tuple((full ^ (1 << x)) & ~history[x] for x in range(n))
    records.append(encode((full,), delta))
    replay(G, radius, records, W, log)


def trial(G, k, radius, log, shrink=2, split=None):
    ell = k if split is None else split
    # Recompute directly on small graphs, with no access to a growth bound.
    n = len(G)
    p = (n-1).bit_length()
    A = [(1 << n)-1] + [0]*(p+2)
    B = [0]*(p+1)
    R = 3*radius-3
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
            assert spent[i]['split']*ell <= len(P)
            assert spent[i]['support']*k <= sum(min(k, hits(T, D)) for D in P)
            row = next((x for x, a in enumerate(G) if splits(P, a) >= ell), None)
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
                batch, marks = sample(G, D, T, k, split is not None, log)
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
    check_output(G, A, B, m, k, ell, radius, log)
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


def construct(G, radius, log, shrink=None):
    if len(G) <= 1:
        return (len(G),)
    b = 2 if shrink is None else shrink
    ell = 2
    while True:
        k = ell if shrink is None else power_up(b)*ell
        split = None if shrink is None else ell
        if b >= len(G) and shrink is not None:
            check_output(G, [(1 << len(G))-1], [], 0, k, ell, radius, log)
            log['one step'] += 1
            return (len(G),)
        result = trial(G, k, min(radius, len(G)), log, b, split)
        if result is not None:
            assert all(b*y <= x for x, y in zip(result, result[1:]))
            assert len(result) == 1 or b**(len(result)-2) < len(G)
            if split is not None and len(result) > 1:
                log['separated'] += 1
            return result
        assert k <= len(G)
        ell *= 2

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
    # After inserting 0, the sixteen columns have two universal rows
    # and eight disjoint two-point traces. Hitting their pair differences
    # forces at least seven insertions and expiry in the next visit.
    G = graph_of(26, [(x, j) for j in range(1, 17)
                      for x in (0, 17, 18+(j-1)//2)])
    before = log['expiry']
    trial(G, 4, 1, log)
    assert log['expiry'] > before
    construct(graph_of(6, [(1, 4)]), 1, log, 6)
    construct(graph_of(6, [(1, 4)]), 1, log, 1 << 100)
    for r in (1, 2, 3):
        for b in (2, 3, 4, 7):
            construct(graph_of(32, combinations(range(31), 2)), r, log, b)
    assert log['terminal'] == log['accepted']+log['one step'] == 2247
    assert all(log[x] for x in ('separated', 'active', 'terminal only', 'last part',
                                 'vector records', 'moves', 'one step'))
    assert all(log[x] for x in ('batch', 'expiry', 'abort', 'support', 'multi', 'override'))
    print('OK sequence replay, game moves and threshold trials', dict(sorted(log.items())))


sample_controls()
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
        for R in (0, 3, 6, 57):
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
        assert L*(k-1) <= (k-1)*(4*k-1)
        for sample_cap in (1, 32, 2048, 2**30):
            c = (1+Fraction(4*sample_cap, 3))*L
            split = power_up(max(2*L, int(4*H**2*c)+1, int(2*H*c)+1))
            for b in (2, 3, 4, 5, 99, 10**8):
                threshold = power_up(b)*split
                assert Fraction(L, split) <= Fraction(1, 2)
                assert 2*H*c/threshold <= min(eta, Fraction(1, b))
                branching = (split-1)*(4*threshold-1)
                assert branching <= 8*split**2*b
    for r in range(1, 12):
        depth = 3*r-3
        diam = 4
        needed = 2
        for i in range(depth):
            needed = max(needed, 2*(diam+1))
            diam = 2*diam+4
        assert needed == 2**(3*r)-6
        assert depth+1 == 3*r-2 and depth >= 2*r-2
        for W in (1, 7, 15, 100):
            assert sum(W**(a+c) for a in range(r+1) for c in range(r)) <= r*(r+1)*W**(2*r-1)
            assert 1+2*W*sum(W**j for j in range(depth+1)) <= 1+2*(depth+1)*W**(3*r-2)
    # Test the local cap inequality for all three-way losses, including
    # the case where no child receives as many as k batch points.
    for k in range(2, 10):
        for a, b, c in product(range(4*k+1), repeat=3):
            if not 3*k <= a+b+c <= 4*k:
                continue
            gain = sum(min(k, i) for i in (a, b, c))-k
            assert gain >= min(k, a+b+c-max(a, b, c))
    print('OK deletion constants, threshold, backward induction and batch loss')



def locality(G, mark, q, log):
    # Full extension types quantify over ALL witnesses. The locality colors
    # see only near extensions and the indices of wholly covered pieces.
    a = q+2
    n = len(G)
    V = range(n)
    full = (1 << n)-1
    tuples = [t for size in range(1, a+1) for t in product(V, repeat=size)]
    atomic = {}
    colors = {}
    for t in tuples:
        key = (tuple(mark >> x & 1 for x in t),
               tuple((x == y, G[x] >> y & 1) for x, y in combinations(t, 2)))
        colors[t] = atomic.setdefault(key, len(atomic))
    types_all = colors.copy()
    for j in range(q+1):
        dist = 6**j
        balls = [ball(G, x, dist) for x in V]
        # Each ordered pair of colors must prescribe a single full type
        # on far pairs. Also check the one-tuple case at every arity.
        table = {}
        for x in V:
            for y in indices(full ^ balls[x]):
                key = colors[x,], colors[y,]
                log['far pairs'] += 1
                log['reused'] += int(key in table)
                assert table.setdefault(key, types_all[x, y]) == types_all[x, y]
        single_tuple = {}
        for t in colors:
            assert single_tuple.setdefault(colors[t], types_all[t]) == types_all[t]
        if j == q:
            break
        groups = partition(full, lambda x: colors[x,])
        doubled = [ball(G, x, 2*dist) for x in V]
        small, large = [], []
        for group in groups:
            left, pieces = group, []
            while left:
                z = single(left)
                pieces.append(left & doubled[z])
                left &= ~doubled[z]
            if len(pieces) > a:
                large.append(group)
                log['large colors'] += 1
            else:
                small.extend(pieces)
                for piece in pieces:
                    assert all(piece & ~ball(G, x, 4*dist) == 0 for x in indices(piece))
        next_colors, next_types = {}, {}
        local_codes, full_codes = {}, {}
        for t in tuples:
            if len(t) > a-j-1:
                continue
            near = 0
            for x in t:
                near |= balls[x]
            assert all(group & ~near for group in large)
            record = (colors[t], frozenset(colors[t+(z,)] for z in indices(near)),
                      tuple(not piece & ~near for piece in small))
            exact = types_all[t], frozenset(types_all[t+(z,)] for z in V)
            next_colors[t] = local_codes.setdefault(record, len(local_codes))
            next_types[t] = full_codes.setdefault(exact, len(full_codes))
        for x, y in combinations(V, 2):
            if not ball(G, x, 6*dist) >> y & 1:
                for piece in small:
                    assert not (piece & balls[x] and piece & balls[y])
                    far = piece & ~(balls[x] | balls[y])
                    assert bool(far) == bool(piece & ~balls[x] and piece & ~balls[y])
        colors, types_all = next_colors, next_types


def flip_game_lights(G, k, s, log):
    # Least fixed point for winning positions on the whole finite game.
    # A move is legal in the old graph and capture uses the new graph.
    n = len(G)
    full = (1 << n)-1
    toggles = [(i, j) for i in range(k) for j in range(i, k)]
    flips = set()
    for c in product(range(k), repeat=n):
        for mask in range(1 << len(toggles)):
            table = {toggles[i] for i in indices(mask)}
            H = graph_of(n, ((x, y) for x, y in combinations(range(n), 2)
                             if (G[x] >> y & 1) ^ (tuple(sorted((c[x], c[y]))) in table)))
            flips.add(H)
    assert G in flips
    reach = {H: tuple(ball(H, x, s) for x in range(n)) for H in flips}
    isolated = {H: sum(1 << x for x in range(n) if not H[x]) for H in flips}
    win = dict.fromkeys(flips, 0)
    while True:
        ends = {win[H] | isolated[H] for H in flips}
        nxt = {H: sum(1 << x for x in range(n)
                      if any(not reach[H][x] & ~ok for ok in ends)) for H in flips}
        if win == nxt:
            break
        assert all(not win[H] & ~nxt[H] for H in flips)
        win = nxt
    if win[G] == full:
        log['winning'] += 1
        for X in subsets(full):
            for m in range(1, pop(X)):
                lights = max(sum(pop(X & reach[H][x]) <= m for x in indices(X))
                             for H in flips)
                assert lights > m
                log['light tests'] += 1


def short_output_edges(Y, groups, t, log):
    # The test here is identity. Toggling Y with the table constructs H
    # and gives a far prescription at distance 1. Reapply the table to
    # check recovery, including the diagonal convention.
    n = len(Y)
    assert t == 2 and all(pop(x & y) <= 1 for x, y in combinations(Y, 2))
    large = [C for C in groups if pop(C) >= 2*t*t+t]
    discard = sum(C for C in groups if C not in large)
    for C, D in product(large, repeat=2):
        bad = sum(1 << x for x in indices(C) if pop(D & ~Y[x] & ~(1 << x)) < 2*t)
        assert pop(bad) < t
        log['near universal'] += pop(bad)
        discard |= bad
    M = len(groups)
    assert pop(discard) <= M*(2*t*t+t)+M*M*(t-1)
    owner = {x: C for C in groups for x in indices(C)}
    cells = [(C, D) for C in groups for D in groups if C <= D]
    for mask in range(1 << len(cells)):
        table = {cells[j] for j in indices(mask)}
        toggled = [sum(D for D in groups if tuple(sorted((owner[x], D))) in table)
                   & ~(1 << x) for x in range(n)]
        H = tuple(Y[x] ^ toggled[x] for x in range(n))
        for x in range(n):
            assert H[x] ^ toggled[x] == Y[x] and not H[x] >> x & 1
            if discard >> x & 1:
                continue
            for y in indices(Y[x] & ~discard):
                log['retained edges'] += 1
                if toggled[x] >> y & 1:
                    U = list(indices(owner[y] & ~Y[x] & ~(1 << x)))[:t]
                    V = [v for v in indices(owner[x] & ~Y[y] & ~(1 << y)) if v not in U][:t]
                    assert len(U) == len(V) == t
                    u, v = next((u, v) for u in U for v in V if not Y[u] >> v & 1)
                    assert H[x] >> u & H[u] >> v & H[v] >> y & 1
                    log['three needed'] += int(not ball(H, x, 2) >> y & 1)
                assert ball(H, x, 3) >> y & 1
        # For depth one, match centers to disjoint leaves, then verify
        # the center-to-center lift for every untouched adjacent pair.
        branch = [((1 << x) | (1 << (x+10))) for x in range(min(10, n-10))
                  if Y[x] >> (x+10) & 1]
        assert sum(bool(D & discard) for D in branch) <= pop(discard)
        for C, D in combinations(branch, 2):
            if (C | D) & discard:
                continue
            if any(Y[x] & D for x in indices(C)):
                assert ball(H, single(C), 9) & (1 << single(D))
                log['depth one'] += 1


def forward_controls():
    log = Counter()
    for w in range(64):
        G = graph_of(4, (pairs[i] for i in indices(w)))
        for mark in range(16):
            locality(G, mark, 1, log)
        locality(G, w & 15, 2, log)
        for k in (1, 2):
            for s in (1, 2, 3, 9):
                flip_game_lights(G, k, s, log)
    for G in [(0,)*8, graph_of(9, [(i, i+1) for i in range(8)]),
              graph_of(9, [(0, 1), (1, 2), (3, 4), (4, 5)])]:
        locality(G, 0, 2, log)
    X = (1 << 10)-1
    shores = (X, X << 10, 1 << 20)
    matching = [(i, i+10) for i in range(10)]
    short_output_edges(graph_of(21, matching+[(0, j) for j in range(11, 20)]),
                       shores, 2, log)
    short_output_edges(graph_of(21, matching+[(i, i+11) for i in range(9)]),
                       shores, 2, log)
    short_output_edges(graph_of(21, matching), (X | X << 10, 1 << 20), 2, log)
    assert all(log[x] for x in ('reused', 'large colors', 'light tests', 'near universal',
                                 'three needed', 'depth one'))
    print('OK locality, light centers and minor paths', dict(sorted(log.items())))


forward_controls()



def sparse_controls():
    # Decoder on every selected subgraph of K4, keeping any isolated
    # branches. Subdivision vertices live on the same original domain.
    base = graph_of(10, ((v, 4+i) for i, e in enumerate(pairs) for v in e))
    count = 0
    for B in range(16):
        allowed = [i for i, (x, y) in enumerate(pairs) if B >> x & B >> y & 1]
        for I in subsets(sum(1 << (4+i) for i in allowed)):
            decoded = {(x, y) for x, y in combinations(indices(B), 2) if base[x] & base[y] & I}
            assert decoded == {pairs[z-4] for z in indices(I)}
            count += 1
    # Check the cut and peeling step on all graphs of order six meeting
    # the threshold for D=1. This is independent of the subsequent D_i.
    edges = list(combinations(range(6), 2))
    peeled = 0
    for w in range(1 << len(edges)):
        if pop(w) < 12:
            continue
        G = graph_of(6, (edges[i] for i in indices(w)))
        cut_size = [sum(pop(G[x] & ~A) for x in indices(A)) for A in range(64)]
        assert sum(cut_size) == 32*pop(w)
        A = cut_size.index(max(cut_size))
        assert max(cut_size) >= 6
        alive = 63
        while True:
            degrees = {x: pop(G[x] & alive & (~A if A >> x & 1 else A))
                       for x in indices(alive)}
            assert degrees
            if min(degrees.values()) >= 1:
                break
            alive ^= 1 << min(degrees, key=degrees.get)
        peeled += 1

    # An actual local step at i=t-1 for a=p=2, u=t=4. Each S_x is B.
    # Tile the pairs within each half of the 512 leaves by quartets.
    # For each nonzero byte x, x and omega(x) span a four-element
    # additive subgroup. Use all its cosets once per distinct subgroup.
    u = t = 4
    thresholds = [(2*u)**(t-i)*max(4*u*u, t) for i in range(t+1)]
    D, lower = thresholds[-2:]
    assert (D, lower) == (512, 64)
    assert all(thresholds[i] == 2*u*thresholds[i+1] for i in range(t))
    directions = set()
    for x in range(1, 256):
        a, b = x & 85, (x >> 1) & 85
        omega = b | ((a ^ b) << 1)
        directions.add(tuple(sorted((0, x, omega, x ^ omega))))
    assert len(directions) == 85
    Q = [0]*D
    stars = 0
    for direction in sorted(directions):
        for x in range(D):
            block = [x ^ y for y in direction]
            if x != min(block):
                continue
            assert len(set(block)) == u
            for y, z in combinations(block, 2):
                assert not Q[y] >> z & 1
                Q[y] |= 1 << z
                Q[z] |= 1 << y
            stars += 1
            if stars == D:
                # With |A|=|B|=D these stars have no repeated pair and average 4.
                assert 2*u*stars >= 2*(stars+D)
                assert sum(map(pop, Q)) == stars*u*(u-1)
    assert stars == 10880
    for y in range(D):
        expected = ((1 << 256)-1) << (256*(y//256))
        assert Q[y] == expected ^ (1 << y)
    # Q is two disjoint cliques. Any four leaves contain a used pair.
    # Continue with identical failed rows, represented by their multiplicity.
    failed = stars+1
    A = stars+failed
    assert 2*stars < A and A >= D
    sizes = [failed if pop(Q[y]) >= lower else 0 for y in range(D)]
    assert sum(z > 0 for z in sizes) >= D//2
    assert 4*sum(sizes) > A*D and sum(map(pop, Q)) <= u*(u-1)*A
    y = next(i for i in range(D) if sizes[i] > pop(Q[i]))
    prior = set(range(D, D+t-1))
    new_B = set(indices(Q[y]))
    assert y not in new_B and prior.isdisjoint(new_B | {y})
    assert sizes[y] > len(new_B) >= lower >= t and len(prior | {y}) == t
    assert all(z in range(D+t-1) for z in new_B | prior | {y})
    assert count == 113 and peeled == 576
    print('OK sparsification:', count, 'marked subgraphs,', peeled, 'cuts,',
          stars, 'pair-disjoint stars, descent', (D, len(new_B), lower))


sparse_controls()



def boundary_controls():
    # A saturating reader must leave even an unaddressable suffix untouched.
    def read(stream, n):
        a = 0
        for digit in stream:
            if digit == '#':
                return a
            a = min(n, 2*a+int(digit))
            if a == n:
                return a
        raise AssertionError('unsaturated stream without a delimiter')

    def no_suffix(n):
        yield from bin(n)[2:]
        raise AssertionError('read beyond saturation')

    for n in range(2, 66):
        assert read(no_suffix(n), n) == n
        for x in list(range(1, 2*n+1))+[1 << 1000]:
            assert read(iter(bin(x)[2:]+'#'), n) == min(x, n)

    # The five-vertex reversal needs the PREVIOUS relation to see
    # the old part of vertex 2 from 4. Then test a later transition
    # with a sixth vertex so the first resolution is two levels old.
    log = Counter()
    G = graph_of(5, [(1, 2), (1, 3), (3, 4)])
    H, beta = check_layer(G, 31, 9, 1, 3, log)
    F, gamma = check_layer(G, 9, 1, 0, 3, log)
    history = tuple(a | b for a, b in zip(H, F))
    for R in (0, 3):
        last_edge(G, 9, history, counted(G, gamma), counted(G, beta), R, 22, log)
    assert log['older needed'] and H[4] & 4 and not F[4] & 4
    G = G+(0,)
    H, _ = check_layer(G, 63, 41, 33, 3, log)
    assert H[4] & 4
    # At the next level all-zero defaults are certified by isolate 5
    # in the coarse non-singleton, and after that by isolate 0.
    for B, isolate in ((1, 5), (0, 0)):
        for D in ordinary(G, B):
            if D & 4:
                assert D >> isolate & 1 and G[isolate] == 0
                assert all(not G[x] >> isolate & 1 for x in indices(D))
    history = tuple(a | b for a, b in zip(H, G))
    assert not G[4] & 4 and history[4] & 4
    assert G[4] & next(D for D in ordinary(G, 33) if D & 4)
    last_edge(G, 33, history, G, G, 3, 22, log)

    # Exercise every selection of source parts on a pure override
    # and on a large-large cell, with unequal split and support caps.
    for G, S, B, k, ell in [
        (graph_of(16, [(0, i) for i in range(1, 4)] +
                  [(i, j) for i in range(1, 4) for j in range(5, 16) if (i, j) != (1, 5)]),
         67, 1, 3, 2),
        (graph_of(48, [(i, j) for i, j in combinations(range(48), 2)
                       if i//24 == j//24 or j-i == 24]), 0, 1 | (1 << 24), 5, 3)]:
        if not S:
            S = sum(1 << single(D) for D in ordinary(G, B))
        A = (1 << len(G))-1
        Q = ordinary(G, S)
        _, table = check_layer(G, A, S, B, k, log, 2, ell, True)
        for size in range(1, len(Q)+1):
            for selected in combinations(Q, size):
                verify_vectors(G, S, B, table, selected, ell, log)
                log['selections'] += 1
    assert log['override'] and log['vector records']
    print('OK saturated streams, last-edge reversals and direct game vectors',
          dict(sorted(log.items())))


boundary_controls()


witnesses_and_falsifiers()
further_controls()
numerical_controls()
print('PASS all finite controls')
