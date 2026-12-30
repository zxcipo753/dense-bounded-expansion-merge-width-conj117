"""Deterministic finite checks for main.tex, using only the standard library.

The first block adapts the staged pilot. All data and procedures are local to
this file. Bounds for arbitrary orders are proved in the accompanying text.
"""
from collections import Counter
from fractions import Fraction
from math import comb
from random import Random
from functools import lru_cache
from itertools import combinations, product

assert __debug__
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
    p = (3, 12)
    prior = 1 << pairs.index((0, 3))
    assert admissible(E, p, prior)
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
    # Every pair of maps on three original vertices, including all overlaps.
    # Then use disjoint witnesses for all edges of a complete 3 by 3 example.
    maps = list(product(range(3), repeat=3))
    dense = tuple(product(range(3), range(3, 6)))
    cases = [(a, b) for a in maps for b in maps]
    cases += [(tuple(range(6)) + tuple(i for i, j in dense),
               tuple(range(6)) + tuple(j for i, j in dense))]
    top = 0
    for f, g in cases:
        U, Z = set(f), set(g)
        witness = {(f[v], g[v]): v for v in range(len(f))}
        good = [(a, b, v) for (a, b), v in witness.items()
                if v not in U | Z and a != b]
        assert len(witness) - len(good) <= 2 * (len(U) + len(Z))
        cuts = []
        for left in subsets(sum(1 << z for z in U | Z)):
            cuts.append([(a, b, v) for a, b, v in good
                         if left >> a & 1 and not left >> b & 1])
        assert 4 * sum(map(len, cuts)) == len(good) * len(cuts)
        keep = max(cuts, key=len)
        top = max(top, len(keep))
        L = {a for a, b, v in keep}
        R = {b for a, b, v in keep}
        W = {v for a, b, v in keep}
        assert L.isdisjoint(R) and (L | R).isdisjoint(W)
        # Decode without using the list of triples.
        inc = {(v, z) for v in W for z in L | R
               if (z in L and z == f[v]) or (z in R and z == g[v])}
        spaces = [{a for w, a in inc if w == v} for v in W]
        assert all(len(q) == 2 for q in spaces)
        assert all(len(p & q) < 2 for p, q in combinations(spaces, 2))
        minor = {(a, b) for a in L for b in R
                 if any((v, a) in inc and (v, b) in inc for v in W)}
        assert minor == {(a, b) for a, b, v in keep}
    assert top == 9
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
        sum_kept = 0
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
                sum_kept += len(group)
        assert sum_kept * (1 << (4 * e + 2)) >= u * (1 << len(rows))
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
    # Check polynomial coefficients of p g'(p) and the deletion expression.
    # Multiplying by p after differentiation preserves each monomial degree.
    powers = [[0] * 4 for _ in cube]
    for b in cube:
        a = pop(b)
        for j in range(4 - a):
            powers[b][a+j] = (-1) ** j * comb(3-a, j)
    for sizes, edges in table:
        for h in range(1, 9):
            g = [max(x-h, 0) for x in sizes]
            drops = [sum(g[b]-g[b ^ (1 << z)] for z in indices(b))
                     for b in cube]
            assert all(0 <= drops[b] <= edges[b] * (sizes[b] > h)
                       for b in cube)
            for j in range(4):
                assert sum((j*g[b]-drops[b])*powers[b][j] for b in cube) == 0
    # Summing these identities is exact for groups. Test the threshold on
    # every pair of families with the least integral incidence cap D.
    for f in cube_families:
        for g in cube_families:
            sizes, other, merged = table[f][0], table[g][0], table[f | g][0]
            for b in range(1, 8):
                a, c, total = sizes[b], other[b], merged[b]
                cap = max(1, (a+c+total+1)//(total+2))
                active = int(a > 2*cap) + int(c > 2*cap)
                assert active <= total
    # Witness for loss after removing the active-key cutoff.
    assert sum(Fraction(1, j) for j in range(1, 65)) > 4
    print('OK map extraction, 256 cube families, 65536 grouped pairs, exact derivative')


cube_families = range(256)
check_maps()
check_projection()


def matrix_rows(word, h, w):
    return tuple((word >> (w*i)) & ((1 << w)-1) for i in range(h))


def transpose(rows, w):
    return tuple(sum(((a >> j) & 1) << i for i, a in enumerate(rows))
                 for j in range(w))


def reach15(rows, cols, bit):
    # Alternating matrix multiplication in the Boolean semiring.
    lm, rm = (1 << len(rows))-1, (1 << len(cols))-1
    rr = [a if bit else rm ^ a for a in rows]
    cc = [a if bit else lm ^ a for a in cols]
    images = []
    for first in rr:
        hit = first
        for _ in range(7):
            back = 0
            for j in indices(hit):
                back |= cc[j]
            new = hit
            for i in indices(back):
                new |= rr[i]
            if new == hit:
                break
            hit = new
        images.append(hit)
    return images


def usable_color(rows, cols, bit):
    present = (1 << len(rows))-1 if not bit else 0
    need = sum(1 << j for j, col in enumerate(cols) if col != present)
    return all(x in (0, need) for x in reach15(rows, cols, bit))


def matrix_audit():
    # All 4x4 matrices, both colors, every single row/column representative.
    mode = Counter()
    h = w = 4
    ones = (1 << w)-1
    for word in range(1 << 16):
        rows = matrix_rows(word, h, w)
        cols = transpose(rows, w)
        usable = [b for b in (0, 1) if usable_color(rows, cols, b)]
        if not usable:
            mode['board'] += 1
            assert len(set(rows)) == len(set(cols)) == 2
            assert all(a in (rows[0], rows[0] ^ ones) for a in rows)
            for i, j in product(range(h), range(w)):
                # The two sampled bits and their intersection determine all.
                assert all((a ^ rows[i]) in (0, ones) and
                           (a ^ rows[i]) == (ones if (a ^ rows[i]) >> j & 1 else 0)
                           for a in rows)
        else:
            mode[len(usable)] += 1
        for line in (rows, cols):
            for i, a in enumerate(line):
                if a in (0, ones):
                    assert (a == ones) in usable
                    # Any agreeing position connects through this pure one.
                    for other in line:
                        for j in range(4):
                            if (other ^ a) >> j & 1 == 0:
                                assert (other >> j & 1) == (a == ones)
    assert mode['board'] == 2 * 7 * 7
    # Long red path, three components, and two components with a blue bridge.
    for rows, w in [([3 << i for i in range(16)], 17),
                    ([1, 2, 4], 3), ([1, 3, 4], 3)]:
        cols = transpose(rows, w)
        assert not usable_color(rows, cols, 1) and usable_color(rows, cols, 0)
    print('OK 65536 rectangles, exceptional checkerboards', mode['board'])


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


def bounded_rectangle(rows, cols):
    # Directly compute the short-walk tables. Pick red first when possible.
    for bit in (1, 0):
        if usable_color(rows, cols, bit):
            return bit
    return None


def cells_and_errors(G, B, S, T, k, w0, log):
    n = len(G)
    P, Q = ordinary(G, B), ordinary(G, S)
    assert refines(T, Q) and refines(Q, P) and all(C & S for C in P)
    H = [0] * n
    assigned = [[None]*n for _ in range(n)]
    for C in P:
        c = single(C & S)
        for D in P:
            if C > D:
                continue
            d = single(D & S)
            rows = matrix(G, C, D)
            cols = transpose(rows, pop(D))
            paths = [reach15(rows, cols, color) for color in (0, 1)]
            choices = []
            for X, Y in ((C, D), (D, C)):
                if hits(T, Y) > 4*w0:
                    major = {int(hits(T, Y & G[x]) >= k) for x in indices(X)}
                    assert len(major) == 1
                    choices.append(major.pop())
                    log['large'] += 1
            if choices:
                assert len(set(choices)) == 1
                base = choices[0]
            else:
                base = bounded_rectangle(rows, cols)
            if base is None:
                log['board'] += 1
            xx = {x: i for i, x in enumerate(indices(C))}
            yy = {y: j for j, y in enumerate(indices(D))}
            for U in Q:
                if not C & U:
                    continue
                for Z in Q:
                    if not Z & D:
                        continue
                    forced = {int(bool(G[x] & D)) for x in indices(U)
                              if G[x] & D in (0, D)}
                    forced.update(int(bool(G[y] & C)) for y in indices(Z)
                                  if G[y] & C in (0, C))
                    assert len(forced) <= 1
                    if forced:
                        b = forced.pop()
                        if b != base:
                            log['override'] += 1
                    elif base is None:
                        b = G[single(U)] >> single(Z) & 1
                        assert all((G[x] & Z) == b * Z for x in indices(U))
                    else:
                        b = base
                    for x, y in product(indices(U), indices(Z)):
                        assert assigned[x][y] in (None, b)
                        assigned[x][y] = assigned[y][x] = b
                        if (G[x] >> y & 1) != b:
                            log['walks'] += 1
                            assert paths[b][xx[x]] >> yy[y] & 1
                            if x != y:
                                H[x] |= 1 << y
                                H[y] |= 1 << x
                            assert G[x] & D not in (0, D)
                            assert G[y] & C not in (0, C)
    assert all(None not in a for a in assigned)
    assert all(hits(T, a) <= 4*k*w0 for a in H)
    return tuple(H), assigned


def ball(H, x, radius):
    seen = 1 << x
    for _ in range(radius):
        old = seen
        for v in indices(old):
            seen |= H[v]
        if old == seen:
            break
    return seen


def check_layer(G, A, S, B, k, w0, log, R=15):
    assert B & S == B and S & A == S
    P, T = ordinary(G, B), types(G, A, R)[-1]
    for x, a in enumerate(G):
        assert splits(P, a) < k
        for D in P:
            assert min(hits(T, D & a), hits(T, D & ~a)) < k
            if D >> x & 1:
                for y in indices(D):
                    assert hits(T, a ^ G[y]) <= w0
    H, assignments = cells_and_errors(G, B, S, T, k, w0, log)
    levels = types(G, A, R)
    W = max(hits(T, a) for a in H)
    for low, high in zip(levels, levels[1:]):
        for U in high:
            options = {tuple(D for D in low if D & (H[x] | (1 << x)))
                       for x in indices(U)}
            assert len(options) == 1 and len(options.pop()) <= W+1
        if low == high:
            break
    for x in range(len(G)):
        assert hits(levels[0], ball(H, x, R)) <= (W+1)**R
    return H, assignments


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
            L = types(G, A, 15)
            for S in subsets(A):
                if not S:
                    continue
                assert all(refines(a, b) for a, b in zip(L, types(G, S, 15)))
                for B in subsets(S):
                    if not all(C & S for C in ordinary(G, B)):
                        continue
                    H, defaults = check_layer(G, A, S, B, 5, 4, log)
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
                                assert ball(forced, x, 15) >> y & 1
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
    check_layer(G, A, S, B, 5, 4, log)
    assert min(log[v] for v in ('large', 'layers', 'reversals', 'walks', 'override')) > 0
    print('OK partitions and walks', dict(sorted(log.items())))


layer_enumeration()


class GrowingSample:
    """Small-instance implementation of Lemma 4. All samples are checked."""
    def __init__(self, graph, k, log):
        self.G = graph
        self.k = k
        self.Y = self.X = self.M = 0
        self.boxes = {}
        self.log = log
        self.stopped = self.started = self.reps = 0

    def install(self, D, batch):
        if not D & self.M:
            self.M |= D & -D
            self.reps += 1
        if not batch and pop(D) >= 8*self.k:
            self.started += 1
            self.log['batch'] += 1
            batch = sum(1 << i for i in list(indices(D))[:8*self.k])
            family = {(x ^ y) & batch for x, y in combinations(set(self.G), 2)}
            large = {b for b in family if 4*pop(b) >= pop(batch)}
            # A deterministic transversal is sufficient here.
            while large:
                best = max(indices(batch), key=lambda x: sum(a >> x & 1 for a in large))
                self.M |= 1 << best
                large = {b for b in large if b & self.M == 0}
            assert all(4*pop(b) < pop(batch) or b & self.M for b in family)
        self.boxes[D] = batch

    def update(self, Y):
        k, G = self.k, self.G
        assert self.Y & Y == self.Y
        if self.Y == Y:
            return self.M
        self.Y = Y
        old = self.boxes
        self.boxes = {}
        for D in partition(Y, lambda y: G[y] & self.X):
            attached = [b for a, b in old.items() if D & a]
            assert len(attached) <= 1
            self.install(D, sum(attached))
        while True:
            for x, row in enumerate(G):
                if any(min(pop(D & row), pop(D & ~row)) >= k for D in self.boxes):
                    self.log['balanced X'] += 1
                    break
                if splits(self.boxes, row) >= k:
                    self.log['split X'] += 1
                    break
            else:
                break
            assert self.X >> x & 1 == 0
            self.X |= 1 << x
            for D in list(self.boxes):
                if D & row in (D, 0):
                    continue
                batch = self.boxes.pop(D)
                small, big = sorted((D & row, D & ~row), key=pop)
                if batch and pop(batch & big) < 4*k:
                    self.log['stopped'] += 1
                    self.stopped += 1
                    batch = 0
                self.install(big, batch)
                self.install(small, 0)
            assert set(self.boxes) == set(partition(Y, lambda y: G[y] & self.X))
        m = pop(Y)
        assert self.reps <= len(self.boxes)
        assert self.stopped * (2*k) <= m
        assert (self.started - self.stopped) * 4*k <= m
        assert k*pop(self.X) <= m + len(self.boxes)
        assert self.M & ~Y == 0
        for x, y in combinations(set(G), 2):
            if (x ^ y) & self.M == 0:
                assert pop((x ^ y) & Y) <= 16*k*k
                for D in self.boxes:
                    if pop(D) >= 8*k:
                        assert pop((x ^ y) & D) < 2*k
        return self.M


def run_closure(G, k, log, radius=1):
    # Parameters here are deliberately small. Check the raw charges, even
    # when the sufficient numerical bound on k for geometric decay is absent.
    n = len(G)
    A = [(1 << n)-1] + [0]*(n+2)
    B = [0]*(n+1)
    Y = [0]*(n+1)
    sampling = [GrowingSample(G, k, log) for _ in B]
    spent = [Counter() for _ in B]
    stable = [None for _ in B]
    depth = 15*radius

    def add(i, mask, cause):
        spent[i][cause] += pop(mask & ~B[i])
        B[i] |= mask
        A[i+1] |= mask

    def cap(T, P):
        return sum(min(k, hits(T, D)) for D in P)

    while True:
        for i in range(n, -1, -1):
            B[i] |= A[i+2]
            A[i+1] |= B[i]
            A[i] |= A[i+1]
        for i in range(n+1):
            if pop(A[i]) < k:
                break
            signature = (A[i], A[i+1], B[i])
            if stable[i] == signature:
                continue
            T = types(G, A[i], depth)[-1]
            for D in T:
                if not D & Y[i]:
                    Y[i] |= D & -D
            assert pop(Y[i]) == len(T)
            M = sampling[i].update(Y[i])
            if M & ~B[i]:
                add(i, M, 'sample')
                break
            P = ordinary(G, B[i])
            for x, row in enumerate(G):
                if splits(T, row) >= k:
                    new = types(G, A[i] | (1 << x), depth)[-1]
                    assert len(new) >= len(T)+k
                    add(i, 1 << x, 'T')
                    break
                if splits(P, row) >= k:
                    new = ordinary(G, B[i] | (1 << x))
                    assert len(new) >= len(P)+k
                    add(i, 1 << x, 'P')
                    break
                if any(min(hits(T, row & D), hits(T, ~row & D)) >= k for D in P):
                    newT = types(G, A[i] | (1 << x), depth)[-1]
                    newP = ordinary(G, B[i] | (1 << x))
                    assert cap(newT, newP) >= cap(T, P)+k
                    add(i, 1 << x, 'cap')
                    break
            else:
                missing = [D for D in P if not D & A[i+1]]
                if missing:
                    A[i+1] |= missing[0] & -missing[0]
                    spent[i]['rep'] += 1
                    break
                stable[i] = signature
                continue
            break
        else:
            break
        if pop(A[i]) < k:
            break

    history = (0,)*n
    seen = 0
    for i in range(n+1):
        if pop(A[i]) < k:
            break
        seen += 1
        assert A[i+2] & B[i] == A[i+2]
        P = ordinary(G, B[i])
        T = types(G, A[i], depth)[-1]
        charges = spent[i]
        log.update(charges)
        assert charges['T']*k <= len(T)
        assert charges['P']*k <= len(P)
        assert charges['cap']*k <= cap(T, P)
        assert charges['rep'] <= len(P)
        assert pop(B[i]) <= pop(A[i+2])+sum(charges.values())-charges['rep']
        assert pop(A[i+1]) <= pop(B[i])+len(P)
        assert max(splits(T, a) for a in G) < k
        H, defaults = check_layer(G, A[i], A[i+1], B[i], k, 16*k*k+2*k, log, depth)
        log['old extras'] += sum(pop(a & ~b) for a, b in zip(history, H)) // 2
        history = tuple(a | b for a, b in zip(history, H))
        for x in range(n):
            assert not (ball(history, x, radius) & ~ball(H, x, depth))
            for y in range(x):
                if not history[x] >> y & 1:
                    assert (G[x] >> y & 1) == defaults[x][y]
    assert seen
    log['steps'] += seen
    log['multi'] += int(seen >= 2)
    return tuple(pop(a) for a in A[:seen+1])


def stress_construction():
    log = Counter()
    rng = Random(18065)
    for n in (32, 48, 76):
        cycle = graph_of(n, [(i, (i+1) % n) for i in range(n)])
        random_graph = graph_of(n, (e for e in combinations(range(n), 2)
                                    if rng.randrange(2)))
        for graph in (cycle, random_graph):
            sampler = GrowingSample(graph, 4, log)
            for count in range(32, n+1, 4):
                sampler.update((1 << count)-1)
    # Ordered artificial cuts force a balanced split followed by batch expiry.
    G = graph_of(36, [(0, i) for i in range(1, 17)] + [(1, i) for i in range(2, 10)])
    GrowingSample(G, 4, log).update((1 << 36)-1)
    assert log['stopped'] > 0
    for n in (14, 24, 34):
        half = n//2
        dense = [(i, j+half) for i in range(half) for j in range(half) if i <= j]
        trees = [((i-1)//2, i) for i in range(1, n)]
        stripes = [(i, j) for i, j in combinations(range(n), 2)
                   if (i // 3 + j // 3) % 4 < 2]
        for edges_ in (dense, trees, stripes):
            k = 8 if edges_ == stripes else 9
            counts = run_closure(graph_of(n, edges_), k, log, 2)
            assert counts[-1] < k and all(y*2 <= x for x,y in zip(counts,counts[1:]))
    for _ in range(20):
        n = 22
        blocks = [rng.randrange(6) for _ in range(n)]
        base = [rng.randrange(2) for _ in range(36)]
        edges_ = [(i, j) for i, j in combinations(range(n), 2)
                  if base[6*min(blocks[i], blocks[j])+max(blocks[i], blocks[j])]
                  ^ (rng.randrange(24) == 0)]
        counts = run_closure(graph_of(n, edges_), 8, log)
        assert counts[-1] < 8 and counts[1] * 2 <= counts[0]
    assert log['multi'] and log['sample'] and log['balanced X']
    print('OK growing samples and closure', dict(sorted(log.items())))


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
    # A single representative need not control the majority.
    assert 0 & 1 == 1022 & 1 and pop(0 ^ 1022) == 9
    # Reversed ordered values become two common neighbors if the target
    # roles are identified. The ordered cut in Lemma 1 avoids the four-cycle.
    ordered = [(0, 1), (1, 0)]
    assert len(set(ordered)) == 2 and len(set(map(frozenset, ordered))) == 1
    # The first layer uses B={0}, S={0,1}. On passing to {0}, the old
    # exception 12 is replaced in the static graph by the walk 1,3,2.
    log = Counter()
    G = graph_of(4, [(0, 1), (0, 2), (0, 3), (1, 2)])
    H, _ = check_layer(G, 15, 3, 1, 5, 4, log)
    F, _ = check_layer(G, 3, 1, 0, 5, 4, log)
    assert H == (0, 4, 2, 0) and F == (0, 8, 8, 6)
    assert ball(F, 1, 1) & 4 == 0 and ball(F, 1, 2) & 4
    # Delete the two-level containment condition. Here the first cell
    # {0,2} x {3} is genuinely mixed, and the negative pair 23 disappears.
    G = graph_of(5, [(0, 1), (0, 2), (0, 3), (1, 2)])
    H, _ = check_layer(G, 31, 18, 16, 6, 5, log)
    F, _ = check_layer(G, 18, 2, 0, 6, 5, log)
    assert 5 in ordinary(G, 18) and 8 in ordinary(G, 18)
    assert G[0] & 8 and not G[2] & 8
    assert H == (0, 8, 8, 6, 0) and F == (8, 0, 0, 1, 0)
    assert H[2] & 8 and ball(F, 2, 15) == 4
    # k far below the stated bound can make the full closure stall.
    assert run_closure(graph_of(4, pairs), 2, Counter()) == (4, 4, 4, 4, 3, 2)
    for n, k, tail in ((24, 5, (22, 20, 16, 12, 8)),
                       (34, 8, (32, 28, 24, 20, 16, 12, 8))):
        h = n//2
        half = graph_of(n, [(i, j+h) for i in range(h) for j in range(i, h)])
        sizes = run_closure(half, k, Counter(), 2)
        assert sizes == (n,)*(n+2-len(tail)) + tail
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


def numerical_and_diagonal_controls():
    for d in range(5):
        D = 2 + 4*d
        c = 1
        for j in range(1, 9):
            edge_bound = (1 << (4*j+3)) * (D+1)*c
            c = (1 << (4*j+4)) * (D+1)*c + 2*D
            assert c == 2*edge_bound + 2*D
            for log_value in (0, 1, 5, 20):
                for m, n in ((0, 1), (1, 0), (1, 20), (20, 1), (7, 12)):
                    integrated = (edge_bound*(1+log_value)**(j-1)
                                  * (2*m + n*log_value) + 2*D*n)
                    assert integrated <= c*(m+n)*(1+log_value)**j
    # Exact inequalities in the sample, charge and backward-induction bounds.
    for L in list(range(2, 31)) + [10**3, 10**9]:
        s = 32
        while (1 << (s//8)) <= 2*L*L*(2*s+1)**2:
            s += 8
        assert Fraction(16, s) <= Fraction(1, 2)
        assert 2*L*L*(2*s+1)**2 < 1 << (s//8)
        H = 2*(1+L)
        C = (3*L+s)*L + 2*L
        k = max(4*L, 4*H**2*C)
        eta = Fraction(1, 2*H)
        assert Fraction(1+L, 1) / (1-Fraction(L, k)) <= H
        assert Fraction(H*C, k) / (1-H*eta) <= eta < Fraction(1, 2)
        for d in (0, 1, 2, 10, 100):
            e = 2*d + 3
            R = 15*L
            b0, b1 = 2*R+4, 100*(R+e+2)
            assert b1 >= max(b0, 2*R+3*e+10, 10*e+21)
            assert 2*(d+2) == e+1 and d+2-1 > d
    # Synthetic budget profiles distinguish arbitrarily long prefixes from
    # one infinite branch. Coordinates are nondecreasing in the budget.
    def cap(m, n, b):
        return m if b <= m else n
    for n in range(2, 65):
        for m in range(2, n+1):
            profile = [cap(m, n, i) for i in range(2, n+2)]
            assert profile == sorted(profile)
            assert cap(m, n, m) == m and cap(m, n, m+1) == n
            for d in range(m, n+1):
                assert cap(m, n, d+1) == n
    # Adding a vertex to a marked set can produce three children.
    # Deleting tags entirely cannot count per-key contributions.
    assert len(ordinary(graph_of(3, [(0, 1)]), 1)) == 3
    assert sum(len({0}) for _ in range(9)) == 9 > len({0})
    print('OK exact sample and size constants, rank and diagonal controls')


witnesses_and_falsifiers()
numerical_and_diagonal_controls()
print('PASS all finite controls')
