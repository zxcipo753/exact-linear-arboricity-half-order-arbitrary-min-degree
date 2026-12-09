#!/usr/bin/env python3
"""Finite certificates for linear arboricity. Run with OMP_NUM_THREADS=1.

Only the Python standard library is required. All graph edges are unordered
pairs of distinct integer vertices. The asymptotic results are analytic.
"""

import itertools
import os
import random
import resource
import signal
import sys
import time
from collections import Counter, defaultdict, deque
from fractions import Fraction


def edge(u, v):
    assert u != v
    return (min(u, v), max(u, v))


def path_edges(seq):
    assert len(seq) == len(set(seq)), "a displayed path repeats a vertex"
    return {edge(u, v) for u, v in zip(seq, seq[1:])}


def degrees(edges):
    return Counter(v for e in edges for v in e)


def adjacency(edges):
    result = defaultdict(set)
    for u, v in edges:
        result[u].add(v)
        result[v].add(u)
    return result


def component_sets(edges):
    adj = adjacency(edges)
    remaining = set(adj)
    pieces = []
    while remaining:
        seed = remaining.pop()
        seen = {seed}
        stack = [seed]
        while stack:
            u = stack.pop()
            for v in adj[u] & remaining:
                remaining.remove(v)
                seen.add(v)
                stack.append(v)
        pieces.append(seen)
    return pieces


def assert_forest(edges):
    degree = degrees(edges)
    assert all(value <= 2 for value in degree.values())
    assert all(any(degree[v] == 1 for v in part) for part in component_sets(edges))


def completion(n, original, d, t):
    assert d >= 9 and d % 2 and isinstance(t, int) and 1 <= t < (d + 1) // 2
    assert all(0 <= u < v < n for u, v in original)
    deg = degrees(original)
    assert max(deg.values(), default=0) <= d
    full = original | {(n + u, n + v) for u, v in original}
    banks = []
    for first in range(0, n, t):
        base = 2 * n + len(banks) * (d + 1)
        bank = set(range(base, base + d + 1))
        banks.append(bank)
        full.update(itertools.combinations(sorted(bank), 2))
        for j, v in enumerate(range(first, min(first + t, n)), 1):
            for a in range(d - deg[v]):
                u, w = base + a, base + (a + j) % (d + 1)
                full.remove(edge(u, w))
                for added in (edge(v, u), edge(n + v, w)):
                    assert added not in full
                    full.add(added)
    size = 2 * n + (d + 1) * ((n + t - 1) // t)
    assert degrees(full) == Counter({v: d for v in range(size)})
    assert {e for e in full if e[1] < n} == original
    assert {(u - n, v - n) for u, v in full if n <= u <= v < 2 * n} == original
    assert not any(u < n <= v < 2 * n for u, v in full)
    adj = adjacency(full)
    for bank in banks:
        assert all(len(adj[v] - bank) <= 2 * t for v in bank)
        # Arithmetic for possible shore sizes, independent of the actual adjacencies.
        for a in range(d + 2):
            for b in range(d + 2 - a):
                if a and b:
                    assert min(a + 2 * t, b + 2 * t) <= (d + 1) / 2 + 2 * t
                elif a or b:
                    assert 2 * t <= (d + 1) / 2 + 2 * t
    return size


def finite_forest_cover(graph, k):
    """Find a certificate on small irregular inputs, then verify it independently."""
    degree = degrees(graph)
    seq = sorted(graph, key=lambda e: (-(degree[e[0]] + degree[e[1]]), e))
    parts = [set() for _ in range(k)]

    # Keep independent checks separate from the search heuristics.
    def search(index):
        if index == len(seq):
            return True
        u, v = seq[index]
        empty = False
        for part in parts:
            if not part:
                if empty:
                    continue
                empty = True
            deg = degrees(part)
            if deg[u] >= 2 or deg[v] >= 2:
                continue
            if any(u in comp and v in comp for comp in component_sets(part)):
                continue
            part.add((u, v))
            if search(index + 1):
                return True
            part.remove((u, v))
        return False

    assert search(0)
    assert set.union(*parts) == graph and sum(map(len, parts)) == len(graph)
    for part in parts:
        assert_forest(part)


def test_completion():
    rng = random.Random(41)
    tested = 0
    covers = 0
    sizes = []
    for n, max_deg in ((15, 9), (17, 10), (23, 15), (18, 11)):
        star = {edge(0, v) for v in range(1, max_deg + 1)}
        clique = set(itertools.combinations(range(max_deg + 1), 2))
        random_edges = set(star)
        deg = degrees(star)
        candidates = list(itertools.combinations(range(1, n), 2))
        rng.shuffle(candidates)
        for u, v in candidates:
            if deg[u] < max_deg and deg[v] < max_deg and rng.random() < 0.28:
                random_edges.add((u, v))
                deg.update((u, v))
        d = max_deg if max_deg % 2 else max_deg + 1
        for graph in (star, clique, random_edges):
            sizes.append(completion(n, graph, d, max(1, d // 8)))
            assert max(degrees(graph).values()) == max_deg and 2 * max_deg > n
            tested += 1
    for n, max_deg in ((7, 4), (8, 5), (9, 5), (9, 6)):
        graph = {edge(0, v) for v in range(1, max_deg + 1)}
        deg = degrees(graph)
        for u, v in itertools.combinations(range(1, n), 2):
            if deg[u] < max_deg and deg[v] < max_deg and rng.random() < 0.38:
                graph.add((u, v))
                deg.update((u, v))
        finite_forest_cover(graph, (max_deg + 2) // 2)
        covers += 1
    return tested, covers, max(sizes)


def test_multiple_shifts():
    """Exercise extreme deficits, simultaneous shifts, and a partial final batch."""
    sizes = []
    for d, t, n in ((9, 4, 11), (11, 5, 13), (17, 2, 19)):
        star = {edge(0, leaf) for leaf in range(1, d + 1)}
        clique = set(itertools.combinations(range(d + 1), 2))
        orders = [completion(n, graph, d, t) for graph in (star, set(), clique)]
        assert len(set(orders)) == 1
        sizes.append(orders[0])
    assert sizes == [52, 62, 218]
    return 3 * len(sizes), sizes


def bounded_bfs(adj, start, goal, banned):
    queue = deque([start])
    parent = {start: None}
    while queue:
        u = queue.popleft()
        if u == goal:
            path = []
            while u is not None:
                path.append(u)
                u = parent[u]
            return path[::-1]
        for v in sorted(adj[u] - banned - parent.keys()):
            parent[v] = u
            queue.append(v)
    raise AssertionError("connector unavailable on the test instance")


def balanced_fictive(ground, support, first, last, A):
    """Build the directed closing path first -> last using exactly the omissions."""
    omitted = ground - support
    by_shore = {
        bit: sorted(v for v in omitted if (v in A) == bit) for bit in (True, False)
    }
    route = [first]
    for _ in range(len(omitted)):
        route.append(by_shore[route[-1] not in A].pop())
    route.append(last)
    assert all((u in A) != (v in A) for u, v in zip(route, route[1:]))
    assert set(route[1:-1]) == omitted and len(set(route)) == len(route)
    return route


def spanning_test_path(adj, vertices, start, end, A, rng):
    """Insert pairs of opposite-shore vertices into a short path on a dense test graph."""
    for _ in range(100):
        left = sorted((vertices & A) - {start, end})
        right = sorted((vertices - A) - {start, end})
        rng.shuffle(left)
        rng.shuffle(right)
        if (start in A) == (end in A):
            pool = right if start in A else left
            common = next((v for v in pool if v in adj[start] & adj[end]), None)
            if common is None:
                continue
            pool.remove(common)
            route = [start, common, end]
        elif end in adj[start]:
            route = [start, end]
        else:
            # Start with a real three-edge connector.
            one, two = (right, left) if start in A else (left, right)
            connector = next(
                (
                    (u, v)
                    for u in one
                    if u in adj[start]
                    for v in two
                    if v in adj[u] & adj[end]
                ),
                None,
            )
            if connector is None:
                continue
            u, v = connector
            one.remove(u)
            two.remove(v)
            route = [start, u, v, end]
        assert len(left) == len(right)
        while left:
            a = left.pop()
            selected = None
            for b in right:
                if b not in adj[a]:
                    continue
                for j, (u, v) in enumerate(zip(route, route[1:])):
                    x, y = (b, a) if u in A else (a, b)
                    if x in adj[u] and y in adj[v]:
                        selected = (b, j, x, y)
                        break
                if selected:
                    break
            if selected is None:
                break
            b, j, x, y = selected
            right.remove(b)
            route[j + 1 : j + 1] = [x, y]
        if set(route) == vertices:
            return route
    raise AssertionError("finite test failed to find a spanning middle")


def test_unbalanced(h):
    n = 26
    all_a = set(range(n + h))
    small_b = set(range(n + h, 2 * n + h))
    W = set(range(n, n + h))
    A = all_a - W
    ground = A | small_b
    all_v = ground | W
    b = sorted(small_b)
    graph = {
        edge(u, v) for u in all_a for v in small_b if (u + 2 * (v - b[0])) % 31 != 9
    }
    original = set(graph)
    rng = random.Random(505 + h)
    endpoints = [
        (0, b[0]),
        (min(W) if W else 1, b[1]),
        (min(W) if W else 2, max(W) if h > 1 else 3),
        (b[7], b[6]),
        (4, max(W) if W else 5),
    ]
    requests = []
    for i, (x, y) in enumerate(endpoints):
        diff = int(x in all_a) + int(y in all_a) - 1
        candidates = sorted(all_a - {x, y})
        if i == 3 and W:
            candidates = sorted(W) + sorted(all_a - W - {x, y})
        else:
            candidates = candidates[6 + i :] + candidates[: 6 + i]
        omit_a = candidates[: h + 2 - diff]
        omit_b = sorted(small_b - {x, y})[-2:]
        z = set(omit_a + omit_b)
        assert (len(all_a - z) - len(small_b - z)) == diff
        requests.append((x, y, z))

    chosen = set()
    blocks_by_color = []
    stub_count = Counter()
    for x, y, z in requests:
        taken = {x, y} | z
        stubs = {}
        for w in sorted(W - z):
            stub = []
            choices = sorted(v for v in small_b - taken if edge(w, v) in graph)
            rng.shuffle(choices)
            for v in choices[: 1 if w in {x, y} else 2]:
                graph.remove(edge(w, v))
                chosen.add(edge(w, v))
                stub_count[v] += 1
                stub.append(v)
                taken.add(v)
            assert len(stub) == (1 if w in {x, y} else 2)
            stubs[w] = stub
        first = [x] + stubs.get(x, [])
        last = stubs.get(y, []) + [y]
        blocks = (
            [first]
            + [[stubs[w][0], w, stubs[w][1]] for w in sorted(W - z - {x, y})]
            + [last]
        )
        blocks_by_color.append(blocks)
    assert max(stub_count.values(), default=0) <= h

    prefixes = []
    for (x, y, z), blocks in zip(requests, blocks_by_color):
        occupied = set().union(*map(set, blocks))
        first = list(blocks[0])
        for block in blocks[1:-1]:
            u, v = first[-1], block[0]
            link = bounded_bfs(adjacency(graph), u, v, (W | occupied | z) - {u, v})
            joined = path_edges(link)
            assert not (joined & chosen)
            graph -= joined
            chosen |= joined
            occupied.update(link)
            first.extend(link[1:] + block[1:])
        last = blocks[-1]
        u, v = first[-1], last[0]
        assert u != v and not (set(first) & set(last))
        support = (all_v - z) - set(first[:-1]) - set(last[1:])
        assert support <= ground and {u, v} <= support
        assert 2 * (len(support & A) - len(support - A)) == sum(
            1 if w in A else -1 for w in (u, v)
        )
        fictive = balanced_fictive(ground, support, v, u, A)
        prefixes.append((first, last, support, fictive))
    used = set()
    for (x, y, z), (first, last, support, fictive) in zip(requests, prefixes):
        middle = spanning_test_path(
            adjacency(graph), support, first[-1], last[0], A, rng
        )
        assert set(middle[:-1] + fictive[:-1]) == ground
        assert len(middle[:-1] + fictive[:-1]) == len(ground)
        graph -= path_edges(middle)
        route = first[:-1] + middle + last[1:]
        edges = path_edges(route)
        assert (route[0], route[-1]) == (x, y) and set(route) == all_v - z
        assert edges <= original and not (edges & used)
        used |= edges
    assert used == original - graph and chosen <= used
    return len(prefixes), len(used), max(stub_count.values(), default=0)


def dummy_test(q, extra_a, extra_b):
    n, R, d = 43, 6, 31
    p = (d + 1 - R) // 2
    A, B = set(range(n)), set(range(n, 2 * n))

    def shift(s):
        return {(u, n + (u + s) % n) for u in A}

    cycles = [shift(j) | shift(j + 1) for j in range(0, R, 2)]
    full = set.union(*cycles)
    assert sum(map(len, cycles)) == len(full) and degrees(full) == Counter(
        {v: R for v in A | B}
    )
    if q >= 1:
        da, db = set(), {n + R * j for j in range(q)}
    elif q <= -1:
        da, db = {R * j for j in range(-q)}, set()
    else:
        da, db = {0}, {n + R}
    dummies = da | db
    residual = {e for e in full if not (set(e) & dummies)}
    deg = degrees(residual)
    real = (A | B) - dummies
    blanks = {v for v in real if deg[v] == R - 1}
    assert all(deg[v] in (R, R - 1) for v in real)
    assert len(blanks & A) - len(blanks & B) == R * q
    assert len(blanks) == R * max(abs(q), 2 if q == 0 else 1)
    # Exceptions use only original neighbors and are never blanks.
    xa = set(sorted(A & (real - blanks))[:extra_a])
    adj = adjacency(full)
    xb = set(
        sorted((B & (real - blanks)) - set().union(*(adj[x] for x in xa)))[:extra_b]
    )
    assert len(xa) == extra_a and len(xb) == extra_b
    core_a, core_b = A - da - xa, B - db - xb
    h = len(core_a) - len(core_b)
    assert h + len(xa) - len(xb) == q
    assert all(adj[x] <= core_b for x in xa) and all(adj[y] <= core_a for y in xb)
    early_diff = d * h - R * (len(xb) - len(xa))
    spent_diff = len(core_a - blanks) - len(core_b - blanks)
    assert 2 * p * h - early_diff == h - R * q == spent_diff
    for cycle in cycles:
        assert component_sets(cycle) == [A | B]
        assert_forest(cycle & residual)
    return h, q, len(blanks), len(residual)


def test_budget():
    p = 12
    checked = 0
    distinct = set()
    # All multisets with range <= 4 and these extrema can be generated in sorted order.
    for lower in range(-4, 1):
        for entries in itertools.combinations_with_replacement(
            range(lower, lower + 5), p
        ):
            if abs(sum(entries)) * 4 >= p:
                continue
            positive = sum(max(i, 0) + (abs(i) <= 1) for i in entries)
            negative = sum(max(-i, 0) + (abs(i) <= 1) for i in entries)
            assert positive - negative == sum(entries) and positive + negative <= 3 * p
            checked += 1
            distinct.add(entries)
    largest = max(max(abs(v) for v in entries) for entries in distinct)
    assert (checked, len(distinct), largest) == (760, 570, 3)
    return checked, len(distinct), largest


def check_marginals(graph, forbidden, length):
    k = len(forbidden)
    adj = adjacency(graph)
    total = Fraction(len(graph), length)
    original = Counter()
    real = Counter()
    seen_slots = Counter()
    colors = Counter()
    conflicts = Counter()
    choice_counts = []
    trials = []
    for u, v in sorted(graph):
        for seq in ([u, v], [v, u]):
            stack = [(seq, Fraction(1, 2 * length))]
            while stack:
                path, weight = stack.pop()
                if len(path) <= length:
                    tail = path[-1]
                    step_weight = weight / len(adj[tail])
                    stack.extend((path + [w], step_weight) for w in adj[tail])
                    continue
                real_path = [edge(x, y) for x, y in zip(path, path[1:])]
                for e in real_path:
                    original[e] += weight
                if len(set(path)) != len(path):
                    continue
                labels = [
                    i for i, banned in enumerate(forbidden) if banned.isdisjoint(path)
                ]
                assert labels
                choice_counts.append(len(labels))
                part = weight / len(labels)
                for e in real_path:
                    real[e] += weight
                # Use the two orientations in the exact weights, one in the greedy test.
                for i in labels:
                    colors[i] += part
                    for v in path:
                        seen_slots[v, i] += part
                    if path[0] < path[-1]:
                        trials.append((i, tuple(path), frozenset(real_path)))
                    tokens = [(0, e) for e in real_path] + [(1, (v, i)) for v in path]
                    for x, y in itertools.combinations(sorted(tokens), 2):
                        conflicts[x, y] += part
    assert original == Counter({e: Fraction(1) for e in graph})
    assert sum(colors.values()) == sum(real.values()) / length
    assert sum(seen_slots.values()) == (length + 1) * sum(colors.values())
    assert all(0 < real[e] <= 1 for e in graph)
    nonreturn = {v: 1 - Fraction(1, len(adj[v])) for v in adj}
    for u, v in graph:
        if length == 2:
            expected = (nonreturn[u] + nonreturn[v]) / 2
        else:
            assert length == 3 and not (adj[u] & adj[v])
            # On the bipartite instance, the two outside vertices of a
            # three-edge walk at its middle edge lie on opposite shores.
            from_u = sum(nonreturn[w] for w in adj[u] - {v}) / len(adj[u])
            from_v = sum(nonreturn[w] for w in adj[v] - {u}) / len(adj[v])
            expected = (from_u + from_v + nonreturn[u] * nonreturn[v]) / 3
        assert real[u, v] == expected
    allow_min = min(choice_counts)
    min_degree = min(map(len, adj.values()))
    for (v, i), w in seen_slots.items():
        assert v not in forbidden[i]
        assert w <= Fraction((length + 1) * len(adj[v]), 2 * length * allow_min)
    for (a, b), w in conflicts.items():
        if a[0] == 0 and b[0] == 1:
            assert w <= Fraction(1, allow_min)
        elif a[0] == b[0] == 0:
            assert w <= min(real[a[1]], real[b[1]])
            assert w <= Fraction(2 * (length - 1), min_degree)
        else:
            assert a[1][1] == b[1][1] and a[1][0] != b[1][0]
            v = a[1][0]
            assert w <= Fraction((length + 1) * len(adj[v]), 2 * allow_min * min_degree)
    assert sum(colors.values()) <= total
    # Check the actual matching-to-forest implication; no asymptotic bound is tested here.
    random.Random(72).shuffle(trials)
    used, occupied = set(), [set() for _ in range(k)]
    parts = [set() for _ in range(k)]
    for label, path, es in trials:
        if used.isdisjoint(es) and occupied[label].isdisjoint(path):
            occupied[label].update(path)
            parts[label].update(es)
            used.update(es)
    assert sum(map(len, parts)) == len(used)
    for i, part in enumerate(parts):
        assert_forest(part)
        assert occupied[i].isdisjoint(forbidden[i])
        assert len(part) == length * len(component_sets(part))
    return len(graph), len(used), round(float(max(seen_slots.values())), 4)


def weight_tests():
    bip = {(u, 6 + (u + j) % 6) for u in range(6) for j in range(3)} - {(0, 6)}
    ordinary = set(itertools.combinations(range(7), 2)) - {(0, 1), (2, 4), (3, 6)}
    # Two ends per color plus a nonuniform extra omitted vertex in a few colors.
    forbidden_b = [
        {i % 6, 6 + (i + 1) % 6} | ({(i + 3) % 6} if i % 4 == 0 else set())
        for i in range(14)
    ]
    forbidden_o = [
        {i % 7, (i + 1) % 7} | ({(i + 3) % 7} if i % 5 == 0 else set())
        for i in range(14)
    ]
    return [
        check_marginals(bip, forbidden_b, 3),
        check_marginals(ordinary, forbidden_o, 2),
    ]


def fictive_example(k, bip):
    if bip:
        assert k % 2 == 1
        s = 2 * k
        ground = set(range(2 * s))
        cycles, fake = [], []
        for i in range(k):
            seq = [v for j in range(s) for v in (j, s + (j + 2 * i + 1) % s)]
            cycles.append(path_edges(seq) | {edge(seq[-1], seq[0])})
            off = 4 * i
            fake.append([seq[(off + j) % (2 * s)] for j in range(5)])
    else:
        s = 2 * k
        ground = set(range(s + 1))
        base = [a for j in range(k) for a in (j, -j - 1)]
        cycles, fake = [], []
        for i in range(k):
            seq = [(v + i) % s for v in base]
            cycle = [s] + seq
            cycles.append(path_edges(cycle) | {edge(cycle[-1], cycle[0])})
            fake.append(seq[k - 2 : k + 2] if i else [seq[-1], s, seq[0]])
    full = set.union(*cycles)
    assert len(full) == sum(map(len, cycles)) and len(full) == k * len(ground)
    assert all(
        degrees(c) == Counter({v: 2 for v in ground}) and component_sets(c) == [ground]
        for c in cycles
    )
    supports, ends, real_parts = [], [], []
    for c, f in zip(cycles, fake):
        fe = path_edges(f)
        assert fe <= c
        part = c - fe
        support = ground - set(f[1:-1])
        assert_forest(part)
        assert component_sets(part) == [support]
        endpoints = {f[0], f[-1]}
        assert {v for v, val in degrees(part).items() if val == 1} == endpoints
        if bip:
            assert 2 * sum(1 if v < s else -1 for v in support) == sum(
                1 if v < s else -1 for v in endpoints
            )
        supports.append(support)
        ends.append(endpoints)
        real_parts.append(part)
    deg = degrees(set.union(*real_parts))
    d = 2 * k - 1
    for v in ground:
        memberships = sum(v in supp for supp in supports)
        charges = sum(v in ep for ep in ends)
        assert 2 * memberships - charges == deg[v] and d - 6 <= deg[v] <= d
        assert k - memberships + charges <= 4
    u, v, w = fake[0][:3]
    other = next(t for t in ground - {u, v, w} if edge(v, t) in cycles[1])
    transpose = {w: other, other: w}
    altered = [
        {edge(transpose.get(a, a), transpose.get(b, b)) for a, b in c} for c in cycles
    ]
    assert set.union(*altered) == full and sum(map(len, altered)) == len(full)
    assert all(
        component_sets(c) == [ground] and degrees(c) == Counter({a: 2 for a in ground})
        for c in altered
    )
    assert edge(u, v) in altered[0] and edge(v, w) in altered[1]
    assert all(not path_edges(fake[0]) <= c for c in altered)
    return len(ground), min(deg.values()), max(deg.values())


def mixed_certificate():
    """Two imbalanced crossing blocks and one near-clique, with a shared exception."""
    d, block = 11, 18
    large, small = set(range(11)), set(range(11, 18))
    # Five spanning paths, followed by the four paths in the cut-free late color.
    early = [
        [16, 1, 14, 2, 0, 10, 13, 9, 15, 4, 3, 12, 7, 17, 5, 6, 8, 11],
        [13, 7, 14, 6, 12, 5, 11, 9, 8, 10, 15, 0, 16, 4, 17, 3, 2, 1],
        [15, 1, 3, 5, 4, 11, 2, 13, 8, 7, 6, 16, 10, 12, 9, 14, 0, 17],
        [12, 4, 2, 17, 6, 13, 1, 0, 9, 10, 14, 8, 15, 5, 16, 3, 11, 7],
        [4, 6, 11, 10, 1, 17, 8, 12, 0, 13, 5, 7, 9, 16, 2, 15, 3, 14],
    ]
    late = [[0, 11, 1, 12, 2], [3, 13, 4, 14, 5], [6, 15, 7, 16, 8], [9, 17, 10]]
    assert all(set(seq) == large | small for seq in early)
    quotient = [path_edges(seq) for seq in early] + [set.union(*map(path_edges, late))]
    desired = {(u, v) for u in large for v in small}
    desired |= {edge(u, (u + j) % 11) for u in large for j in (1, 2)}
    assert set.union(*quotient) == desired and sum(map(len, quotient)) == len(desired)
    parts = []
    for color, part in enumerate(quotient):
        lifted = set()
        for u, v in part:
            for sheet in (0, 1):
                other = 1 - sheet if u in large and v in large else sheet
                lifted.add(edge(sheet * block + u, other * block + v))
        assert_forest(lifted)
        base = [(color + x) % 12 + 2 * block for j in range(6) for x in (j, -j - 1)]
        parts.append(lifted | path_edges(base))
    # Swap one edge through the exception with an early edge of the third piece.
    x = 11
    u, x_end = next(e for e in sorted(parts[0]) if x in e and e[1] < block)
    assert x == x_end
    v, w = next(e for e in sorted(parts[0]) if e[0] >= 2 * block)
    parts[0] -= {edge(u, x), edge(v, w)}
    parts[0].update((edge(u, v), edge(x, w)))
    graph = set.union(*parts)
    assert sum(map(len, parts)) == len(graph)
    assert degrees(graph) == Counter({v: d for v in range(2 * block + 12)})
    for part in parts:
        assert_forest(part)
    cut = {e for e in graph if e[0] < block <= e[1] < 2 * block}
    assert degrees(cut) == Counter(
        {v + sheet * block: 4 for v in large for sheet in (0, 1)}
    )
    assert all(not cut.isdisjoint(c) for c in parts[:5])
    assert cut.isdisjoint(parts[-1])
    assert {(0, 20), (0, 28)} <= cut & parts[0]
    assert adjacency(parts[-1])[x] <= large and len(adjacency(parts[-1])[x]) == 2
    assert any(v >= 2 * block for v in adjacency(graph)[x])
    assert len(large) - len(small - {x}) == 5 and len(large) - len(small) == 4
    return (
        len(degrees(graph)),
        d,
        len(graph),
        len(cut),
        [len(component_sets(c)) for c in parts],
    )


def main():
    if not __debug__:
        sys.exit("Run with Python assertions enabled.")
    if os.environ.get("OMP_NUM_THREADS") != "1":
        sys.exit("Set OMP_NUM_THREADS=1 before starting the suite.")
    start = time.monotonic()
    signal.alarm(1)
    print(
        "single-shift completions, irregular forest certificates, largest host",
        test_completion(),
    )
    print(
        "multi-shift completions, host orders by parameter triple",
        test_multiple_shifts(),
    )
    for h in (0, 2, 5):
        print(
            "restored paths (gap, paths, edges, maximum opposite-row stub load)",
            (h, *test_unbalanced(h)),
        )
    print(
        "slot budgets (iterations, distinct sorted vectors, largest magnitude)",
        test_budget(),
    )
    for args in ((0, 2, 1), (1, 0, 2), (4, 1, 3), (-3, 2, 0)):
        print(
            "original and assigned imbalance, blanks, real late edges",
            dummy_test(*args),
        )
    print(
        "mixed host (order, degree, edges, interblock edges, components per color)",
        mixed_certificate(),
    )
    print(
        "path weights and disjoint matched forests (bulk edges, covered, maximum slot)",
        weight_tests(),
    )
    for k in (5, 11, 21):
        print(
            "compatible data and splitting Hamilton decomposition",
            k,
            fictive_example(k, False),
            fictive_example(k, True),
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    elapsed = time.monotonic() - start
    assert elapsed < 1 and rss < 50_000_000
    print(f"{elapsed:.3f} s, {rss:,} bytes peak RSS, OMP_NUM_THREADS=1")
    signal.alarm(0)


if __name__ == "__main__":
    main()
