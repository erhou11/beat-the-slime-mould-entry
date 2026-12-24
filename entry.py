"""Beat the slime mould: design a railway from population alone.

Usage: python entry.py city.json network.json

Recipe (fully deterministic, no city names, no stored networks, no internet):
1. Candidate graph: 50 population peaks + the 500 most populated 1 km cells act as
   Steiner/stop anchors; any pair of anchors within 12 km is a candidate straight
   track segment (plus every peak's nearest anchors and all peak-peak pairs so the
   graph is always connected).
2. Adaptive targets (from the input alone): the share of people within 1 km of the
   50 peaks sets the coverage target C0 = clip(0.80 + 0.20*pk1, 0.74, 0.93); the
   number of populated cells sets the mean-detour target
   D0 = clip(4.6558 - 0.3565*ln(ncells) - 0.34, 1.31, 1.40); cut-off target is 0.
   Initial network: a Steiner-like minimum spanning tree over the 50 peaks (paths
   found in the candidate graph), then greedy corridor growth: repeatedly add the
   candidate segment that attaches to the network and covers the most not-yet-served
   people per kilometre, until C0 is reached.
3. Large-neighbourhood search: 1000 deterministic "remove a low-value edge
   (and maybe a neighbour), reconnect any stranded peaks by the cheapest path, refill
   coverage greedily" trials. A trial is accepted when its objective
   (track length + a penalty for excess mean peak-to-peak detour) improves.
4. Crossing junctions: every pair of selected segments that crosses is split at the
   crossing point (same total track, free connectivity).
5. Detour chords: while the mean peak-to-peak network detour exceeds the target, add
   the candidate chord with the largest detour reduction per km.
6. 2-edge-connectivity: while any bridge separates peaks, add the cheapest chord that
   covers the most bridge km per km (removes all bridges that could strand a peak).
7. Prune and straighten: remove every edge whose deletion keeps all constraints
   (coverage >= target, no peak-stranding bridge, detour <= target); then repeatedly
   shortcut degree-2 non-peak nodes by a direct edge when feasible.
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- parameters
# Adaptive targets (no city names, monotone in population statistics):
#   pk1   = share of people living within 1 km of one of the 50 population peaks
#   C0    = clip(0.80 + 0.20 * pk1, 0.74, 0.93)          (coverage target)
#   muD   = 4.6558 - 0.3565 * ln(number of populated cells)
#   D0    = clip(muD - 0.34, 1.31, 1.40)                  (mean detour target)
# Both margins were set so that C0 exceeds every real railway's measured coverage
# and D0 stays below its measured mean detour on 37 reference cities.
COVER_BASE, COVER_SLOPE, COVER_FLOOR, COVER_CAP = 0.80, 0.20, 0.74, 0.93
DETOUR_A, DETOUR_B, DETOUR_MARGIN, DETOUR_FLOOR, DETOUR_CAP = 4.65580103, -0.35651835, 0.34, 1.31, 1.40
N_ANCHOR = 500           # population cells used as extra anchors (Steiner nodes)
ANCHOR_RADIUS = 12.0     # km, candidate segment length limit among anchors
MAX_CHORD = 30.0         # km, longest chord considered for detour / bypass edges
MAX_BYPASS = 35.0        # km, longest bypass edge considered
LNS_TRIALS = 1000        # deterministic number of large-neighbourhood trials
LNS_SEED = 1
LNS_DETOUR_WEIGHT = 40.0 # km of track per unit of excess mean detour
HALF = 30.5


def seg_dist(pts, a, b):
    """Exact distance from each point in pts (N,2) to the segment a-b."""
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-12:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / L2, 0.0, 1.0)
    proj = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(pts - proj, axis=1)


def build_candidates(city):
    """Anchors (peaks first, then densely populated cells) and candidate segments."""
    X = np.array(city["people"], float)
    XY, pop = X[:, :2], X[:, 2]
    P = np.array(city["peaks"], float)
    npeak = len(P)
    order = np.argsort(-pop, kind="stable")
    anchors = [tuple(p) for p in P]
    picked = 0
    for i in order:
        if picked >= N_ANCHOR:
            break
        if min(math.dist(XY[i], a) for a in anchors) < 1.2:
            continue
        anchors.append(tuple(XY[i]))
        picked += 1
    A = np.array(anchors, float)
    n = len(A)
    D = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(2))
    euset = set()
    for i in range(n):
        for j in range(i + 1, n):
            if 0.3 < D[i, j] <= ANCHOR_RADIUS:
                euset.add((i, j))
    # every peak gets links to its nearest anchors and to every other peak
    for i in range(npeak):
        ordj = np.argsort(D[i])
        c = 0
        for j in ordj:
            if j == i:
                continue
            if D[i, j] > 0.3:
                euset.add((min(i, int(j)), max(i, int(j))))
                c += 1
            if c >= 8:
                break
        for j in range(i + 1, npeak):
            if D[i, j] > 0.3:
                euset.add((i, j))
    eu = np.array(sorted(euset), int)
    lens = np.zeros(len(eu))
    tree = cKDTree(XY)
    rows, cols = [], []
    for k, (i, j) in enumerate(eu):
        a, b = A[i], A[j]
        l = float(D[i, j])
        lens[k] = l
        cand = tree.query_ball_point((a + b) / 2, l / 2 + 1.0)
        if cand:
            idx = np.array(cand, int)
            d = seg_dist(XY[idx], a, b)
            idx = idx[d <= 1.0]
            rows.append(np.full(len(idx), k, int))
            cols.append(idx)
        else:
            rows.append(np.zeros(0, int)); cols.append(np.zeros(0, int))
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    M = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(eu), len(XY)))
    M.sum_duplicates()
    M.data[:] = 1.0
    # population share within 1 km of the 50 peaks (used by the adaptive targets)
    tree_p = cKDTree(P)
    pk1 = float(pop[tree_p.query(XY)[0] <= 1.0].sum() / pop.sum())
    return {"A": A, "eu": eu, "lens": lens, "M": M, "pop": pop, "XY": XY, "n": n, "npeak": npeak,
            "pk1": pk1, "ncells": len(pop)}


def init_solution(G, C0):
    """Steiner-like PVST over peaks, then greedy coverage corridors."""
    eu, lens, M, pop, n, npeak = G["eu"], G["lens"], G["M"], G["pop"], G["n"], G["npeak"]
    full = csr_matrix((np.r_[lens, lens], (np.r_[eu[:, 0], eu[:, 1]], np.r_[eu[:, 1], eu[:, 0]])), shape=(n, n))
    dist, pred = dijkstra(full, directed=False, indices=np.arange(npeak), return_predecessors=True)
    lookup = {}
    for k in range(len(lens)):
        lookup[(int(eu[k, 0]), int(eu[k, 1]))] = k
    sel = set()
    covered = np.zeros(len(pop), bool)
    incomp = np.zeros(n, bool)

    def add(k):
        nonlocal covered
        sel.add(k)
        covered |= (M[k].toarray().ravel() > 0.5)
        incomp[eu[k, 0]] = True; incomp[eu[k, 1]] = True

    usedp = np.zeros(npeak, bool); usedp[0] = True
    while not usedp.all():
        best = None
        for i in np.nonzero(usedp)[0]:
            for j in np.nonzero(~usedp)[0]:
                if best is None or dist[i, j] < best[0]:
                    best = (dist[i, j], i, j)
        _, i, j = best
        cur = int(j)
        while cur != i:
            pv = int(pred[i, cur]); aa, bb = min(pv, cur), max(pv, cur)
            k = lookup.get((aa, bb))
            if k is None:
                raise RuntimeError("candidate graph disconnected")
            if k not in sel:
                add(k)
            cur = pv
        usedp[j] = True
    tot = pop.sum()
    while pop[covered].sum() / tot < C0:
        cov = pop * (~covered)
        gain = np.asarray(M @ cov).ravel()
        across = incomp[eu[:, 0]] ^ incomp[eu[:, 1]]
        inside = incomp[eu[:, 0]] & incomp[eu[:, 1]]
        ok = (across | inside) & (gain > 0)
        if sel:
            ok[list(sel)] = False
        sc = np.where(ok, gain / np.maximum(lens, 1e-6), -1)
        k = int(sc.argmax())
        if sc[k] <= 1e-9:
            break
        add(k)
    return sel, covered


def lns(G, sel, C0, trials, seed, delta, wd, verbose=False):
    """Large-neighbourhood search on the coverage network (keeps peaks connected)."""
    eu, lens, M, pop, n, npeak = G["eu"], G["lens"], G["M"], G["pop"], G["n"], G["npeak"]
    tot = pop.sum()
    lookup = {}
    for k in range(len(lens)):
        lookup[(int(eu[k, 0]), int(eu[k, 1]))] = k
    full = csr_matrix((np.r_[lens, lens], (np.r_[eu[:, 0], eu[:, 1]], np.r_[eu[:, 1], eu[:, 0]])), shape=(n, n))
    rng = np.random.default_rng(seed)
    dall, pall = dijkstra(full, directed=False, indices=np.arange(n), return_predecessors=True)
    dm_cache = {}

    P = G["A"][:npeak]
    E = np.maximum(np.sqrt(((P[:, None] - P[None, :]) ** 2).sum(2)), 1e-9)
    iu = np.triu_indices(npeak, 1)

    def fitness(S, L):
        i = [int(eu[k, 0]) for k in S]; j = [int(eu[k, 1]) for k in S]
        w = [float(lens[k]) for k in S]
        mat = csr_matrix((w, (i, j)), shape=(n, n)); mat = mat + mat.T
        d = dijkstra(mat, directed=False, indices=np.arange(npeak))[:, :npeak]
        if not np.all(np.isfinite(d[iu])):
            return 1e9
        det = float(np.mean(d[iu] / E[iu]))
        return L + wd * max(0.0, det - delta)

    def dm(k):
        m = dm_cache.get(k)
        if m is None:
            m = M[k].toarray().ravel() > 0.5
            dm_cache[k] = m
        return m

    def comps_of(S):
        adj = defaultdict(list)
        for k in S:
            a, b = int(eu[k, 0]), int(eu[k, 1])
            adj[a].append(b); adj[b].append(a)
        comp = -np.ones(n, int)
        cid = 0
        for st in range(n):
            if comp[st] >= 0:
                continue
            stack = [st]; comp[st] = cid
            while stack:
                u = stack.pop()
                for v in adj.get(u, ()):
                    if comp[v] < 0:
                        comp[v] = cid; stack.append(v)
            cid += 1
        return comp

    bestF = fitness(sel, float(lens[list(sel)].sum()))
    bestS = set(sel)

    for tr in range(trials):
        S = set(sel)
        sl = sorted(S)
        masks = np.stack([dm(k) for k in sl])
        counts = masks.sum(axis=0)
        w1 = pop * (counts == 1)
        marg = (masks * w1[None, :]).sum(axis=1)
        cost = marg / np.maximum(lens[sl], 1e-6)
        order = np.argsort(cost)
        if rng.random() < 0.15:
            victim = sl[int(rng.integers(len(sl)))]
        else:
            pool = order[:max(3, len(order) // 4)]
            victim = sl[int(rng.choice(pool))]
        remove = {victim}
        if rng.random() < 0.5:
            adj = defaultdict(list)
            for k in S:
                a, b = int(eu[k, 0]), int(eu[k, 1])
                adj[a].append(k); adj[b].append(k)
            va, vb = int(eu[victim, 0]), int(eu[victim, 1])
            nbrs = [k for k in adj.get(va, []) + adj.get(vb, []) if k != victim and k not in remove]
            if nbrs:
                remove.add(nbrs[int(rng.integers(len(nbrs)))])
        S -= remove
        tabu = set(remove)

        okconn = True
        for _ in range(10):
            comp = comps_of(S)
            mainc = comp[0]
            peakcomps = set(int(comp[p]) for p in range(npeak)) - {mainc}
            if not peakcomps:
                break
            main_nodes = np.nonzero(comp == mainc)[0]
            cand_t = [u for u in range(n) if comp[u] in peakcomps]
            sub = dall[np.ix_(main_nodes, cand_t)]
            ai, bi = np.unravel_index(np.argmin(sub), sub.shape)
            src_node, tgt = int(main_nodes[ai]), int(cand_t[bi])
            if not np.isfinite(sub[ai, bi]):
                okconn = False; break
            path = [tgt]; cur = tgt
            while cur != src_node:
                cur = int(pall[src_node, cur]); path.append(cur)
                if len(path) > n + 2:
                    okconn = False; break
            if not okconn:
                break
            path = path[::-1]
            for a, b in zip(path, path[1:]):
                aa, bb = min(a, b), max(a, b)
                k = lookup.get((aa, bb))
                if k is None:
                    okconn = False; break
                S.add(k)
            if not okconn:
                break
        if not okconn:
            continue
        comp = comps_of(S)
        if not all(comp[p] == comp[0] for p in range(npeak)):
            continue
        S = {k for k in S if comp[int(eu[k, 0])] == comp[0] and comp[int(eu[k, 1])] == comp[0]}

        cov_vec = np.zeros(len(pop), bool)
        for k in S:
            cov_vec |= dm(k)
        incomp = np.zeros(n, bool)
        incomp[np.nonzero(comp == comp[0])[0]] = True
        okstep = True
        while pop[cov_vec].sum() / tot < C0:
            cv = pop * (~cov_vec)
            gain = np.asarray(M @ cv).ravel()
            across = incomp[eu[:, 0]] ^ incomp[eu[:, 1]]
            inside = incomp[eu[:, 0]] & incomp[eu[:, 1]]
            ok = (across | inside) & (gain > 0)
            if S:
                ok[list(S)] = False
            for k in tabu:
                ok[k] = False
            sc = np.where(ok, gain / np.maximum(lens, 1e-6), -1)
            k = int(sc.argmax())
            if sc[k] <= 1e-9:
                okstep = False; break
            S.add(k)
            cov_vec |= dm(k)
            incomp[eu[k, 0]] = True; incomp[eu[k, 1]] = True
        if not okstep:
            continue
        L = float(lens[list(S)].sum())
        FS = fitness(S, L)
        if FS < bestF - 1e-9:
            bestF = FS; bestS = set(S); sel = S
            if verbose:
                print("  lns %d: F %.1f L %.1f" % (tr, FS, L), file=sys.stderr)
        elif FS <= fitness(sel, float(lens[list(sel)].sum())) + 1e-9 and rng.random() < 0.5:
            sel = S
    return bestS


class Net:
    def __init__(self, A, XY, pop, npeak):
        self.A = np.asarray(A, float)
        self.XY = XY
        self.pop = pop
        self.npeak = npeak
        self.n = len(self.A)
        self.edges = {}
        self.mask_cache = {}
        self.tree = cKDTree(XY)
        self.D = np.sqrt(((self.A[:, None, :] - self.A[None, :, :]) ** 2).sum(2))

    def length(self, i, j):
        return float(self.D[i, j])

    def total_length(self, edges=None):
        edges = self.edges if edges is None else edges
        return sum(self.length(i, j) for (i, j) in edges)

    def add(self, i, j):
        if i > j:
            i, j = j, i
        if i != j:
            self.edges[(i, j)] = None

    def mask(self, i, j):
        if i > j:
            i, j = j, i
        k = (i, j)
        m = self.mask_cache.get(k)
        if m is None:
            a, b = self.A[i], self.A[j]
            l = float(self.D[i, j])
            cand = self.tree.query_ball_point((a + b) / 2, l / 2 + 1.0)
            v = np.zeros(len(self.pop), bool)
            if cand:
                idx = np.array(cand, int)
                ab = b - a
                L2 = float(ab @ ab)
                if L2 < 1e-12:
                    d = np.linalg.norm(self.XY[idx] - a, axis=1)
                else:
                    t = np.clip(((self.XY[idx] - a) @ ab) / L2, 0.0, 1.0)
                    proj = a + t[:, None] * ab
                    d = np.linalg.norm(self.XY[idx] - proj, axis=1)
                v[idx[d <= 1.0]] = True
            self.mask_cache[k] = v
            return v
        return m

    def main_edges(self, edges=None):
        edges = self.edges if edges is None else edges
        G = nx.Graph(); G.add_nodes_from(range(self.n))
        for (i, j) in edges:
            G.add_edge(i, j)
        comp = nx.node_connected_component(G, 0)
        return [e for e in edges if e[0] in comp and e[1] in comp]

    def coverage(self, edges=None):
        edges = self.main_edges(edges)
        cov = np.zeros(len(self.pop), bool)
        for (i, j) in edges:
            cov |= self.mask(i, j)
        return float(self.pop[cov].sum() / self.pop.sum())

    def nxgraph(self, edges=None):
        edges = self.edges if edges is None else edges
        G = nx.Graph(); G.add_nodes_from(range(self.n))
        for (i, j) in edges:
            G.add_edge(i, j, km=self.length(i, j))
        return G

    def hot_bridges(self, edges=None):
        edges = self.edges if edges is None else edges
        G = self.nxgraph(edges)
        br = list(nx.bridges(G))
        if not br:
            return [], G, None
        Hb = G.copy(); Hb.remove_edges_from(br)
        comp = {u: i for i, cc in enumerate(nx.connected_components(Hb)) for u in cc}
        T = nx.Graph()
        for u, v in br:
            T.add_edge(comp[u], comp[v], km=G[u][v]["km"], edge=(u, v))
        held = {}
        for p in range(self.npeak):
            held[comp[p]] = held.get(comp[p], 0) + 1
        total = self.npeak
        hot = []
        for cc_nodes in nx.connected_components(T):
            root = next(iter(cc_nodes))
            par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
            below = {}
            for u in list(nx.dfs_postorder_nodes(T, root)):
                below[u] = below.get(u, 0) + held.get(u, 0)
                if u in par:
                    below[par[u]] = below.get(par[u], 0) + below[u]
                    if 0 < below[u] < total:
                        hot.append(T[u][par[u]]["edge"])
        return hot, G, (comp, T)

    def peak_dist(self, edges=None):
        edges = self.edges if edges is None else edges
        i = [a for a, b in edges]; j = [b for a, b in edges]; w = [self.length(a, b) for a, b in edges]
        mat = csr_matrix((w, (i, j)), shape=(self.n, self.n)); mat = mat + mat.T
        return dijkstra(mat, directed=False, indices=np.arange(self.npeak))

    def detour(self, edges=None):
        dist = self.peak_dist(edges)
        Dp = dist[:, :self.npeak]
        P = self.A[:self.npeak]
        E = np.maximum(np.sqrt(((P[:, None] - P[None, :]) ** 2).sum(2)), 1e-9)
        iu = np.triu_indices(self.npeak, 1)
        if not np.all(np.isfinite(Dp[iu])):
            return 99.0
        return float(np.mean(Dp[iu] / E[iu]))


def split_crossings(A, edges):
    """Insert a junction node wherever two selected segments cross."""
    pts = [tuple(map(float, p)) for p in A]
    E = [(int(u), int(v)) for u, v in edges]
    sp = defaultdict(set)
    n0 = len(E)
    for i in range(n0):
        u, v = E[i]
        p1, p2 = A[u], A[v]
        d1 = p2 - p1
        for j in range(i + 1, n0):
            a, b = E[j]
            if len({u, v, a, b}) < 4:
                continue
            p3, p4 = A[a], A[b]
            d2 = p4 - p3
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-12:
                continue
            t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
            uu = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / den
            if not (1e-6 < t < 1 - 1e-6 and 1e-6 < uu < 1 - 1e-6):
                continue
            x = p1 + t * d1
            k = None
            for idx in range(len(A), len(pts)):
                if math.dist(pts[idx], x) < 0.03:
                    k = idx; break
            if k is None:
                pts.append((float(x[0]), float(x[1]))); k = len(pts) - 1
            sp[i].add(k); sp[j].add(k)
    out = []
    for i, (u, v) in enumerate(E):
        ks = sorted(sp.get(i, ()), key=lambda k: math.dist(pts[u], pts[k]))
        chain = [u] + ks + [v]
        for a, b in zip(chain, chain[1:]):
            if a != b:
                out.append((min(a, b), max(a, b)))
    return np.array(pts), sorted(set(out))


def solve(city):
    t_x = np.array(city["people"], float)
    XY, pop = t_x[:, :2], t_x[:, 2]
    G = build_candidates(city)
    npeak = G["npeak"]

    # adaptive targets from input-only statistics
    C0 = float(min(COVER_CAP, max(COVER_FLOOR, COVER_BASE + COVER_SLOPE * G["pk1"])))
    mu_d = DETOUR_A + DETOUR_B * math.log(max(G["ncells"], 2))
    D0 = float(min(DETOUR_CAP, max(DETOUR_FLOOR, mu_d - DETOUR_MARGIN)))

    sel_idx, _ = init_solution(G, C0)
    sel_idx = lns(G, sel_idx, C0, LNS_TRIALS, LNS_SEED, D0, LNS_DETOUR_WEIGHT)

    net = Net(G["A"], XY, pop, npeak)
    for k in sel_idx:
        net.add(int(G["eu"][k, 0]), int(G["eu"][k, 1]))

    A2, edges2 = split_crossings(net.A, list(net.edges))
    net2 = Net(A2, XY, pop, npeak)
    for (a, b) in edges2:
        net2.add(a, b)
    net = net2
    n = net.n

    P = net.A[:npeak]
    E = np.maximum(np.sqrt(((P[:, None] - P[None, :]) ** 2).sum(2)), 1e-9)
    iu = np.triu_indices(npeak, 1)
    npairs = len(iu[0])
    upper = np.triu(np.ones((npeak, npeak)), 1)

    # ---- detour chords ----
    guard = 0
    while net.detour() > D0 and guard < 400:
        guard += 1
        Dm = net.peak_dist()
        active = sorted({x for e in net.edges for x in e})
        cands = []
        for ai in range(len(active)):
            i = active[ai]
            for aj in range(ai + 1, len(active)):
                j = active[aj]
                if (i, j) in net.edges:
                    continue
                d = net.D[i, j]
                if 1.0 < d <= MAX_CHORD:
                    cands.append((i, j))
        if not cands:
            break
        cands = np.array(cands, int)
        Dpp = Dm[:, :npeak]
        best = (0.0, None)
        for s in range(0, len(cands), 512):
            cc = cands[s:s + 512]
            aa = cc[:, 0]; bb = cc[:, 1]; ll = net.D[aa, bb]
            Da = Dm[:, aa]; Db = Dm[:, bb]
            via = np.minimum(Da[:, None, :] + ll[None, None, :] + Db[None, :, :],
                             Db[:, None, :] + ll[None, None, :] + Da[None, :, :])
            newD = np.minimum(Dpp[:, :, None], via)
            imp = (((Dpp[:, :, None] - newD) / E[:, :, None]) * upper[:, :, None]).sum(axis=(0, 1)) / npairs
            sc = imp / np.maximum(ll, 1e-6)
            kk = int(sc.argmax())
            if sc[kk] > best[0]:
                best = (float(sc[kk]), (int(cc[kk, 0]), int(cc[kk, 1])))
        if best[1] is None:
            break
        net.add(*best[1])

    # ---- 2-edge-connectivity: remove all peak-stranding bridges ----
    guard = 0
    while guard < 400:
        guard += 1
        hot, Gxy, extra = net.hot_bridges()
        if not hot:
            break
        comp, _ = extra
        Th = nx.Graph()
        for u, v in hot:
            Th.add_edge(comp[u], comp[v], km=Gxy[u][v]["km"])
        hdist = {}
        for s in Th.nodes:
            for t_, v in nx.single_source_dijkstra_path_length(Th, s, weight="km").items():
                hdist[(s, t_)] = v
        active = sorted({x for e in net.edges for x in e} | set(range(npeak)))
        best = (0.0, None)
        for ai in range(len(active)):
            i = active[ai]; ci = comp[i]
            for aj in range(ai + 1, len(active)):
                j = active[aj]
                if (i, j) in net.edges:
                    continue
                cj = comp[j]
                if ci == cj:
                    continue
                km = hdist.get((ci, cj), 0.0)
                if km <= 0:
                    continue
                l = net.D[i, j]
                if l > MAX_BYPASS:
                    continue
                sc = km / max(l, 1e-6)
                if sc > best[0]:
                    best = (sc, (i, j))
        if best[1] is None:
            break
        net.add(*best[1])

    # ---- prune / shortcut ----
    def ok(edges):
        if net.coverage(edges) < C0 - 1e-9:
            return False
        hot_, _, _ = net.hot_bridges(edges)
        if hot_:
            return False
        d = net.peak_dist(edges)
        if not np.all(np.isfinite(d[:, :npeak])):
            return False
        if net.detour(edges) > D0 + 1e-9:
            return False
        return True

    def prune_edges():
        improved = True
        while improved:
            improved = False
            for e in sorted(list(net.edges), key=lambda e: -net.length(*e)):
                st = set(net.edges) - {e}
                if ok(st):
                    del net.edges[e]; improved = True

    def shortcut_edges():
        changed = True
        while changed:
            changed = False
            adj = defaultdict(list)
            for (a, b) in net.edges:
                adj[a].append(b); adj[b].append(a)
            for w in range(net.npeak, net.n):
                if len(adj[w]) != 2:
                    continue
                u, v = adj[w]
                if u == v:
                    continue
                e1 = (min(u, w), max(u, w)); e2 = (min(w, v), max(w, v))
                e3 = (min(u, v), max(u, v))
                if e3 in net.edges:
                    continue
                if net.length(*e3) >= net.length(*e1) + net.length(*e2) - 1e-9:
                    continue
                st = set(net.edges) - {e1, e2} | {e3}
                if ok(st):
                    net.edges = {e: None for e in st}
                    changed = True
                    break

    prune_edges()
    shortcut_edges()
    prune_edges()
    shortcut_edges()

    keep = set(net.main_edges())
    net.edges = {e: None for e in keep}
    nodes = [[float(x), float(y)] for x, y in net.A]
    links = [[int(a), int(b)] for (a, b) in sorted(net.edges)]
    return {"nodes": nodes, "links": links, "peaks": list(range(npeak))}


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python entry.py city.json network.json")
    city = json.load(open(sys.argv[1]))
    net = solve(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
