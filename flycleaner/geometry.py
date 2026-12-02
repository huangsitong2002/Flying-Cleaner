"""几何：禁飞矩形与绕行距离。"""
import heapq
import math

Rect = tuple


def euclid(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def bounding_rect(points, margin=1.5):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)


def point_in_rect(p, rect):
    return rect[0] < p[0] < rect[2] and rect[1] < p[1] < rect[3]


def seg_crosses_rect(p, q, rect, eps=1e-6):
    x0, y0 = p
    x1, y1 = q
    xmin, ymin, xmax, ymax = rect[0] + eps, rect[1] + eps, rect[2] - eps, rect[3] - eps
    if xmin >= xmax or ymin >= ymax:
        return False
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(pp) < 1e-12:
            if qq < 0:
                return False
        else:
            r = qq / pp
            if pp < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 < t1


def crosses_any(p, q, rects):
    return any(seg_crosses_rect(p, q, r) for r in rects)


def avoid_path(p, q, rects, m=0.4):
    rects = [r for r in rects if not point_in_rect(p, r)]
    if not rects or not crosses_any(p, q, rects):
        return euclid(p, q), [p, q]
    nodes = [p, q]
    for (xmin, ymin, xmax, ymax) in rects:
        nodes += [(xmin - m, ymin - m), (xmax + m, ymin - m), (xmax + m, ymax + m), (xmin - m, ymax + m)]
    n = len(nodes)
    inf = float("inf")
    dist, prev = [inf] * n, [-1] * n
    dist[0] = 0.0
    pq = [(0.0, 0)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == 1:
            break
        for v in range(n):
            if v == u or crosses_any(nodes[u], nodes[v], rects):
                continue
            w = d + euclid(nodes[u], nodes[v])
            if w < dist[v] - 1e-12:
                dist[v], prev[v] = w, u
                heapq.heappush(pq, (w, v))
    if dist[1] >= inf:
        return euclid(p, q) * 3.0, [p, q]
    path, u = [], 1
    while u != -1:
        path.append(nodes[u])
        u = prev[u]
    return dist[1], list(reversed(path))


class DetourMetric:

    def __init__(self, coords, rects=None):
        self.coords = coords
        self.rects = list(rects or [])
        self._cache = {}

    def dist(self, a, b):
        if a == b:
            return 0.0
        key = (a, b) if a < b else (b, a)
        d = self._cache.get(key)
        if d is None:
            d = avoid_path(self.coords[a], self.coords[b], self.rects)[0]
            self._cache[key] = d
        return d

    def polyline(self, a, b):
        return avoid_path(self.coords[a], self.coords[b], self.rects)[1]
