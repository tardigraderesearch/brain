#!/usr/bin/env python3
"""Reproducible CPU layout benchmark, including grid construction each step."""
import argparse
import time

import numpy as np

try:
    from .model import Layout
except ImportError:
    from model import Layout


def make_graph(nodes=8000, links=12000, clusters=15, seed=17):
    rng = np.random.default_rng(seed)
    # Golden-angle shell plus the central vault.
    projects = max(1, clusters - 1)
    i = np.arange(projects)
    y = 1 - 2 * (i + .5) / projects
    r = np.sqrt(1 - y * y)
    angle = i * np.pi * (3 - np.sqrt(5))
    shell = 3 * np.column_stack((r * np.cos(angle), y, r * np.sin(angle)))
    anchors = np.vstack((np.zeros((1, 3)), shell))[:clusters]
    group = np.arange(nodes) % clusters
    source = rng.integers(nodes, size=links)
    # 95% local links, with a few cross-project connections.
    target = rng.integers(nodes, size=links)
    local = rng.random(links) < .95
    sizes = (nodes - 1 - group[source]) // clusters + 1
    target[local] = (group[source] + clusters * (rng.random(links) * sizes).astype(int))[local]
    return dict(
        clusters=[dict(id=str(j), label=str(j), kind='vault' if j == 0 else 'project',
                       anchor=a.tolist()) for j, a in enumerate(anchors)],
        nodes=[dict(id=str(j), cluster=str(group[j]), label=str(j), deg=0) for j in range(nodes)],
        links=[dict(s=str(s), t=str(t), kind='include') for s, t in zip(source, target)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nodes', type=int, default=8000)
    parser.add_argument('--links', type=int, default=12000)
    parser.add_argument('--clusters', type=int, default=15)
    parser.add_argument('--steps', '-N', type=int, default=100)
    parser.add_argument('--max-ms', type=float, default=1000 / 15)
    args = parser.parse_args()
    if min(args.nodes, args.clusters, args.steps) < 1 or args.links < 0:
        parser.error('nodes, clusters and steps must be positive; links must be nonnegative')
    if not np.isfinite(args.max_ms) or args.max_ms <= 0:
        parser.error('max-ms must be finite and positive')
    layout = Layout(make_graph(args.nodes, args.links, args.clusters))
    start = time.perf_counter()
    for _ in range(args.steps):
        layout.step()
    mean_ms = (time.perf_counter() - start) * 1000 / args.steps
    print(f'{args.nodes} nodes, {args.links} links, {args.clusters} clusters, '
          f'{args.steps} steps: mean {mean_ms:.3f} ms/step (max {args.max_ms:.3f})')
    return int(mean_ms > args.max_ms or not np.isfinite(layout.pos).all())


if __name__ == '__main__':
    raise SystemExit(main())
