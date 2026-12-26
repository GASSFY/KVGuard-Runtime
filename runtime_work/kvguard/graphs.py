"""Bounded CUDA graph cache for a single pool on its owning stream."""
import torch
from .packed import launch


class AttentionGraphs:
    def __init__(self, pool, limit=8):
        self.pool = pool
        self.limit = limit
        self.entries = {}
        self.hits = self.fallbacks = 0

    def run(self, pool, layer, args, chunk):
        if pool is not self.pool:
            raise ValueError("graph pools cannot be shared")
        key = layer, chunk, tuple((x.shape, x.dtype) for x in args)
        if key not in self.entries:
            if len(self.entries) >= self.limit:
                self.fallbacks += 1
                return launch(pool, layer, *args, chunk)
            static = tuple(x.clone() for x in args)
            stream = torch.cuda.Stream()
            stream.wait_stream(pool.stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    launch(pool, layer, *static, chunk)
                with torch.cuda.graph(graph, stream=stream):
                    out = launch(pool, layer, *static, chunk)
            pool.stream.wait_stream(stream)
            self.entries[key] = graph, static, out
        else:
            self.hits += 1
        graph, static, out = self.entries[key]
        for dst, src in zip(static, args):
            dst.copy_(src)
        graph.replay()
        return out.clone()
