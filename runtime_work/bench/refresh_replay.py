"""Small fixed-input calibration experiment, no model download or server."""
import argparse
import json

import numpy as np
import torch

from runtime_work.kvguard.engine import Engine
from runtime_work.kvguard.executor import GPUExecutor
from runtime_work.kvguard.policy import policy_from_tensor
from runtime_work.kvguard.replay_cache import ReplayCache
from runtime_work.tests.reference import build_reference


class ReplayExecutor(GPUExecutor):
    """Real tensor operations with fixed token IDs, never count as model inference."""
    simulated = True
    stream_label = 'cpu'

    def __init__(self, cache):
        self.cache = cache
        super().__init__(self.step)

    def step(self, action):
        if action.kind == "PREFILL":
            return {"q_stats": self.cache.prefill(), "token": 1}
        if action.kind == "DECODE":
            self.cache.append()
            return {"token": 1}
        if action.kind == "REFRESH_GROUP":
            return {"levels": self.cache.refresh()}
        return {}


def run(prompt, device):
    ref = build_reference(prompt)
    # V selection is sensitive to backend reduction order. Compare on CPU;
    # the optional GPU check below exercises the K statistics and level map.
    policy = policy_from_tensor(ref["prior"])
    cache = ReplayCache(policy, ref["prior"], ref["norms"], ref["source_queries"],
                        ref["source_keys"], ref["source_values"])
    engine = Engine(ReplayExecutor(cache))
    engine.add("demo", prompt_fixture="synthetic", prompt_len=prompt,
               max_new=ref["boundary"] + 258 - prompt, arrival_ns=0)
    engine.drain()
    req = engine.requests["demo"]
    np.testing.assert_array_equal(req.levels, ref["levels"])
    for actual, expected in [(cache.keys, ref["final_keys"]), (cache.values, ref["final_values"]),
                             (req.q_stats, ref["q_abs"])]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if device == "cuda":
        keys = ref["source_keys"][:, :, :ref["boundary"]].cuda()
        gpu_map = policy.levels_from_cache(req.q_stats.cuda(), keys, ref["prior"])
        np.testing.assert_array_equal(gpu_map, req.levels)
    return dict(simulated=True, prompt=prompt, boundary=ref["boundary"],
                appends_to_refresh=ref["boundary"] - prompt, final_length=req.L,
                level_shape=list(req.levels.shape), K_bits=float((2 << req.levels).mean()),
                cpu_reconstruction="exact", cuda_K_map="exact" if device == "cuda" else "not run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=int, default=2207)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(args.prompt, args.device), indent=2))
