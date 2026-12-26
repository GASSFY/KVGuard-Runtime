"""Real Llama layers with paired original/new cache reads on the same inputs."""
import json
import torch
import numpy as np
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from cot_kvguard.probe_runner import compute_wo_channel_norms
from bench.efficiency.refresh_stream import RefreshCache
from runtime_work.kvguard.packed import PagePool, PackedRequest, attend, strict_attention


@torch.inference_mode()
def run(prompt=287, steps=390, *, fused=False, prefill_chunk=None, chunk=4):
    torch.manual_seed(151)
    config = LlamaConfig(vocab_size=128, hidden_size=512, intermediate_size=768,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=128, max_position_embeddings=4096)
    model = LlamaForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
    norms = compute_wo_channel_norms(model)
    prior = torch.rand(2, 2)
    old = RefreshCache(norms, prior, prompt, prompt+steps, 1., chunk)
    old.begin()
    pool = PagePool(norms, prior, (prompt+steps-32)//128)
    new = PackedRequest(pool, prompt)
    tokens = torch.arange(prompt, device="cuda").view(1,-1) % 128
    collected = []
    chunks = [[] for _ in range(config.num_hidden_layers)]
    chunk_start = None
    errors = []
    layer_outputs = {}
    layer_errors = []
    use_old = False

    def callback(module, query, key, value, attention_mask, **kwargs):
        i = module.layer_idx
        if chunk_start is not None:
            chunks[i].append((query[0],key[0],value[0]))
            from torch.nn.attention.bias import causal_lower_right
            # Each new query can see all preceding tokens and itself.
            ks, vs = [torch.cat(parts,1)[None] for parts in list(zip(*chunks[i]))[1:]]
            assert ks.size(2) == chunk_start + query.size(2)
            out = torch.nn.functional.scaled_dot_product_attention(
                query,ks,vs,attn_mask=causal_lower_right(query.size(2),ks.size(2)),
                enable_gqa=True)
        elif query.size(2) > 1:
            old.prefill(i, query, key[0], value[0])
            collected.append((query[0], key[0], value[0]))
            out = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, is_causal=True, enable_gqa=True)
        elif use_old:
            pos = 32 + (new.length - 32) % 128
            old.s.k[i,:,pos:pos+1].copy_(key[0])
            old.s.v[i,:,pos:pos+1].copy_(value[0])
            args = (old.ptr,old.boundary) if new.length < old.boundary else ()
            out = old.s.attention(i,query,new.visible,*args)
            layer_outputs[i] = out.clone()
        else:
            new.write_layer(i,key[0],value[0])
            out = (attend([new],i,query,chunk,reduction_pages=pool.capacity)
                   if fused else strict_attention(new,i,query,pool.capacity,chunk))
            layer_errors.append((out.float()-layer_outputs.pop(i).float()).abs().max())
        return out.transpose(1,2).contiguous(), None

    tag = "kvguard_local_parity"
    if tag in ALL_ATTENTION_FUNCTIONS:
        raise RuntimeError("attention name already registered")
    original = config._attn_implementation
    ALL_ATTENTION_FUNCTIONS[tag] = callback
    try:
        config._attn_implementation = tag
        initial = model(input_ids=tokens,use_cache=False,logits_to_keep=1).logits
        token = initial.argmax(-1)
        reference = tuple(torch.stack(x) for x in zip(*collected))
        inputs = reference
        if prefill_chunk is not None:
            if prefill_chunk < 1:
                raise ValueError("invalid chunk")
            # Match GEMM row counts of the unchunked reference. Only
            # attention and KV storage use the true prefix length.
            def pad(mod,args):
                return (torch.nn.functional.pad(args[0],(0,0,0,prompt-args[0].size(1))),)
            def trim(mod,args,out):
                return out[:,:end-chunk_start]
            hooks = []
            for mod in model.model.modules():
                if isinstance(mod,torch.nn.Linear):
                    hooks.extend((mod.register_forward_pre_hook(pad),mod.register_forward_hook(trim)))
            for chunk_start in range(0,prompt,prefill_chunk):
                end = min(prompt,chunk_start+prefill_chunk)
                positions = torch.arange(chunk_start,end,device="cuda")
                last = model(input_ids=tokens[:,chunk_start:end],position_ids=positions[None],
                             cache_position=positions,use_cache=False,logits_to_keep=1).logits
            for hook in hooks:
                hook.remove()
            chunk_start = None
            inputs = tuple(torch.stack([torch.cat([block[j] for block in layer],1)
                                        for layer in chunks]) for j in range(3))
            for a,b in zip(reference,inputs):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            torch.testing.assert_close(last,initial,atol=0,rtol=0)
            chunks.clear()
        new.prefill(*inputs)
        torch.testing.assert_close(old.q,new.q_stats,atol=0,rtol=0)
        for pos in range(prompt, prompt+steps):
            position = torch.tensor([pos],device="cuda")
            def step():
                return model(input_ids=token, position_ids=position[None], cache_position=position,
                             use_cache=False,logits_to_keep=1).logits
            use_old = True
            expected = step()
            use_old = False
            actual = step()
            errors.append((actual-expected).abs().max())
            token = expected.argmax(-1)
            new.commit()
            if (new.length-32)%128 == 0:
                old.seal(new.length)
            if new.length == new.boundary:
                np.testing.assert_array_equal(old.levels,new.refresh())
        max_attention = float(torch.stack(layer_errors).max())
        assert max_attention == 0.0, (max_attention,torch.stack(layer_errors).nonzero()[:10])
        max_error = float(torch.stack(errors).max())
        assert max_error == 0.0 and new.levels is not None, (max_error,torch.stack(errors).nonzero()[:10],new.length,new.boundary)
        return dict(backend="fused" if fused else "strict", model="random Llama", prompt=prompt, layers=2, steps=steps,
                    boundary=new.boundary, chunk=chunk, prefill_chunk=prefill_chunk,
                    max_attention_error=max_attention, max_logit_error=max_error)
    finally:
        config._attn_implementation = original
        del ALL_ATTENTION_FUNCTIONS[tag]
        new.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fused", action="store_true", help="diagnostic: keep zero-error assertion")
    parser.add_argument("--prefill-chunk",type=int)
    parser.add_argument("--chunk",type=int,choices=(1,2,4),default=4)
    print(json.dumps(run(**vars(parser.parse_args()))))
