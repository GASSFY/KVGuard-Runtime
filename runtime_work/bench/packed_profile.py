"""Equal-input packed kernel comparison, not model throughput."""
import argparse
import json
import statistics
import torch

from cot_kvguard.kernels.mixed_stream import MixedStream
from runtime_work.kvguard.packed import PagePool, PackedRequest, attend
from runtime_work.kvguard.positions import boundary


def measure(call, repeats):
    for _ in range(10):
        call()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(repeats)]
    for start, end in pairs:
        start.record()
        call()
        end.record()
    torch.cuda.synchronize()
    samples = [a.elapsed_time(b) for a,b in pairs]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.inference_mode()
def run(pages, repeats):
    if not 4 <= pages <= 256 or repeats < 1:
        raise ValueError("expected 4..256 pages and positive repeat count")
    torch.manual_seed(343)
    p = 32 + (pages-4)*128
    n, h = 2, 2
    norms, prior = torch.rand(n,h,128), torch.rand(n,h)
    pool = PagePool(norms,prior,pages)
    r = PackedRequest(pool,p)
    def rand(heads, length):
        return torch.randn(n,heads,length,128,device="cuda",dtype=torch.bfloat16)
    x,y = rand(h,boundary(p)+1), rand(h,boundary(p)+1)
    r.prefill(rand(h*4,p),x[:,:,:p],y[:,:,:p])
    for t in range(p,r.boundary):
        r.write(x[:,:,t:t+1],y[:,:,t:t+1])
        r.commit()
    r.refresh()
    t = r.boundary
    r.write(x[:,:,t:t+1],y[:,:,t:t+1])
    base = MixedStream(r.levels,norms,pages)
    base.k.copy_(r.k)
    base.v.copy_(r.v)
    for j, pid in enumerate(r.ids):
        span = slice(32+j*128,160+j*128)
        base.seal(j,x[:,:,span],y[:,:,span])
        for a,b in [(base.vc[:,j],pool.vc[:,pid]),(base.km[:,j].flatten(1),pool.km[:,pid]),
                    (base.vm[:,j].flatten(1),pool.vm[:,pid])]:
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        valid = torch.cat([base.kc[i,j,:int(r.kb[i].sum())] for i in range(n)])
        assert torch.equal(valid,pool.kc[pid])
    length = torch.tensor([t+1],device="cuda",dtype=torch.int32)
    q = rand(h*4,1)[:1]
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, seed=343,
                  pages=pages, scope="single layer attention including dispatch and temporary buffers",
                  legacy_page_bytes=sum(a.nbytes for a in
                                        (base.kc,base.vc,base.km,base.vm,base.vb,base.vo)),
                  packed_page_bytes=pool.bytes(), mask_bytes=pool.mask.nbytes,
                  legacy_index_bytes=base.vb.nbytes+base.vo.nbytes, timing={})
    for chunk in [1,2,4]:
        base.chunk = chunk
        def original():
            return base.attention(0,q,length)
        def paged():
            return attend([r],0,q,chunk)
        torch.testing.assert_close(original(),paged(),rtol=0,atol=0)
        report["timing"][chunk] = {"legacy": measure(original,repeats),
                                   "paged": measure(paged,repeats)}
    r.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = run(args.pages,args.repeats)
    with open(args.output, "x", encoding="utf8") as out:
        json.dump(report,out,indent=2)
    print({k:v for k,v in report.items() if k!="timing"})
    for chunk,row in report["timing"].items():
        print(chunk,{k:v["median_ms"] for k,v in row.items()})
