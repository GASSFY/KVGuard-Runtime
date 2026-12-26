"""Derived from cot_kvguard/kernels/mixed_stream.py _partial.
Batch rows, logical-to-physical lookup, uint16 V layout. Keep original reduction order.
"""
import triton
import triton.language as tl
from cot_kvguard.kernels.mixed_stream import _read


@triton.jit
def _pop(x):
    return tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r",
                                     args=[x.to(tl.int32)], dtype=tl.int32,
                                     is_pure=True, pack=1)


@triton.jit
def _partial(Q,K,V,KC,VC,KM,VM,KB,KO,Mask,Table,Order,Len,P,L,
             H:tl.constexpr,G:tl.constexpr,N:tl.constexpr,QH:tl.constexpr,
             KS:tl.constexpr,VS:tl.constexpr,CHUNK:tl.constexpr,
             DENSE_PTR,DENSE_T:tl.constexpr,LAYER):
    row=tl.program_id(2)
    h=tl.program_id(0)
    Q += row*H*G*128
    K += row*H*160*128
    V += row*H*160*128
    KB += row*H*512
    KO += row*H*512
    Len += row
    P += row*H*G*N*128
    L += row*H*G*N
    part=tl.program_id(1)
    length=tl.load(Len)
    pages=(length-33)//128
    r=tl.arange(0,16)
    d=tl.arange(0,128)
    t=tl.arange(0,32)
    head=h*G+r
    dst=head*N+part
    num=pages*(4//CHUNK)
    if part>=num+5:
        tl.store(L+dst,-float('inf'),r<G)
        tl.store(P+dst[:,None]*128+d[None,:],0.,r[:,None]<G)
        return
    q=tl.load(Q+head[:,None]*QH+d[None,:],r[:,None]<G,0)
    if part<num:
        logical=part//(4//CHUNK)
        pg=tl.load(Table+row*((N-5)//(4//CHUNK))+logical).to(tl.int64)
        m=tl.full([16],-1.e30,tl.float32)
        den=tl.full([16],0.,tl.float32)
        acc=tl.full([16,128],0.,tl.float32)
        if DENSE_T == -1:
            stride = tl.load(DENSE_PTR+row*2+1).to(tl.int32)
        else:
            stride = DENSE_T
        for split in tl.range(0,CHUNK,num_stages=1):
            gh=(h*4+(part*CHUNK)%4+split)*128
            gk=gh+d
            if DENSE_T == 0:
                k=_read(KC+pg*KS,KM+pg*H*1024,gk[None,:],t[:,None],
                        tl.load(KB+gk)[None,:],tl.load(KO+gk)[None,:])
            elif stride != 0:
                dense = tl.load(DENSE_PTR+row*2).to(tl.pointer_type(tl.bfloat16))
                pos = 32 + logical*128 + ((part*CHUNK)%4+split)*32 + t
                k = tl.load(dense + ((LAYER*H+h)*stride+pos[:,None])*128+d[None,:])
            else:
                k=_read(KC+pg*KS,KM+pg*H*1024,gk[None,:],t[:,None],
                        tl.load(KB+gk)[None,:],tl.load(KO+gk)[None,:])
            gv=gh+t[:,None]*4+d[None,:]//32
            idx=2*(pg*H+h)
            mask=tl.load(Mask+idx).to(tl.int32) | (tl.load(Mask+idx+1).to(tl.int32)<<8)
            a=(part*CHUNK)%4+split
            col=d[None,:]//32
            line=(mask>>(4*a))&15
            before=_pop(mask&((1<<(4*a))-1))
            extra=32*before+t[:,None]*_pop(line)+_pop(line&((1<<col)-1))
            # Tensor (not scalar) byte load matches frozen VB's producer
            # width. On SM86 / Triton 3.3 scalar extraction changes W@V
            # MMA kWidth 4 -> 2 and changes FP32 partial sums.
            bits=tl.load(Mask+idx+((gv%512)//256)).to(tl.int32)
            bits=2+2*((bits>>((a%2)*4+col))&1)
            off=h*1280+2*(gv-h*512)+2*extra
            v=_read(VC+pg*VS,VM+pg*H*1024,gv,d[None,:]%32,bits,off)
            z=tl.dot(q,tl.trans(k))*0.08838834764831845
            mx=tl.maximum(m,tl.max(z,1))
            alpha=tl.exp(m-mx)
            w=tl.exp(z-mx[:,None])
            den=den*alpha+tl.sum(w,1)
            acc=acc*alpha[:,None]+tl.dot(w.to(tl.bfloat16),v)
            m=mx
        o=acc/den[:,None]
    else:
        a=(part-num)*32+t
        vi=tl.load(Order+h*128+d)
        k=tl.load(K+h*160*128+a[:,None]*128+d[None,:])
        v=tl.load(V+h*160*128+a[:,None]*128+vi[None,:])
        z=tl.dot(q,tl.trans(k))*0.08838834764831845
        z=tl.where(a[None,:]<length-pages*128,z,-float('inf'))
        m=tl.maximum(tl.max(z,1),-1.e30)
        w=tl.exp(z-m[:,None])
        den=tl.maximum(tl.sum(w,1),1.e-30)
        o=tl.dot(w.to(tl.bfloat16),v)/den[:,None]
    tl.store(P+dst[:,None]*128+d[None,:],o,r[:,None]<G)
    tl.store(L+dst,m+tl.log(den),r<G)


