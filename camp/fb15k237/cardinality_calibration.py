import numpy as np

GAMMA=0.30
SEEDS_FOR_PRIOR=(23,42,2026)

def require(ok,msg):
    if not ok:raise RuntimeError("STOP_"+msg)

def bin4_np(a):
    a=np.asarray(a)
    return np.where(a==0,0,np.where(a==1,1,np.where(a<=3,2,3))).astype(np.int64)
def xbin_np(a):
    a=np.asarray(a)
    return np.where(a==0,0,np.where(a<=2,1,np.where(a<=9,2,3))).astype(np.int64)
def norm(a):
    x=np.maximum(np.asarray(a,dtype=np.float64),0)+1e-9
    return x/x.sum(-1,keepdims=True)
def smooth(a,base,k):
    return norm(a+k*norm(base))

def build_dc_stats(raw,entity2id,relation2id,active):
    """All statistics TRAIN-only. Input is ORIGINAL-direction raw TRAIN."""
    require(len(raw)>0,"EMPTY_TRAIN")
    require(len(entity2id)>0 and len(relation2id)>0,"CATALOG_COUNTS")
    relations=sorted({r for _,r,_ in raw})
    require(len(relations)>0 and len(relation2id)==2*len(relations),"ORIGINAL_RELATIONS")
    require(all(not r.startswith("be") for r in relations),"ORIGINAL_RELATION_PREFIX")
    require(all(("/be"+r) in relation2id for r in relations),"INVERSE_RELATIONS")
    orig_index={r:i for i,r in enumerate(relations)}
    F=len(relations)
    family=np.empty(len(relation2id),dtype=np.int64)
    for r in relations:
        family[relation2id[r]]=orig_index[r]
        family[relation2id["/be"+r]]=orig_index[r]
    active_ids=[i for i,v in enumerate(active) if v]
    require(len(active_ids)>0,"NO_ACTIVE_ONE_TO_MANY_DIRECTIONS")
    ar=np.asarray([(entity2id[h],orig_index[r],entity2id[t])
                   for h,r,t in raw],dtype=np.int32)
    require(len(np.unique(ar,axis=0))==len(ar),"DUPLICATE_TRAIN_TRIPLES")
    E=len(entity2id);R=len(relation2id)
    origrids=[(relation2id[r],relation2id["/be"+r]) for r in relations]

    def state(rows,with_population=True):
        hd=np.zeros((R,E),dtype=np.int32)
        td=np.zeros((R,E),dtype=np.int32)
        fam=np.zeros((F,E),dtype=np.int32)
        tot=np.zeros(E,dtype=np.int32)
        h,ir,t=rows.T
        for oi,(rid,rev) in enumerate(origrids):
            mask=(ir==oi)
            a,b=h[mask],t[mask]
            np.add.at(hd[rid],a,1);np.add.at(td[rid],b,1)
            np.add.at(hd[rev],b,1);np.add.at(td[rev],a,1)
            np.add.at(fam[oi],a,1);np.add.at(fam[oi],b,1)
        np.add.at(tot,h,1);np.add.at(tot,t,1)
        outside=tot[None,:]-fam[family]
        require(np.all(outside>=0),"NEGATIVE_OUTSIDE_FAMILY")
        hb=bin4_np(hd);tb=bin4_np(td);gb=xbin_np(outside)
        pop=np.zeros((R,4,4),dtype=np.float64)
        if with_population:
            for rr in active_ids:
                pop[rr]=norm(np.bincount(tb[rr]*4+gb[rr],
                                         minlength=16).reshape(4,4)+1e-6)
        return hd,td,hb,tb,gb,pop

    pos4=np.zeros((R,4,4),dtype=np.float64)
    pos16=np.zeros((R,4,4),dtype=np.float64)
    populations=[]
    for seed in SEEDS_FOR_PRIOR:
        perm=np.random.default_rng(seed).permutation(len(ar))
        n=round(.1*len(ar))
        ref=ar[perm[n:]]; held=ar[perm[:n]]
        _,_,hb,tb,gb,pop=state(ref)
        populations.append(pop)
        for hi,oi,ti in held:
            rid,rev=origrids[int(oi)]
            for rr,head_id,tail_id in (
                (rid,int(hi),int(ti)),(rev,int(ti),int(hi))):
                if rr not in active_ids: continue
                i,j,g=(int(hb[rr,head_id]),
                       int(tb[rr,tail_id]),int(gb[rr,tail_id]))
                pos4[rr,i,j]+=1
                pos16[rr,j,g]+=1
    require(int(pos4.sum())==int(pos16.sum()),"PSEUDO_TARGET_PARITY")
    pooled=pos4[active_ids].sum(0)
    tail_type=norm(pooled.sum(0))
    head_cond=np.stack([
        smooth(pooled[i],tail_type,64.) for i in range(4)
    ])
    rel_marg=np.stack([
        smooth(pos4[r].sum(0),tail_type,128.) for r in range(R)
    ])
    factor=norm(rel_marg[:,None,:]*head_cond[None,:,:]/tail_type[None,None,:])
    qbar=np.mean(populations,axis=0)
    ratio=np.ones((R,4,4),dtype=np.float64)
    for rr in active_ids:
        x=pos16[rr]
        p=(x+128.*qbar[rr])/(x.sum(-1,keepdims=True)+128.)
        ratio[rr]=p/qbar[rr]
    lift=np.log(ratio).clip(-2.,2.)
    hd,td,hb,tb,gb,_=state(ar,False)
    require(np.all(np.isfinite(lift)) and np.all(np.isfinite(factor)),
            "PROFILE_NAN")
    assert np.allclose(factor.sum(-1),1,atol=1e-7)
    return {"head_degree":hd,"tail_degree":td,
            "cell16":tb*4+gb,"prior":factor,
            "lift16":lift,"active":np.asarray(active,dtype=bool),
            "pos16_count":int(pos16.sum())}

def apply_16(logits,heads,relations,tails,is_training,buffers,no_cross=False):
    """16 distinct candidate states. LOO of target and its inverse at TRAIN."""
    import torch
    import torch.nn.functional as F
    B,E=logits.shape
    hd=buffers["head_degree"]
    td=buffers["tail_degree"]
    cell_full=buffers["cell16"]
    rows=torch.arange(B,device=logits.device)
    gate=buffers["active"][relations].to(logits.dtype)

    hdegree=hd[relations,heads]
    if is_training:
        tdegree=td[relations,tails]
        require(bool((hdegree>=1).all()) and bool((tdegree>=1).all()),
                "TRAIN_TARGET_NOT_IN_REFERENCE")
        # Exact LOO for both directed representations of the current edge.
        head_bin=torch.where(hdegree-1==0,0,
                 torch.where(hdegree-1==1,1,
                 torch.where(hdegree-1<=3,2,3)))
        target_j=torch.where(tdegree-1==0,0,
                 torch.where(tdegree-1==1,1,
                 torch.where(tdegree-1<=3,2,3)))
        cell=cell_full[relations].clone()
        target_g=cell[rows,tails]%4
        cell[rows,tails]=4*target_j+target_g
        # Outside-family participation cannot change when removing
        # a fact from the current relation family.
    else:
        head_bin=torch.where(hdegree==0,0,
                 torch.where(hdegree==1,1,
                 torch.where(hdegree<=3,2,3)))
        cell=cell_full[relations]
    require(bool(((cell>=0)&(cell<16)).all()),"CELL_OUT_OF_RANGE")
    cand_j=torch.div(cell,4,rounding_mode="floor")

    qprob=F.softmax(logits.float(),dim=1)
    q16=torch.zeros((B,16),device=logits.device,
                    dtype=torch.float32).scatter_add_(1,cell,qprob)
    q16=q16.reshape(B,4,4)
    q4=q16.sum(-1)
    target_prior=buffers["prior"][relations,head_bin]
    base=(target_prior.clamp_min(1e-9).log()-
          q4.clamp_min(1e-9).log()).clamp(-3.,3.)
    lift=buffers["lift16"][relations]
    if no_cross: lift=lift*0.
    exponent=GAMMA*lift
    num=(q16*torch.exp(exponent)).sum(-1)
    center=torch.where(
        q4>1e-12,
        torch.log((num/q4.clamp_min(1e-12)).clamp_min(1e-12)),
        torch.zeros_like(q4)
    )
    z16=GAMMA*base[:,:,None]+exponent-center[:,:,None]
    corr=z16.reshape(B,16).gather(1,cell)
    scored=logits+gate[:,None]*corr.to(logits.dtype)
    require(bool(torch.isfinite(scored).all()),"NONFINITE_CORRECTED_SCORES")
    return scored,z16

