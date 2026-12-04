from collections import defaultdict
from hashlib import blake2b

import numpy as np
import torch
import cardinality_calibration as formal


def prepare_calibration(qmod0):
    train=qmod0.read_triplets_from_txt('data/WN18RR/train.tsv')
    e2id=qmod0.read_entity('data/WN18RR/entities.txt')
    r2id=qmod0.read_entity('data/WN18RR/reverse_relations.txt')
    profile=qmod0.v11.build_relation_type_profile(
        qmod0.v11.add_reverse_triples(train),r2id)
    active=(profile[:,1]>.5).detach().cpu().numpy()
    stats=formal.build_dc_stats(train,e2id,r2id,active)
    assert len(train)==86835 and len(e2id)==40943 and int(active.sum())==7
    assert stats['pos16_count']==16259
    families=sorted({r for _,r,_ in train})
    F=len(families); E=len(e2id); R=len(r2id)
    assert F==11 and R==22
    pair=[(r2id[r],r2id['be'+r]) for r in families]
    family_ids={r:i for i,r in enumerate(families)}
    family_of=np.empty(R,dtype=np.int32)
    for i,(rr,rev) in enumerate(pair):family_of[rr]=family_of[rev]=i
    rnames={v:k for k,v in r2id.items()}
    enames={v:k for k,v in e2id.items()}
    original=np.array([(e2id[h],family_ids[r],e2id[t]) for h,r,t in train],dtype=np.int32)
    assert np.unique(original,axis=0).shape[0]==86835, 'STOP_TRAIN_DUPLICATES'

    # Original FP-PH computation retained byte-for-byte in relevant formula.
    full_td=stats['tail_degree'].astype(np.int32)
    gfull=(stats['cell16']%4).astype(np.int64)
    fp_pos=np.zeros((R,4,4),np.float64)
    fp_pops=[]
    for seed in (23,42,2026):
        perm=np.random.default_rng(seed).permutation(len(original))
        held=original[perm[:round(.1*len(original))]]
        removed=np.zeros_like(full_td)
        for fi,(rr,rev) in enumerate(pair):
            subset=held[held[:,1]==fi]
            np.add.at(removed[rr],subset[:,2],1)
            np.add.at(removed[rev],subset[:,0],1)
        j=formal.bin4_np(full_td-removed)
        pop=np.zeros((R,4,4),np.float64)
        for rr in np.flatnonzero(active):
            pop[rr]=formal.norm(np.bincount(j[rr]*4+gfull[rr],
                minlength=16).reshape(4,4)+1e-6)
        fp_pops.append(pop)
        for fi,(rr,rev) in enumerate(pair):
            subset=held[held[:,1]==fi]
            for rid,targets in ((rr,subset[:,2]),(rev,subset[:,0])):
                if active[rid]:np.add.at(fp_pos[rid],(j[rid,targets],gfull[rid,targets]),1)
    assert int(fp_pos.sum())==16259
    qbar=np.mean(fp_pops,axis=0)
    fp_lift=np.zeros_like(stats['lift16'])
    for rr in np.flatnonzero(active):
        x=fp_pos[rr]
        p=(x+128*qbar[rr])/(x.sum(-1,keepdims=True)+128.)
        fp_lift[rr]=np.log(p/qbar[rr]).clip(-2,2)
    assert np.isfinite(fp_lift).all()

    # Unique-group 10% holdout in each relation-family, preserving other families.
    # Hash based on entity/relation names, NOT catalog id order.
    def selected(seed,rr,tail):
        v=f'{seed}\x1f{rnames[rr]}\x1f{enames[tail]}'.encode()
        return int.from_bytes(blake2b(v,digest_size=8).digest(),'big')<(1<<64)//10

    def split(data,seed):
        chosen={}
        for h,f,t in data:
            rr,rev=pair[int(f)]
            if active[rr]:chosen.setdefault((rr,int(t)),selected(seed,rr,int(t)))
            if active[rev]:chosen.setdefault((rev,int(h)),selected(seed,rev,int(h)))
        kept=[];held=[];positive=set()
        for h,f,t in data:
            rr,rev=pair[int(f)]
            hk=chosen.get((rr,int(t)),False)
            rk=chosen.get((rev,int(h)),False)
            if hk or rk:
                held.append((h,f,t))
                if hk and active[rr]:positive.add((rr,int(t)))
                if rk and active[rev]:positive.add((rev,int(h)))
            else:kept.append((h,f,t))
        for h,f,t in kept:
            rr,rev=pair[int(f)]
            assert (rr,int(t)) not in positive and (rev,int(h)) not in positive
        return kept,held,sorted(positive)

    def ref_state(data):
        td=np.zeros((R,E),dtype=np.int32)
        role=np.zeros((R,E),dtype=np.bool_)
        fam=np.zeros((F,E),dtype=np.int32)
        total=np.zeros(E,dtype=np.int32)
        for h,f,t in data:
            h=int(h);f=int(f);t=int(t)
            rr,rev=pair[f]
            td[rr,t]+=1;td[rev,h]+=1
            role[rr,h]=True;role[rev,t]=True
            fam[f,h]+=1;fam[f,t]+=1
            total[h]+=1;total[t]+=1
        assert np.all(total[None,:]-fam>=0)
        return td,role,fam,total

    # Reproduce the exact previously reported outer holdout before fitting.
    ck_ref,ck_held,ck_pos=split(original,42)
    assert len(ck_ref)==81487 and len(ck_held)==5348 and len(ck_pos)==5113, 'STOP_OOF_SPLIT_MISMATCH'
    del ck_ref,ck_held,ck_pos
    print('TRAIN_ONLY_GROUP_SPLIT_PARITY_PASS',flush=True)

    n_pos=np.zeros((R,10),dtype=np.int64)
    n_bg=np.zeros((R,10),dtype=np.int64)
    pos_role=np.zeros((R,10,R),np.float64)
    bg_role=np.zeros((R,10,R),np.float64)
    for seed in (23,2026,1108):
        ref,held,pos=split(original,seed)
        td,role,fam,total=ref_state(ref)
        for rr in np.flatnonzero(active):
            outside=total-fam[family_of[rr]]
            for n in range(1,10):
                pool=np.flatnonzero((td[rr]==0)&(outside==n))
                if len(pool)<50:continue
                n_bg[rr,n]+=len(pool)
                bg_role[rr,n]+=role[:,pool].sum(axis=1)
        for rr,t in pos:
            assert td[rr,t]==0,'STOP_GROUP_LEAK'
            n=int(total[t]-fam[family_of[rr],t])
            if 1<=n<=9 and np.count_nonzero((td[rr]==0)&(total-fam[family_of[rr]]==n))>=50:
                n_pos[rr,n]+=1
                pos_role[rr,n]+=role[:,t]
        print('ROLE_TRAIN_ONLY_GROUP_FOLD',seed,len(ref),len(held),len(pos),flush=True)
    weights=np.zeros((R,10,R),np.float64)
    supported=(n_pos>=10)&(n_bg>=100)
    for rr in np.flatnonzero(active):
        for n in range(1,10):
            if not supported[rr,n]:continue
            bg=(bg_role[rr,n]+.5)/(n_bg[rr,n]+1.)
            post=(pos_role[rr,n]+20.*bg)/(n_pos[rr,n]+20.)
            bg=np.clip(bg,1e-5,1-1e-5);post=np.clip(post,1e-5,1-1e-5)
            w=np.log(post/(1-post))-np.log(bg/(1-bg))
            w=np.clip(w,-3.,3.)
            f=family_of[rr]; fwd,rev=pair[f]
            w[[fwd,rev]]=0.
            weights[rr,n]=w
    assert np.isfinite(weights).all()

    # Preserve every 16-cell probability mass; only reorder candidates inside it.
    LAM=.25
    alltd,allrole,allfam,alltotal=ref_state(original)
    assert np.array_equal(alltd,stats['tail_degree'])
    def role_matrix(permuted=False):
        score=np.zeros((R,E),np.float32)
        for rr in np.flatnonzero(active):
            outside=alltotal-allfam[family_of[rr]]
            fwd,rev=pair[family_of[rr]]
            a=np.asarray([k for k in range(R) if k not in (fwd,rev)])
            for n in range(1,10):
                if not supported[rr,n]:continue
                candidates=np.flatnonzero((alltd[rr]==0)&(outside==n))
                if not len(candidates):continue
                w=weights[rr,n].copy()
                if permuted:
                    w0=np.zeros(R)
                    w0[a]=w[a[np.random.default_rng(7*100+int(rr)).permutation(len(a))]]
                    w=w0
                raw=w@allrole[:,candidates]
                score[rr,candidates]=(LAM*np.clip(raw,-3.,3.)).astype(np.float32)
        return score
    real_score=role_matrix(False)
    null_score=role_matrix(True)
    assert np.isfinite(real_score).all() and np.isfinite(null_score).all()
    assert np.max(abs(real_score))<=3*LAM+1e-6
    assert np.all(real_score[~active]==0)
    print('TYPED_ROLE_FIXED_DESIGN','LAMBDA',LAM,'TOTAL_SUPPORTED_BINS',int(supported.sum()),
          'MAX_ABS_DELTA',float(np.max(abs(real_score))),flush=True)

    # Exact within-16-cell mass conservation after adding typed candidate information.
    def cell_normalized(base_logits,relations,buffers,delta_matrix):
        cells=buffers['cell16'][relations]
        p=base_logits.to(torch.float64).softmax(-1)
        delta=delta_matrix[relations].to(torch.float64)
        weights=p*delta.exp()
        mass=torch.zeros((p.shape[0],16),device=p.device,dtype=p.dtype)
        mass.scatter_add_(1,cells,p)
        mass_alt=torch.zeros_like(mass)
        mass_alt.scatter_add_(1,cells,weights)
        norm=(mass_alt.clamp_min(1e-30)/mass.clamp_min(1e-30)).log()
        return base_logits.to(torch.float64)+delta-norm.gather(1,cells)

    def as_buffers(device):
        d={}
        for key in ('head_degree','tail_degree','cell16','prior','lift16','active'):
            val=fp_lift if key=='lift16' else stats[key]
            dtype=(torch.float32 if key in ('prior','lift16') else
                   torch.bool if key=='active' else torch.long)
            d[key]=torch.as_tensor(val,device=device,dtype=dtype)
        return d

    return {
        "train": train, "e2id": e2id, "r2id": r2id,
        "stats": stats, "active": active, "fp_lift": fp_lift,
        "qbar": qbar, "fp_pos": fp_pos,
        "real_score": real_score, "null_score": null_score,
        "cell_normalized": cell_normalized, "as_buffers": as_buffers,
    }
