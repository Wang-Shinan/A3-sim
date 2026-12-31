"""Deterministic RGBD sample schedule; only admitted training episodes can enter."""
from pathlib import Path
import json,os,hashlib,zlib,io,random,datetime,collections,threading
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
from PIL import Image
from reki.inference.features import EnvObs,build_inference_sample,decode_action
from reki.inference.spec import select_stats
from reki.data.robotics.normalization import normalize_feature,quantile_keys
from reki.data.robotics.registry import DATASETS
from reki.data.robotics.transforms import negate_gripper_dims
from reki.data.robotics.collate import combined_collate
from reki.policy.constants import ACTION,OBS_STATE,OBS_LANGUAGE_TOKENS,ACTION_IS_PAD
from deploy import ROOT,digest,unpack
SEED=161226514
BATCH=8
N=2000
TASK='Fill the target box.'
CAM=['front','left_wrist','right_wrist']
def read(p):return json.loads(Path(p).read_bytes())
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def publish(p,doc):
    tmp=p.with_name('.'+p.name+'.tmp')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def choose(n,out):
    if n:
        source=ROOT.parent/f'control/round-{n:03d}.json'
        intent=read(source)
        assert intent['approved'] is True and intent['steps']==N and intent['round']==n
        assert intent['parent_step']==60000+(n-1)*N
        if n>1:assert intent['parent_complete_sha256']==digest(ROOT/f'round-{n-1:03d}/complete.json')
    else:
        source=out/'sample.json'
        if not source.exists():
            index=read(ROOT.parents[1]/'reki_course_rgbd_20261216/render/index.json')
            rows=[r for r in index['rows'] if r['split']=='train' and r['accepted']]
            taken=[]
            for k in [0,1,2,3,4,5,20,21]:
                taken.append(min((r for r in rows if r['group']==k),key=lambda r:r['steps']))
            # Use one short prefilled trajectory and the recorded episode without geometry IDs.
            for j,entry in enumerate([min(rows,key=lambda r:r['steps']),next(r for r in rows if not r.get('has_geom_id'))]):
                if entry not in taken:taken[6+j]=entry
            publish(source,dict(rows=taken,formal=False,utc=now()))
        intent=read(source)
    rows=intent['rows']
    assert len({r['seed'] for r in rows})==len({r['scene_sha256'] for r in rows})==len(rows)
    for r in rows:
        assert r['accepted'] and r['split']=='train' and r['task']==TASK and r['steps']>=20
        assert r['stride']==5 and r['hz']==20 and r['frames']==(r['steps']+4)//5 and r['cameras']==CAM
    if n:
        counts=collections.Counter(r['group'] for r in rows)
        assert set(counts)==set(range(22)) and len(rows)>=220 and min(counts.values())>=5
        assert len(set(r['case'] for r in rows))==22
    return source,rows

def schedule(n,rows):
    rng=random.Random(SEED+n)
    cases=collections.defaultdict(list)
    for i,r in enumerate(rows):cases[r['group']].append(i)
    def cycle(values):
        while True:
            x=list(values)
            rng.shuffle(x)
            yield from x
    # Balance across 22 tasks, then episodes, then distinct terminal start ticks within an episode.
    episodes={k:cycle(v) for k,v in cases.items()}
    it=cycle(sorted(cases))
    last=[cycle(range(0,r['steps']-19,5)) for r in rows]
    order=[];covered=collections.Counter()
    for i in range((N if n else 2)*BATCH):
        ep=next(episodes[next(it)]) if n else i%len(rows)
        if not n:
            end=5*((rows[ep]['steps']-20)//5)
            t=min(40,end) if i<BATCH else end
        else:t=next(last[ep])
        chain=list(range(t%20,t+1,20))[-3:]
        order.append([ep,chain])
        covered[ep]+=1
    assert len(covered)==len(rows)
    cnt=collections.Counter(rows[e]['case'] for e,g in order)
    if n:assert len(cnt)==22 and max(cnt.values())-min(cnt.values())<=1
    return order,dict(train_episodes=len(rows),batches=len(order)//BATCH,groups=len(order),
        groups_by_case=dict(sorted(cnt.items())),groups_per_episode=[covered[j] for j in range(len(rows))],
        valid_action_blocks=sum(len(g) for e,g in order),history_lengths=dict(collections.Counter(len(g) for e,g in order)),
        late_groups=sum(g[-1]>=rows[e]['steps']//2 for e,g in order),seed=SEED+n)

def load_record(record,ticks):
    p=Path(record['path'])
    assert p.stat().st_size==record['bytes'] and digest(record['receipt'])==record['receipt_sha256']
    # One read of each original file. SHA covers all the original compressed data.
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==record['sha256']
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        arr={k:z[k] for k in ['rgb','frame_steps','depth_mm','action','state']}
    del raw
    f=record['frames'];n=record['steps']
    assert np.array_equal(arr['frame_steps'],np.arange(0,n,5))
    rgb,depth=arr['rgb'],arr['depth_mm']
    assert rgb.shape==(f,3,256,256,3) and rgb.dtype==np.uint8
    assert depth.shape==(f,3,256,256) and depth.dtype==np.uint16
    for k in ['state','action']:
        assert arr[k].shape==(n,8) and arr[k].dtype==np.float32 and np.isfinite(arr[k]).all()
    valid=(depth>0).sum(axis=(2,3))
    assert np.all(valid>0)
    packed={}
    for t in sorted(ticks):
        assert t%5==0 and t+20<=n
        i=t//5
        packed[t]=zlib.compress(rgb[i].tobytes()+depth[i].tobytes(),1)
    return arr['state'],arr['action'],packed,valid.sum(0).tolist()

def move(x):
    if torch.is_tensor(x):return x.cuda(non_blocking=True)
    if isinstance(x,list):return [move(i) for i in x]
    if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
    return x

class Dataset:
    def __init__(self,n,out,driver):
        self.out=out
        self.driver=driver
        self.source,self.rows=choose(n,out)
        self.order,self.coverage=schedule(n,self.rows)
        self.coverage['manifest_sha256']=digest(self.source)
        plan=out/'order.json'
        if plan.exists():assert read(plan)==self.order
        else:publish(plan,self.order)
        self.coverage['order_sha256']=digest(plan)
        self.storage={};self.raw={};self.actions={};self.bytes=0
        self.spill_count=0
        self.capacity=8*1024**3
        self.state_stats,self.action_stats=select_stats(driver.policy.stats,False,None)
        sp=driver.policy.spec
        assert sp.dataset=='a3_course_bc_left8' and sp.control_mode=='absolute joint' and sp.embodiment=='a3_left_joint'
        assert sp.camera_keys==['camera_top','camera_wrist_left','camera_wrist_right'] and sp.camera_indices is None
        assert driver.policy.train_cfg.history_k==3 and driver.policy.train_cfg.history_stride_s==1
        assert sp.chunk_size==sp.n_action_steps==20 and sp.action_dim==sp.state_dim==8
        wanted=collections.defaultdict(set)
        for ep,chain in self.order:wanted[ep].update(chain)
        clips={k:np.zeros(8,dtype=np.int64) for k in ['state','action']}
        total=0;error=0.;masks=[]
        # Keep no more than two decompressed episodes live in the preparation threads.
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=collections.deque()
            def submit(j):
                if j<len(self.rows):futures.append(pool.submit(load_record,self.rows[j],wanted[j]))
            submit(0);submit(1)
            for i,r in enumerate(self.rows):
                s,a,frames,valid=futures.popleft().result();submit(i+2)
                self.raw[i]=s
                total+=len(s);masks.append(valid)
                for key,stats,raw in [('state',self.state_stats,s),('action',self.action_stats,a)]:
                    lo,hi=(stats[k] for k in quantile_keys(stats))
                    clips[key]+=((raw<lo.numpy())|(raw>hi.numpy())).sum(0)
                norm=normalize_feature(torch.from_numpy(a),self.action_stats)
                negate_gripper_dims(norm,DATASETS[sp.dataset].gripper_flip_action)
                self.actions[i]=norm
                dec=decode_action(norm,self.action_stats,dataset=sp.dataset,euler_rot_dims=None)
                error=max(error,float(np.abs(np.clip(a,lo.numpy(),hi.numpy())-dec).max()))
                size=sum(map(len,frames.values()))
                if self.bytes+size<=self.capacity:
                    self.bytes+=size
                    for tick,b in frames.items():self.storage[i,tick]=b
                else:
                    root=out/'cache';root.mkdir(exist_ok=True)
                    path=root/f"{r['seed']}.bin"
                    with path.open('wb') as f:
                        for tick,b in frames.items():
                            self.storage[i,tick]=(path,f.tell(),len(b));f.write(b)
                    self.spill_count+=1
                if (i+1)%10==0:print('LOAD',now(),i+1,len(self.rows),self.bytes,self.spill_count)
        assert error<1e-5
        self.coverage.update(raw_steps=total,clipped_by_native_stats={k:a.tolist() for k,a in clips.items()},
            clipped_action_roundtrip=error,cached_bytes=self.bytes,cfs_spill_episodes=self.spill_count,
            valid_depth_pixels=np.array(masks).sum(0).tolist(),needed_frames=len(self.storage))
        publish(out/'coverage.json',self.coverage)
        # Populate the native tokenizer cache once on the main thread. The prompt and image sizes are fixed.
        self.probe=self.frame(0,min(wanted[0]))
        print('COVERAGE',now(),self.coverage['valid_action_blocks'],self.bytes,'clipping',self.coverage['clipped_by_native_stats'])

    def frame(self,ep,t):
        raw=self.storage[ep,t]
        if isinstance(raw,tuple):
            p,start,size=raw
            with p.open('rb') as f:f.seek(start);raw=f.read(size)
        buf=bytearray(zlib.decompress(raw))
        size=3*256*256
        rgb=np.frombuffer(buf,np.uint8,count=size*3).reshape(3,256,256,3)
        depth=np.frombuffer(buf,np.uint16,offset=size*3).reshape(3,256,256)
        return rgb,self.raw[ep][t],depth

    def sample(self,ep,ticks,check):
        policy=self.driver.policy
        sp=policy.spec
        items=[];targets=[]
        for t in ticks:
            rgb,state,depth=self.frame(ep,t)
            obs=EnvObs([Image.fromarray(x) for x in rgb],state,TASK)
            native=build_inference_sample(obs,preprocessor=policy.preprocessor,train_cfg=policy.train_cfg,state_stats=self.state_stats,
                embodiment=sp.embodiment,control_mode=sp.control_mode,device='cpu',camera_indices=sp.camera_indices,
                robot_type=sp.robot_type,fps=sp.prompt_fps,action_dim=sp.action_dim,dataset=sp.dataset)
            vision=native['vision_inputs'][0]
            assert vision['image_grid_thw'].tolist()==[[1,16,16]]*3
            if check:
                restored=unpack(vision['pixel_values'],policy.preprocessor._fast_img)
                assert torch.equal(restored,torch.from_numpy(rgb))
                decoded=policy.preprocessor.tokenizer.decode(native[OBS_LANGUAGE_TOKENS].tolist(),skip_special_tokens=False)
                assert TASK in decoded and sp.control_mode in decoded and sp.robot_type in decoded
            target=self.actions[ep][t:t+20]
            assert target.shape==(20,8)
            items.append({ACTION:target.clone(),ACTION_IS_PAD:torch.zeros(20,dtype=torch.bool),
                OBS_STATE:native[OBS_STATE][0],OBS_LANGUAGE_TOKENS:native[OBS_LANGUAGE_TOKENS],
                'vision_inputs':vision,'state_mlp_embodiment':sp.embodiment,'chunk_size':20,
                'camera_indices':torch.arange(3)})
            targets.append(torch.from_numpy(depth))
        return {'group_items':items},torch.stack(targets)

    def submit(self,pool,i,check=False):
        return [pool.submit(self.sample,ep,g,check) for ep,g in self.order[BATCH*i:BATCH*(i+1)]]

    def collate(self,jobs):
        assert len(jobs)==BATCH
        rows=[j.result() for j in jobs]
        batch=combined_collate([x[0] for x in rows])
        depth=torch.cat([x[1] for x in rows]).flatten(0,1)
        assert len(depth)==len(batch[ACTION])*3 and all((~m).all() for m in batch[ACTION_IS_PAD])
        return move(batch),depth.cuda(non_blocking=True)
