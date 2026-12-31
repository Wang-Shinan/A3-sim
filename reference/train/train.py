"""One gated monocular-depth auxiliary loss and the native single action expert."""
import math,time,sys,os,hashlib,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
from safetensors.torch import save_file,load_file
from reki.policy.optim import StochasticRoundingAdamW,EMAModel
from deploy import BASE,MODEL,DINO_SHA256,RekiCoursePolicy,ROOT,install,digest
from data import SEED,TASK,N,BATCH,Dataset,now,publish,read

DEPTH_WEIGHT=.1
GRAD_WEIGHT=.5
DECAY=.999
ACTION_LR=2.e-6
ADAPTER_LR=1.e-4
SEAL=ROOT/'receipts/source.sha256'
JOB=os.environ['ROBOLOOP_JOB_ID']

def disparity_loss(logz,depth):
    # Axial metric depth. Invalid/background has no loss, including on incident gradient edges.
    z=depth.float()
    valid=z>0
    assert logz.shape==z.shape and z.shape[1:]==(256,256)
    err=logz-(z.clamp_min(1)*.001).log()
    def avg(x,m):return (x.abs()*m).sum((-2,-1)).div(m.sum((-2,-1)).clamp_min(1)).mean()
    d=avg(err,valid)
    dx=avg(err[:,:,1:]-err[:,:,:-1],valid[:,:,1:]&valid[:,:,:-1])
    dy=avg(err[:,1:]-err[:,:-1],valid[:,1:]&valid[:,:-1])
    g=(dx+dy)*.5
    return d,g

def exact_ema(net):
    action=load_file(str(MODEL/'ema.safetensors'))
    params=dict(net.named_parameters())
    assert len(action)==256 and set(action)=={k for k,v in params.items() if v.requires_grad}
    assert all(torch.equal(params[k],x.to(params[k])) for k,x in action.items())
    assert not any(v.requires_grad for v in net.model.vlm_with_expert.vlm.parameters())
    return {k:params[k] for k in action}

def predict(driver,dataset):
    driver.reset()
    ep,chain=dataset.order[0]
    results=[]
    for tick in chain:
        rgb,state,_=dataset.frame(ep,tick)
        imgs=dict(zip(driver.policy.spec.camera_keys,rgb,strict=True))
        results.append(driver._predict(imgs,state,TASK))
    driver.reset()
    return np.stack(results)

def norm(p):
    return 0. if p.grad is None else float(p.grad.float().norm())

class Session:
    def __init__(self,round_id):
        self.r=n=round_id
        self.out=out=ROOT/(f'round-{n:03d}' if n else 'preflight')
        self.start=60000+N*max(0,n-1)
        assert not (out/'complete.json').exists()
        print('BEGIN',JOB,now(),n,torch.__version__,torch.cuda.get_device_name())
        torch.manual_seed(SEED)
        assert read(ROOT/'receipts/probe.json')['checked']==BASE
        self.driver=RekiCoursePolicy(MODEL,device='cuda',use_ema=True,compile=False)
        net=self.net=self.driver.policy.policy
        self.action=exact_ema(net)
        print('NATIVE_EMA_OK',len(self.action),now())
        self.data=Dataset(n,out,self.driver)
        if not n:
            native=predict(self.driver,self.data)
            print('BASE_PREDICT_OK',native.shape,now())
        torch.manual_seed(SEED+7)
        f=self.fusion=install(self.driver)
        self.adapter=f.adapter
        assert not any(v.requires_grad for v in f.dino.parameters())
        if not n:
            f.retain_pixels=True
            trial=predict(self.driver,self.data)
            ep,chain=self.data.order[0]
            assert torch.equal(f.audit_pixels.cpu(),torch.from_numpy(self.data.frame(ep,chain[-1])[0]))
            f.retain_pixels=False
            assert np.array_equal(native,trial) and f.calls==len(chain)
            publish(out/'equivalence.json',dict(seed=self.data.rows[ep]['seed'],ticks=chain,
                 role='train_only_probe',action_shape=list(trial.shape),max_abs_error=float(np.abs(native-trial).max()),
                 native_sha256=hashlib.sha256(native.tobytes()).hexdigest(),zero_gate_sha256=hashlib.sha256(trial.tobytes()).hexdigest(),
                 restored_rgb_exact=True,flow_noise='13000 + block_index*1 (probe seed 0)'))
            print('ZERO_GATE_EQUIVALENCE',trial.shape,now())
        net.train()
        net.model.vlm_with_expert.gradient_checkpointing=False
        self.opt=StochasticRoundingAdamW(list(self.action.values()),lr=ACTION_LR,weight_decay=1e-8,master_weights=True)
        self.aux=torch.optim.AdamW(self.adapter.parameters(),lr=ADAPTER_LR,weight_decay=1e-4)
        self.ema=EMAModel(net,DECAY)
        self.adapter_ema=EMAModel(self.adapter,DECAY)
        # Restore official FP32 EMA shadows, keeping optimizer initialisation independent.
        self.ema.load_state_dict(load_file(str(MODEL/'ema.safetensors')))
        self.cursor=0
        self.plan=dict(round=n,parent_step=self.start,job=JOB,seed=SEED,groups_per_update=BATCH,
            action_lr=ACTION_LR,adapter_lr=ADAPTER_LR,depth_weight=DEPTH_WEIGHT,depth_gradient_weight=GRAD_WEIGHT,ema_decay=DECAY,
            base_files=BASE,base_model_sha256=BASE['model.safetensors'],base_ema_sha256=BASE['ema.safetensors'],
            dino_sha256=DINO_SHA256,deployment_sha256=digest(ROOT/'deploy.py'),source_sha256=digest(SEAL),
            order_sha256=self.data.coverage['order_sha256'],manifest_sha256=self.data.coverage['manifest_sha256'],
            training_actions='a3_left_joint',prompt=TASK,training_episodes=len(self.data.rows),gate_initialization=0.,
            normalized_target='native shared qk01/qk99',optimizer_origin='base EMA parameters, fresh AdamW' if n<=1 else 'previous full state')
        if n:
            if n>1:self.plan['parent_complete_sha256']=digest(ROOT/f'round-{n-1:03d}/complete.json')
            prior=out/'latest.json'
            if prior.exists():self.restore(out,read(prior),True)
            elif n>1:
                folder=ROOT/f'round-{n-1:03d}'
                self.restore(folder,read(folder/'complete.json'),False)
            elif (out/'resume.pt').exists():
                raise RuntimeError('unpublished state: verify before restarting')
        publish(out/'plan.json',self.plan)
        print('READY',self.cursor,now())

    def restore(self,folder,receipt,within):
        path=folder/receipt['resume_file']
        assert digest(path)==receipt['resume_sha256']
        for k in ['source_sha256','dino_sha256','base_files','deployment_sha256']:
            assert receipt[k]==self.plan[k]
        if within:
            assert all(receipt[k]==self.plan[k] for k in ['manifest_sha256','order_sha256','round'])
            self.cursor=receipt['step']-self.start
        else:assert receipt['step']==self.start
        state=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        assert state['step']==self.start+self.cursor and set(state['action'])==set(self.action)
        status=self.net.load_state_dict(state['action'],strict=False)
        assert not status.unexpected_keys
        self.adapter.load_state_dict(state['adapter'])
        for obj,key in [(self.opt,'opt'),(self.aux,'aux'),(self.ema,'ema'),(self.adapter_ema,'adapter_ema')]:
            obj.load_state_dict(state[key])
        self.opt._sr_step=state['sr_step']
        for obj,key in [(self.ema,'ema_count'),(self.adapter_ema,'adapter_count')]:
            obj.update_count=state[key]
            assert set(obj.update_count.values())=={state['step']-60000}
        assert self.opt.param_groups[0]['lr']==ACTION_LR and self.aux.param_groups[0]['lr']==ADAPTER_LR
        print('RESTORED',state['step'],now())

    def snapshot(self,step):
        final=step==self.start+N
        state=dict(step=step,action={k:v.detach() for k,v in self.action.items()},adapter=self.adapter.state_dict(),
            opt=self.opt.state_dict(),aux=self.aux.state_dict(),sr_step=self.opt._sr_step,
            ema=self.ema.shadow,ema_count=self.ema.update_count,adapter_ema=self.adapter_ema.shadow,adapter_count=self.adapter_ema.update_count)
        assert set(self.ema.update_count.values())==set(self.adapter_ema.update_count.values())=={step-60000}
        dest=self.out/('resume.pt' if final else f'resume-{step}.pt')
        temp=dest.with_suffix('.tmp')
        print('SAVING',step,now())
        torch.save(state,temp)
        h=digest(temp)
        temp.replace(dest)
        receipt=dict(self.plan,step=step,resume_sha256=h,resume_file=dest.name,utc=now())
        publish(self.out/'latest.json',receipt)
        # Keep the last verified restart and every round end. Earlier snapshots are superseded.
        for p in self.out.glob('resume-*.pt'):
            if p!=dest:p.unlink()
        return receipt

    def release(self,receipt):
        for name,ema in [('action_ema',self.ema),('adapter_ema',self.adapter_ema)]:
            p=self.out/f'{name}.safetensors';tmp=p.with_suffix('.tmp')
            save_file({k:v.cpu().contiguous() for k,v in ema.shadow.items()},str(tmp))
            receipt[name+'_sha256']=digest(tmp)
            tmp.replace(p)
        receipt.update(utc=now(),gate_ema=float(self.adapter_ema.shadow['gate']),gate=float(self.adapter.gate.detach()),
          progress=read(self.out/'progress.json'),coverage_sha256=digest(self.out/'coverage.json'))
        assert self.data.coverage['manifest_sha256']==digest(self.data.source)
        publish(self.out/'complete.json',receipt)
        print('DEPLOYED',receipt['step'],now())

    def update(self,batch,metric,i,audited):
        tic=time.monotonic()
        step=self.start+i+1
        torch.manual_seed(SEED+step)
        self.opt.zero_grad(set_to_none=True);self.aux.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            flow,_=self.net(batch)
            pred=self.adapter.log_depth(self.fusion.features)
        self.fusion.features=None
        d,g=disparity_loss(pred,metric)
        depth=DEPTH_WEIGHT*(d+GRAD_WEIGHT*g)
        total=flow+depth
        gate0=float(self.adapter.gate.detach())
        if audited:
            assert torch.isfinite(pred).all()
            # Probe each path before combining the two gradients. The frozen VLM still propagates input gradients.
            probe=self.adapter.spatial[1].weight
            depth_grad=float(torch.autograd.grad(depth,probe,retain_graph=True)[0].norm())
            flow.backward(retain_graph=True)
            grads=dict(action_gate=norm(self.adapter.gate),action_project=norm(self.adapter.project.weight),
                       action_spatial=norm(probe),depth_spatial=depth_grad,action_decoder=norm(self.adapter.decoder[0].weight))
            print('PATHS',gate0,grads,now())
            assert all(math.isfinite(x) for x in grads.values()) and grads['action_gate']>0 and depth_grad>0
            assert grads['action_decoder']==0
            if gate0:
                assert grads['action_project']>0 and grads['action_spatial']>0
            else:assert grads['action_project']==grads['action_spatial']==0
            depth.backward()
            assert not any(v.grad is not None for v in self.net.model.vlm_with_expert.vlm.parameters())
            assert not any(v.grad is not None for v in self.fusion.dino.parameters())
        else:total.backward()
        a=float(torch.nn.utils.clip_grad_norm_(list(self.action.values()),1.,error_if_nonfinite=True))
        b=float(torch.nn.utils.clip_grad_norm_(self.adapter.parameters(),1.,error_if_nonfinite=True))
        assert min(a,b)>0 and math.isfinite(float(total.detach()))
        self.opt.step();self.aux.step()
        self.ema.update(self.net);self.adapter_ema.update(self.adapter)
        gate=float(self.adapter.gate.detach())
        result=dict(step=step,step_in_round=i+1,job=JOB,utc=now(),flow=float(flow.detach()),loss=float(total.detach()),
            log_depth=float(d.detach()),gradient_loss=float(g.detach()),action_norm=a,adapter_norm=b,gate_before=gate0,gate=gate,
            gate_ema=float(self.adapter_ema.shadow['gate']),wall_s=time.monotonic()-tic,
            gpu_peak_gib=torch.cuda.max_memory_allocated()/1024**3,valid_chunks=len(metric)//3)
        if audited:
            assert gate!=0
            result.update(grads)
            publish(self.out/f'gradients-{i+1}.json',result)
        return result

    def run(self):
        n=N if self.r else 2
        if self.cursor==n:
            self.release(read(self.out/'latest.json'));return
        with ThreadPoolExecutor(max_workers=3) as pool,(self.out/f'{JOB}.jsonl').open('x') as trace:
            jobs=self.data.submit(pool,self.cursor,True)
            for i in range(self.cursor,n):
                batch,metric=self.data.collate(jobs)
                if i+1<n:jobs=self.data.submit(pool,i+1,i==self.cursor)
                result=self.update(batch,metric,i,i<self.cursor+2)
                trace.write(json.dumps(result,allow_nan=False)+'\n')
                if i<self.cursor+3 or (i+1)%10==0:
                    trace.flush()
                    publish(self.out/'progress.json',result)
                    print('UPDATE',result)
                if self.r and (i+1)%500==0:
                    receipt=self.snapshot(self.start+i+1)
        if self.r:self.release(receipt)
        else:
            publish(self.out/'complete.json',dict(self.plan,formal=False,step=60000,trial_steps=2,utc=now(),
              zero_gate=read(self.out/'equivalence.json'),gradients=[read(self.out/f'gradients-{i}.json') for i in (1,2)]))
            print('PREFLIGHT_OK',now())

if __name__=='__main__':
    assert os.environ['A3_EVAL_GPU_LEASE_UUID']==os.environ['CUDA_VISIBLE_DEVICES']
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='NVIDIA H20'
    torch.set_num_threads(1)
    Session(int(sys.argv[1])).run()
