"""Native course BC policy with a gated DINO spatial residual. No depth input."""
from pathlib import Path
import json,hashlib
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from reki_course_policy import RekiCoursePolicy
from roboloop.dino_reki import DinoEncoder,DINO_SHA256

ROOT=Path(__file__).resolve().parent
STORE=ROOT.parents[2]
MODEL=STORE/'models/dyouwang/reki-a3-course-bc-60k'
DINO=STORE/'models/dinov3_vits16_timm_3bf4720/model.safetensors'
BASE=json.loads((STORE/'runs/reki_course_bc60k_20261216/receipts/model.json').read_text())['files']

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def unpack(patches,processor):
    # Reverse the actual native camera packing before the VLM's cast to BF16.
    assert patches.ndim==2 and patches.shape[1]==768 and len(patches)%768==0
    m=processor._mean.flatten().to(patches)
    s=processor._std.flatten().to(patches)
    x=patches.reshape(-1,8,8,2,2,3,16,16).permute(0,1,3,6,2,4,7,5)
    return ((x.reshape(-1,256,256,3)*s+m)*255).round().clamp(0,255).to(torch.uint8)

class DepthAdapter(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.spatial=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,256),nn.GELU(),nn.LayerNorm(256))
        self.project=nn.Linear(256,width,bias=False)
        self.gate=nn.Parameter(torch.zeros(()))
        self.decoder=nn.Sequential(nn.Conv2d(256,192,3,padding=1),nn.GELU(),nn.PixelShuffle(2),
                           nn.Conv2d(48,128,3,padding=1),nn.GELU(),nn.PixelShuffle(2),
                           nn.Conv2d(32,64,3,padding=1),nn.GELU(),nn.PixelShuffle(2),
                           nn.Conv2d(16,16,3,padding=1),nn.PixelShuffle(4))

    def adapt(self,patches):
        # Pool only within a view. DINO patches are row-major, and Qwen's merger is 8 x 8.
        source=patches.float().reshape(-1,8,2,8,2,384).mean((2,4))
        return self.spatial(source)

    def log_depth(self,features):
        return self.decoder(features.permute(0,3,1,2).contiguous()).float().squeeze(1)

class Fusion:
    def __init__(self,driver,device):
        stack=driver.policy.policy.model.vlm_with_expert
        self.processor=driver.policy.preprocessor._fast_img
        self.adapter=DepthAdapter(stack.text_backbone.embed_tokens.embedding_dim).to(device)
        self.dino=DinoEncoder.from_weights(DINO).to(device).eval().requires_grad_(False)
        self.raw=None
        self.features=None
        self.calls=0
        self.retain_pixels=False
        original=stack.embed_vlm_inputs
        def embedded(input_ids,vision_inputs,seq_lens=None):
            assert self.raw is None
            px=torch.cat([v['pixel_values'] for v in vision_inputs])
            assert px.dtype==torch.float32
            self.raw=unpack(px,self.processor)
            if self.retain_pixels:self.audit_pixels=self.raw
            try:
                result=original(input_ids,vision_inputs,seq_lens)
                assert self.raw is None,'missing residual'
                return result
            finally:self.raw=None
        stack.embed_vlm_inputs=embedded
        self.merger=stack.image_encoder.merger.register_forward_hook(self.merge)

    def merge(self,module,args,output):
        rgb=self.raw
        self.raw=None
        assert rgb is not None and output.shape[0]==len(rgb)*64
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            patches=self.dino.encode_images(rgb)
        with torch.autocast('cuda',enabled=False):
            z=self.adapter.adapt(patches)
            residual=self.adapter.project(z).reshape_as(output)
            fused=(output.float()+self.adapter.gate*residual).to(output.dtype)
        self.features=z
        self.calls+=1
        return fused

def install(driver,device='cuda'):
    f=driver.depth_fusion=Fusion(driver,device)
    driver.depth_adapter=f.adapter
    driver.depth_dino=f.dino
    return f

def build_policy(deployment,device='cuda'):
    folder=Path(deployment)
    rec=json.loads((folder/'complete.json').read_text())
    assert rec['deployment_sha256']==digest(__file__) and rec['dino_sha256']==DINO_SHA256
    assert rec['base_model_sha256']==BASE['model.safetensors'] and rec['base_ema_sha256']==BASE['ema.safetensors']
    assert rec['base_files']==BASE
    for name in ['adapter_ema','action_ema']:
        assert digest(folder/(name+'.safetensors'))==rec[name+'_sha256']
    driver=RekiCoursePolicy(MODEL,device=device,use_ema=True,compile=False)
    policy=driver.policy.policy
    action=load_file(str(folder/'action_ema.safetensors'))
    assert len(action)==256 and set(action)=={k for k,v in policy.named_parameters() if v.requires_grad}
    missing=policy.load_state_dict(action,strict=False)
    assert not missing.unexpected_keys
    install(driver,device)
    driver.depth_adapter.load_state_dict(load_file(str(folder/'adapter_ema.safetensors')),strict=True)
    driver.depth_adapter.eval().requires_grad_(False)
    policy.eval()
    driver.name='reki-bc-rgbd-'+str(rec['step'])
    driver.reset()
    return driver
