from pathlib import Path
import os,json,hashlib
import torch
from safetensors import safe_open
from reki_course_policy import RekiCoursePolicy
from a3_training_data import register_a3
from reki.inference.policy import build_eval_preprocessor,TrainConfig
from reki.inference.spec import inference_spec_for,select_stats
from reki.data.robotics.collate import combined_collate
from roboloop.dino_reki import DinoEncoder,DINO_SHA256
import timm
register_a3()
m=Path(os.environ['REKI_CHECKPOINT'])
config=TrainConfig.from_checkpoint(m)
spec,stats=inference_spec_for(m,config,None)
processor=build_eval_preprocessor(config)
print('PROCESSOR_READY',torch.__version__,timm.__version__,spec)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
checked=json.load(open('../../reki_course_bc60k_20261216/receipts/model.json'))['files']
for name,digest in checked.items():
    assert sha(m/name)==digest
    print(name,digest)
dino=m.parents[1]/'dinov3_vits16_timm_3bf4720/model.safetensors'
assert sha(dino)==DINO_SHA256
ck=Path('receipts/probe.json')
ck.with_suffix('.tmp').write_text(json.dumps(dict(checked=checked,dino_sha256=DINO_SHA256,torch=torch.__version__,timm=timm.__version__),indent=2))
ck.with_suffix('.tmp').replace(ck)
