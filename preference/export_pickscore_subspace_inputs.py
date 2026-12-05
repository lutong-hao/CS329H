"""Export existing pooled features and visual projection; no image inference."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--teacher',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 from safetensors import safe_open
 c=np.load(a.teacher/'image-cache.npz');t=np.load(a.teacher/'teacher-scores.npz')
 np.testing.assert_array_equal(c['keys'],t['image_keys']);assert c['complete'].all()
 np.testing.assert_array_equal(c['embeddings'],t['embeddings'])
 identity=json.loads((a.teacher/'identity.json').read_text());assert digest(a.checkpoint)==identity['teacher_sha256']
 with safe_open(a.checkpoint,framework='numpy') as f:w=f.get_tensor('visual_projection.weight')
 q=c['pooled']@w.T;z=q/np.linalg.norm(q,axis=1,keepdims=True)
 error=float(abs(z-t['embeddings']).max());assert error<1e-5
 a.out.mkdir(exist_ok=True,parents=True)
 np.savez_compressed(a.out/'pooled-inputs.npz',pooled=c['pooled'],visual_projection=w,image_keys=c['keys'],precise=c['precise'])
 (a.out/'inputs-provenance.json').write_text(json.dumps(dict(checkpoint_sha256=identity['teacher_sha256'],cache_sha256=digest(a.teacher/'image-cache.npz'),score_sha256=digest(a.teacher/'teacher-scores.npz'),export_sha256=digest(a.out/'pooled-inputs.npz'),max_embedding_reconstruction_error=error,source='Existing BF16/FP32 mixed cache from completed comparison; no encoder rerun.'),indent=2)+'\n')
 print((a.out/'inputs-provenance.json').read_text())
if __name__=='__main__':main()
