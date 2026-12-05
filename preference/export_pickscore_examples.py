"""Export bounded thumbnails of exact, selected comparison pairs for review."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps


def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    selected=json.loads(a.selection.read_text());assert len(selected)<=24
    a.out.mkdir(parents=True,exist_ok=True);result=[]
    for row in selected:
        exported=dict(row);exported['images']=[];exported['source_sha256']=[]
        for side,key in enumerate(row['image_keys']):
            assert len(key)==64 and all(c in '0123456789abcdef' for c in key)
            bases=['/mnt/pickapic360k/run/data','/opt/siglip-attention/large-attention-v1/data','/opt/siglip-attention/overnight-data']
            source=next((Path(b)/'images'/(key+'.jpg') for b in bases if (Path(b)/'images'/(key+'.jpg')).exists()),None)
            assert source is not None
            exported['source_sha256'].append(hashlib.sha256(source.read_bytes()).hexdigest())
            name=f'{row["selection_id"]:02d}-{side}.jpg'
            with Image.open(source) as image:
                image=ImageOps.exif_transpose(image).convert('RGB');image.thumbnail((640,640));image.save(a.out/name,quality=92)
            exported['images'].append('examples/'+name)
        result.append(exported)
    (a.out.parent/'examples-unscreened.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Exported',len(result),'pairs for visual screening')


if __name__=='__main__':main()
