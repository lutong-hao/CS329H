"""Display predetermined held-out prompts/seeds before and after training."""
import argparse,json,textwrap
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--label',default='primary-final');a=ap.parse_args()
 scores=json.loads((HERE/'collected/heldout512'/a.label/'scores.json').read_text())
 prompts=json.loads((HERE/'selection.json').read_text())['prompts'];lookup={r['prompt_id']:r['prompt'] for r in prompts}
 ids=[r['prompt_id'] for r in prompts if r['split']=='heldout'][:6]
 rows=[next(r for r in scores if r['prompt_id']==pid and r['sample']==0) for pid in ids]
 canvas=Image.new('RGB',(1064,len(rows)*594),'#f6f8fa');draw=ImageDraw.Draw(canvas)
 fonts=[Path('/System/Library/Fonts/Supplemental/Arial.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
 font=next((ImageFont.truetype(str(p),18) for p in fonts if p.exists()),ImageFont.load_default())
 records=[]
 for i,row in enumerate(rows):
  pid=row['prompt_id'];y=i*594;caption=textwrap.shorten(lookup[pid],width=110,placeholder='…')
  draw.text((16,y+4),f'Prompt {pid}: {caption}',fill='#182a40',font=font)
  draw.text((16,y+31),f'Original SD1.5 • score {row["base_score"]:.4f}',fill='#182a40',font=font)
  draw.text((548,y+31),f'Gated LoRA • score {row["score"]:.4f} • change {row["score"]-row["base_score"]:+.4f}',fill='#182a40',font=font)
  base=HERE/f'collected/spot512/images/base/{pid}-0.png';trained=HERE/f'collected/heldout512/images/{a.label}/{pid}-0.png'
  for x,path in [(16,base),(548,trained)]:
   image=Image.open(path).convert('RGB');assert image.size==(512,512);canvas.paste(image,(x,y+65))
  records.append({**row,'base':str(base.relative_to(HERE)),'trained':str(trained.relative_to(HERE))})
 canvas.save(HERE/'heldout-paired-gallery.jpg',quality=93)
 (HERE/'heldout-paired-gallery-records.json').write_text(json.dumps({'selection':'First6 predeclared held-out prompts, first seed each; no score selection','records':records},indent=2)+'\n')
 print(str(HERE/'heldout-paired-gallery.jpg'))
if __name__=='__main__':main()
