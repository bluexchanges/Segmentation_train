from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import sys
folder=Path(sys.argv[1]); imgs=sorted(folder.glob('page-*.png'))
for j in range(0,len(imgs),4):
    out=Image.new('RGB',(1720,2250),'#cccccc')
    d=ImageDraw.Draw(out)
    for k,p in enumerate(imgs[j:j+4]):
        im=Image.open(p).convert('RGB');im.thumbnail((850,1100))
        x=(k%2)*860;y=(k//2)*1125
        out.paste(im,(x,y+24));d.text((x+12,y+3),p.stem,fill='black')
    out.save(folder/f'sheet-{j//4+1:02}.jpg',quality=90)
print(len(imgs),'pages',len(range(0,len(imgs),4)),'sheets')
