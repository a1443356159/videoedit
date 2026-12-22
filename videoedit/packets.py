"""Filesystem boundary between model backends and stateless agents."""
import json
import math
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from .render import save, load

PROMPTS = Path(__file__).with_name('prompts')


def sheet(name, views, width, cols, crop=None):
    with Image.open(views[0][0]) as f:
        box = None
        height = round(width*f.height/f.width)
        if crop:
            box = tuple(round(v*s) for v,s in zip(crop,f.size*2))
            width,height = box[2]-box[0],box[3]-box[1]
            if min(width,height) <= 0:
                raise ValueError('Empty crop')
            cols = max(1,min(cols,1800//width))
    gap = 4
    out = Image.new('RGB', (cols*(width+gap), math.ceil(len(views)/cols)*(height+23)), '#101d2a')
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for i,(f,tag) in enumerate(views):
        x, y = i%cols*(width+gap), i//cols*(height+23)
        draw.text((x+4,y+2),tag,font=font,fill='#dcf3ff')
        with Image.open(f) as pic:
            if box:
                pic = pic.crop(box)
            out.paste(pic.convert('RGB').resize((width,height),Image.Resampling.LANCZOS),(x,y+21))
    out.save(name,quality=91)


def packet(runs, dest, role='plan', focus=(), width=224, per=3, rows=5, state=None, crop=None, denoise=False):
    from .contracts import instruction, SF_CAPS
    if not runs or role not in ('plan','review') or (role=='plan' and len(runs)!=1):
        raise ValueError('plan needs one input; review needs one or more')
    if len(runs)>26 or rows<1 or not 1<=per<=12 or width<64:
        raise ValueError('Invalid packet layout')
    runs = list(map(Path,runs))
    if role=='review':
        random.SystemRandom().shuffle(runs)
        if state: raise ValueError('No prior notes in a blind review')
    recs=[json.loads(load(p/'receipt.json')) for p in runs]
    task=recs[0]['task']
    if any(r['task']!=task or r['lengths']!=recs[0]['lengths'] for r in recs):
        raise ValueError('Compare aligned runs of one task')
    lens=recs[0]['lengths']
    if any(b<1 or b>len(lens) for b in focus):
        raise ValueError('Focus outside video')
    if crop:
        from .contracts import check_crop
        check_crop(crop)
        if not focus:
            raise ValueError('Crop requires focus')
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    mapping={chr(65+i):str(p.resolve()) for i,p in enumerate(runs)}
    if role=='review':
        save(dest.parent/(dest.name+'.private.json'),mapping)
    info={'goal':task['goal'],'fps':task['fps'],'lengths':lens,
          'candidates':list(mapping),'focus':list(focus)}
    if crop:
        info['crop_xyxy']=crop
    info['sampling']={'frames_per_block':per, 'dense_blocks':list(focus)}
    if role=='plan':
        info.update(prompt=task['prompt'],seed=task['seed'],blocks=task['blocks'],
                    capabilities=task.get('capabilities', SF_CAPS if recs[0]['adapter']=='self_forcing' else {}))
        if recs[0]['adapter']=='self_forcing' and recs[0]['branch']['id']!='baseline':
            from .timeline import from_receipt
            info['current_schedule']=from_receipt(recs[0])
        if state:info['memory']=state
    pages=[]
    def emit(views,w,c,region=None):
        name=f'panel{len(pages)+1:03}.jpg'
        sheet(dest/name,views,w,c,region)
        pages.append(name)
    for first in range(1,len(lens)+1,rows):
        for alias,p in mapping.items():
            views=[]
            for b in range(first,min(first+rows,len(lens)+1)):
                fs=sorted((Path(p)/f'b{b:04}'/'frames').glob('*.jpg'))
                if len(fs)!=lens[b-1]:raise ValueError('Missing frame')
                for j in range(per):
                    k=round((len(fs)-1)*j/(per-1)) if per>1 else len(fs)//2
                    views.append((fs[k],f'{alias}   B{b}   F{k+1}'))
            emit(views,width,per)
    for b in focus:
        for alias,p in mapping.items():
            folder=Path(p)/f'b{b:04}'
            items=sorted(folder.glob('step*')) if role=='plan' and denoise else []
            for sub in [*items,folder/'frames']:
                frames=sorted(sub.glob('*.jpg'))
                if frames:
                    emit([(f,f'{alias} B{b} F{i+1}  {sub.name}') for i,f in enumerate(frames)],max(width,240),4)
            if crop:
                fs=sorted((folder/'frames').glob('*.jpg'))
                emit([(f,f'{alias} B{b} F{i+1} crop') for i,f in enumerate(fs)],width,4,crop)
    save(dest/'packet.json',dict(role=role,input=info,images=pages))
    (dest/'system.txt').write_text(load(PROMPTS/(role+'.md'))+'\n'+instruction(role,info),encoding='utf8')
    return info
