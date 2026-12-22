import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from videoedit.client import agent
from videoedit.contracts import check_plan, check_review, validate
from videoedit.control import cycle, decide, read
from videoedit.media import export, ingest
from videoedit.packets import packet
from videoedit.pixels import apply, parse
from videoedit.render import dispatch, save

TASK = dict(prompt="red dot",goal="dot moves right",fps=16,blocks=3,seed=13,
            capabilities={'steps':[1]})
PLAN = dict(action='repair',state='dot',diagnosis='drift',branches=[
    dict(id='drift',start=2,edits=[dict(block=2,step=1,program='x - .03*t,y,1,0')])])


def rating(key):
    return dict(alias=key,visual=4,identity=4,physics=4,motion=4,task=5,
                major=[],evidence='dot moving right in B1-B3')


def judgment(best='A'):
    return dict(ratings=[rating(k) for k in 'AB'],best=best,decision='accept',reason='good')


def fixture(folder):
    for b in range(1,4):
        frames = folder/f'b{b:04}'/'frames'
        frames.mkdir(parents=True)
        for i in range(1,7):
            img = Image.new('RGB',(160,96),'#234455')
            x = (b-1)*36+i*6
            ImageDraw.Draw(img).ellipse((x,24,x+20,44),fill='red')
            img.save(frames/f'{i:02}.jpg')
    save(folder/'receipt.json',dict(task=TASK,lengths=[6]*3,adapter='videoedit.adapters.rgb'))


class Protocol(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.parent = self.d/'original'
        fixture(self.parent)

    def test_operators(self):
        for bad in ("__import__('os'),y,1,0","x.shape,y,1,0","x,y,t,3","[x],y,1,0",
                    "x**2,y,1,0","x,y,1,True","x,y,1,-1"):
            with self.assertRaises(ValueError):
                parse(bad,0)
        frames = np.zeros((3,21,21,3),dtype=np.uint8)
        frames[:,10,10,:]=255
        result = apply('x-0.2*ramp(t),y,1,0',frames,[])
        self.assertEqual(result[-1,10,14,0],255)
        self.assertTrue(np.array_equal(result[0],frames[0]))
        self.assertTrue(np.array_equal(apply('x,y,1,-1',frames,[result])[0],result[-1]))

    def test_forbidden_plans(self):
        for ops in [dict(seed=3),dict(directives=[dict(first=2,last=4,prompt='foo')]),
                    dict(edits=[dict(block=1,step=1,program='x,y,1,0')]),
                    dict(edits=[dict(block=2,step=2,program='x,y,1,0')])]:
            with self.assertRaises(ValueError):
                check_plan(dict(PLAN,branches=[dict(id='fork',start=2,**ops)]),TASK)
        with self.assertRaises(ValueError):
            check_plan(dict(PLAN,branches=[dict(PLAN['branches'][0],id='../out')]),TASK)

    def test_focus(self):
        pack = self.d/'agent'
        packet([self.parent],pack)
        request = dict(action='inspect',reason='uncertain',focus=[2],crop=[0,.1,.5,.6])
        doc = read(pack/'packet.json')
        validate(request,doc)
        with self.assertRaises(ValueError):
            validate(dict(request,crop=[0,0,2,1]),doc)
        packet([self.parent],self.d/'detail',focus=[2],crop=request['crop'])
        detail = read(self.d/'detail/packet.json')
        self.assertEqual(len(detail['images']),3)
        with self.assertRaises(ValueError):
            validate(request,detail)

    def test_blind_gate(self):
        alt = self.d/'new'
        dispatch(TASK,alt,'videoedit.adapters.rgb',self.parent,PLAN,'drift')
        self.assertEqual((alt/'b0001/frames/01.jpg').read_bytes(),
                         (self.parent/'b0001/frames/01.jpg').read_bytes())
        self.assertGreater(read(alt/'b0002/events.json')['rgb_mae'],0)
        blind = self.d/'review'
        packet([self.parent,alt],blind,role='review')
        self.assertNotIn(str(self.parent),str(read(blind/'packet.json')))
        self.assertNotIn('seed',read(blind/'packet.json')['input'])
        one,two = self.d/'one.json', self.d/'two.json'
        save(one,judgment())
        save(two,judgment('B'))
        self.assertTrue(decide(blind,[one])['accepted'])
        self.assertFalse(decide(blind,[one,two])['accepted'])
        broken = judgment()
        broken['ratings'][0]['major']=['wrong direction']
        with self.assertRaises(ValueError):
            check_review(broken,['A','B'])

    def test_wrapper_inspection_loop(self):
        wrapper = self.d/'other_agent.py'
        wrapper.write_text(f"""import sys,json,pathlib
data=json.loads((pathlib.Path(sys.argv[1])/'packet.json').read_text())
assert sys.stdin.read().strip()
if data['role']=='review':
    result={judgment()!r}
elif data['input']['focus']:
    result={PLAN!r}
else:
    result=dict(action='inspect',focus=[2],reason='missed step')
print(json.dumps(result))
""", encoding='utf8')
        config = dict(command=[sys.executable,str(wrapper)])
        result = cycle(self.d/'rounds',self.parent,dict(planner=config,reviewers=[config]))
        self.assertTrue(result['accepted'])
        self.assertEqual(read(self.d/'rounds/round01/detail.json'),PLAN)

    def test_repeated_edits_and_time(self):
        from videoedit.audit import audit
        from videoedit.contracts import expand
        e = dict(block=1,step=1,through=3,every=2,program='x+0.01*t,y,1,0')
        branch = dict(id='arc',start=1,edits=[e])
        check_plan(dict(PLAN,branches=[branch]),TASK)
        self.assertEqual([k['block'] for k in expand(branch)['edits']],[1,3])
        with self.assertRaises(ValueError):
            check_plan(dict(PLAN,branches=[dict(branch,edits=[e,e])]),TASK)
        result = audit(self.parent)
        self.assertEqual(result['frames'],18)
        self.assertEqual(result['unchanged_transitions'],0)

    def test_nested_schedule(self):
        from videoedit.timeline import resolve
        prompts = [dict(first=2,last=2,prompt='new')]
        one = resolve(TASK,dict(start=2,seed=42,directives=prompts))
        two = resolve(TASK,dict(start=2),one)
        self.assertEqual(one,two)
        self.assertEqual([p['seed'] for p in two],[13,42,42])
        self.assertEqual(two[1]['prompt'],'new')
        self.assertEqual(two[2]['prompt'],'red dot')

    def test_roundtrip(self):
        path = self.d/'test.mp4'
        export([self.parent],path)
        ingest(path,self.d/'readback','dot',span=6)
        self.assertEqual(read(self.d/'readback/receipt.json')['lengths'],[6,6,6])


if __name__ == '__main__':
    unittest.main()
