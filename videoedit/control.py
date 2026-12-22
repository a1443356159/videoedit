"""Controller owns paths and candidate identity. No agent can directly commit."""
import json
from pathlib import Path
from .client import agent
from .contracts import SCORES, validate
from .packets import packet
from .render import dispatch, load, save


def read(p):
    return json.loads(load(p))


def decide(directory, replies):
    directory = Path(directory)
    spec = read(directory/'packet.json')
    if spec['role'] != 'review' or not replies:
        raise ValueError('Need a review packet and independent judgments')
    paths = read(directory.parent/(directory.name+'.private.json'))
    if set(paths) != set(spec['input']['candidates']):
        raise ValueError('Invalid private map')
    reviews = [validate(read(r),spec) for r in replies]
    by_name = {x: [] for x in paths}
    for review in reviews:
        for rating in review['ratings']:
            by_name[rating['alias']].append(rating)
    def rank(label):
        ratings = by_name[label]
        return (sum(r['best']==label for r in reviews),
                -sum(len(r['major']) for r in ratings),
                min(r[k] for r in ratings for k in SCORES),
                sum(r[k] for r in ratings for k in SCORES))
    best = max(paths, key=rank)
    passed = all(r['best']==best and r['decision']=='accept' for r in reviews)
    memory = dict(status='accepted' if passed else 'provisional',
                  observations=[{k:r[k] for k in ('evidence','major')} for r in by_name[best]])
    return dict(accepted=passed, preferred=best, path=paths[best], memory=memory)


def cycle(root, parent, settings):
    """Run a bounded search. Manual mode can instead split these stages across hosts."""
    root = Path(root).resolve()
    root.mkdir(parents=True,exist_ok=False)
    parent = Path(parent).resolve()
    rounds = settings.get('rounds',2)
    reviews = settings['reviewers']
    if not 1 <= rounds <= 10 or not reviews:
        raise ValueError('Need 1..10 rounds and at least one reviewer')
    history = []
    for i in range(rounds):
        folder = root/f'round{i+1:02}'
        record = read(parent/'receipt.json')
        layout = settings.get('layout',{})
        packet([parent],folder/'plan', state=history or None, **layout)
        plan = agent(folder/'plan',folder/'plan.json', **settings['planner'])
        if plan['action']=='inspect':
            detail = dict(layout,focus=plan['focus'],crop=plan.get('crop'),denoise=True)
            packet([parent],folder/'detail', state=history+[{'question':plan['reason']}], **detail)
            plan = agent(folder/'detail',folder/'detail.json', **settings['planner'])
            layout = dict(detail,denoise=False)
        candidates = [parent]
        for br in plan['branches']:
            run = folder/('run-'+br['id'])
            dispatch(record['task'],run,record['adapter'],parent,plan,br['id'])
            candidates.append(run)
        packet(candidates, folder/'review',role='review',**layout)
        replies = []
        for j, reviewer in enumerate(reviews):
            path = folder/f'judge{j+1}.json'
            agent(folder/'review',path,**reviewer)
            replies.append(path)
        result = decide(folder/'review', replies)
        save(folder/'decision.json', result)
        if result['accepted']:
            break
        parent = Path(result['path'])
        history.append(dict(previous_hypothesis=plan['state'], **result['memory']))
    save(root/'decision.json', result)
    return result
