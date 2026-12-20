"""Matched end-to-end interventions on disjoint SQL and memory test records.

The optional joint run uses all three sibling repos. Verification reads only local, anonymized outcomes.
"""
import argparse,sqlite3,sys,gzip,json,random,re,time,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import closing
from functools import lru_cache
import numpy as np
R=Path(__file__).resolve().parent
M=R.parent
S=M.parent/'AgentRL-Credit'
H=M.parent/'SkillOpt-Harness'
W=M/'work/joint'
SEEDS=[101,202,303,404,505]
ARMS={
 'A':('base',False,'recent'),'B':('sft',False,'recent'),'C':('branch',False,'recent'),
 'D':('base',True,'recent'),'E':('branch',True,'recent'),'F':('branch',True,'hybrid'),
 'G':('branch',False,'hybrid'),'H':('branch',True,'lex'),'I':('branch',False,'lex'),
 'J':('sft',False,'hybrid'),'K':('base',False,'hybrid'),'L':('branch',False,'expected'),
 'M':('branch',False,'replan'),'N':('branch',True,'replan')}
def jload(p):return json.loads(p.read_text('utf8'))
def dump(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
def lines(path):
    with (gzip.open(path,'rt',encoding='utf8') if path.suffix=='.gz' else path.open(encoding='utf8')) as f:
        return [json.loads(x) for x in f]
def sha(p):
    with open(p,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def qset():return lines(S/'work/main/test.jsonl')
def input_job(queue,model):
    sys.path.insert(0,str(S))
    from credit.tasks import prompts
    from offline_gpu import enqueue,Engine
    text=(H/'results/sql_meta.txt').read_text('utf8').strip()
    grouped=[];idx={}
    for t in qset():
        seq=['参考手册：\n'+text+'\n优先根据当前工具回执选择下方候选动作。\n'+v for v in list(prompts(t))[2:]]
        grouped.append([idx.setdefault(v,len(idx)) for v in seq])
    if (W/'prompts.json').exists():assert jload(W/'prompts.json')==list(idx)
    else:dump(W/'prompts.json',list(idx))
    dump(W/'mapping.json',grouped)
    dump(W/'manual.json',dict(handbook_sha256=hashlib.sha256(text.encode()).hexdigest(),unique=len(idx)))
    if queue:
        if not (W/'ticket.json').exists():dump(W/'ticket.json',Path(enqueue(W,'big','states',priority=7)).name)
    else:Engine(model).process(W,'states')
    print('handbook prompts',len(idx),flush=True)
def predictions(tasks):
    import torch
    text=(H/'results/sql_meta.txt').read_text('utf8').strip()
    assert text==jload(H/'manuals/locked.json')['sql']['meta'].strip()
    assert jload(W/'manual.json')['handbook_sha256']==hashlib.sha256(text.encode()).hexdigest()
    enc=jload(W/'cache.json')
    assert enc['prompt_sha256']==sha(W/'prompts.json')
    assert all(sha(W/k)==v for k,v in enc['outputs'].items())
    h=np.load(W/'states.npy')
    out=np.load(W/'head.npy')
    indices=jload(W/'mapping.json')
    assert len(indices)==len(tasks)
    preds={}
    for seed in SEEDS:
        for policy in ['base','sft','branch']:
            scores=torch.load(S/f'work/training/{seed}/{policy}.pt',weights_only=True,map_location='cpu')
            pref=(h@out.T+h@scores['A'].numpy()@scores['B'].numpy()).argmax(-1)
            rows=lines(S/f'work/predictions/{seed}/{policy}.jsonl')
            assert len(rows)==len(tasks)
            saved=[]
            for idx,t,r in zip(indices,tasks,rows):
                assert t['id']==r['id'] and t['seed']==r['db_seed'] and r['arm']==policy and seed==r['seed']
                assert r['route']==(r['actions'][2:]==t['target'][2:])
                route_ok=pref[idx].tolist()==t['target'][2:]
                saved.append((r['actions'][0],r['actions'][1]+1,bool(r['route']),route_ok))
            preds[seed,policy]=saved
    return preds
def options(r):
    out={'expected':tuple(sorted(r['expected'])),'recent':tuple(sorted(r['recent']))}
    for k in ['lex','hybrid','replan']:
        for s in SEEDS:
            a=r[k+'_action'][str(s)]
            out[k,s]=tuple(sorted(r[k][str(s)])) if a==4 else ()
    assert all(x and 1<=x<=32 for seq in out.values() for x in seq)
    return out
def metrics(t,selections):
    from credit.environment import SCHEMA_SQL,build,truth,query
    all_tags=sorted({x for _,_,seq in selections for x in seq}|{0})
    db_results={a:[] for a in selections}
    with closing(sqlite3.connect(':memory:')) as db:
        db.executescript('CREATE TABLE sales(oid INT,uid INT,sid INT,qty INT,price INT,segment INT);CREATE TABLE shops(sid INT PRIMARY KEY,zone INT);')
        for k in range(3):
            db.executescript('DELETE FROM sales; DELETE FROM shops;')
            original,shops=build(t['seed'],k)
            pool={tag:[(o+tag*10000,u+tag*10000,s,q+tag,p+tag,tag) for o,u,s,q,p in original] for tag in all_tags}
            db.executemany('INSERT INTO shops VALUES (?,?)',shops)
            db.executemany('INSERT INTO sales VALUES (?,?,?,?,?,?)',(r for batch in pool.values() for r in batch))
            for a in selections:
                m,z,seq=a
                if not seq:db_results[a].append(None);continue
                sql=query(m,z)+' AND s.segment IN ('+','.join('?' for _ in seq)+')'
                val=db.execute(sql,seq).fetchone()[0]
                ref=truth([v[:5] for tag in seq for v in pool[tag]],shops,m,z)
                assert abs(ref-val)<1e-6
                db_results[a].append(val)
    return db_results
def main():
    sys.path.insert(0,str(S))
    from credit.environment import hits
    tasks=qset();pred=predictions(tasks)
    reads=[r for r in lines(M/'results/reads_fixed.jsonl.gz') if r['expected']]
    other={(r['episode'],r['turn']):r for r in lines(M/'results/reads.jsonl.gz')}
    for r in reads:
        second=other[r['episode'],r['turn']]
        assert r['expected']==second['expected'] and r['recent']==second['recent']
        r.update(replan=second['hybrid'],replan_action=second['hybrid_action'])
    assert len({(r['episode'],r['turn']) for r in reads})==len(reads)
    assignments=[]
    rng=random.Random(511709)
    while len(assignments)<len(reads):
        ids=list(range(len(tasks)));rng.shuffle(ids);assignments.extend(ids)
    assignments=assignments[:len(reads)]
    assert len(set(assignments))==len(tasks)
    traces=[]
    with gzip.open(R/'outcomes.jsonl.gz','wt',encoding='utf8',compresslevel=6) as output:
        for j,(r,i) in enumerate(zip(reads,assignments)):
            t=tasks[i];memory=options(r);g=memory['expected']
            gold=(t['m'],t['z'],g)
            choices={};selections={gold}
            for seed in SEEDS:
                for name,(model,skill,key) in ARMS.items():
                    m,z,bare,enh=pred[seed,model][i]
                    seg=memory[key] if key in ('expected','recent') else memory[key,seed]
                    a=(m,z,seg)
                    choices[seed,name]=(a,enh if skill else bare)
                    selections.add(a)
            values=metrics(t,selections)
            for seed in SEEDS:
                rec=dict(episode=r['episode'],turn=r['turn'],id=t['id'],seed=seed,multi=len(g)>1,success='',memory='',route='',answer='')
                for name in ARMS:
                    a,route=choices[seed,name]
                    mem_ok=a[2]==g
                    val=hits(values[a],values[gold])
                    for k,v in [('success',mem_ok and val and route),('route',route),('answer',val),('memory',mem_ok)]:
                        rec[k]+=str(int(v))
                output.write(json.dumps(rec,separators=(',',':'))+'\n')
                if len(traces)<12 and seed==101 and rec['success'][2]!=rec['success'][6]:
                    traces.append(dict(index=j,**rec,gold=gold,reference=values[gold],cases={tag:dict(query=choices[seed,tag][0],
                        values=values[choices[seed,tag][0]],route=choices[seed,tag][1]) for tag in ['C','F','G','I']}))
            if j%500==0:print(j,len(reads),flush=True)
    dump(R/'examples.json',traces)
    inputs=[M/'results/reads.jsonl.gz',M/'results/reads_fixed.jsonl.gz',S/'work/main/test.jsonl',H/'results/sql_meta.txt',H/'manuals/locked.json']
    inputs += [W/k for k in ['states.npy','head.npy','mapping.json','prompts.json','cache.json']]
    for seed in SEEDS:
        for policy in ('base','sft','branch'):
            inputs.extend([S/f'work/training/{seed}/{policy}.pt',S/f'work/predictions/{seed}/{policy}.jsonl'])
    dump(R/'manifest.json',dict(inputs={p.relative_to(M.parent).as_posix():sha(p) for p in inputs},
             seeds=SEEDS,arms=ARMS,assign_seed=511709,sqlite=sqlite3.sqlite_version,
             counts=dict(reads=len(reads),tasks=len(tasks),multi=sum(len(r['expected'])>1 for r in reads))))
    out=analyze();dump(R/'summary.json',out)
    print(out,flush=True)
def analyze():
    rows=lines(R/'outcomes.jsonl.gz')
    d=jload(R/'manifest.json')
    assert len(rows)==d['counts']['reads']*len(SEEDS)
    assert len({r['id'] for r in rows})==d['counts']['tasks']
    assert len(set((r['episode'],r['turn'],r['seed']) for r in rows))==len(rows)
    assert d['arms']=={k:list(v) for k,v in ARMS.items()} and list(d['arms'])==list(ARMS)
    assert d['seeds']==SEEDS and d['assign_seed']==511709
    obs=defaultdict(dict)
    for r in rows:
        obs[r['episode'],r['turn']][r['seed']]=(r['id'],r['multi'])
    assert len(obs)==d['counts']['reads']
    assert all(set(g)==set(SEEDS) and len(set(g.values()))==1 for g in obs.values())
    rows=sorted(rows,key=lambda r:(r['episode'],r['turn'],r['seed']))
    x={k:np.array([[int(z) for z in r[k]] for r in rows],dtype=np.int8) for k in ['memory','answer','route','success']}
    assert np.array_equal(x['success'],x['memory']*x['route']*x['answer'])
    m=np.array([r['multi'] for r in rows])
    assert m.sum()==d['counts']['multi']*len(SEEDS)
    tab={arm:{k:float(v[:,i].mean()*100) for k,v in x.items()} for i,arm in enumerate(ARMS)}
    for i,arm in enumerate(ARMS):
        tab[arm].update(single=float(x['success'][~m,i].mean()*100),multi=float(x['success'][m,i].mean()*100),
           seeds=[int(x['success'][s::len(SEEDS),i].sum()) for s in range(len(SEEDS))])
    # Cluster bootstrap by memory episode. Repeated SQL tasks are tracked separately.
    u,loc=np.unique([r['episode'] for r in rows],return_inverse=True)
    cnt=np.bincount(loc)
    delta={}
    pairs=[('G','C'),('M','C'),('G','I'),('F','G'),('N','M'),('J','G'),('L','G'),('M','G')]
    for a,b in pairs:
        rng=np.random.default_rng(527)
        diff=x['success'][:,list(ARMS).index(a)]-x['success'][:,list(ARMS).index(b)]
        total=np.bincount(loc,weights=diff)
        idx=rng.integers(0,len(u),(2500,len(u)))
        values=100*total[idx].sum(1)/cnt[idx].sum(1)
        delta[a+'-'+b]=[float(diff.mean()*100),*np.percentile(values,[2.5,97.5]).tolist()]
    # Resample the two crossed factors independently. Keep all seeds on an observation together.
    uniq=rows[::len(SEEDS)]
    a,ia=np.unique([r['episode'] for r in uniq],return_inverse=True)
    b,ib=np.unique([r['id'] for r in uniq],return_inverse=True)
    success=x['success'].reshape(len(uniq),len(SEEDS),len(ARMS)).mean(1)
    diff=np.stack([success[:,list(ARMS).index(k)]-success[:,list(ARMS).index(l)] for k,l in pairs],1)
    rng=np.random.default_rng(618)
    sims=[]
    for _ in range(25):
        ca=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=100)
        cb=rng.multinomial(len(b),np.full(len(b),1/len(b)),size=100)
        w=ca[:,ia]*cb[:,ib]
        sims.append((w@diff)*100/w.sum(1,keepdims=True))
    ci=np.percentile(np.vstack(sims),[2.5,97.5],axis=0)
    crossed={k:[v[0],*ci[:,i].tolist()] for i,(k,v) in enumerate(delta.items())}
    return dict(n=d['counts'],episodes=len(u),scores=tab,deltas=delta,crossed=crossed)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prompt','eval','verify'])
    p.add_argument('--model')
    p.add_argument('--queue',action='store_true')
    a=p.parse_args()
    if a.phase=='prompt':input_job(a.queue,a.model)
    if a.phase=='eval':main()
    if a.phase=='verify':
        assert analyze()==jload(R/'summary.json')
        print('All joint results reproduced from indicators.')
