"""Local HF inference. Run standalone against a folder containing prompts.json.
No external endpoints, no custom Hub code. Optional local enqueue is just a JSON spool.
"""
from pathlib import Path
import os,json,sys,time,hashlib,argparse,uuid,math
os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
    HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')
DEFAULT='你是数据分析助手。每次仅输出所选动作对应的一个英文字母。'
def savejson(path,obj):
    path=Path(path)
    temp=path.with_name(path.name+'.partial.'+str(os.getpid())+uuid.uuid4().hex[:4])
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    temp.replace(path)
def enqueue(folder,model='small',mode='logits',system=DEFAULT,max_new=128,priority=5,**kwargs):
    folder=Path(folder).resolve()
    if not (folder/'prompts.json').is_file():raise FileNotFoundError(str(folder/'prompts.json'))
    base=next((p for p in folder.parents if (p/'gpu_queue').is_dir()),None)
    if base is None:raise ValueError('Run the standalone CLI when not using the local queue.')
    path=base/'gpu_queue'/f'{int(priority):02d}_{time.time_ns()}_{uuid.uuid4().hex[:6]}.json'
    savejson(path,dict(folder=str(folder.relative_to(base)),model=model,mode=mode,system=system,max_new=max_new,**kwargs))
    return str(path)
def fingerprint(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Engine:
    def __init__(self,model):
        import torch,transformers,numpy as np
        from transformers import AutoModelForCausalLM,AutoTokenizer
        torch.set_num_threads(4)
        self.path=Path(model).resolve()
        self.tok=AutoTokenizer.from_pretrained(self.path,local_files_only=True,padding_side='left',trust_remote_code=False)
        self.tok.padding_side='left'
        self.net=AutoModelForCausalLM.from_pretrained(self.path,dtype=torch.bfloat16,device_map={'':'cuda'},
            trust_remote_code=False,local_files_only=True,use_safetensors=True,use_kernels=False).eval().requires_grad_(False)
        codes=[self.tok.encode(s,add_special_tokens=False) for s in 'ABCDEFGH']
        assert all(len(a)==1 for a in codes)
        self.head=self.net.get_output_embeddings().weight[[a[0] for a in codes]].detach().float().contiguous()
        self.big=self.net.config.hidden_size>2000
        self.meta=dict(model=self.path.name,torch=str(torch.__version__),transformers=transformers.__version__,python=sys.version.split()[0],
             device=torch.cuda.get_device_name(),precision='bf16',letters='ABCDEFGH',token_ids=[a[0] for a in codes],
             config_sha256=fingerprint(self.path/'config.json'))
    def tokens(self,s,system):
        msgs=([{'role':'system','content':system}] if system else [])+[{'role':'user','content':s}]
        chat=self.tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        return self.tok.encode(chat,add_special_tokens=False)
    def infer(self,ids,mode,max_new):
        import torch,numpy as np
        data=self.tok.pad({'input_ids':ids},padding=True,return_attention_mask=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            if mode=='generate':
                reply=self.net.generate(**data,do_sample=False,max_new_tokens=max_new,temperature=None,
                   top_k=None,top_p=None,pad_token_id=self.tok.pad_token_id,use_cache=True)
                extra=reply[:,data['input_ids'].shape[1]:]
                return self.tok.batch_decode(extra,skip_special_tokens=True)
            data['position_ids']=(data['attention_mask'].long().cumsum(1)-1).clamp_min(0)
            x=self.net.model(**data,use_cache=False).last_hidden_state
            if mode=='embed':
                h=(x*data['attention_mask'].unsqueeze(-1)).sum(1,dtype=torch.float32)/data['attention_mask'].sum(1,keepdim=True)
                h=torch.nn.functional.normalize(h)
            else:h=x[:,-1].float()
            return (h@self.head.T if mode=='logits' else h).cpu().numpy()
    def process(self,folder,mode='logits',system=DEFAULT,max_new=128,batch_tokens=0,**_):
        import torch,numpy as np
        start=time.monotonic()
        folder=Path(folder)
        spec=dict(mode=mode,system=system,max_new=max_new,model=self.path.name,prompt_sha256=fingerprint(folder/'prompts.json'))
        cache=folder/'cache.json'
        names={'states':['head.npy','states.npy'],'generate':['answers.json'],'logits':['logits.npy'],'embed':['embed.npy']}[mode]
        if cache.exists():
            prev=json.loads(cache.read_text('utf8'))
            if any(prev.get(k)!=v for k,v in spec.items()):raise ValueError('Choose a fresh folder for a new prompt, model or mode.')
            if all((folder/f).exists() for f in names):return prev
        torch.cuda.reset_peak_memory_stats()
        prompts=json.loads((folder/'prompts.json').read_text('utf-8-sig'))
        assert isinstance(prompts,list) and prompts and all(isinstance(x,str) for x in prompts)
        unique=list(dict.fromkeys(prompts))
        lookup={x:i for i,x in enumerate(unique)}
        inverse=np.array([lookup[x] for x in prompts])
        packed=[self.tokens(s,system) for s in unique]
        lengths=[len(r) for r in packed]
        order=sorted(range(len(packed)),key=lengths.__getitem__)
        if mode=='generate':out=[None]*len(packed)
        else:out=np.empty((len(packed),8 if mode=='logits' else self.head.shape[1]),dtype='float32')
        limit=batch_tokens or (2700 if self.big else 6200)
        if mode=='generate':limit=min(limit,2550 if self.big else 6000)
        bmax=(16 if self.big else 36) if mode=='generate' else (36 if self.big else 84)
        print('RUN',folder,mode,len(unique),self.path.name,'longest',max(lengths),flush=True)
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
        checkpoint=folder/('partial_'+key+'.json')
        j=0
        if mode=='generate' and checkpoint.exists():
            out=json.loads(checkpoint.read_text('utf8'))
            while j<len(order) and out[order[j]] is not None:j+=1
        prefix=folder/('partial_'+key+'.npz')
        if mode!='generate' and prefix.exists():
            with np.load(prefix) as z:
                j=int(z['n']);out[order[:j]]=z['rows']
        last=0
        last_save=0
        torch.cuda.empty_cache()
        while j<len(order):
            if torch.cuda.memory_reserved() > 10250*2**20:torch.cuda.empty_cache()
            bs=1
            while bs<bmax and j+bs<len(order) and (bs+1)*(lengths[order[j+bs]]+(max_new if mode=='generate' else 0))<=limit:bs+=1
            chosen=order[j:j+bs]
            try:values=self.infer([packed[t] for t in chosen],mode,max_new)
            except torch.cuda.OutOfMemoryError:
                if bs==1:raise
                bmax=max(1,bs//2); limit=max(1024,int(limit*.75))
                torch.cuda.empty_cache()
                continue
            if mode=='generate':
                for i,v in zip(chosen,values):out[i]=v
            else:out[chosen]=values
            j+=bs
            if time.monotonic()-last>20 or j==len(order):
                runtime=round(time.monotonic()-start,2)
                savejson(folder/'progress.json',dict(done=j,n=len(order),seconds=runtime))
                if mode=='generate':savejson(checkpoint,out)
                elif time.monotonic()-last_save>100 and j<len(order):
                    p=prefix.with_suffix('.part.npz')
                    np.savez(p,n=j,rows=out[order[:j]])
                    p.replace(prefix)
                    last_save=time.monotonic()
                print('PROGRESS',j,len(order),runtime,'reserved',torch.cuda.memory_reserved()//2**20,flush=True);last=time.monotonic()
        if mode=='states':np.save(folder/'head.npy',self.head.cpu().numpy())
        if mode=='generate':savejson(folder/'answers.json',[out[k] for k in inverse])
        else:
            assert np.isfinite(out).all()
            np.save(folder/(mode+'.npy'),out[inverse])
        np.save(folder/'lengths.npy',np.array(lengths,dtype='int32')[inverse])
        meta={**self.meta,**spec,'n':len(prompts),'unique':len(unique),'tokens':sum(lengths),'peak_mib':int(torch.cuda.max_memory_allocated()/2**20),
              'seconds':round(time.monotonic()-start,3),'outputs':{f:fingerprint(folder/f) for f in names}}
        savejson(cache,meta)
        return meta
if __name__=='__main__':
    ag=argparse.ArgumentParser(description=__doc__)
    ag.add_argument('--model',required=True);ag.add_argument('--folder',required=True)
    ag.add_argument('--mode',choices=['logits','generate','states','embed'],default='states')
    ag.add_argument('--max-new',type=int,default=128);ag.add_argument('--system',default=DEFAULT)
    ag.add_argument('--batch-tokens',type=int,default=0)
    args=vars(ag.parse_args())
    print(Engine(args.pop('model')).process(**args))
