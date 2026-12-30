"""Point-in-time graph aggregations. The large joins are implemented in C++.

All kernels operate on a database snapshot. `ids` are just the nodes for
which the final readout is requested; the database statistics don't use them.
"""
from pathlib import Path
import ctypes as ct
import subprocess
import time
import numpy as np
import torch
import polars as pl
from data import asdate, c, PERIOD

HERE = Path(__file__).parent
DROP = {'lastdate','snapshot','season','firstdate','lastgenre','firstgenre'}


def pointer(a):
    return ct.c_void_p(a.ctypes.data) if a is not None else None


class Extractor:
    def __init__(self,db,tmp):
        # Bind the named columns of the three tables to row-major float arrays.
        self.db=db
        defs=''.join('struct '+k+' { float '+','.join(df.columns)+'; };\n' for k,df in db.items())
        (tmp/'tables.h').write_text(defs)
        library=tmp/'features.so'
        sources=[str(HERE/f'{s}.cpp') for s in ('features','cohort','graph')]
        subprocess.run(['g++','-std=c++17','-I'+str(tmp),'-O3','-march=native','-ffp-contract=off',
                        '-fPIC','-shared','-fopenmp',*sources,'-o',str(library)],check=True)
        self.lib=ct.CDLL(str(library))
        self.arrays=[df.select(pl.all().cast(pl.Float32)).to_numpy(order='c') for df in db.values()]
        rv=db['Review']
        sz=np.bincount(rv['uid'].to_numpy(),minlength=len(db['Customer']))
        self.offsets=np.r_[0,np.cumsum(sz)].astype('i')
        self.args=[pointer(x) for x in self.arrays]+list(map(len,self.arrays))
        self.end=int(rv['day'].max())

    def examples(self,t):
        # Same active-user criterion as the benchmark. For each of the last
        # few training dates, use a *shorter* follow-up ending at the cutoff.
        assert t<self.end
        end=min(t+PERIOD,self.end)
        return (self.db['Review'].filter(c('day').is_between(t-PERIOD+1,end))
                .group_by('uid').agg(start=c('day').min(),last=c('day').max())
                .filter(c('start')<=t)
                .select(c('uid').cast(pl.Int32),(c('last')<=t).alias('y')).sort('uid'))

    def readout(self,t,ids,kernels):
        assert t<=self.end
        ids=np.ascontiguousarray(ids,dtype='i')
        n=len(ids)
        assert n and ids.min()>=0 and ids.max()<len(self.db['Customer'])
        widths={'activity':600,'timeline':1876}
        context={key:np.empty((n,widths[key]),'f') for key in sorted(kernels)}
        blocks=[]
        names=[]
        for method,max_width in [('process',500),('process_cohort',230),('process_graph',140)]:
            buf=ct.create_string_buffer(1<<18)
            x=np.empty(n*max_width,dtype='f')
            extra=[]
            if method=='process_cohort':
                extra=[pointer(context.get(key)) for key in ('activity','timeline')]
            width=getattr(self.lib,method)(*self.args,int(t),pointer(self.offsets),pointer(ids),n,
                                           pointer(x),max_width,buf,*extra)
            assert 0<width<=max_width
            cols=buf.value.decode().splitlines()
            assert len(cols)==width
            names.extend(cols)
            blocks.append(torch.as_tensor(x[:n*width].reshape(n,width),device='cuda'))
        features=torch.cat(blocks,dim=1)
        keys=[j for j,k in enumerate(names) if k not in DROP]
        info=torch.empty((n,3),device='cuda',dtype=torch.int32)
        info[:,0]=torch.as_tensor(ids.copy(),device='cuda')
        info[:,1]=int(t)
        info[:,2]=features[:,names.index('nrev')]
        context={k:torch.as_tensor(x,device='cuda',dtype=torch.float16) for k,x in context.items()}
        return [names[j] for j in keys],features[:,keys],context,info


class TrainingCache:
    """Avoid rebuilding shared dates between fits. Store only raw features, not
    ranks or scalers; each fit gets its own normalization. No query cases here.
    """
    def __init__(self,root,plan):
        self.root=root
        self.uses={}
        for dates,models in plan:
            for t in dates:
                self.uses.setdefault(t,[]).append({m.kernel for _,m in models})

    def readout(self,extractor,t,ids,kernels):
        path=self.root/f'{t}.npz'
        remaining=self.uses[t]
        expected=remaining.pop(0)
        assert expected==kernels
        later=set().union(*remaining)
        if path.exists():
            with np.load(path) as a:
                names=a['names'].tolist()
                tab=torch.as_tensor(a['tab'],device='cuda')
                assert np.array_equal(a['info'][:,0],ids)
                info=torch.as_tensor(a['info'],device='cuda')
                context={k:torch.as_tensor(a[k],device='cuda') for k in sorted(kernels)}
            if not remaining:path.unlink()
        else:
            names,tab,context,info=extractor.readout(t,ids,kernels|later)
            if remaining:
                future={k:context[k].cpu().numpy() for k in sorted(later)}
                np.savez(path,names=np.array(names),tab=tab.cpu().numpy(),info=info.cpu().numpy(),**future)
                context={k:context[k] for k in sorted(kernels)}
        return names,tab,context,info


class Sample:
    """Holds either a collection of training snapshots or one inference snapshot."""
    def __init__(self,extractor,kernels,dates=None,query=None,cache=None):
        self.is_train=(query is None)
        if self.is_train:
            assert dates and all(t<extractor.end for t in dates)
            examples=[extractor.examples(t) for t in dates]
        else:
            dates=[extractor.end]
            examples=[query.select(c('customer_id').cast(pl.Int32).alias('uid'))]
        self.n=sum(len(q) for q in examples)
        print('Training' if self.is_train else 'Inference',self.n,'examples',flush=True)
        self.dates=dates
        offset=0
        for t,q in zip(dates,examples):
            start=time.time()
            if cache is None:
                names,tab,context,info=extractor.readout(t,q['uid'].to_numpy(),kernels)
            else:
                assert self.is_train
                names,tab,context,info=cache.readout(extractor,t,q['uid'].to_numpy(),kernels)
            if offset==0:
                self.names=names
                self.x=torch.empty((self.n,len(names)),device='cuda')
                self.info=torch.empty((self.n,3),device='cuda',dtype=torch.int32)
                self.context={k:v.new_empty((self.n,v.shape[1])) for k,v in context.items()}
                if self.is_train:self.y=torch.empty(self.n,device='cuda',dtype=torch.float32)
            assert self.names==names
            seg=slice(offset,offset+len(q))
            self.x[seg].copy_(tab)
            self.info[seg].copy_(info)
            for k,v in context.items():self.context[k][seg].copy_(v)
            if self.is_train:self.y[seg].copy_(torch.as_tensor(q['y'].to_numpy().copy(),device='cuda'))
            offset+=len(q)
            del tab,context,info
            torch.cuda.synchronize()
            print('Snapshot',asdate(t),len(q),round(time.time()-start,1),'s',flush=True)
        torch.cuda.empty_cache()

    def choose(self,kernel):
        self.wave=self.context[kernel]
