from . import grammar as single, grammar_sds as multi
from .recovery import OnlineStop, trigger
import re

RUN=re.compile(r'(?:^|,|<box>|</box>)\s*(<\d{1,4}>)\s*,(?:\s*\1\s*,){31}')
def fragment(text):
    m=RUN.search(text)
    return m.end() if m else None

class Both:
    def __init__(self,tok,n):
        self.n=n;self.tok=tok;self.old=OnlineStop(tok,n)
        self.buf='';self.tail=0
    def __call__(self,input_ids,scores,**kw):
        if self.old(input_ids,scores,**kw):return True
        last=int(input_ids[0,-1])
        piece=self.old.pieces[last]
        self.buf=(self.buf+piece)[-1024:]
        if ',' in piece and len(self.buf)>=128 and fragment(self.buf) is not None:
            s=self.tok.decode(input_ids[0,self.n:].tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
            return fragment(s) is not None
        return False

class ConstrainedDecoder:
    def __init__(self,start,sds):
        self.start=start;self.ids=[];self.top=[];self.machine=multi.build() if sds else None
        self.state='first';self.pools={}
    def __call__(self,input_ids,scores):
        import torch
        j=len(self.ids)
        assert input_ids.shape[1]==self.start+j and input_ids.shape[0]==1
        natural=int(scores[0].argmax())
        if self.machine is not None:allowed=self.machine.allowed()
        elif j<4:allowed=[single.PREF[j]]
        else:allowed=single.LEGAL[self.state]
        if len(allowed)==1:chosen=int(allowed[0])
        else:
            key=tuple(allowed)
            if key not in self.pools:self.pools[key]=torch.tensor(sorted(key),device=scores.device)
            pool=self.pools[key];chosen=int(pool[scores[0].index_select(0,pool).argmax()])
        if natural in allowed:assert natural==chosen
        if self.machine is not None:self.machine.step(chosen)
        elif j>=4:self.state=single.transition(self.state,chosen)
        self.ids.append(chosen);self.top.append(natural)
        scores.fill_(float('-inf'));scores[0,chosen]=0
        return scores

def route(a):
    t=trigger(a['response']);f=fragment(a['response'])
    if f and (not t or f<t['end']):return 'constrained'
    return 'rotate' if t else 'keep'

