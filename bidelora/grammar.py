"""Constrain single-class output syntax without filtering duplicate or degenerate boxes."""
import re
from collections import Counter
PREFIX='<ref>ship</ref><box>'
PREF=[152670,5270,152671,152672]
NUM=list(range(151669,152670))
NONE,CLOSE,COMMA,SPACE,EOS=6697,152673,11,220,151645
END={151645,151643}
LEGAL={'first':NUM+[NONE], 'x1':NUM, 'gap':NUM+[SPACE], 'x2':NUM, 'y1':NUM, 'y2':NUM,
       'separator':[COMMA,CLOSE],'after_none':[CLOSE],'end':[EOS]}
def transition(state,token):
    if state=='first' and token==NONE:return 'after_none'
    if state=='gap' and token==SPACE:return 'x1'
    if state=='separator':return 'gap' if token==COMMA else 'end'
    return {'first':'y1','gap':'y1','x1':'y1','y1':'x2','x2':'y2','y2':'separator','after_none':'end','end':'done'}[state]
def verify_vocab(tok):
    for text,ids in [(PREFIX,PREF),('none',[NONE]),('</box>',[CLOSE]),(',',[COMMA]),(' ',[SPACE]),('<|im_end|>',[EOS])]:
        assert tok.encode(text,add_special_tokens=False)==ids,text
    coords=[f'<{n}>' for n in range(1001)]
    assert tok.convert_tokens_to_ids(coords)==NUM and tok.convert_ids_to_tokens(NUM)==coords
    assert tok.decode(PREF+[NUM[0],NUM[1],NUM[999],NUM[1000],CLOSE],skip_special_tokens=False)==PREFIX+'<0><1><999><1000></box>'
def inspect(ids):
    assert ids[:4]==PREF and len(ids)<=4096
    state='first'; text=PREFIX; coords=[]
    other={NONE:'none',CLOSE:'</box>',COMMA:',',SPACE:' ',EOS:''}
    for token in ids[4:]:
        assert token in LEGAL[state],(state,token)
        if token in other:text+=other[token]
        else:
            n=token-NUM[0];text+=f'<{n}>';coords.append(n)
        state=transition(state,token)
    assert state=='done' or len(ids)==4096
    boxes=[tuple(coords[j:j+4]) for j in range(0,len(coords)-3,4)]
    bad=sum(x1>=x2 or y1>=y2 for x1,y1,x2,y2 in boxes)
    return text,dict(closed=state=='done',blank=NONE in ids,boxes_total=len(boxes),degenerate=bad,
                     duplicate=len(boxes)-len(set(boxes)),tail=len(coords)%4)
def test():
    assert inspect(PREF+[NONE,CLOSE,EOS])[1]['blank']
    nums=[NUM[8],NUM[4],NUM[7],NUM[1]]
    v=inspect(PREF+nums+[COMMA,SPACE]+nums+[COMMA]+nums+[CLOSE,EOS])[1]
    assert v['degenerate']==3 and v['duplicate']==2
    for broken in ([CLOSE,EOS],[NUM[0],COMMA],[NONE,COMMA],nums+[COMMA,NONE],nums+[NUM[0]]):
        try:inspect(PREF+broken)
        except AssertionError:continue
        raise ValueError(broken)
    assert not inspect((PREF+(nums+[COMMA])*820)[:4096])[1]['closed']
if __name__=='__main__':test()
