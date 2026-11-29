import json,random,statistics
from vs import models,corpus
s=json.load(open('experiments/P-G-039/intracontinental-multicrystalline/model.json'))
tr,_=corpus.split_pages('practice')
pages={h:models.scoped(tr,{'hand':h}) for h in ['1','3','4']}
s['weights']='fit'; weights=models.fit_weights(s,pages['1']); print('hand 1 weights',weights,flush=True)
rng=random.Random(20261129)
for h in ['3','4']:
 pp=pages[h]; n={id(p):len(models.page_streams([p])[0]) for p in pp}; found=[]; attempts=0
 while len(found)<25 and attempts<100000:
  attempts+=1; sample=rng.sample(pp,7); a=sum(n[id(x)] for x in sample[:5]); b=sum(n[id(x)] for x in sample[5:]);
  if 500<=a<=1000 and 200<=b<=300: found.append(sample)
 print('samples',h,len(found),'attempts',attempts,flush=True)
 diff=[]
 for sample in found:
  built=models.build(s,sample[:5]); ref=models.build({'components':[{'type':'letters','order':3}]},sample[:5]); streams=models.page_streams(sample[5:]); x,nw=models._code_length(built,weights,streams); y,_=models._code_length(ref,[1.],streams); diff.append((x-y)/nw)
 print('pooled minus letters',h,'mean',statistics.mean(diff) if diff else None,'range',min(diff) if diff else None,max(diff) if diff else None,flush=True)
