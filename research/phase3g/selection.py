"""Existing coordinate, balanced and SPAR recipes; no newly proposed selector."""
import heapq,random
from common import *
from state_runtime import attach_state,make_tiers,StateSession
from ghost_control import state_prune

def allocation(spectra,average,protected=(),floor=2,protected_rank=None):
 n=len(spectra);counts=[(average if protected_rank is None else protected_rank) if i in protected else floor for i in range(n)];heap=[]
 for i,s in enumerate(spectra):
  if i not in protected:heapq.heappush(heap,(-float(s[counts[i]]**2),i))
 for _ in range(n*average-sum(counts)):
  gain,i=heapq.heappop(heap);counts[i]+=1
  if counts[i]<len(spectra[i]):heapq.heappush(heap,(-float(spectra[i][counts[i]]**2),i))
 assert sum(counts)==n*average;return counts

def calibration():return torch.load(ROOT/'results/phase3g/calibration-v1/bases.pt',map_location='cpu',weights_only=False)
def head_selection(name,count):
 old=json.loads((ROOT/'results/phase3e/mappings-v2/mappings.json').read_text());key='gradient_legacy_anchor' if name=='anchor' else name
 if count==20:return {int(k):v for k,v in old[key]['selection'].items()}
 order=orders('mamba2-130m') if name in ('gradient','anchor') else old['joint']['orders'];counts=[count]*24
 if name=='anchor':
  anchors=[0,1,5,15,20,21,22,23];others=[i for i in range(24) if i not in anchors];left=count*24-24*len(anchors);counts=[24 if i in anchors else left//len(others)+(others.index(i)<left%len(others)) for i in range(24)]
 return {i:sorted(order[i][:counts[i]]) for i in range(24)}

def build(master,name,bases=None):
 if name=='full':return copy.deepcopy(master),None,{'family':'native','effective_ranks':[128]*24}
 bases=calibration() if bases is None else bases;kind,_,number=name.partition('-');rank=int(number.split('-')[0]) if number else 128
 if kind in ('gradient','joint','anchor'):
  sel=head_selection(kind,rank);return physical_selection(master,sel),None,{'family':'native_head','heads':sel,'effective_ranks':[128]*24}
 if kind in ('ghost','ghost2','energy','random'):
  if kind=='ghost2':coords=json.loads((ROOT/'results/phase3g/ghost2-calibration-v1/mappings.json').read_text())[str(rank)]['coordinates']
  elif kind=='ghost':coords=json.loads((ROOT/'results/phase3g/calibration-v1/ghost-mappings.json').read_text())[str(rank)]['coordinates']
  elif kind=='energy':coords=[e.argsort(descending=True,stable=True)[:rank].sort().values.tolist() for e in bases['state_energy']]
  else:
   seed=int(name.split('-')[2]);rng=random.Random(seed);coords=[sorted(rng.sample(range(128),rank)) for _ in range(24)]
  return state_prune(master,{i:c for i,c in enumerate(coords)}),None,{'family':'native_coordinate','coordinates':coords,'effective_ranks':[rank]*24}
 qs=bases['q'] if kind.endswith('raw') else bases['q_dt'];ranks=[rank]*24;padded=False
 if kind in ('spar','sparr','sparfull'):
  protected=[]
  if kind in ('sparr','sparfull'):
   probe='spar-weighted64-v1' if rank==64 else 'spar-weighted112-v1';protected=json.loads((ROOT/'results/phase3g'/probe/'summary.json').read_text())['protected_layers']
  ranks=allocation(bases['singular_values_dt'],rank,protected,protected_rank=128 if kind=='sparfull' else None);padded=True
 model=attach_state(master);sub=[]
 for q,r in zip(qs,ranks):
  value=q[:,:r].to('cuda')
  if padded:value=nn.functional.pad(value,(0,128-r))
  sub.append(value)
 tiers=make_tiers(model,sub);return model,tiers,{'family':'balanced_padded' if padded else 'balanced_physical','effective_ranks':ranks,'physical_ranks':[128]*24 if padded else ranks,'basis_definition':'pre-delta coupling proxy' if kind.endswith('raw') else 'Eq3 B=delta*Btilde; mean across group heads','padding_scope':'Padded nonuniform baseline is quality-only, full physical state charged, not a deployed compact SPAR reproduction' if padded else 'Actual compact uniform state'}

def predict(model,tiers,ids):
 if tiers is None:return model(ids).logits
 return StateSession(tiers,batch=ids.shape[0]).feed(model,ids)
def resident(model,tiers):return unique_bytes([*model.parameters(),*model.buffers(),*[b for t in (tiers or []) for b in t.buffers()]])
