"""Actual physical Full→Narrow→Full, inherited F/L/A, discovery diagnosis only."""
import argparse,time
from common import *
from phase3a_dynamic import Session,make_plan,replay_local
from phase3a_run import divergence
from phase3b0r_packed import attach,pack_model,narrow_cache,widen_cache

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2/wiki-discovery.jsonl';mp='results/phase3e/importance-v1/mappings.json';cfg,out=init(a.output,[data,mp]);model=load_model(cfg['model']).requires_grad_(False);attach(model);full=make_plan(model);maps=json.loads((ROOT/mp).read_text());guard=Guard();records=[];started=time.monotonic()
 def decode(session,ids):
  ys=[]
  for t in ids.split(1,dim=1):guard.check();ys.append(session.feed(model,t)[0,0])
  return torch.stack(ys)
 for index,r in enumerate(rows(data)):
  ids=torch.tensor(r['tokens'],device='cuda')[None];initial=Session(1024,full);initial.feed(model,ids[:,:256]);f=initial.branch();fgap=decode(f,ids[:,256:384]);fend=f.branch();fp=decode(f,ids[:,384:512]);fulln=nn.functional.cross_entropy(fp.float(),ids[0,385:513],reduction='none')
  for name in (['full_control'] if index==0 else [])+['gradient','gradient_legacy_anchor','joint']:
   selection={} if name=='full_control' else {int(k):v for k,v in maps[name]['selection'].items()};pack_model(model,selection);actual=initial.branch();compact=narrow_cache(model,actual);compact.record();ygap=decode(compact,ids[:,256:384]);local=replay_local(model,initial,compact.trace);actual=widen_cache(model,actual,compact);geometry=divergence(actual,local,fend)
   yp=decode(actual,ids[:,384:512]);yl=decode(local,ids[:,384:512]);an=nn.functional.cross_entropy(yp.float(),ids[0,385:513],reduction='none');ln=nn.functional.cross_entropy(yl.float(),ids[0,385:513],reduction='none')
   if name=='full_control':assert_close(yp,fp,TOL);assert_close(yl,fp,TOL)
   records.append({'id':r['id'],'family_id':r['id'],'strategy':name,'input_sha256':r['input_sha256'],'prefix':256,'gap':128,'post':128,'windows':{str(w):{'A_minus_F':float((an[:w]-fulln[:w]).mean()),'L_minus_F':float((ln[:w]-fulln[:w]).mean()),'A_minus_L':float((an[:w]-ln[:w]).mean())} for w in (1,8,32,128)},'gap_nll':float(nn.functional.cross_entropy(ygap.float(),ids[0,257:385])),'full_gap_nll':float(nn.functional.cross_entropy(fgap.float(),ids[0,257:385])),'geometry':geometry,'local_input_oracle':True})
   write(out/'rows.json',records);print(index,name,flush=True)
 write(out/'summary.json',{'status':'PASS','documents':8,'seconds':time.monotonic()-started,'scope':'Discovery physical narrowing, Freeze inactive Conv+SSM. Exact local replay uses extra FULL local projections/conv and fixed recorded narrow inputs (Oracle). No deployment recovery or new H2 confirmation claim.'});seal(out)
if __name__=='__main__':main()
