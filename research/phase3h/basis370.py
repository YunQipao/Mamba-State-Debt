"""Bounded new370M fixed balanced-basis calibration, not an official BASS reproduction."""
from hcommon import *
from calibrate import coefficients

def main():
 data=CFG['data']+'/language-calibration.jsonl';cfg,out=init('results/phase3h/basis-370-v1',[data],model='mamba2-370m',spec={'calibration_source_tokens':2048,'scope':'Same Eq3 delta-weighted group-mean write Gramian and post-Conv B/C as G; new370M basis, no retrieval-layer search.'});m=load_model('mamba2-370m').requires_grad_(False);captured={};hooks=[l.mixer.register_forward_pre_hook(lambda mod,a,i=i:captured.setdefault(i,[]).append(a[0].detach().clone())) for i,l in enumerate(m.backbone.layers)]
 for r in rows(data):m(torch.tensor(r['tokens'][:512],device='cuda')[None])
 for h in hooks:h.remove()
 qs=[];spectra=[];guard=Guard()
 def root(v):e,u=torch.linalg.eigh(v);return (u*e.clamp_min(0).sqrt())@u.T
 for i,l in enumerate(m.backbone.layers):
  guard.check();wc=torch.zeros(128,128,device='cuda',dtype=torch.float64);wo=wc.clone()
  for hidden in captured[i]:
   x,b,c,dt=coefficients(l.mixer,hidden);bd=b.double()*dt.double().square().mean(-1).sqrt().unsqueeze(-1);bd=bd.reshape(-1,128);cc=c.double().reshape(-1,128);wc+=bd.T@bd;wo+=cc.T@cc
  lc,lo=root(wc/2048),root(wo/2048);u,s,vh=torch.linalg.svd(lo.T@lc);q,_=torch.linalg.qr(lc@vh.T);qs.append(q.float().cpu());spectra.append(s.cpu())
 torch.save({'q_dt':qs,'singular_values_dt':spectra},out/'bases.pt');finish(out,{'status':'PASS','layers':len(qs),'source_tokens':2048,'scope':'Fixed balanced basis only; exactness must pass CUDA validation before independent370M effects.'})
if __name__=='__main__':main()
