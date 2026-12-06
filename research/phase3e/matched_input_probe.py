"""Calibration-only diagnostic: same input, change target, decompose gate sensitivity in time."""
import argparse,gc,time
from common import *
from transformers import AutoTokenizer

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();data='results/phase3e/data-v2/recall-calibration.jsonl';cfg,out=init(a.output,[data,'research/phase3e/DISCOVERY_DIAGNOSTICS.md']);model=load_model(cfg['model']).requires_grad_(False);torch.set_grad_enabled(True);tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);guard=Guard();records=[]
 for r in [r for r in rows(data) if r['delay_inserted_tokens']==128]:
  guard.check();ids=torch.tensor(r['tokens']+[r['target_token']],device='cuda')[None];gates=[];hooks=[]
  for l in model.backbone.layers:
   gate=torch.ones(1,ids.shape[1],24,1,device='cuda',requires_grad=True);gates.append(gate)
   hooks.append(l.mixer.out_proj.register_forward_pre_hook(lambda m,args,g=gate:( (args[0].reshape(1,-1,24,64)*g).flatten(-2),)))
  y=model(ids).logits.float();lm=nn.functional.cross_entropy(y[0,:-1],ids[0,1:]);query=-y[0,-2].log_softmax(-1)[r['target_token']];gl=torch.autograd.grad(lm,gates,retain_graph=True);gq=torch.autograd.grad(query,gates)
  text=tok.decode(r['tokens']);before,question=text.rsplit('\n\n',1);qlen=len(tok.encode('\n\n'+question,add_special_tokens=False));boundary=len(r['tokens'])-qlen
  records.append({'id':r['id'],'family_id':r['family_id'],'lm_loss':float(lm),'query_loss':float(query),'input_sha256':r['input_sha256'],'lm_gate_deletion':[(-g.sum((0,1,3))).detach().cpu().tolist() for g in gl],'query_gate_deletion':[(-g.sum((0,1,3))).detach().cpu().tolist() for g in gq],'query_history_deletion':[(-g[:,:boundary].sum((0,1,3))).detach().cpu().tolist() for g in gq],'query_suffix_deletion':[(-g[:,boundary:-1].sum((0,1,3))).detach().cpu().tolist() for g in gq],'unused_answer_input_max_gradient':max(float(g[:,-1].abs().max()) for g in gq)})
  for h in hooks:h.remove()
  write(out/'rows.json',records);del y,lm,query,gl,gq,gates,hooks;gc.collect()
 write(out/'summary.json',{'status':'PASS','families':16,'rows':len(records),'scope':'Calibration only, same full prompt+answer input for all-position LM and answer-only objectives. Time-resolved POST-NORM readout gates are not SSM-write gates; zero historical readout gradient does not imply absent local stored memory. No new rankings or confirmation retuning.'});seal(out)
if __name__=='__main__':main()
