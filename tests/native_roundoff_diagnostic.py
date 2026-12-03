"""Diagnose a failed native-only case; no width intervention."""
import argparse,json,copy
from pathlib import Path
import torch
import torch.nn.functional as F
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams
from runtime import ROOT,write_json,provenance,errors
p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True); torch.set_grad_enabled(False); torch.manual_seed(1337); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
m=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models/mamba2-130m'),device='cuda',dtype=torch.float32).eval()
for prefix in [1,3]: torch.randint(0,50277,(2,prefix+8),device='cuda')
ids=torch.randint(0,50277,(2,24),device='cuda')
def run(prefix,chunk):
    for l in m.backbone.layers:l.mixer.chunk_size=chunk
    captured=[]; handle=m.backbone.layers[16].mixer.register_forward_pre_hook(lambda mod,args:captured.append(args[0].clone()))
    par=InferenceParams(max_seqlen=24,max_batch_size=2); ys=[m(ids[:,:prefix],inference_params=par).logits]; par.seqlen_offset=prefix
    for t in range(prefix,24):ys.append(m(ids[:,t:t+1],inference_params=par).logits); par.seqlen_offset+=1
    handle.remove(); return torch.cat(ys,1),par,torch.cat(captured,1)
def fp64_state(mix,hidden):
    q=F.linear(hidden.double(),mix.in_proj.weight.double()); z,raw,dt=torch.split(q,[mix.d_ssm,mix.d_ssm+2*mix.ngroups*mix.d_state,mix.nheads],-1)
    v=F.silu(F.conv1d(raw.transpose(1,2),mix.conv1d.weight.double(),mix.conv1d.bias.double(),padding=3,groups=raw.shape[-1])[:,:,:hidden.shape[1]].transpose(1,2)); x,B,C=torch.split(v,[mix.d_ssm,mix.ngroups*mix.d_state,mix.ngroups*mix.d_state],-1); x=x.reshape(2,24,mix.nheads,mix.headdim); B=B.reshape(2,24,mix.ngroups,mix.d_state).repeat_interleave(mix.nheads//mix.ngroups,2); delta=F.softplus(dt+mix.dt_bias.double()); A=-mix.A_log.double().exp(); state=torch.zeros(2,mix.nheads,mix.headdim,mix.d_state,device='cuda',dtype=torch.float64)
    for t in range(24):state=state*torch.exp(delta[:,t]*A)[:,:,None,None]+delta[:,t,:,None,None]*x[:,t,:,:,None]*B[:,t,:,None,:]
    return state,{'A_abs_max':float(A.abs().max()),'dt_A_abs_max':float((delta*A).abs().max()),'dt_A_cumulative_abs_max':float((delta*A).cumsum(1).abs().max())}
rows=[]
for chunk in [256,64,16]:
    full,fp,fh=run(24,chunk); mixed,mp,mh=run(16,chunk); fs,stats=fp64_state(m.backbone.layers[16].mixer,fh); ms,_=fp64_state(m.backbone.layers[16].mixer,mh)
    row={'chunk_size':chunk,'native_full_vs_step_logits':errors(mixed,full),'layer16_native_full_state_vs_fp64':errors(fp.key_value_memory_dict[16][1],fs),'layer16_native_mixed_state_vs_fp64':errors(mp.key_value_memory_dict[16][1],ms),'layer16_hidden_difference':errors(mh,fh),'layer16_state_partition_difference':errors(mp.key_value_memory_dict[16][1],fp.key_value_memory_dict[16][1]),'all_layers_state_relative_l2':{str(i):errors(mp.key_value_memory_dict[i][1],fp.key_value_memory_dict[i][1]) for i in fp.key_value_memory_dict},**stats}; rows.append(row); print(json.dumps(row),flush=True)
write_json(out/'report.json',{'provenance':provenance(vars(a)),'rows':rows,'scope':'numerical native-only diagnostic on the failed random-token configuration, no State Debt hypothesis'})
