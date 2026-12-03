"""Full-only memory and free-generation smoke; no state intervention."""
import argparse,json,torch
from transformers import AutoTokenizer
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams
from runtime import ROOT,write_json,provenance
p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--output',required=True); a=p.parse_args(); torch.set_grad_enabled(False); torch.manual_seed(77)
m=MambaLMHeadModel.from_pretrained(str(ROOT/'assets/models'/a.model),device='cuda',dtype=torch.float32).eval()
for layer in m.backbone.layers: layer.mixer.chunk_size=256
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True); colors=['red','blue','green','yellow']; rows=[]
for i in range(32):
    target=i%4; text=f'The secret password is {colors[target]}. Please remember it. The secret password is'
    ctx=tok.encode(text); scores=[]
    for c in colors:
        label=tok.encode(' '+c); ids=torch.tensor(ctx+label,device='cuda')[None]; logits=m(ids).logits.float(); lp=logits[:,len(ctx)-1:len(ctx)-1+len(label)].log_softmax(-1); scores.append(float(lp[0].gather(-1,torch.tensor(label,device='cuda')[:,None]).sum()))
    pred=max(range(4),key=lambda j:scores[j]); rows.append({'id':i,'target':colors[target],'prediction':colors[pred],'correct':pred==target,'wrong_label_control_correct':pred==(target+1)%4})
# Native free greedy generation, separately from teacher-forced metrics.
generation=[]
for text in ['The capital of France is','The secret password is red. The secret password is']:
    ids=torch.tensor(tok.encode(text),device='cuda')[None]; par=InferenceParams(max_seqlen=ids.shape[1]+8,max_batch_size=1); y=m(ids,inference_params=par,num_last_tokens=1).logits; par.seqlen_offset=ids.shape[1]; generated=[]
    for t in range(8):
        token=y[:,-1].argmax(-1).reshape(1,1); generated.append(int(token)); y=m(token,inference_params=par,num_last_tokens=1).logits; par.seqlen_offset+=1
    generation.append({'prompt':text,'generated_ids':generated,'text':tok.decode(generated)})
accuracy=sum(r['correct'] for r in rows)/len(rows); write_json(a.output,{'provenance':provenance(vars(a)),'task':'short natural-language four-choice password recall, full only','rows':rows,'accuracy':accuracy,'chance':.25,'wrong_label_control_accuracy':sum(r['wrong_label_control_correct'] for r in rows)/len(rows),'decision':'smoke-only; only 4 unique templates, not independent 32-example research benchmark; no formal recall claim','free_generation':generation})
