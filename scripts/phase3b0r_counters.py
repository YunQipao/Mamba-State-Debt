"""Isolate one input projection for GPU hardware traffic counters."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from torch.nn import functional as F

from analyze_phase3a import verify_seal
from phase3b0r_gate import load, read, setup, width_plan
from phase3b0r_packed import PackedMixer
from review_provenance import ROOT, capture, seal, write


METRICS=('dram__bytes_read.sum','dram__bytes_write.sum','lts__t_bytes.sum')


def worker(args):
    cfg=read(ROOT/args.config)
    setup(cfg,args.model)
    model,order,_=load(cfg,args.model)
    mixer=model.backbone.layers[0].mixer
    hidden=torch.randn(1,mixer.d_model,device='cuda',dtype=torch.float32)
    if args.worker=='native':
        weight,bias=mixer.in_proj.weight,mixer.in_proj.bias
    else:
        _,selection=width_plan(model,order,.83)
        pack=PackedMixer(mixer,selection[0],False)
        weight,bias=pack.in_weight,pack.in_bias
    print('projection',args.worker,list(weight.shape),weight.numel()*weight.element_size(),flush=True)
    for _ in range(4):
        F.linear(hidden,weight,bias)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range('phase3b0r_gemv'):
        F.linear(hidden,weight,bias)
    torch.cuda.synchronize()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--model',required=True)
    p.add_argument('--profile',required=True);p.add_argument('--output',required=True)
    p.add_argument('--worker',choices=('native','packed'))
    args=p.parse_args()
    if args.worker:
        worker(args)
        return
    verify_seal(ROOT/args.profile)
    out=ROOT/args.output
    out.mkdir(parents=True,exist_ok=False)
    ncu=shutil.which('ncu')
    write(out/'provenance.json',capture(vars(args),[args.config,args.profile+'/seal.json'],models=[args.model],cuda=False))
    status=[]
    if ncu is not None:
        version=subprocess.run([ncu,'--version'],check=True,capture_output=True,text=True).stdout
        (out/'collector-version.txt').write_text(version)
        for path in ('native','packed'):
            capture_file=out/f'{path}.csv'
            command=[ncu,'--csv','--log-file',str(capture_file),'--nvtx','--nvtx-include','phase3b0r_gemv/',
                     '--metrics',','.join(METRICS),'--launch-count','1',sys.executable,
                     str(Path(__file__).resolve()),*sys.argv[1:],'--worker',path]
            with (out/f'{path}.stderr').open('w') as stderr, (out/f'{path}.stdout').open('w') as stdout:
                process=subprocess.run(command,env={**os.environ},stdout=stdout,stderr=stderr)
            contents=capture_file.read_text() if capture_file.exists() else ''
            got_metrics=process.returncode==0 and all(metric in contents for metric in METRICS)
            status.append({'path':path,'returncode':process.returncode,'has_counters':got_metrics,'command':command})
            if not got_metrics:
                break
    write(out/'summary.json',{'status':'PASS','model':args.model,'hardware_counters_available':bool(status) and
                             len(status)==2 and all(row['has_counters'] for row in status),'attempts':status})
    seal(out)


if __name__=='__main__':
    main()
