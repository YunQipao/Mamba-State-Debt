"""CPU coordinate manifest: ranking != sorted physical extraction != full permutation."""
import json,sys
from common import *

def main():
 out=ROOT/'research/phase3e/HEAD_MAPPING_AUDIT.json';result={'scope':'130M actual six StageD checkpoints; 130M/370M historical ranking extraction recipes. 370M not trained/accepted in StageD.','sources':{},'models':{},'checkpoint_checks':[]}
 for model in ('mamba2-130m','mamba2-370m'):
  path=ROOT/CAL[model];record=json.loads(path.read_text());order=record['orders'];heads=len(order[0]);layers=len(order);result['sources'][model]={'calibration_path':CAL[model],'sha256':sha(path),'formula':record.get('formula'),'document_ids':record.get('document_ids')}
  result['models'][model]={}
  for width in (.5,2/3,5/6):
   k=round(heads*width);full=heads*64;w=k*64;maps=[]
   for i,o in enumerate(order):
    selected=sorted(o[:k]);mapping=[]
    for dst,h in enumerate(selected):mapping.append({'original_head':h,'importance_rank':o.index(h),'physical_head':dst,'in_z_original_rows':[h*64,(h+1)*64],'in_z_physical_rows':[dst*64,(dst+1)*64],'in_x_original_rows':[full+h*64,full+(h+1)*64],'in_x_physical_rows':[w+dst*64,w+(dst+1)*64],'dt_original_row':2*full+256+h,'dt_physical_row':2*w+256+dst,'conv_x_original_rows':[h*64,(h+1)*64],'conv_x_physical_rows':[dst*64,(dst+1)*64],'out_norm_original_columns':[h*64,(h+1)*64],'out_norm_physical_columns':[dst*64,(dst+1)*64],'A_D_dt_state_original_head':h,'A_D_dt_state_physical_head':dst})
    maps.append({'layer':i,'full_heads':heads,'retained_heads':k,'full_ranking_original_ids':o,'selected_original_ids':selected,'mapping':mapping,'shared_BC_original_in_rows':[2*full,2*full+256],'shared_BC_physical_in_rows':[2*w,2*w+256],'shared_BC_original_conv_rows':[full,full+256],'shared_BC_physical_conv_rows':[w,w+256],'ngroups':1,'headdim':64,'d_state':128,'norm_group_size':w})
   result['models'][model][str(k)+'heads']={'fraction_actual':k/heads,'anchor':False,'synchronized_full_reordered':False,'shared_multiwidth_parameter_storage':False,'layers':maps}
 for name in ('w50-lm','w50-kd','w50-ssm','w67-kd','w83-kd','full-lm'):
  path=ROOT/'results/phase3d'/name/'best.pt';ck=torch.load(path,map_location='cpu',weights_only=False);order=json.loads((ROOT/CAL['mamba2-130m']).read_text())['orders'];expected={i:sorted(o[:round(24*ck['width'])]) for i,o in enumerate(order)};assert expected==ck['selection'];result['checkpoint_checks'].append({'run':name,'checkpoint_sha256':sha(path),'width':ck['width'],'all_layer_maps_match_original_gradient':True,'anchor_used':False})
 write(out,result);print('PASS: six actual checkpoints, complete per-layer/per-head coordinate recipes for both scales')
if __name__=='__main__':main()
