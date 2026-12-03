"""Independent synthetic key-value families; no model is imported or consulted."""
import argparse,hashlib,itertools,json,random
from pathlib import Path
from transformers import AutoTokenizer
from review_provenance import capture,seal,write as evidence_write
ROOT=Path(__file__).resolve().parents[1]
def digest(x):return hashlib.sha256(x).hexdigest()
def write(path,obj):Path(path).parent.mkdir(parents=True,exist_ok=True);Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
FIRST='Alice Bob Carol David Emma Frank Grace Henry Irene Jack Kate Liam Maya Noah Olivia Paul Quinn Rose Sam Tina Uma Victor Wendy Xavier Yara Zoe Aaron Bella Clara Daniel Elena Felix Gina Hugo Isabel Julia Kevin Leah Marco Nina Oscar Peter Rita Simon Tara Vera Walter Ada Evan Flora George Holly Isaac Jonah Kira Lucy Miles Nora Owen Pia Ralph Sara Theo Violet Will'.split()
LAST='Allen Baker Clark Davis Evans Fisher Hall Hill James King Lane Lewis Martin Miller Moore Morgan Nelson Owen Parker Perry Reed Ross Scott Shaw Smith Stone Taylor Turner Ward White Wood Young Bell Brown Brooks Carter Cole Cook Ford Gray Hayes Hunt Jones Kelly Lee Long Page Price Quinn Ray Rice Rose Snow West Wolf York Dean Kent'.split()
OBJECTS='notebook suitcase folder cabinet locker parcel package journal ticket basket laptop tablet envelope drawer box bottle'.split()
SENTENCES=['A quiet visitor checked the weekly timetable.','The morning meeting ended before lunch.','Several people walked past the old station.','A small office kept a list of local events.','The team reviewed the notes during the afternoon.','A visitor left a newspaper beside the window.','The next delivery arrived on a calm evening.','Someone placed a chair near the front entrance.','The desk held an ordinary calendar and a lamp.','A worker checked the opening hours on Tuesday.','The building had a narrow hall and many windows.','The report described a short trip to a nearby town.']
PATTERNS=[('The access color for {key} is {color}.','The access color for {key} is'),('For {key}, the assigned color is {color}.','For {key}, the assigned color is'),('Record: {key}. Access color: {color}.','Record: {key}. Access color:'),('{key} has the access color {color}.','The access color for {key} is')]
p=argparse.ArgumentParser();p.add_argument('--config',default='configs/recall-review.json');p.add_argument('--split',choices=['validation','test'],required=True);p.add_argument('--selection');a=p.parse_args();cfg=json.loads((ROOT/a.config).read_text());root=ROOT/cfg['data_root'];root.mkdir(parents=True,exist_ok=True)
evidence=ROOT/'results/private'/('recall-generation-'+a.split+'-v1')
if evidence.exists():raise RuntimeError('Generation evidence already exists; preserve and version separately')
evidence.mkdir(parents=True)
evidence_write(evidence/'provenance.json',capture({**cfg,**vars(a)},files=[a.config]+([a.selection] if a.selection else []),models=['gpt-neox-20b'],cuda=False))
tok=AutoTokenizer.from_pretrained(ROOT/'assets/models/gpt-neox-20b',local_files_only=True);label_ids=[tok.encode(' '+x,add_special_tokens=False) for x in cfg['labels']];assert all(len(x)==1 for x in label_ids);labels=[x[0] for x in label_ids]
keys=[f"{first} {last}'s {obj}" for first,last,obj in itertools.product(FIRST,LAST,OBJECTS)];random.Random(cfg['seed']).shuffle(keys)
pools={'calibration':keys[:2048],'validation':keys[2048:10240],'test':keys[10240:]};assert len(set(keys))==len(keys)
filler=[tok.encode(' '+s,add_special_tokens=False) for s in SENTENCES]
def make(split,cells,count_per_cell):
 rng=random.Random(cfg['split_seeds'][split]);bank=pools[split].copy();rng.shuffle(bank);cursor=0;rows=[]
 def padding(n):
  out=[]
  while len(out)<n:out+=rng.choice(filler)
  return out[:n]
 for records,context_size in cells:
  for i in range(count_per_cell):
   family=f'{split}/facts{records}/context{context_size}/{i:05d}';entities=bank[cursor:cursor+records+1];cursor+=records+1;assert len(entities)==records+1
   target_slot=(i//4)%records;partner=(target_slot+1+(i//(4*records))%(records-1))%records
   target_label=i%4;other_label=(target_label+1+(i//4)%3)%4;assign=[None]*records;assign[target_slot]=target_label;assign[partner]=other_label;rest=[j for j in range(4) if j not in [target_label,other_label]];rng.shuffle(rest)
   for k in range(records):
    if assign[k] is None:assign[k]=rest.pop()
   # Template choice does not encode the answer: rotate label/template crossing by block.
   template=(i//(4*records))%len(PATTERNS);statement,question=PATTERNS[template]
   factual=[tok.encode('\n'+statement.format(key=k,color=cfg['labels'][v]),add_special_tokens=False) for k,v in zip(entities,assign)]
   remaining=context_size-sum(map(len,factual));assert remaining>=0
   cuts=sorted([0,remaining]+[rng.randrange(remaining+1) for _ in range(records)]);pieces=[padding(cuts[j+1]-cuts[j]) for j in range(records+1)]
   for variant in [0,1]:
    values=assign.copy()
    if variant:values[target_slot],values[partner]=values[partner],values[target_slot]
    context=[];offsets=[]
    for j in range(records):
     context+=pieces[j];offsets.append(len(context));context+=tok.encode('\n'+statement.format(key=entities[j],color=cfg['labels'][values[j]]),add_special_tokens=False)
    context+=pieces[-1];assert len(context)==context_size
    query=tok.encode('\n\n'+question.format(key=entities[target_slot]),add_special_tokens=False);null_query=tok.encode('\n\n'+question.format(key=entities[-1]),add_special_tokens=False);tokens=context+query;null=context+null_query
    target=values[target_slot];rows.append({'id':family+f'/v{variant}','family_id':family,'split':split,'variant':variant,'facts':records,'context_tokens':context_size,'template':template,'key_strings':entities,'target_slot':target_slot,'partner_slot':partner,'target_index':target,'label_ids':labels,'tokens':tokens,'null_tokens':null,'input_sha256':digest(json.dumps(tokens,separators=(',',':')).encode()),'null_sha256':digest(json.dumps(null,separators=(',',':')).encode()),'target_fact_start':offsets[target_slot],'target_distance_tokens':len(tokens)-offsets[target_slot],'last_value_index':values[-1]})
 assert cursor<=len(bank)
 return rows
if a.split=='validation':
 calibration=make('calibration',[(4,128)],cfg['calibration_families']);cells=list(itertools.product(cfg['candidate_fact_counts'],cfg['candidate_context_tokens']));rows=make('validation',cells,cfg['validation_families_per_cell']);sets={'calibration':calibration,'validation':rows}
else:
 if not a.selection:raise ValueError('Freeze validation-only selection before creating test')
 selection=json.loads((ROOT/a.selection).read_text());assert selection['status']=='QUALIFIED';cells=[(selection['facts'],n) for n in selection['context_tokens']];assert cfg['test_families_total']%len(cells)==0;rows=make('test',cells,cfg['test_families_total']//len(cells));sets={'test':rows}
for name,rs in sets.items():
 path=root/(name+'.jsonl')
 if path.exists():raise RuntimeError('Dataset already exists; use an independently versioned directory')
 path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
 manifest={'benchmark':cfg['benchmark'],'official_mqar_reproduction':False,'tokenizer':'EleutherAI/gpt-neox-20b','tokenizer_revision':[r['revision'] for r in json.loads((ROOT/'results/public/model_revisions.json').read_text()) if r['model'].endswith('/gpt-neox-20b')][0],'split':name,'families':len({r['family_id'] for r in rs}),'rows':len(rs),'file_sha256':digest(path.read_bytes()),'generator_sha256':digest(Path(__file__).read_bytes()),'config_sha256':digest((ROOT/a.config).read_bytes()),'seed':cfg['split_seeds'][name],'rows_manifest':[{k:r[k] for k in ['id','family_id','variant','facts','context_tokens','target_index','input_sha256','null_sha256','target_slot','template']} for r in rs],'assumptions':['Zero-shot natural-language single-query adaptation, not official MQAR model/training reproduction.','Four label scores; n-fact visible-value guessing is 1/n.','Counterfactual swaps target and partner colors; each family is one independent statistical unit.','Context filler may end at a tokenizer boundary; keys/facts remain complete.','Entity strings are globally disjoint across calibration, validation and test pools.','Synthetic calibration is reserved and unused for weight gradients; historical WikiText train8 remains allocation calibration.']}
 write(root/(name+'-manifest.json'),manifest)
 print(name,manifest['families'],'independent families',manifest['rows'],'paired rows')

evidence_write(evidence/'summary.json',{'status':'PASS','output_files':{str(p.relative_to(ROOT)):digest(p.read_bytes()) for name in sets for p in [root/(name+'.jsonl'),root/(name+'-manifest.json')]},'scope':'CPU-only deterministic dataset creation; no model evaluation'});seal(evidence)
