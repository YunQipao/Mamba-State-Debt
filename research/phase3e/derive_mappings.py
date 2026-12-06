"""Prospective CPU-only missing-confound control, all existing selections unchanged."""
from common import *
def main():
 cfg,out=init('results/phase3e/mappings-v2',['results/phase3e/importance-v1/mappings.json','results/phase3e/importance-v1/scores.json','results/phase3e/ghost-calibration-v1/mappings.json'],cuda=False)
 maps=json.loads((ROOT/'results/phase3e/importance-v1/mappings.json').read_text());s=json.loads((ROOT/'results/phase3e/importance-v1/scores.json').read_text())['language'];base=orders(cfg['model']);order=[sorted(range(24),key=lambda h:(-s[i][h],base[i].index(h))) for i in range(24)];maps['language_gate']={'orders':order,'counts':[20]*24,'anchors':[],'selection':{i:sorted(o[:20]) for i,o in enumerate(order)}}
 nested={}
 for name,m in maps.items():
  nested[name]={}
  for keep in (12,16,20):
   anchors=m.get('anchors',[]);other=(keep*24-len(anchors)*24)//(24-len(anchors)) if anchors else keep;counts=[24 if i in anchors else other for i in range(24)];assert sum(counts)==keep*24
   nested[name][str(keep)]={'counts':counts,'selection':{i:sorted(m['orders'][i][:counts[i]]) for i in range(24)}}
 write(out/'mappings.json',maps);write(out/'nested.json',nested);write(out/'summary.json',{'status':'PASS','scope':'All v1 selections unchanged. Add LANGUAGE readout-gate ranking with IDENTICAL estimator/ties to memory/joint; prevents attributing estimator changes to memory. Nested maps are recipes, not tested 50/67% quality.'});seal(out)
if __name__=='__main__':main()
