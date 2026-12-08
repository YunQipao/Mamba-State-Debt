"""Historical validation illustration, not new confirmation or adaptation proof."""
import json,hashlib,subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
p=ROOT/'results/private/evidence-driven-redesign/historical-curves-v1.json';r=json.loads(p.read_text());fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
for c in r['curves']:
 label=c['name'].replace('train-','');x=[a['prediction_tokens']/1024 for a in c['curve']]
 for ax,k in zip(axs,['language_nll','query_nll']):ax.plot(x,[a[k] for a in c['curve']],marker='.',label=label);ax.set_xlabel('Recorded prediction tokens (Ki)');ax.set_ylabel(k)
axs[0].set_title('Old F validation: language');axs[1].set_title('Old F validation: recall query');axs[1].legend(fontsize=7);out=ROOT/'research/evidence-driven-redesign/figures';out.mkdir(exist_ok=True);target=out/'historical-validation.png';fig.savefig(target,dpi=160);plt.close(fig);(out/'manifest.json').write_text(json.dumps({'input_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'figure_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'git':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'scope':'Historical validation, different initial memory quality. Not new training/independent test or proof of faster learning.'},indent=2)+'\n')
