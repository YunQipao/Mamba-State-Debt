"""Scientific figures from sealed primary analysis; no deployment-speed implication."""
import hashlib,json,subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
def main():
 data=ROOT/'results/phase3i/primary-analysis-v1.json';r=json.loads(data.read_text());out=ROOT/'research/phase3i/figures';out.mkdir(exist_ok=True);fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained');pairs=[p for p in r['primary'] if 'a' in p]
 for i,p in enumerate(pairs):
  m=p['windows']['local_exact']['8'];v=m['mean'];lo,hi=m['ci'];ax[0].errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=4,color=['#246B8E','#CA7840'][i])
 ax[0].axvspan(-.02,.02,color='#ddd',alpha=.5);ax[0].axvline(0,color='k',lw=.7);ax[0].set_yticks(range(len(pairs)),['Same cache + gap NLL','Gap NLL only']);ax[0].set_xlabel('Paired W8 DeltaNLL: A minus B');ax[0].set_title('Neither meets practical-effect gate');ax[0].invert_yaxis()
 imp=r['prediction']['improvements']
 for i,(n,m) in enumerate(imp.items()):
  v=100*m['relative_RMSE_improvement'];lo,hi=[100*x for x in m['ci']];ax[1].errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=4,color='#3A765C' if m['pass'] else '#AA5050')
 ax[1].axvline(0,color='k',lw=.7);ax[1].axvline(5,color='#777',ls='--');ax[1].set_yticks(range(4),['Observed','Gap damage Oracle','State Oracle','Configuration mean']);ax[1].invert_yaxis();ax[1].set_xlabel('Mechanistic Oracle RMSE improvement (%)');ax[1].set_title('Fails strongest-reference increment gate')
 for ext in ('png','svg'):fig.savefig(out/('primary-boundaries.'+ext),dpi=180)
 svg=out/'primary-boundaries.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
 plt.close(fig);manifest={'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'source_git':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'figures':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()},'scope':'Corrected document-bootstrap intervals. Same-cache pair a=head75,b=stateonly75-D0; quality-only a=stateonly87.5,b=BASS32. No causal identification from NLL matching alone.'};(ROOT/'research/phase3i/figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
