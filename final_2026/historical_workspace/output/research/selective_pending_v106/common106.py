from pathlib import Path
import sys,json,datetime
H=Path(__file__).resolve().parent;ROOT=H.parent;OUT=H/'results';sys.path.insert(0,str(ROOT/'delayed_rivalry_v105'));import common105 as a
save=a.save;write=a.write;sha=a.sha;module=a.module

def freeze():
 if (OUT/'plan.json').exists():return verify()
 p=a.verify();m=json.loads((a.OUT/'models_lock.json').read_text());d={k:p[k] for k in ['scenes','train_end','training_GT_root','selected','excluded','V95_model_and_bias','seeds']};d.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),parent_plan_sha256=sha(a.OUT/'plan.json'),models_lock_sha256=sha(a.OUT/'models_lock.json'),models=m['models'],rationale='One declared refinement after fixed-delay V105 training showedIDSW+23..68and externaldiagnostics were already available. PreserveconfidentV95firstconfirmationlinks immediately;onlyremaininguncertainqueries use trainedpendingmodel. No further training or loss/featurechanges. This is continueddevelopment,neverindependentvalidation. Selectivevariantsettings chosenONLYfulltrainingOOFnative metrics,notDanceTrack. No further variants inthisexperiment.',policy='Stage1 exactoriginalV95Decoder withbias=oldlockedbias+confidence_marginτ;Stage2 SAMEV105 pendinghead/featurebuilder,minimumdelay1,maxage3. Aliasdictshared,collisionguardsretained;removealreadyaliased/source-reservedtargetsfrompending. Originalrawboxesscoresorderunchanged,neverrewritepastlabels. ImmaturewinnerdoesnotreserveID. Stage1τ0/pendingdisabled MUSTbyteexactreproduceV95.',selection='Gridτ0/.5/1 × pendingbias0/1/2/4,delayfixed1. Perseed eachtraining sceneFN<=V95,IDSW<=V95,IDF1>=V95,andcombinedIDSWstrictlylower. TiebreaklowestIDSW,highestIDF1,lowestFN,smallerτ,higherpendingbias. ElsefrozenV95fallback. LockbeforeSELECTIVEexternalreplay. Predeclaredrawdiagnosticτ0,pendingbias0,allseeds. Neverchooseexternalseed/config.',evaluation='Samealready-auditedDanceTrack0023/24/27,2649frames. No0016/0020imagesGT. Reportraw+trainingselected+V95+V105rawcontrolsallseeds. No claimtraining-selectiondeployedpolicywillimprove;no criterionrelaxation.',sources={f.name:sha(f) for f in H.glob('*.py') if f.name in ['common106.py','infer106.py','select106.py']});save(OUT/'plan.json',d);save(OUT/'plan_lock.json',dict(sha256=sha(OUT/'plan.json')));return d

def verify():
 a.verify();p=json.loads((OUT/'plan.json').read_text());assert sha(OUT/'plan.json')==json.loads((OUT/'plan_lock.json').read_text())['sha256'];assert sha(a.OUT/'plan.json')==p['parent_plan_sha256'];assert sha(a.OUT/'models_lock.json')==p['models_lock_sha256']
 for m in p['models']:
  for r in [m['full']]+m['folds']:assert sha(r['path'])==r['sha256']
 for f,h in p['sources'].items():assert sha(H/f)==h
 return p
