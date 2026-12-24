import common91 as c
import csv,json
def main():
 p=c.verify();rr=list(csv.DictReader((c.a.OUT/'tracking/internal/CLEAR_matches.csv').open()));sets={m:{(r['sequence'],int(r['gt_id']),int(r['frame'])+p['train_end'][r['sequence']]) for r in rr if r['variant']==m} for m in ['V82']+list(p['models'])};out=[];cases=[]
 for m in p['models']:
  lost=sets['V82']-sets[m];gain=sets[m]-sets['V82'];out.append(dict(method=m,extra_FN_GT_frames=len(lost),gained_GT_frames=len(gain),net_extra_FN=len(lost)-len(gain)))
  for seq,g,f in sorted(lost):cases.append(dict(method=m,scene=seq,GT=g,frame=f))
 c.write(c.OUT/'archived_internal_extra_FN.csv',cases);c.write(c.OUT/'archived_FN_accounting.csv',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
