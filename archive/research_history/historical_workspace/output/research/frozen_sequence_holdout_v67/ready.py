import common as c
import numpy as np,configparser
def main():
 p=c.verify();rows=[]
 for seq in p['selected']:
  root=c.DATA/'train'/seq;ini=configparser.ConfigParser();ini.read(root/'seqinfo.ini');s=ini['Sequence'];n=int(s['seqLength']);images=sorted((root/'img1').glob('*.jpg'));assert len(images)==n and [int(f.stem) for f in images]==list(range(1,n+1));gt=np.loadtxt(root/'gt/gt.txt',delimiter=',',ndmin=2);assert gt.shape[1]==9 and (gt[:,6:8]==1).all() and (gt[:,4:6]>0).all() and (gt[:,0]>=1).all() and (gt[:,0]<=n).all();rows.append(dict(sequence=seq,frames=n,fps=int(s['frameRate']),width=int(s['imWidth']),height=int(s['imHeight']),GT_rows=len(gt),GT_sha256=c.sha(root/'gt/gt.txt'),seqinfo_sha256=c.sha(root/'seqinfo.ini')))
 c.save(c.OUT/'readiness.json',dict(sequences=rows,total_frames=sum(r['frames'] for r in rows),GT_rows=sum(r['GT_rows'] for r in rows)));print(rows,flush=True)
if __name__=='__main__':main()
