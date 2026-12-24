import common as c
import numpy as np,configparser
def main():
 p=c.verify();checks=[]
 for e in p['full_inputs']:
  seq=e['sequence'];gt=np.loadtxt(e['GT'],delimiter=',',ndmin=2)
  for phase in ['train','selection']:
   a,b=(1,p['train_boundaries'][seq]) if phase=='train' else (p['train_boundaries'][seq]+1,e['info']['validation_frames']);rows=gt[(gt[:,0]>=a)&(gt[:,0]<=b)].copy();assert len(rows)>0;rows[:,0]-=a-1;root=c.OUT/'evaluation_GT'/phase/seq;(root/'gt').mkdir(parents=True,exist_ok=True);np.savetxt(root/'gt/gt.txt',rows,delimiter=',',fmt='%.9g');cfg=configparser.ConfigParser();cfg['Sequence']=dict(name=seq,imDir='img1',frameRate=str(e['info']['fps']),seqLength=str(b-a+1),imWidth=str(e['info']['width']),imHeight=str(e['info']['height']),imExt='.jpg')
   with (root/'seqinfo.ini').open('w') as h:cfg.write(h)
   checks.append(dict(sequence=seq,phase=phase,first_original=a,last_original=b,frames=b-a+1,GT_sha256=c.sha(root/'gt/gt.txt')))
 c.save(c.OUT/'GT_split_checks.json',checks)
if __name__=='__main__':main()
