"""Final-checkpoint endpoint error by simulated gap, normalized and pixels."""
import protocol as q
import torch,json,numpy as np
def main():
    torch.set_num_threads(1);split=json.loads(q.BASE.SPLIT.read_text());rows=[];predictions=[]
    for arm in q.ARMS:
        for seed in q.SEEDS:
            m,_=q.load(q.path(arm,seed));m.eval().requires_grad_(False);stats={}
            with torch.no_grad():
                for r in q.D.records('validation'):
                    b=q.D.load(r['path']);out=m(b);info=split[r['scene']];w,h=info['width'],info['height'];scale=min(320/w,320/h);sx=round(w*scale)/w;sy=round(h*scale)/h
                    wh=(b['previous_boxes'][:,2:]-b['previous_boxes'][:,:2])*torch.tensor([320/sx,320/sy]);error=out['delta']-b['target'];pixel=error*wh;zero=b['target'];group=stats.setdefault(r['gap'],dict(n=0,sq=0.,pixelsq=0.,KF_sq=0.,KF_pixelsq=0.))
                    group['n']+=len(error);group['sq']+=float(error.square().sum());group['pixelsq']+=float(pixel.square().sum());group['KF_sq']+=float(zero.square().sum());group['KF_pixelsq']+=float((zero*wh).square().sum())
                    if seed==q.SEEDS[0]:
                        for delta,target in zip(out['delta'].numpy(),b['target'].numpy()):predictions.append(dict(arm=arm,gap=r['gap'],pred_x=float(delta[0]),pred_y=float(delta[1]),target_x=float(target[0]),target_y=float(target[1])))
            for gap,s in stats.items():rows.append(dict(arm=arm,seed=seed,gap=gap,objects=s['n'],endpoint_RMSE=(s['sq']/s['n'])**.5,pixel_endpoint_RMSE=(s['pixelsq']/s['n'])**.5,KF_endpoint_RMSE=(s['KF_sq']/s['n'])**.5,KF_pixel_endpoint_RMSE=(s['KF_pixelsq']/s['n'])**.5))
    q.write(q.OUT/'motion_by_gap.csv',rows);q.write(q.OUT/'motion_predictions_seed1.csv',predictions);print('SIMULATED GAP MOTION AUDIT COMPLETE')
if __name__=='__main__':main()
