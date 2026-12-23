import json,sys,numpy as np
def agg(fs):
    R={}
    for f in fs:R.update(json.load(open(f)))
    s=lambda k,i:sum(r[k][i] for r in R.values());
    g=lambda k:sum(r[k] for r in R.values())
    return dict(n=len(R),road_iou=round(s('road',0)/s('road',1),3),bld_iou=round(s('bld',0)/s('bld',1),3),mae_all=round(s('mae_all',0)/s('mae_all',1),2),base_all=round(g('base_all')/s('mae_all',1),2),mae_bld=round(s('mae_b',0)/max(s('mae_b',1),1),2),base_bld=round(g('base_b')/max(s('mae_b',1),1),2),bld_px_share=round(s('mae_b',1)/s('mae_all',1),3))
if __name__=='__main__':
    for n,fs in(('NYC dev-holdout (from official train)',['/tmp/gb_nyc_a.json','/tmp/gb_nyc_b.json']),('PHL official-val sample',['/tmp/gb_phl.json']),('DC val (33, selection history)',['/tmp/gb_dc.json'])):print(n,agg(fs))
