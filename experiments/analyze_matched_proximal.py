"""Summarize all captured launches and strictly verified first-contact replays."""
import argparse
import csv
from pathlib import Path
import numpy as np
from experiments.proximal_cushion_study import save


def val(row,key):
    return None if row.get(key) in ('',None) else float(row[key])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    with a.input.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    groups={}
    for r in rows:
        key=(int(r['seed']),int(r['scenario']),r['profile'])
        run=(r['run_kind'],float(r['scale']))
        if run in groups.setdefault(key,{}):raise ValueError(f'Duplicate {key} {run}')
        groups[key][run]=r
    pairs=[];captures=[]
    for (seed,case,profile),g in sorted(groups.items()):
        cap=g.get(('captured',1.))
        if cap is None:raise ValueError('Missing captured run')
        captures.append(dict(seed=seed,case=case,profile=profile,accepted=int(cap['accepted']),
                             first_contact_s=val(cap,'first_contact_s')))
        if not int(cap['accepted']) or val(cap,'first_contact_s') is None:
            if len(g)!=1:raise ValueError('Unexpected replay of unavailable capture')
            continue
        expected={('captured',1.),('replayed',1.),('replayed',.85),('replayed',.75)}
        if set(g)!=expected:raise ValueError(f'Incomplete replay set {seed} {case} {profile}')
        base=g[('replayed',1.)]
        for scale in (.85,.75):
            alt=g[('replayed',scale)]
            for row in (base,alt):
                if not int(row['accepted']) or val(row,'first_state_max_abs_diff') is None or val(row,'first_state_max_abs_diff')>1e-9:
                    raise ValueError('Invalid first-contact replay')
            item=dict(seed=seed,case=case,profile=profile,scale=scale,
                baseline_held=int(base['held']),variant_held=int(alt['held']),
                baseline_qualified=int(base['qualified']),variant_qualified=int(alt['qualified']),
                baseline_deadline_misses=int(base['deadline_misses']),variant_deadline_misses=int(alt['deadline_misses']),
                first_state_max_abs_diff=val(alt,'first_state_max_abs_diff'))
            for metric in ('rebound_0_80_m_s','rebound_80_200_m_s','peak_normal_first100ms_N',
                           'proximal_peak_rad','proximal_peak_speed_rad_s','drift_mm','peak_accel'):
                before,after=val(base,metric),val(alt,metric)
                item['baseline_'+metric]=before;item['variant_'+metric]=after
                item['difference_'+metric]=None if before is None or after is None else after-before
            pairs.append(item)
    summary=[]
    for profile in sorted({c['profile'] for c in captures}):
        subset=[c for c in captures if c['profile']==profile]
        for scale in (.85,.75):
            g=[r for r in pairs if r['profile']==profile and r['scale']==scale]
            item=dict(profile=profile,scale=scale,captures=len(subset),
                applied_captures=sum(c['accepted'] for c in subset),matched_pairs=len(g),
                baseline_held=sum(r['baseline_held'] for r in g),variant_held=sum(r['variant_held'] for r in g),
                hold_gains=sum(not r['baseline_held'] and r['variant_held'] for r in g),
                hold_losses=sum(r['baseline_held'] and not r['variant_held'] for r in g),
                baseline_qualified=sum(r['baseline_qualified'] for r in g),variant_qualified=sum(r['variant_qualified'] for r in g))
            for metric in ('rebound_0_80_m_s','rebound_80_200_m_s','peak_normal_first100ms_N',
                           'proximal_peak_rad','proximal_peak_speed_rad_s','drift_mm','peak_accel'):
                values=[r['difference_'+metric] for r in g if r['difference_'+metric] is not None]
                item['median_change_'+metric]=None if not values else float(np.median(values))
                item['n_change_'+metric]=len(values)
            summary.append(item)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    save(a.output_dir/'captures.csv',captures);save(a.output_dir/'pairs.csv',pairs);save(a.output_dir/'summary.csv',summary)
    if pairs:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        labels=[f"{r['profile'].title()}\n{int(r['scale']*100)}% (n={r['matched_pairs']})" for r in summary]
        x=np.arange(len(summary))
        for ax,key,title,unit in ((axes[0],'rebound_80_200_m_s','Change in outward velocity','m/s'),
                                  (axes[1],'peak_normal_first100ms_N','Change in peak normal load','N')):
            for i,r in enumerate(summary):
                vals=[v['difference_'+key] for v in pairs if v['profile']==r['profile'] and v['scale']==r['scale'] and v['difference_'+key] is not None]
                if vals:
                    ax.scatter(np.full(len(vals),i),vals,alpha=.65)
                    ax.plot([i-.2,i+.2],[np.median(vals)]*2,color='black',linewidth=2)
            ax.axhline(0,color='gray',linewidth=1);ax.set_xticks(x,labels);ax.set_ylabel(f'Variant minus baseline ({unit})')
            ax.set_title(title);ax.grid(axis='y',alpha=.2)
        fig.suptitle('First-contact-matched trials: dots are paired throws')
        fig.savefig(a.output_dir/'summary.png',dpi=160);plt.close(fig)
    for r in summary:print(r,flush=True)


if __name__=='__main__':main()
