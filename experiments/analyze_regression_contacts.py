"""Summarize selected matched captures with fixed windows and loaded-contact timing."""
import argparse
import csv
import hashlib
from pathlib import Path


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def metrics(rows, group, start, end):
    chosen=[r for r in rows if r['group']==group and start <= float(r['ms']) < end]
    total=sum(float(r['normal_N']) for r in chosen)
    if not chosen:
        return dict(point_steps=0, loaded_steps=0, scalar_impulse_Ns=0.,
                    separation_m_s=None, tangent_m_s=None, x_mm=None, y_mm=None, z_mm=None)
    if total <= 0: raise ValueError('Nonpositive load')
    def average(key):
        return sum(float(r['normal_N'])*float(r[key]) for r in chosen)/total
    return dict(point_steps=len(chosen),loaded_steps=len(set(r['ms'] for r in chosen)),
                scalar_impulse_Ns=.002*total,separation_m_s=average('separating_m_s'),
                tangent_m_s=average('tangent_m_s'),
                x_mm=1000*average('object_x_m'),y_mm=1000*average('object_y_m'),
                z_mm=1000*average('object_z_m'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    captures=read(a.input_dir/'captures.csv');trials=read(a.input_dir/'trials.csv')
    pairs=[]; windows=[]
    for capture in captures:
        if capture['eligible'] != '1': continue
        cid=capture['capture']; group={r['policy']:r for r in trials if r['capture']==cid}
        if set(group)!={'original','shadow','active','original_repeat'}:raise ValueError('Incomplete policy pair')
        pair=dict(capture=cid, first_contact_s=capture['first_contact_s'],
                  **{k+'_held':group[k]['held'] for k in group})
        pair['regression']=int(pair['original_held']=='1' and pair['active_held']=='0')
        for policy in ('original','shadow','active','original_repeat'):
            trial=group[policy];path=a.input_dir/('capture_'+cid)/(policy+'_contacts.csv')
            if not path.exists() and int(trial['contact_rows']) != 0:raise FileNotFoundError(path)
            pair[policy+'_contact_log_sha256']=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ''
            rows=read(path) if path.exists() else []
            if len(rows)!=int(trial['contact_rows']):raise ValueError('Missing contact records')
            last=max((float(r['ms']) for r in rows),default=None)
            pair[policy+'_last_loaded_ms_within_300']=last
            pair[policy+'_last_loaded_censored']=int(last is not None and last>=298.)
            for start,end in ((0,80),(80,120),(120,160),(160,200),(200,240),(240,300)):
                for digit in ('index','middle','ring','thumb','palm'):
                    windows.append(dict(capture=cid,policy=policy,held=trial['held'],start_ms=start,end_ms=end,
                                        group=digit,**metrics(rows,digit,start,end)))
        pairs.append(pair)
    for filename,rows in (('pairs.csv',pairs),('windows.csv',windows)):
        if not rows:continue
        with (a.output_dir/filename).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('eligible',len(pairs),'regressions',sum(r['regression'] for r in pairs))


if __name__=='__main__':main()
