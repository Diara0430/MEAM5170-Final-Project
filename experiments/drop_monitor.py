"""Record cuboid retention signals without changing the controller or physics."""
import csv
from pathlib import Path
import numpy as np


class DropMonitor:
    """Track floor contact and diagnostic retention signals at physics-step rate."""
    def __init__(self, dt, settle_s=.3, drift_limit_mm=25.):
        if not np.isfinite(dt) or dt <= 0: raise ValueError('dt must be positive')
        self.dt=float(dt);self.settle_s=settle_s;self.drift_limit_mm=drift_limit_mm
        self.samples=[];self.first_contact=None;self.first_floor=None;self.hold_origin=None
        self.hold_rotation=None;self.gap_steps=0;self.max_gap_steps=0;self.total_gap_steps=0
        self.first_gap=None;self.first_over_limit=None

    def record(self, t, first_contact, floor, finger_contact, drift_mm, palm_position, palm_rotation,
               object_position, object_rotation):
        # 数据均来自仿真刚完成的物理步；这里只观察，不对控制器反馈。
        t=float(t)
        if first_contact is not None: self.first_contact=float(first_contact)
        if floor and self.first_floor is None: self.first_floor=t
        relative=palm_rotation.T@(object_position-palm_position)
        rotation=palm_rotation.T@object_rotation
        in_hold=self.first_contact is not None and t>=self.first_contact+self.settle_s-1e-10
        shift=None;angle=None
        if in_hold:
            if self.hold_origin is None:
                self.hold_origin=relative.copy();self.hold_rotation=rotation.copy()
            shift=1000.*float(np.linalg.norm(relative-self.hold_origin))
            c=float(np.clip((np.trace(self.hold_rotation.T@rotation)-1.)/2.,-1.,1.))
            angle=float(np.degrees(np.arccos(c)))
            if not finger_contact:
                self.gap_steps+=1;self.total_gap_steps+=1
                self.max_gap_steps=max(self.max_gap_steps,self.gap_steps)
                if self.first_gap is None:self.first_gap=t
            else:self.gap_steps=0
            if drift_mm>self.drift_limit_mm and self.first_over_limit is None:self.first_over_limit=t
        self.samples.append(dict(time_s=t,first_contact_s=self.first_contact,hold_phase=int(in_hold),
            finger_contact=int(bool(finger_contact)),floor=int(bool(floor)),
            drift_mm=float(drift_mm) if in_hold else None,center_shift_mm=shift,rotation_deg=angle,
            relative_x_mm=1000.*float(relative[0]),relative_y_mm=1000.*float(relative[1]),
            relative_z_mm=1000.*float(relative[2])))

    def summary(self):
        if not self.samples:raise ValueError('No monitor samples')
        hold=[x for x in self.samples if x['hold_phase']]
        first=self.first_contact;last=self.samples[-1]['time_s']
        floor_after=(self.first_floor is not None and first is not None and self.first_floor>=first)
        floor_before=(self.first_floor is not None and (first is None or self.first_floor<first))
        return dict(first_contact_s=first,first_floor_s=self.first_floor,
            floor_after_contact=int(floor_after),floor_before_contact=int(floor_before),
            end_time_s=last,observed_after_contact_s=None if first is None else max(0.,last-first),
            hold_observation_s=None if not hold else max(0.,hold[-1]['time_s']-hold[0]['time_s']),
            max_drift_mm=None if not hold else max(x['drift_mm'] for x in hold),
            max_relative_rotation_deg=None if not hold else max(x['rotation_deg'] for x in hold),
            first_finger_gap_s=self.first_gap,longest_finger_gap_ms=1000.*self.max_gap_steps*self.dt,
            total_finger_gap_ms=1000.*self.total_gap_steps*self.dt,first_drift_over_limit_s=self.first_over_limit,
            observation_complete=int(first is not None and last>=first+2.3-1e-8))

    def save(self, directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        for name,rows in [('frames.csv',self.samples),('summary.csv',[self.summary()])]:
            with (directory/name).open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        # 只作诊断图；位移是物体中心相对手掌的变化，并非单个接触点滑移速度。
        import matplotlib.pyplot as plt
        hold=[s for s in self.samples if s['hold_phase']]
        if not hold:return
        t=np.array([s['time_s']-self.first_contact for s in hold])
        fig,axes=plt.subplots(3,1,figsize=(8,7),sharex=True,constrained_layout=True)
        axes[0].plot(t,[s['center_shift_mm'] for s in hold],label='Center displacement')
        axes[0].axhline(self.drift_limit_mm,color='tab:red',linestyle='--',label='25 mm reference')
        axes[0].set_ylabel('Displacement (mm)');axes[0].legend()
        axes[1].plot(t,[s['rotation_deg'] for s in hold],color='tab:orange');axes[1].set_ylabel('Rotation (deg)')
        axes[2].step(t,[s['finger_contact'] for s in hold],where='post',label='Finger contact')
        axes[2].step(t,[s['floor'] for s in hold],where='post',label='Floor contact')
        axes[2].set_ylabel('Contact');axes[2].set_yticks([0,1]);axes[2].set_xlabel('Time after first contact (s)');axes[2].legend()
        for ax in axes:ax.grid(alpha=.2)
        fig.suptitle('Cuboid retention monitoring');fig.savefig(directory/'retention.png',dpi=160);plt.close(fig)
