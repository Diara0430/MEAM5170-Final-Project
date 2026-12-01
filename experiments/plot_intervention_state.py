"""Plot contact loads and finger contact around a selected wrist intervention."""
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    fig,axes=plt.subplots(3,1,figsize=(10,7.5),sharex=True,constrained_layout=True)
    for policy,color in (('shadow','#276896'),('active','#d2762f')):
        with (args.input_dir/f'rock_6_{policy}_frames.csv').open(newline='',encoding='utf-8') as f:
            rows=[r for r in csv.DictReader(f) if 700<=float(r['ms'])<=1450]
        t=[float(r['ms']) for r in rows]
        axes[0].step(t,[int(r['finger']) for r in rows],where='post',label=policy.title(),color=color)
        axes[1].plot(t,[float(r['middle_N']) for r in rows],label=policy.title(),color=color)
        axes[2].plot(t,[float(r['palm_N']) for r in rows],label=policy.title(),color=color)
    for ax in axes:
        ax.axvline(802,color='#555555',linestyle='--',linewidth=1,label='First command after selection')
        ax.grid(alpha=.2);ax.legend(loc='upper right')
    axes[0].set_ylim(-.1,1.5);axes[0].set_ylabel('Raw finger contact')
    axes[1].set_ylabel('Middle normal load (N)')
    axes[2].set_ylabel('Palm normal load (N)')
    axes[2].set_xlabel('Time after first contact (ms)')
    fig.suptitle('Rock catch: contact response to wrist intervention')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=160)
    plt.close(fig)


if __name__=='__main__':main()
