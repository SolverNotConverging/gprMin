"""Static plots of computed modal powers. Recreate after assess.py and fresh.py."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticks
from matplotlib.lines import Line2D
import pandas as pd
root=Path(__file__).parent
d=pd.read_csv(root/'joint_reflection.csv')
p=d[d['set']=='original']
base='Whitney'
new='smaller_diagonal'
ink='#132940'
grey='#637181'
teal='#00796d'
orange='#ba531b'
blue='#285ba9'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
    'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#a5b2bf','xtick.color':ink,'ytick.color':ink,
    'font.size':10,'legend.frameon':False,'axes.titleweight':500,'axes.titlecolor':ink})
def axis(ax):
    ax.tick_params(axis='both',length=3)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dbe1e5',lw=.75)
def legend(fig,items,ypos):
    handles=[Line2D([],[],lw=2.3,color=c,marker=m,ms=4,ls=sty,label=lab) for lab,c,sty,m in items]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,ypos),ncol=len(items),handlelength=2.6,columnspacing=2.4)
def fig1():
    fig,axs=plt.subplots(2,3,figsize=(11.8,6.85),sharex=True,sharey=True)
    bottom=10*np.floor((p[p.model.isin([base,new])].total_dB.min()-1)/10)
    fig.subplots_adjust(left=.088,right=.98,top=.774,bottom=.145,hspace=.17,wspace=.12)
    fig.text(.045,.945,'Reflection from a single planar Yee–DGTD interface',fontsize=17,weight=600)
    fig.text(.045,.900,'Vacuum   /   Full host Courant   /   P3 tetrahedra, 4 fine cubes per Yee edge   /   0° azimuth',color=grey,fontsize=11)
    legend(fig,[('Whitney baseline',grey,'--','o'),('Three weighted rows and reduced time exchange',teal,'-','o')],.887)
    for row,pol in enumerate(['TE','TM']):
        for col,n in enumerate([6,8,10]):
            ax=axs[row,col]
            axis(ax)
            for model,c,style in [(base,grey,'--'),(new,teal,'-')]:
                a=p[(p.pol==pol)&(p.N==n)&(p.model==model)].sort_values('theta')
                assert len(a)==16
                ax.plot(a.theta,a.total_dB,marker='o',ms=3,lw=2,color=c,ls=style)
            ax.set(xlim=(-1,76),ylim=(bottom,0),xticks=[0,15,30,45,60,75],yticks=np.arange(bottom,1,10))
            if row==0: ax.set_title(f'{n} Yee cells per wavelength',fontsize=11.4,pad=9)
            if col==0: ax.set_ylabel(f'{pol}   ·   Reflected power (dB)',labelpad=9)
    fig.text(.53,.078,'Incident phase angle (degrees)',ha='center',fontsize=10.5)
    fig.text(.045,.023,'Both outgoing Yee polarizations are included. Lower curves mean less reflected power. Dots mark individual solves.',color=grey,fontsize=9.5)
    fig.savefig(root/'comparison.png',dpi=175)
    plt.close(fig)

def fig2():
    q=pd.read_csv(root/'fresh_reflection.csv')
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.9))
    fig.subplots_adjust(left=.085,right=.98,top=.718,bottom=.195,wspace=.29)
    fig.text(.045,.92,'Two checks that changed the design',fontsize=16.5,weight=600)
    legend(fig,[('Whitney baseline',grey,'--','o'),('First fit, grid-aligned angles only',orange,':','s'),('Revised three-row design',teal,'-','o')],.9)
    a,b=axs
    for ax in axs:axis(ax)
    a.set_title('Diagonal incidence   ·   6 cells per wavelength',fontsize=11.4,pad=10)
    b.set_title('Power outside the incident frequency   ·   0°',fontsize=11.4,pad=10)
    for model,c,marker,style in [(base,grey,'o','--'),('Axis only',orange,'s',':'),(new,teal,'o','-')]:
        x=d[(d.phi==45)&(d.N==6)&(d.pol=='TM')&(d.model==model)].sort_values('theta')
        assert len(x)==7
        a.plot(x.theta,x.total_dB,color=c,marker=marker,ls=style,lw=2,ms=4)
        x=q[(q.theta==0)&(q.pol=='TM')&(q.model==model)].sort_values('N')
        assert len(x)==40
        b.plot(x.N,x.P_other*100,color=c,marker=marker,lw=1.9,ms=3,ls=style)
    a.set(xticks=[30,40,50,60,70,75],xlabel='Incident phase angle (degrees)',ylabel='TM reflected power (dB)')
    b.set(xticks=[6,7,8,9,10],yscale='log',xlabel='Host cells per wavelength',ylabel='Power in other temporal harmonics (%)')
    b.set_yticks([.15,.2,.3,.5,.8,1.,1.5])
    b.set_ylim(.13,1.65)
    b.yaxis.set_major_formatter(ticks.FuncFormatter(lambda y,_: ('%g'%y)))
    b.yaxis.set_minor_formatter(ticks.NullFormatter())
    fig.text(.045,.038,'Left   /   45° azimuth, including the cross-polarized return.     Right   /   Independent frequency sweep, logarithmic scale.',fontsize=9.6,color=grey)
    fig.savefig(root/'stress.png',dpi=175)
    plt.close(fig)

if __name__=='__main__':
    fig1()
    if (root/'fresh_reflection.csv').exists(): fig2()
