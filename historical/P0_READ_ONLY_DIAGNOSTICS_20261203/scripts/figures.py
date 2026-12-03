from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none'})
def read(n):return pd.read_csv(P/n)
entries=[]
def save(name,fig,inputs,description):
    for ext in ['png','svg']:fig.savefig(P/'figures'/(name+'.'+ext),dpi=240,bbox_inches='tight',facecolor='white')
    plt.close(fig);entries.append(dict(figure=name,inputs=inputs,description=description))
contrast=read('B_DYNAMIC/PAIRED_DOMAIN_COMPARISONS.csv')
choices={'A3 vs A0':('Continuous weighting vs uniform','#256f8b'),'H2 vs H1':('Decorrelation vs dual path','#bb6a37'),'H3-Dynamic vs H3-Static':('Dynamic vs static gates','#329277')}
f,axs=plt.subplots(2,3,figsize=(11.5,6.7),layout='constrained')
for i,domain in enumerate(['Ordinary Val','Cold-Val']):
    for j,target in enumerate(['wind','pv','load']):
        a=axs[i,j]
        for name,(label,color) in choices.items():
            x=contrast[(contrast.contrast==name)&(contrast.domain==domain)&(contrast.target==target)]
            for seed,marker in [(42,'o'),(3407,'s')]:
                r=x[x.seed==seed].iloc[0];a.scatter(r.MAE_change_percent,r.ramp_MAE_change_percent,c=color,marker=marker,s=55)
        a.axhline(0,color='#808080',lw=.8);a.axvline(0,color='#808080',lw=.8);a.grid(alpha=.15)
        a.set(title=domain+' | '+target.title(),xlabel='Power MAE change (%)',ylabel='15-min Ramp MAE change (%)')
handles=[Line2D([],[],marker='o',ls='',color=c,label=lab) for lab,c in choices.values()]
handles += [Line2D([],[],marker=m,ls='',color='#333',label='Seed '+str(s)) for s,m in [(42,'o'),(3407,'s')]]
f.legend(handles=handles,loc='outside lower center',ncol=3,frameon=False)
f.suptitle('Overall accuracy and short-term dynamics can move in different directions\nNegative change indicates improvement within the matched comparison')
save('F01_LEVEL_VS_RAMP',f,'B_DYNAMIC/PAIRED_DOMAIN_COMPARISONS.csv','Separate overall and short-term gains; both seeds and domains')
data=read('B_DYNAMIC/PATH_ATTRIBUTION.csv')
f,axs=plt.subplots(2,3,figsize=(11.5,6.3),layout='constrained')
for i,m in enumerate(['H2','H3-Dynamic']):
    for j,t in enumerate(['wind','pv','load']):
        a=axs[i,j]
        for seed,c in [(42,'#317797'),(3407,'#b96537')]:
            q=data[(data.method==m)&(data.target==t)&(data.seed==seed)&(data.domain=='Cold-Val')&(data.group=='all')].iloc[0]
            values=100*(q[['Baseline','Shared_only','Private_only','Full']].astype(float).to_numpy()/q.Baseline-1)
            a.plot(range(4),values,'o-',color=c,label='Seed '+str(seed))
        a.axhline(0,c='#666',lw=.8);a.grid(alpha=.15)
        a.set(xticks=range(4),xticklabels=['O4 base','Shared','Private','Full'],ylabel='MAE change vs frozen O4 (%)',title=m+' | '+t.title())
f.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
f.suptitle('Same-checkpoint path interventions | Cold-Val, 2022-11-28–30\nShared and private contributions depend on the target and seed')
save('F02_PATH_INTERVENTIONS',f,'B_DYNAMIC/PATH_ATTRIBUTION.csv','Fixed checkpoint interventions; no retraining and no new forward')
month=read('C_A3_COVERAGE/MONTHLY_WEIGHT_COVERAGE.csv')
rank=read('C_A3_COVERAGE/WEIGHT_RANKED_DATES.csv')
f,axs=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
a=axs[0];x=np.arange(len(month))
a.bar(x-.18,100*month.sample_share,.36,color='#b9cbd2',label='Share of legal Train dates')
a.bar(x+.18,100*month.weight_share,.36,color='#2f7d8d',label='Share of frozen loss weights')
a.set(xticks=x,xticklabels=[z[-2:] for z in month.month],xlabel='2022 month',ylabel='Share (%)',title='Continuous severity redistributes supervision across months')
a.legend(frameon=False,fontsize=8)
a=axs[1];a.plot(rank['rank'],100*rank.cumulative_weight_share,color='#2f7d8d',label='Frozen A3 weights')
a.plot(rank['rank'],100*rank['rank']/262,ls='--',color='#999',label='Uniform weights')
for k in [10,20]:
    r=rank.iloc[k-1];a.scatter(k,100*r.cumulative_weight_share,c='#a35f33')
    a.annotate(f'Top {k}: {100*r.cumulative_weight_share:.1f}%',(k,100*r.cumulative_weight_share),xytext=(k+25,100*r.cumulative_weight_share-2),fontsize=8)
a.set(xlabel='Dates ranked by descending weight',ylabel='Cumulative weight (%)',title='Concentration without changing the frozen weights');a.legend(frameon=False)
f.suptitle('Train-only A3 coverage | 262 legal dates | weights are dimensionless')
save('F04_WEIGHT_COVERAGE',f,'C_A3_COVERAGE/MONTHLY_WEIGHT_COVERAGE.csv|C_A3_COVERAGE/WEIGHT_RANKED_DATES.csv','Frozen date and monthly coverage; no refitting')
g=read('B_DYNAMIC/EXISTING_GATE_STATE_HOURLY.csv')
g=g[g.domain=='Cold-Val'].copy()
g['elapsed_hour']=(pd.to_datetime(g.date)-pd.Timestamp('2022-11-28')).dt.days*24+g.hour
f=plt.figure(figsize=(11.5,8),layout='constrained');grid=f.add_gridspec(3,3,height_ratios=[.8,1,1]);top=f.add_subplot(grid[0,:])
states=g[(g.method=='H3-Dynamic')&(g.seed==42)&(g.target=='wind')].sort_values('elapsed_hour')
for col,color,label in [('T','#356c92','Frozen hourly T'),('C','#bd713b','Frozen hourly C'),('R','#3b8a72','Frozen hourly R')]:
    top.plot(states.elapsed_hour,states[col],c=color,label=label)
top.set(ylabel='Frozen state score',title='Existing low-temperature process representation')
top.legend(ncol=3,frameon=False)
for i,seed in enumerate([42,3407]):
    for j,target in enumerate(['wind','pv','load']):
        a=f.add_subplot(grid[i+1,j],sharex=top)
        for method,style in [('H3-Dynamic','-'),('H3-Static',':')]:
            z=g[(g.method==method)&(g.seed==seed)&(g.target==target)].sort_values('elapsed_hour')
            for field,c in [('shared_gate','#2f7b8d'),('private_gate','#b46f3b')]:
                a.plot(z.elapsed_hour,z[field],ls=style,color=c,lw=1.2,label=method+' '+field.split('_')[0])
        a.axhspan(.5,.55,color='#e4e8eb');a.axhspan(1.45,1.5,color='#e4e8eb')
        a.set(ylim=(.49,1.51),ylabel='Gate multiplier',title=target.title()+' | Seed '+str(seed))
        a.set_xticks([0,24,48,71],['Nov 28','Nov 29','Nov 30','23:00'])
        for v in [24,48]:a.axvline(v,c='#aaa',lw=.6,ls='--')
        if i==1 and j==0:handles,labels=a.get_legend_handles_labels()
top.set(xlim=(0,71),xticks=[0,24,48,71],xticklabels=['Nov 28','Nov 29','Nov 30','23:00'])
f.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
f.suptitle('Observed gate variation and near-boundary behavior | fixed Cold-Val checkpoints\nGate changes are responses, not evidence of error improvement by themselves')
save('F03_EXISTING_GATE_STATE',f,'B_DYNAMIC/EXISTING_GATE_STATE_HOURLY.csv','Existing hourly outputs and fixed T/C/R context; near-boundary zones use original threshold')
pd.DataFrame(entries).to_csv(P/'FIGURE_EVIDENCE.csv',index=False)
print('four explanatory figures written')
