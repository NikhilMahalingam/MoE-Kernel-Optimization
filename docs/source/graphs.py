import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as p
import pandas as pd
from matplotlib.patches import FancyBboxPatch
mpl.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.45,'lines.markersize':4})
c=['#596575','#b44b16','#006d77']
def save(f,name):
 f.savefig(name+'.pdf',bbox_inches='tight',pad_inches=.025)
def graph(file,x,y,ys,name,query):
 df=pd.read_csv('../../results/raw/'+file+'.csv').query(query)
 f,a=p.subplots(figsize=(3.35,1.82))
 for i,(m,t) in enumerate(zip(['naive','gemv','gemm'],['Naive','GEMV','Tiled GEMM'])):
  d=df[df.method==m]
  a.plot(d[x],d[y],marker=['s','^','o'][i],color=c[i],label=t,ls=['--','-.','-'][i])
 a.set_xscale('log',base=2);a.set_xticks(d[x],d[x]);a.set_ylabel(ys);a.set_xlabel('Tokens per expert' if x=='M' else 'Total tokens');a.set_ylim(bottom=0);a.grid(axis='y',alpha=.28);a.legend(frameon=False,loc='upper left',fontsize=7.5)
 save(f,name)
graph('matmul','M','gflops','Throughput (GFLOP/s)','throughput','layer==1')
graph('moe','tokens','wall_ms','Resident wall time (ms)','latency','distribution=="balanced"')
f,a=p.subplots(figsize=(3.93,1.88));a.set(xlim=(0,10),ylim=(0,6));a.axis('off')
def box(x,y,w,h,t,g=0):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.09',fc=['#eef1f5','#e2f4f3','#fff1e7'][g],ec=[c[0],c[2],c[1]][g],lw=.8));a.text(x+w/2,y+h/2,t,va='center',ha='center',fontsize=7.6)
def ar(x,y,X,Y):
 a.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',lw=.8,color='#243847',shrinkA=0,shrinkB=0))
import runpy
runpy.run_path('pipeline.py')
f,a=p.subplots(figsize=(3.65,1.48));a.set(xlim=(0,10),ylim=(0,5));a.axis('off')
box(.08,3.45,2.4,1.28,'Expert row\ncount M');box(3.5,3.45,2.45,1.28,'M = 0?');box(7.2,3.45,2.7,1.28,'Skip expert')
ar(2.5,4.1,3.48,4.1);ar(5.98,4.1,7.17,4.1);a.text(6.56,4.33,'Yes',ha='center')
ar(4.72,3.43,4.72,1.56);a.text(4.93,2.37,'No')
box(3.5,.22,2.45,1.3,'M < 8?');box(.08,.22,2.4,1.3,'GEMV',2);box(7.2,.22,2.7,1.3,'GEMM',1)
ar(3.48,.88,2.51,.88);ar(5.98,.88,7.17,.88);a.text(3,1.12,'Yes',ha='center');a.text(6.55,1.12,'No',ha='center')
save(f,'decision')
import numpy as np
get=lambda name: pd.read_csv('../../results/raw/'+name+'.csv')
f,a=p.subplots(figsize=(3.4,1.8))
d=get('tiles')
edges=sorted(d.tile.unique())
x=np.arange(len(edges))
for j,label in enumerate(['B − 1','B','B + 1']):
 vals=[1000*d.loc[(d.tile==b)&(d.M==b+j-1),'time_ms'].item() for b in edges]
 a.bar(x+(j-1)*.255,vals,.245,color=c[j],label=label)
a.set_xticks(x,edges);a.set_ylabel('Kernel time (µs)');a.set_xlabel('Tile edge B')
a.legend(ncol=3,frameon=False,loc='upper left',fontsize=7);a.set_ylim(0,370);a.set_axisbelow(True);a.grid(axis='y',alpha=.25);save(f,'edge')
f,a=p.subplots(figsize=(3.4,1.9))
d=get('moe'); d=d[(d.distribution=='mixed')&(d.tokens>=64)]
for key,color,m,label in [('total_kernel_ms',c[2],'o','Kernel sum'),('wall_ms',c[1],'^','Wall time')]:
 t=d.pivot(index='tokens',columns='method',values=key)
 a.plot(range(4),t.drop(columns='hybrid').min(axis=1)/t.hybrid,color=color,marker=m,label=label)
a.axhline(1,ls='--',lw=.8,c=c[0]);a.set_xticks(range(4),t.index);a.set_ylabel('Best fixed time / hybrid time');a.set_xlabel('Total tokens, mixed routing');a.set_ylim(.9,1.39);a.legend(frameon=False,fontsize=7);a.grid(axis='y',alpha=.25);save(f,'gain')
f,a=p.subplots(figsize=(3.4,1.85))
d=get('matmul').merge(get('cpu_matmul'),on=['layer','M','N','K']);d=d[d.layer==1]
for i,m in enumerate(['naive','gemv','gemm']):
 t=d[d.method==m];a.plot(range(len(t)),t.time_ms/t.kernel_ms,color=c[i],marker='s^o'[i],label=m.upper() if i else 'Naive')
a.set_xticks(range(len(t)),t.M);a.set_ylabel('CPU time / GPU kernel time');a.set_xlabel('Tokens per expert');a.legend(frameon=False,fontsize=7);a.grid(axis='y',alpha=.25);save(f,'speed')
