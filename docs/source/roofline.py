import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
data=pd.read_csv('../../results/raw/matmul_analysis.csv').query('layer==1')
tiles=pd.read_csv('../../results/raw/tiles.csv').query('tile==12 and M==256')
peak=3584*2*1.777
ridge=peak/360
fig,a=plt.subplots(figsize=(3.42,2.2))
x=np.geomspace(.35,165,500)
a.loglog(x,np.minimum(peak,360*x),color='#253447',lw=1.6)
a.axvline(ridge,ls=':',c='#677885',lw=1)
a.text(31,17600,'Ridge 35.4',ha='right',fontsize=7.5)
a.text(151,7300,'12.74 TFLOP/s',ha='right',fontsize=7)
for m,n,c,k in [('gemv','GEMV','#b44b16','o'),('gemm','16 × 16','#006d77','s')]:
 d=data[data.method==m]
 a.plot(d.arithmetic_intensity,d.gflops,color=c,marker=k,ms=3.2,label=n)
a.scatter(d.arithmetic_intensity.max(),tiles.gflops.iloc[0],s=30,marker='^',c='#574195',label='12 × 12',zorder=5)
a.set(xlim=(.35,165),ylim=(15,30000),xlabel='Ideal arithmetic intensity (FLOPs/byte)',ylabel='Throughput (GFLOP/s)')
a.set_xticks([.5,1,2,4,8,16,32,64,128],['0.5','1','2','4','8','16','32','64','128'])
a.set_yticks([20,100,500,2000,10000],['20','100','500','2,000','10,000'])
a.minorticks_off()
a.grid(axis='y',alpha=.18)
a.legend(loc='lower right',frameon=False,fontsize=7,ncol=3,columnspacing=.7,handlelength=1.2,handletextpad=.35)
fig.savefig('roofline.pdf',bbox_inches='tight',pad_inches=.03)
