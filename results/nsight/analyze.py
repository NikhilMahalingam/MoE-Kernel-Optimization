import pandas as pd
import numpy as np
d=pd.read_csv("opencl_gaps.csv")
assert d.tokens.eq(64).all() and (d.duration_us>=0).all()
runs=[]
for (dist,method,r),g in d.groupby(['distribution','method','run']):
 assert g.command.is_unique and g.previous.iloc[1:].tolist()==g.command.iloc[:-1].tolist()
 assert g.gap_before_us.isna().sum()==1 and (g.gap_before_us.iloc[1:]>=0).all()
 assert len(g)==(25 if dist=='balanced' else 23)
 aux=g.command.isin(['reset_counts','reset_cursor','offset_copy'])
 gap=g.gap_before_us.sum()
 span=gap+g.duration_us.sum()
 experts=g[g.command.str.startswith('layer') & g.previous.str.startswith('layer',na=False)].gap_before_us
 runs.append(dict(routing=dist,method=method,trial=r,kernels_ms=g.duration_us[~aux].sum()/1000,reset_copy_ms=g.duration_us[aux].sum()/1000,gaps_ms=gap/1000,span_ms=span/1000,gap_pct=100*gap/span,expert_gap_sum_ms=experts.sum()/1000,expert_gap_median_us=experts.median(),expert_gap_max_us=experts.max(),after_copy_us=g[g.previous=='offset_copy'].gap_before_us.item(),copy_us=g[g.command=='offset_copy'].duration_us.item()))
a=pd.DataFrame(runs)
assert len(a)==160 and a.groupby(['routing','method']).size().eq(20).all()
b=a.drop(columns='trial').groupby(['routing','method']).median()
b['expert_gap_max_us']=a.groupby(['routing','method']).expert_gap_max_us.max()
print(b.round(3).to_string())
print(a.query('routing=="skewed" and method=="hybrid" and trial==7'))
a.to_csv('per_run.csv',index=False)
b.to_csv('gap_summary.csv',float_format='%.6f')
