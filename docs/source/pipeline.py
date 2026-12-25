import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'pdf.fonttype':42})
fig=plt.figure(figsize=(3.45,3.58))
a=fig.add_axes([0,0,1,1])
a.set(xlim=(0,248),ylim=(258,0))
a.axis('off')
ink='#173146'
gpu='#006961'
cpu='#a44516'

def box(x,y,w,h,edge,fill):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=3',linewidth=.65,edgecolor=edge,facecolor=fill))
def label(x,y,s,sz=7,clr=ink,bold=False,mono=False):
    a.text(x,y,s,va='center',ha='center',fontsize=sz,color=clr,fontweight='bold' if bold else 'normal',family='DejaVu Sans Mono' if mono else 'DejaVu Sans')
def arrow(x,y,u,v,color=ink):
    a.add_patch(FancyArrowPatch((x,y),(u,v),lw=.7,mutation_scale=7,arrowstyle='-|>',shrinkA=0,shrinkB=0,color=color))
box(1,1,246,28,ink,'#eff3f7')
label(124,9,'GPU-resident inputs',7.6,ink,True)
label(124,20,'X   expert_ids   router_weights   W1   W2',7.3,mono=True)
arrow(77,29,77,41)
label(174,36,'GPU  /  Grouping',7.3,gpu,True)
def stage(y,k,out):
    box(1,y,152,18,gpu,'#e7f5f2')
    label(77,y+9,k,7.45,gpu,mono=True)
    arrow(154,y+9,163,y+9)
    box(164,y,83,18,'#8799a5','#f1f5f8')
    label(205.5,y+9,out,7.15,ink,mono=True)
stage(42,'count_privatized','counts')
stage(66,'prefix_sum','offsets')
stage(90,'scatter_privatized (cursor)','')
stage(114,'gather_tokens_resident','Xs')
for y in [60,84,108]:arrow(77,y,77,y+6)
label(205,95,'sorted_idx',6.9,ink,mono=True)
label(205,103,'inv_idx',6.9,ink,mono=True)
box(1,140,246,27,cpu,'#fff2e8')
arrow(77,132,77,140,cpu)
label(124,148,'CPU  /  Read nine offsets (36 B)',7.55,cpu,True)
label(124,159,'Skip empty experts. Select gemv or gemm per expert.',7.1)
arrow(77,167,77,179)
label(178,173,'GPU  /  Experts',7.3,gpu,True)
stage(180,'gemv or gemm (Xs, W1)','H')
stage(204,'relu (H, in place)','H')
stage(228,'gemv or gemm (H, W2)','Ys')
for y in [198,222]:arrow(77,y,77,y+6)
# Extend the canvas for the final inverse permutation.
a.set_ylim(272,0)
arrow(77,246,77,252)
stage(252,'combine_outputs (Ys, inv_idx)','Y')
fig.savefig('pipeline.pdf')
