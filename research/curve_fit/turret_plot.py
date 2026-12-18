from views import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

source=sahara()
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
def depths(m,x,z):
    coords=np.c_[x.ravel(),np.zeros(x.size),z.ravel()]
    p=cast(RayMeshIntersector(m),*rays(m,coords,True))[0]
    return p[:,1].reshape(x.shape)
x,z=np.meshgrid(np.linspace(-1,1,520),np.linspace(-.31,1.71,520))
height=depths(source,x,z)
extent=[-5,5,-1.55,8.55]
fig,axes=plt.subplots(1,3,figsize=(11.8,4.85))
fig.subplots_adjust(left=.025,right=.975,bottom=.2,top=.83,wspace=.14)
axes[0].imshow(height,extent=extent,origin='lower',cmap='Blues',vmin=5.7,vmax=10.5)
axes[0].add_patch(Rectangle((1.95,1.8),1.8,2.6,lw=2,ec='#ea6617',fill=False))
x,z=np.meshgrid(np.linspace(.39,.75,340),np.linspace(.36,.88,470))
truth=depths(source,x,z)
cmap=LinearSegmentedColormap.from_list('miss',['#eef7fb','#90c4df','#376aa1','#ee9d55','#9b3026'])
for i,(src,ax) in enumerate(zip(['straight','curved'],axes[1:])):
    specs=[Spec(**s) for s in json.loads((dest/(src+'.json')).read_text())]
    errors=np.abs(depths(assemble(specs),x,z)-truth)
    im=ax.imshow(errors,extent=[1.95,3.75,1.8,4.4],origin='lower',vmin=0,vmax=.20,cmap=cmap)
    for spec in specs[1:]:
        ax.axvline(spec.nodes[0][0],lw=1,color='#182435',ls='--',alpha=.75)
    print(src,np.isnan(errors).sum(),np.nanquantile(errors,.95))
for ax,title in zip(axes,['撒哈拉炮塔 · 选区','4 张直边 · 误差分布','4 张可弯边 · 误差分布']):
    ax.set_title(title,fontproperties=font,fontsize=13,pad=10,color='#182435')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
bar=fig.colorbar(im,cax=fig.add_axes([.43,.117,.455,.032]),orientation='horizontal',extend='max')
bar.set_ticks([0,.05,.1,.15,.2])
bar.outline.set_visible(False)
fig.text(.165,.115,'虚线为自动选取的分片位置',ha='center',fontproperties=font,color='#182435',fontsize=11)
fig.text(.655,.018,'竖直方向的绝对误差（格）',ha='center',fontproperties=font,color='#182435',fontsize=11)
fig.savefig(dest/'turret.png',dpi=135)
