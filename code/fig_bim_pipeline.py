# -*- coding: utf-8 -*-
"""BIM pipeline figure: IFC geometry -> voxelized FDS obstructions -> FDS field."""
import sys,numpy as np; sys.path.insert(0,"code")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
plt.rcParams.update({"font.family":"DejaVu Sans","axes.unicode_minus":False})
from bim_to_fds import load_mesh
from fds_slice import read_slice
OUT="docs/EACFM_Temp/figs/fig_bim_pipeline.png"
IFC="datasets/bim_fds/ifc/Duplex.ifc"; DX=0.25
print("loading IFC...")
mesh=load_mesh(IFC); mesh.apply_translation(-mesh.bounds[0])
print("faces",len(mesh.faces),"extents",mesh.extents)
fig=plt.figure(figsize=(15,4.8))
# panel 1: IFC surface
ax1=fig.add_subplot(1,3,1,projection="3d")
V=mesh.vertices; F=mesh.faces
step=max(1,len(F)//15000); tris=V[F[::step]]
pc=Poly3DCollection(tris,facecolor="#9fb0c4",edgecolor="#5a6b82",linewidths=.15,alpha=.16)
ax1.add_collection3d(pc)
ax1.set_xlim(0,mesh.extents[0]);ax1.set_ylim(0,mesh.extents[1]);ax1.set_zlim(0,mesh.extents[2])
try: ax1.set_box_aspect(mesh.extents)
except Exception: pass
ax1.view_init(22,-60); ax1.set_title("(a) Public IFC building model\n(Duplex apartment)",fontsize=10,fontweight="bold")
ax1.set_xlabel("x (m)",fontsize=7); ax1.set_ylabel("y (m)",fontsize=7); ax1.tick_params(labelsize=6)
# panel 2: voxelized obstructions
ax2=fig.add_subplot(1,3,2,projection="3d")
vox=mesh.voxelized(pitch=DX); occ=vox.matrix
print("vox",occ.shape,"filled",int(occ.sum()))
# subsample occupied voxels for scatter
idx=np.argwhere(occ); 
if len(idx)>9000: idx=idx[np.random.default_rng(0).choice(len(idx),9000,replace=False)]
ax2.scatter(idx[:,0]*DX,idx[:,1]*DX,idx[:,2]*DX,c=idx[:,2]*DX,cmap="bone",s=2,marker="s",alpha=.5)
ax2.set_title(f"(b) Surface voxelization → FDS &OBST\n{occ.shape[0]}×{occ.shape[1]}×{occ.shape[2]} = {np.prod(occ.shape):,} cells",fontsize=10,fontweight="bold")
try: ax2.set_box_aspect(occ.shape)
except Exception: pass
ax2.view_init(22,-60); ax2.set_xlabel("x (m)",fontsize=7); ax2.set_ylabel("y (m)",fontsize=7); ax2.tick_params(labelsize=6)
# panel 3: FDS temperature slice result
ax3=fig.add_subplot(1,3,3)
T=read_slice("datasets/bim_fds/fds_decks/bim_case_1_1.sf"); a=np.squeeze(T["data"][-1])
im=ax3.imshow(a.T,origin="lower",cmap="inferno",aspect="auto",vmin=20,vmax=500)
ax3.set_title(f"(c) FDS fire on real geometry\n(t={T['times'][-1]:.0f} s, max {T['data'].max():.0f} °C)",fontsize=10,fontweight="bold")
ax3.set_xticks([]); ax3.set_yticks([]); plt.colorbar(im,ax=ax3,label="T (°C)",fraction=.046)
fig.suptitle("BIM/IFC → FDS pipeline: real as-built geometry voxelized into CFD obstructions and burned",fontsize=13,fontweight="bold")
fig.tight_layout(); fig.savefig(OUT,dpi=140); print("saved",OUT)
