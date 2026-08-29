# -*- coding: utf-8 -*-
"""BIM/mesh → FDS 변환 파이프라인.
지원: .obj/.stl/.ply/.glb(trimesh) · .ifc(ifcopenshell 설치 시). mesh를 dx로 voxel화 → FDS OBST 생성.
데모: --demo 로 다실 2층 건물 mesh 생성해 변환 검증.  실제 BIM: --mesh <file>.
  python code/bim_to_fds.py --demo --dx 0.3 [--run]
  python code/bim_to_fds.py --mesh building.ifc --dx 0.4 --fire 3,3,0
"""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
D=ROOT/"datasets"/"bim_fds"; DECKS=D/"fds_decks"; DECKS.mkdir(parents=True,exist_ok=True)
FDS_BAT=r"C:\Program Files\firemodels\FDS6\bin\fds_local.bat"

def demo_building():
    """다실 2층 건물 mesh(외벽·내벽·바닥·문 개구) — BIM 대용 데모."""
    import trimesh
    parts=[]
    Lx,Ly,H,t=10.0,8.0,3.0,0.2
    def box(x0,y0,z0,x1,y1,z1): return trimesh.creation.box(bounds=[[x0,y0,z0],[x1,y1,z1]])
    for fz in (0.0,H+t):                       # 2개 층 바닥
        parts.append(box(0,0,fz,Lx,Ly,fz+t))
    for fz in (t,H+2*t):                        # 층별 외벽(문 개구 포함)
        parts += [box(0,0,fz,t,Ly,fz+H), box(Lx-t,0,fz,Lx,Ly,fz+H), box(0,0,fz,Lx,t,fz+H)]
        # 뒷벽에 문 개구(가운데 비움) → 두 조각
        parts += [box(0,Ly-t,fz,4,Ly,fz+H), box(6,Ly-t,fz,Lx,Ly,fz+H)]
        # 내벽(방 분할) + 문 개구
        parts += [box(5-t/2,t,fz,5+t/2,3,fz+H), box(5-t/2,5,fz,5+t/2,Ly-t,fz+H)]
    parts.append(box(0,0,2*H+2*t,Lx,Ly,2*H+3*t))   # 지붕
    m=trimesh.util.concatenate(parts)
    return m

def load_mesh(path):
    p=Path(path)
    if p.suffix.lower()==".ifc":
        try: import ifcopenshell, ifcopenshell.geom  # noqa
        except Exception: sys.exit("IFC 처리에 ifcopenshell 필요: pip install ifcopenshell")
        import ifcopenshell, ifcopenshell.geom, trimesh
        f=ifcopenshell.open(path); s=ifcopenshell.geom.settings(); s.set(s.USE_WORLD_COORDS,True)
        meshes=[]
        for prod in f.by_type("IfcProduct"):
            if not prod.Representation: continue
            try:
                sh=ifcopenshell.geom.create_shape(s,prod); g=sh.geometry
                v=np.array(g.verts).reshape(-1,3); fcs=np.array(g.faces).reshape(-1,3)
                meshes.append(trimesh.Trimesh(vertices=v,faces=fcs))
            except Exception: pass
        return trimesh.util.concatenate(meshes)
    import trimesh
    g=trimesh.load(path, force="mesh"); return g

def voxelize_to_obst(mesh, dx, fire=None, tend=120.0):
    import trimesh
    mesh.apply_translation(-mesh.bounds[0])          # 원점 이동
    ext=mesh.extents; vox=mesh.voxelized(pitch=dx)  # 표면만(방 내부 열림)
    occ=vox.matrix; org=vox.transform[:3,3]-dx/2
    nx,ny,nz=occ.shape
    L=[f"&HEAD CHID='bim_case', TITLE='BIM-derived FDS geometry' /",
       f"&MESH IJK={nx},{ny},{nz}, XB=0,{nx*dx:.2f},0,{ny*dx:.2f},0,{nz*dx:.2f} /",
       f"&TIME T_END={tend:.0f} /", "&MISC TMPA=20. /",
       "&DUMP DT_SLCF=2.0, SMOKE3D=.TRUE. /",
       "&REAC FUEL='PROPANE', SOOT_YIELD=0.1, CO_YIELD=0.02 /",
       "&SURF ID='WALL', RGB=200,200,200 /",
       "&VENT MB='ZMIN', SURF_ID='OPEN' /"]
    # 점유 voxel을 x-연속 런으로 묶어 OBST 수 축소
    nobst=0
    for k in range(nz):
        for j in range(ny):
            i=0
            while i<nx:
                if occ[i,j,k]:
                    i0=i
                    while i<nx and occ[i,j,k]: i+=1
                    x0=org[0]+i0*dx; x1=org[0]+i*dx; y0=org[1]+j*dx; y1=y0+dx; z0=org[2]+k*dx; z1=z0+dx
                    L.append(f"&OBST XB={x0:.2f},{x1:.2f},{y0:.2f},{y1:.2f},{z0:.2f},{z1:.2f}, SURF_ID='WALL' /")
                    nobst+=1
                else: i+=1
    # 화원 자동배치: 지정 없으면 바닥 부근(k=1..3) 열린 셀 중 중앙에 가장 가까운 곳
    if fire:
        fx,fy,fz=fire
    else:
        ci,cj=nx//2,ny//2; best=None;bd=1e9
        for i in range(2,nx-2):
            for j in range(2,ny-2):
                for k in range(2,nz-4):
                    if occ[i,j,k]: continue
                    below=any(occ[i,j,kk] for kk in range(max(0,k-3),k))   # 아래 바닥
                    room=(not occ[i,j,k+1]) and (not occ[i,j,k+2]) and (not occ[i,j,k+3])  # 위 방 공기
                    if below and room:
                        d=(i-ci)**2+(j-cj)**2
                        if d<bd: bd=d;best=(i,j,k)
        i,j,k=best if best else (ci,cj,max(2,nz//4))
        fx=org[0]+i*dx; fy=org[1]+j*dx; fz=org[2]+k*dx
    L.append("&SURF ID='FIRE', HRRPUA=500., COLOR='RED' /")
    L.append(f"&OBST XB={fx:.1f},{fx+1.5:.1f},{fy:.1f},{fy+1.5:.1f},{fz:.1f},{fz+0.3:.1f}, SURF_IDS='FIRE','INERT','INERT' /")
    L += [f"&SLCF PBY={fy:.1f}, QUANTITY='TEMPERATURE' /",
          f"&SLCF PBY={fy:.1f}, QUANTITY='MASS FRACTION', SPEC_ID='SOOT' /",
          f"&SLCF PBZ=1.8, QUANTITY='VISIBILITY' /", "&TAIL /"]
    return "\n".join(L)+"\n",(nx,ny,nz),nobst

def win(p):
    s=str(p); return (s[5].upper()+":"+s[6:].replace("/","\\")) if s.startswith("/mnt/") else s

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--demo",action="store_true"); ap.add_argument("--mesh")
    ap.add_argument("--dx",type=float,default=0.3); ap.add_argument("--fire"); ap.add_argument("--tend",type=float,default=120.0)
    ap.add_argument("--run",action="store_true"); a=ap.parse_args()
    m=demo_building() if a.demo else load_mesh(a.mesh)
    print(f"mesh: 정점 {len(m.vertices):,} 면 {len(m.faces):,} 크기 {m.extents.round(2)}")
    fire=tuple(float(x) for x in a.fire.split(",")) if a.fire else None
    deck,ijk,nob=voxelize_to_obst(m,a.dx,fire,a.tend)
    (DECKS/"bim_case.fds").write_text(deck)
    print(f"FDS 덱 생성: {DECKS/'bim_case.fds'}  격자 {ijk}={ijk[0]*ijk[1]*ijk[2]:,}셀  OBST {nob:,}개")
    if a.run:
        import subprocess
        bat=DECKS/"_run.bat"; bat.write_text(f'cd /d "{win(DECKS)}"\r\ncall "{FDS_BAT}" -p 1 -o 4 bim_case.fds\r\nexit\r\n')
        subprocess.run(["cmd.exe","/c",win(bat)],timeout=36000)

if __name__=="__main__": main()
