# -*- coding: utf-8 -*-
"""FSRI 구획 화재 FDS 재현 — FSRI 실제 형상(3.7×3.7×2.4)+전면 문(0.9×2.0), 지정 HRR.
벽·천장=석고보드(FSRI 조건 반영), 바닥=콘크리트. 천장 25mm 하부 사분면 온도 대조."""
import sys
from pathlib import Path
DK=Path("datasets/fsri_val/fds_decks"); DK.mkdir(parents=True,exist_ok=True)
def deck(hrr_kw, chid, dx=0.1, tend=180):
    LX,LY,LZ=3.7,3.7,2.4; A=0.25; hrrpua=hrr_kw/A  # 0.5×0.5 버너
    nx,ny,nz=round(LX/dx),round(LY/dx),round(LZ/dx)
    bx,by=LX/2,LY/2
    L=[f"&HEAD CHID='{chid}', TITLE='FSRI compartment {hrr_kw}kW' /",
       f"&MESH IJK={nx},{ny},{nz}, XB=0,{LX},0,{LY},0,{LZ} /",
       f"&TIME T_END={tend} /","&MISC TMPA=20. /","&DUMP DT_DEVC=2., DT_SLCF=5. /",
       "&REAC FUEL='PROPANE', SOOT_YIELD=0.1, CO_YIELD=0.02 /",
       # FSRI 벽·천장 = 석고보드(가열되며 열손실↓), 바닥 = 콘크리트
       "&MATL ID='GYPSUM', CONDUCTIVITY=0.17, SPECIFIC_HEAT=1.09, DENSITY=720., EMISSIVITY=0.9 /",
       "&MATL ID='CONCRETE', CONDUCTIVITY=1.6, SPECIFIC_HEAT=0.88, DENSITY=2300., EMISSIVITY=0.9 /",
       "&SURF ID='WALL', MATL_ID='GYPSUM', THICKNESS=0.0127, BACKING='EXPOSED' /",
       "&SURF ID='FLOOR', MATL_ID='CONCRETE', THICKNESS=0.15 /",
       f"&SURF ID='BURNER', HRRPUA={hrrpua:.0f}, COLOR='RED' /",
       f"&OBST XB={bx-0.25},{bx+0.25},{by-0.25},{by+0.25},0,0.2, SURF_IDS='BURNER','INERT','INERT' /",
       # 경계: 벽·천장=석고, 바닥=콘크리트, 유일 개구=앞벽 문(0.9×2.0)
       "&VENT MB='XMIN', SURF_ID='WALL' /","&VENT MB='XMAX', SURF_ID='WALL' /",
       "&VENT MB='YMIN', SURF_ID='WALL' /","&VENT MB='YMAX', SURF_ID='WALL' /",
       "&VENT MB='ZMAX', SURF_ID='WALL' /","&VENT MB='ZMIN', SURF_ID='FLOOR' /",
       f"&VENT XB=0,0,{by-0.45},{by+0.45},0,2.0, SURF_ID='OPEN' /",
       # 천장 25mm 하부 사분면 4개 센서(FSRI Quadrant 위치) — 후처리에서 평균
       f"&DEVC ID='T_QA', QUANTITY='TEMPERATURE', XYZ={LX*0.25:.2f},{LY*0.25:.2f},{LZ-0.025} /",
       f"&DEVC ID='T_QB', QUANTITY='TEMPERATURE', XYZ={LX*0.75:.2f},{LY*0.25:.2f},{LZ-0.025} /",
       f"&DEVC ID='T_QC', QUANTITY='TEMPERATURE', XYZ={LX*0.25:.2f},{LY*0.75:.2f},{LZ-0.025} /",
       f"&DEVC ID='T_QD', QUANTITY='TEMPERATURE', XYZ={LX*0.75:.2f},{LY*0.75:.2f},{LZ-0.025} /",
       f"&SLCF PBY={by}, QUANTITY='TEMPERATURE' /","&TAIL /"]
    return "\n".join(x for x in L if x)+"\n",(nx,ny,nz)
if __name__=="__main__":
    hrr=float(sys.argv[1]); chid=sys.argv[2]
    d,ijk=deck(hrr,chid); (DK/f"{chid}.fds").write_text(d)
    print(f"{chid}: {hrr}kW  격자 {ijk}={ijk[0]*ijk[1]*ijk[2]:,}셀")
