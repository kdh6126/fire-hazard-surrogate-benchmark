# -*- coding: utf-8 -*-
"""발표자료(HTML 슬라이드 덱) 생성 — 그림 base64 임베드 + 수치표. 자체완결 HTML."""
import base64, csv, html
from pathlib import Path

FIG = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/ppt_fig")
NUM = Path("/mnt/d/dohun/ETRI_서류/2026/화재시뮬레이션/수치")
OUT = Path("/tmp/claude-1000/-mnt-c-ubuntu-PINN-CODEX/4757d39a-4d03-4cb7-a54a-4260b47b764e/scratchpad/재난시뮬레이터_발표자료.html")


def img64(name):
    p = FIG / name
    if not p.exists():
        return ""
    b = base64.b64encode(p.read_bytes()).decode()
    return f"data:image/png;base64,{b}"


def tbl(name, cls=""):
    p = NUM / name
    if not p.exists():
        return ""
    rows = list(csv.reader(open(p)))
    out = [f'<table class="dt {cls}">']
    for i, r in enumerate(rows):
        tag = "th" if i == 0 else "td"
        cells = "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in r)
        out.append(f"<tr>{cells}</tr>")
    out.append("</table>")
    return "\n".join(out)


def fig(name, cap=""):
    src = img64(name)
    c = f'<figcaption>{html.escape(cap)}</figcaption>' if cap else ""
    return f'<figure class="fig"><img src="{src}" alt="{html.escape(cap)}"/>{c}</figure>'


# ---------- 슬라이드 정의 ----------
SLIDES = []


def slide(scn, kicker, title, body, note=""):
    notehtml = f'<p class="note">{note}</p>' if note else ""
    SLIDES.append(f'''<section class="slide" data-scn="{scn}">
  <header class="shead">
    <span class="chip chip-{scn}">{kicker}</span>
    <h2>{title}</h2>
  </header>
  <div class="sbody">{body}</div>
  {notehtml}
</section>''')


# 1. 표지
SLIDES.append('''<section class="slide cover" data-scn="cover">
  <div class="cover-wrap">
    <div class="cover-kick">ETRI · FDS(CFD) 기반 재난 시뮬레이션 · 2026</div>
    <h1>재난 시나리오 시뮬레이터<br>구축 및 데이터 산출</h1>
    <p class="cover-sub">가스누출·폭발 · 물류창고 화재 · 터널 방음구조체 화재 — 3개 시나리오의 입력변수 · 산출 시계열 · 조건 민감도 정량</p>
    <div class="cover-scns">
      <div class="cscn"><span class="dot d-gas"></span>C/L 가스누출·폭발<em>메탄·프로판·수소 · 파단×바람 16</em></div>
      <div class="cscn"><span class="dot d-d"></span>D 물류창고 화재<em>초기진화·단열재·적재밀도 5조건</em></div>
      <div class="cscn"><span class="dot d-e"></span>E 터널 화재<em>제연×풍속 6조건 · 연기축적 정량</em></div>
    </div>
  </div>
</section>''')

# 2. 개요/방법
slide("intro", "OVERVIEW", "시나리오 ↔ 시뮬레이터 매핑 · 방법론",
      f'''<div class="two">
      <div>
        <p class="lead">게재 시나리오 프레임워크(2.2 C/L · 2.3 D · 2.4 E)의 핵심 물리단계를 FDS(저마하 Navier–Stokes LES)로 구현하고, 상태판정[S]·전이확률 CPT·피해규모[D] 산정에 투입할 시계열·필드·정량 데이터를 산출.</p>
        <ul class="steps">
          <li><b>입력</b> 도메인 형상 · 발화/누출원 · 동적 환경(기온·풍속·환기)</li>
          <li><b>FDS 계산</b> 온도·유동·화학종(연기 soot / 가스) 시공간장</li>
          <li><b>상태 판정</b> 가연한계 LEL/UEL · 온도 · 가시거리 임계</li>
          <li><b>조건 민감도</b> 파단·풍속·제연·스프링클러·가스종류 다중 실행</li>
          <li><b>산출</b> 시계열·정량지표 → CPT 조건부 분포 · 피해규모 입력</li>
        </ul>
      </div>
      <div>{tbl("../수치/개요.csv") or ''}
        <table class="dt">
          <tr><th>시나리오</th><th>재현 사례</th><th>핵심 산출</th></tr>
          <tr><td>C/L 가스</td><td>교량붕괴 가스관 파단</td><td>가스농도장·가연성 가스운(LEL/UEL)</td></tr>
          <tr><td>D 물류창고</td><td>이천 쿠팡 물류센터(B2~4F)</td><td>층별 온도·연기·확산타이밍</td></tr>
          <tr><td>E 터널</td><td>제2경인 방음터널(PMMA)</td><td>천장온도·연기·가시거리</td></tr>
        </table>
        <p class="note">신뢰성: 격자해상도 D*/δx≈5 · 터널 임계풍속 상관식(≈1.7 m/s) 정성 일치 · NIST FDS6 검증코드.</p>
      </div></div>''')

# 3. 가스 종류 비교
slide("gas", "C/L 가스 · 01", "가스 종류별 확산 비교 — 메탄·프로판·수소",
      f'''<div class="two t60">
        <div>{fig("gas_type_sections.png", "누출점 연직 단면 농도 (동일 누출률, 밀도차 거동)")}</div>
        <div>{tbl("가스종류.csv")}
        <p class="note">동일 누출률에서도 물성(밀도·인화한계)에 따라 축적 위치·가연성 구름 규모가 상이 → 가스 종류별 CPT 조건 분기.</p></div>
      </div>''',
      "메탄=부력 상승·상판하부 축적 / 프로판(LPG,중량)=바닥 정체·수평확산(저지대 위험) / 수소=인화 4–75%·급상승·광범위 가연영역(484셀).")

# 4. 가스 가연성 규모 시계열
slide("gas", "C/L 가스 · 02", "가스 종류별 가연성 구름 규모 시계열",
      f'''<div class="one">{fig("gas_type_flam.png")}</div>''',
      "인화한계(LEL~UEL) 내 체적이 곧 폭발 가능 규모. 수소는 넓은 인화범위로 가연영역이 압도적, 프로판은 좁은 범위·바닥 집중.")

# 5. 가스 매트릭스
slide("gas", "C/L 가스 · 03", "조건 민감도 — 파단 4단계 × 바람 4단계 (16)",
      f'''<div class="two t60">
        <div>{fig("matrix_gas_4x4.png")}</div>
        <div>{tbl("가스매트릭스.csv")}
        <p class="note">셀수 = 가연성 가스운 규모(단면). 파단 심각도↑ → 급증, 바람↑ → 플룸 하류 편향·희석.</p>
        <div class="heat">{fig("matrix_gas_heatmap.png")}</div></div>
      </div>''',
      "최악 = 심각파단(3.5)+무풍(138셀). 바람은 가연영역을 희석·축소 → CPT 조건부 분포의 근거 데이터.")

# 6. 가스 VCE 방안
slide("gas", "C/L 가스 · 04", "[방안] 점화·폭발 전이 및 피해규모 산정",
      f'''<div class="two t55">
        <div>{fig("vce_overpressure.png", "예시: 가연성 가스운 → TNT 등가 과압-거리 (Kinney-Graham)")}</div>
        <div><ul class="steps">
          <li><b>① 점화 전이확률</b> P(폭발 | 가스축적, 점화원, 공간) — FDS 가연성 가스운 체적·위치·지속시간 입력</li>
          <li><b>② 폭발 규모</b> 가연성 질량 × 연소에너지 → TNT 등가 · TNO Multi-Energy · BST</li>
          <li><b>③ 피해규모[D]</b> 과압 임계(유리 1 / 부분 7 / 심각 20 / 인명 35 kPa) × 거리 × 체류인구</li>
        </ul>
        <p class="note">흐름: 가연성 가스운[S] → (점화원·공간)CPT → 폭발규모(VCE) → 과압·열 등고선 → 피해[D]</p></div>
      </div>''')

# 7. D 파라메트릭 단면
slide("d", "D 물류창고 · 01", "파라메트릭 — 초기진화 × 가연성단열재 × 적재밀도 (5조건)",
      f'''<div class="two t62">
        <div>{fig("param_coupang_matrix.png", "연직 단면 연기 확산 (B2→4F 6층, t=360 s)")}</div>
        <div>{tbl("D_물류창고.csv")}
        <p class="note">평균 연기농도 기준 인자별 저감: 초기진화성공 62% · 단열재제거 43% · 저밀도 23% · 복합최선 90%.</p></div>
      </div>''',
      "가연성 단열재=층간 2차 확산 경로, 고밀도 적재=화재하중. 각 인자가 연기·화세에 미치는 효과를 정량 → 초기진화 CPT·피해규모 근거.")

# 8. D 요약 지표
slide("d", "D 물류창고 · 02", "조건별 요약 지표 — 평균 연기농도·평균온도",
      f'''<div class="one">{fig("param_coupang_bars.png")}</div>''',
      "단면 평균 농도·온도는 360 s 완전연소 시점에도 인자 효과를 뚜렷이 구분(면적 포화도는 대부분 85%로 포화되어 사용하지 않음).")

# 9. E 제연 2D 단면
slide("e", "E 터널 · 01", "연기 단면(2D) — 제연(실패/작동) × 풍속 3단계",
      f'''<div class="two t62">
        <div>{fig("param_tunnel_exhaust.png", "파선=대피높이 2.5 m, 적색=화원(트럭)")}</div>
        <div>{tbl("E_터널.csv")}
        <p class="note">제연 실패=전 단면 연기충전(대피높이 아래까지) / 제연 작동=크라운 배연구로 상부 배출→점유구역 청정.</p></div>
      </div>''',
      "제연 작동 시 점유구역(대피높이 z≤2.5 m) 연기 포화 47%→0.1%(무풍), 최고온도 1460→1044 ℃.")

# 10. E 연기축적 정량
slide("e", "E 터널 · 02", "연기 축적 정량지표 — 점유구역 포화도·가시거리",
      f'''<div class="one">{fig("tunnel_metrics.png")}</div>''',
      "정량지표 = ①면적대비 포화도(대피높이 단면 중 연기 임계 초과 면적%) ②점유구역 평균 soot ③가시거리 ④최고온도. 가시거리는 화원부 연기로 전 구간 임계(10 m) 이하 → 대피 제약.")

# 11. 수치 종합
slide("data", "DATA", "산출 수치 종합",
      f'''<div class="two">
        <div><h3 class="tt tt-d">D 물류창고 — 조건별 연기·온도</h3>{tbl("D_물류창고.csv","sm")}
        <h3 class="tt tt-gas">가스 종류별 확산·가연성</h3>{tbl("가스종류.csv","sm")}</div>
        <div><h3 class="tt tt-e">E 터널 — 제연×풍속 연기축적</h3>{tbl("E_터널.csv","sm")}
        <h3 class="tt tt-gas">가스 파단×바람 매트릭스(가연셀)</h3>{tbl("가스매트릭스.csv","sm")}</div>
      </div>''')

# 12. 연결·종합
slide("intro", "LINKAGE · SUMMARY", "산출 데이터 → 상태판정·CPT·피해 · 종합",
      f'''<div class="two">
        <div><table class="dt">
          <tr><th>단계</th><th>C/L 가스</th><th>D 물류창고</th><th>E 터널</th></tr>
          <tr><td>FDS 산출</td><td>가스농도장</td><td>온도(층)·연기</td><td>천장온도·soot·가시</td></tr>
          <tr><td>상태[S]</td><td>LEL/UEL 가스운</td><td>부분/전면연소</td><td>연기축적·가시(10m)</td></tr>
          <tr><td>CPT</td><td>P(폭발|축적,점화)</td><td>P(전면연소|진화실패)</td><td>P(대피실패|연기)</td></tr>
          <tr><td>피해[D]</td><td>과압·열×인구</td><td>재고·내장재 손실</td><td>인적피해·시설</td></tr>
        </table></div>
        <div><ul class="steps">
          <li>동일 조건에서도 공간정보·동적 기상에 따라 상태가 달라짐 → 조건 민감도 데이터로 CPT 조건부 분포 구성.</li>
          <li>산출 시계열/정량지표는 베이지안 위험망(CPT) 근거 + 대체모델(FDS-보정 존모델/CD-PINN) 학습데이터로 활용.</li>
          <li>확보: 가스 16+3종 · 물류창고 5조건 · 터널 6조건 + 연기축적 정량.</li>
          <li>향후: 실제 GIS·당일 기상 반영, 점화·폭발(VCE)·CO 독성 확장.</li>
        </ul></div>
      </div>''')

# ---------- 스타일 + 스크립트 ----------
N = len(SLIDES)
CSS = '''
:root{
  --ground:#eef1f5; --panel:#ffffff; --panel2:#f7f9fc; --ink:#1a2130; --muted:#5c6779;
  --line:#d7dce4; --navy:#1f3860; --gas:#1f8a9e; --d:#dd7b1a; --e:#c0392b; --data:#4a5a86;
  --shadow:0 6px 22px rgba(20,30,55,.10);
}
:root:not([data-theme="light"]){ }
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --ground:#0d1017; --panel:#161c27; --panel2:#1c2431; --ink:#e7ecf5; --muted:#97a2b5;
  --line:#2a3345; --navy:#7ea6df; --gas:#4fc7db; --d:#f0a94a; --e:#f0776a; --data:#93a6d6;
  --shadow:0 6px 22px rgba(0,0,0,.4);
}}
:root[data-theme="dark"]{
  --ground:#0d1017; --panel:#161c27; --panel2:#1c2431; --ink:#e7ecf5; --muted:#97a2b5;
  --line:#2a3345; --navy:#7ea6df; --gas:#4fc7db; --d:#f0a94a; --e:#f0776a; --data:#93a6d6;
  --shadow:0 6px 22px rgba(0,0,0,.4);
}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--ground);color:var(--ink);
  font-family:"Noto Sans KR",system-ui,sans-serif;font-size:15px;line-height:1.5;
  -webkit-font-smoothing:antialiased;display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100vh}
.mono,.dt td,.dt th,.chip,.cover-kick{font-family:"IBM Plex Mono","Noto Sans KR",monospace}
.stage{width:min(96vw,1180px);aspect-ratio:16/9;position:relative}
.slide{position:absolute;inset:0;background:var(--panel);border:1px solid var(--line);
  border-radius:14px;box-shadow:var(--shadow);padding:30px 38px;overflow:hidden;
  display:none;flex-direction:column}
.slide.active{display:flex}
.shead{display:flex;flex-direction:column;gap:8px;border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:16px}
.shead h2{margin:0;font-size:23px;font-weight:800;letter-spacing:-.01em;text-wrap:balance;line-height:1.2}
.chip{align-self:flex-start;font-size:11px;font-weight:600;letter-spacing:.12em;text-transform:uppercase;
  padding:3px 10px;border-radius:20px;color:#fff}
.chip-gas{background:var(--gas)} .chip-d{background:var(--d)} .chip-e{background:var(--e)}
.chip-intro{background:var(--navy)} .chip-data{background:var(--data)}
.slide[data-scn="gas"] .shead{border-color:color-mix(in srgb,var(--gas) 40%,var(--line))}
.slide[data-scn="d"] .shead{border-color:color-mix(in srgb,var(--d) 40%,var(--line))}
.slide[data-scn="e"] .shead{border-color:color-mix(in srgb,var(--e) 40%,var(--line))}
.sbody{flex:1;min-height:0;display:flex;flex-direction:column}
.two{display:grid;grid-template-columns:1fr 1fr;gap:22px;flex:1;min-height:0}
.two.t60{grid-template-columns:1.5fr 1fr} .two.t62{grid-template-columns:1.6fr 1fr} .two.t55{grid-template-columns:1.2fr 1fr}
.two>div{min-width:0;display:flex;flex-direction:column;gap:10px}
.one{flex:1;min-height:0;display:flex;align-items:center;justify-content:center}
.fig{margin:0;display:flex;flex-direction:column;gap:6px;min-height:0;align-items:center;justify-content:center}
.fig img,.one img{max-width:100%;max-height:100%;object-fit:contain;border-radius:6px}
.one .fig{width:100%;height:100%}
figcaption{font-size:11.5px;color:var(--muted);text-align:center}
.heat{max-height:150px;display:flex;justify-content:center}
.lead{font-size:14.5px;margin:0 0 12px}
.steps{list-style:none;padding:0;margin:0;display:flex;flex-direction:column;gap:9px}
.steps li{position:relative;padding-left:16px;font-size:13.5px}
.steps li::before{content:"";position:absolute;left:0;top:8px;width:6px;height:6px;border-radius:50%;background:var(--navy)}
.steps b{color:var(--navy);font-weight:700}
.dt{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
.dt th{background:var(--navy);color:#fff;font-weight:600;text-align:left;padding:6px 8px;font-size:11px}
.dt td{padding:5px 8px;border-bottom:1px solid var(--line)}
.dt tr:nth-child(even) td{background:var(--panel2)}
.dt td:first-child{font-weight:600}
.dt.sm{font-size:11px} .dt.sm th,.dt.sm td{padding:3.5px 6px}
.tt{font-size:13px;font-weight:700;margin:6px 0 6px;padding-left:9px;border-left:3px solid var(--navy)}
.tt-gas{border-color:var(--gas)} .tt-d{border-color:var(--d)} .tt-e{border-color:var(--e)}
.note{font-size:12px;color:var(--muted);margin:12px 0 0;padding-top:10px;border-top:1px dashed var(--line);line-height:1.45}
/* 표지 */
.cover{background:linear-gradient(140deg,#16294a,#0e1524);align-items:flex-start;justify-content:center}
.cover-wrap{color:#eaf0fb;max-width:820px}
.cover-kick{font-size:12px;letter-spacing:.16em;text-transform:uppercase;color:#8fb2e6;margin-bottom:18px}
.cover h1{font-size:44px;font-weight:900;line-height:1.12;margin:0 0 18px;letter-spacing:-.02em;text-wrap:balance}
.cover-sub{font-size:15px;color:#c2cfe6;margin:0 0 26px;max-width:70ch}
.cover-scns{display:flex;flex-direction:column;gap:12px}
.cscn{display:flex;align-items:baseline;gap:11px;font-size:16px;font-weight:700}
.cscn em{font-style:normal;font-weight:400;font-size:13px;color:#a9b8d4;font-family:"IBM Plex Mono",monospace}
.dot{width:11px;height:11px;border-radius:50%;flex:none;transform:translateY(1px)}
.d-gas{background:#4fc7db} .d-d{background:#f0a94a} .d-e{background:#f0776a}
/* 네비 */
.nav{display:flex;align-items:center;gap:14px;margin-top:16px;width:min(96vw,1180px);justify-content:space-between}
.dots{display:flex;gap:7px;flex-wrap:wrap}
.dots button{width:9px;height:9px;border-radius:50%;border:none;background:var(--line);cursor:pointer;padding:0}
.dots button.on{background:var(--navy);transform:scale(1.25)}
.nbtns{display:flex;gap:8px;align-items:center}
.nbtns button{font-family:inherit;font-size:13px;border:1px solid var(--line);background:var(--panel);color:var(--ink);
  border-radius:8px;padding:6px 14px;cursor:pointer;font-weight:600}
.nbtns button:hover{border-color:var(--navy);color:var(--navy)}
.nbtns button:focus-visible{outline:2px solid var(--navy);outline-offset:2px}
.count{font-family:"IBM Plex Mono",monospace;font-size:13px;color:var(--muted);min-width:52px;text-align:center}
@media (max-width:720px){
  .stage{aspect-ratio:auto;height:auto;min-height:70vh}
  .slide{position:relative;display:none}.slide.active{display:flex}
  .two{grid-template-columns:1fr!important}
  .cover h1{font-size:30px}
}
'''

SCRIPT = '''
const slides=[...document.querySelectorAll('.slide')];
const dots=document.querySelector('.dots');
const count=document.querySelector('.count');
let i=0;
slides.forEach((_,n)=>{const b=document.createElement('button');b.onclick=()=>go(n);dots.appendChild(b);});
function go(n){i=Math.max(0,Math.min(slides.length-1,n));
  slides.forEach((s,k)=>s.classList.toggle('active',k===i));
  [...dots.children].forEach((d,k)=>d.classList.toggle('on',k===i));
  count.textContent=(i+1)+' / '+slides.length;}
document.addEventListener('keydown',e=>{
  if(e.key==='ArrowRight'||e.key===' '||e.key==='PageDown'){go(i+1);e.preventDefault();}
  if(e.key==='ArrowLeft'||e.key==='PageUp'){go(i-1);e.preventDefault();}
  if(e.key==='Home')go(0); if(e.key==='End')go(slides.length-1);});
document.querySelector('.prev').onclick=()=>go(i-1);
document.querySelector('.next').onclick=()=>go(i+1);
go(0);
'''

DECK = f'''<title>재난 시뮬레이터 데이터 산출</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;600;700;800;900&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<style>{CSS}</style>
<div class="stage">
{"".join(SLIDES)}
</div>
<nav class="nav">
  <div class="dots"></div>
  <div class="nbtns">
    <button class="prev">← 이전</button>
    <span class="count"></span>
    <button class="next">다음 →</button>
  </div>
</nav>
<script>{SCRIPT}</script>
'''

OUT.write_text(DECK, encoding="utf-8")
print("saved:", OUT, f"({len(DECK)/1024:.0f} KB, {N} slides)")
