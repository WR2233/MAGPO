"""RWARE の再生ビューアを、状態つきダンプ(probs_*.npz)から作る。タスク・学習量・seed・環境番号を、ページ上で切り替えられる。
出力: <out-dir>/index.html(ビューア本体)と、<out-dir>/data/<キー>.js(データセットごと。選んだときだけ読み込む)。index.html をブラウザで開く。
4 手法(MAGPO の student・guider、Sable、MAPPO)を、同じ初期状態(--eval-seed 0 は全手法で共通)から並べて再生する。
各 agent の位置・向き・荷・行動・行動確率、棚の位置と要求、ゴール、累積報酬、終了(衝突 / 時間切れ)を表示する。
ライブ実行ではなく、保存済みの軌道の再生(方策が実際に動かした 1 回の rollout)。

座標: x が行(下向きに増える)、y が列。向き 0=上(x が減る) 1=右(y が増える) 2=下 3=左。ゴールは、報酬が出たステップで荷を持った agent が入ったマスから推定する。
各環境のエピソードは 1 回だけ(終了後は環境がリセットされずに進むので、最初の done までを表示する)。

使い方:
  .venv/bin/python analysis/build_rware_replay.py [--out-dir figures/07_rware_task/replay] [--envs 12]
  ダンプが増えたら、同じコマンドをもう一度実行する(CATALOG に載っているダンプのうち、存在するものを全部入れる)。
"""
import argparse, base64, json, os
import numpy as np

METHODS = [("magpo_student", "MAGPO(student)"), ("magpo_guider", "MAGPO(guider)"), ("sable", "Sable"), ("mappo", "MAPPO")]

def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

def load(path, n_env):
    z = np.load(path, allow_pickle=True)
    T, E, A = z["action"].shape
    n = min(n_env, E)
    d = {}
    for k_out, k_in in (("x", "tr_agent_x"), ("y", "tr_agent_y"), ("dir", "tr_agent_dir"), ("carry", "tr_agent_carry")):
        d[k_out] = z[k_in][:, :n].astype(np.uint8)
    d["act"] = z["action"][:, :n].astype(np.uint8)
    d["probs"] = np.clip(np.round(z["probs"][:, :n] * 255), 0, 255).astype(np.uint8)          # (T, n, A, 5) を 0..255 に量子化
    d["rew"] = np.round(z["reward"][:, :n]).astype(np.uint8)                                   # そのステップで出た報酬(0/1 が大半)
    done = z["tr_done"][:, :n]
    d["first"] = np.array([np.where(done[:, e])[0][0] if done[:, e].any() else T - 1 for e in range(n)], dtype=np.int32)
    d["coll"] = np.array([bool(done[:, e].any() and (z["tr_step_count"][d["first"][e], e] + 1) < 500) for e in range(n)], dtype=np.uint8)
    # 棚: 変化点だけ記録(t, id, x, y, req)。t = 0 は初期状態
    sx, sy, sr = z["tr_shelf_x"][:, :n].astype(np.uint8), z["tr_shelf_y"][:, :n].astype(np.uint8), z["tr_shelf_req"][:, :n].astype(np.uint8)
    S = sx.shape[-1]; ch = []
    for e in range(n):
        rec = [(0, s, sx[0, e, s], sy[0, e, s], sr[0, e, s]) for s in range(S)]
        for t in range(1, T):
            m = np.where((sx[t, e] != sx[t - 1, e]) | (sy[t, e] != sy[t - 1, e]) | (sr[t, e] != sr[t - 1, e]))[0]
            rec += [(t, int(s), sx[t, e, s], sy[t, e, s], sr[t, e, s]) for s in m]
        arr = np.array(rec, dtype=np.int32)
        ch.append(arr)
    d["shelf_changes"] = ch
    d["T"], d["n"], d["A"], d["S"] = T, n, A, S
    d["step"] = int(z["step"])
    # ゴールの推定用: 報酬が出たステップで、荷を持って新しいマスに入った agent の移動先
    cnt = {}
    nrew = 0
    x, y, carry, r = z["tr_agent_x"].astype(int), z["tr_agent_y"].astype(int), z["tr_agent_carry"].astype(int), z["reward"]
    for e in range(E):
        first = np.where(z["tr_done"][:, e])[0][0] if z["tr_done"][:, e].any() else T - 1
        for t in range(min(first, T - 2) + 1):
            if r[t, e] > 0:
                nrew += 1
                for g in range(A):
                    if carry[t, e, g] == 1 and (x[t + 1, e, g] != x[t, e, g] or y[t + 1, e, g] != y[t, e, g]):
                        k = (int(x[t + 1, e, g]), int(y[t + 1, e, g])); cnt[k] = cnt.get(k, 0) + 1
    d["goal_cnt"], d["n_rew"] = cnt, nrew
    d["extent"] = (int(max(z["tr_agent_x"].max(), z["tr_shelf_x"].max())) + 1, int(max(z["tr_agent_y"].max(), z["tr_shelf_y"].max())) + 1)
    return d

# (表示名, キー, タスク, ダンプのフォルダ(先に見つかった方を使う))。3×3 のみ。
CATALOG = [
    ("tiny-2ag 3×3(1 倍)", "tiny-2ag", "tiny-2ag", ["results/policy_trace"]),
    ("tiny-4ag 3×3(1 倍)", "tiny-4ag", "tiny-4ag", ["results/policy_trace", "results/policy_trace_mv"]),
    ("small-4ag 3×3(1 倍)", "small-4ag", "small-4ag", ["results/policy_trace_mv"]),
    ("small-4ag-q2 3×3(1 倍)", "small-4ag-q2", "small-4ag-q2", ["results/policy_trace_mv"]),
    ("small-4ag-q4 3×3(1 倍)", "small-4ag-q4", "small-4ag-q4", ["results/policy_trace_mv"]),
    ("large-4ag-q16 3×3(1 倍)", "large-4ag-q16", "large-4ag-q16", ["results/policy_trace_mv"]),
    ("medium-8ag-q4 3×3(1 倍)", "medium-8ag-q4", "medium-8ag-q4", ["results/policy_trace"]),
    ("medium-8ag-q4 3×3(2 倍)", "medium-8ag-q4_x2", "medium-8ag-q4", ["results/policy_trace_mv_x2"]),
    ("large-4ag 3×3(2 倍)", "large-4ag_x2", "large-4ag", ["results/policy_trace"]),
]

def build_dataset(d_list, task, seed, n_env, title):
    path = lambda m: next((os.path.join(d, f"probs_rware_{task}_{m}_s{seed}_best.npz") for d in d_list if os.path.exists(os.path.join(d, f"probs_rware_{task}_{m}_s{seed}_best.npz"))), None)
    if any(path(m) is None for m, _ in METHODS): return None
    data = {}; goal_cnt = {}; nrew = 0
    for m, _ in METHODS:
        data[m] = load(path(m), n_env)
        for k, v in data[m]["goal_cnt"].items(): goal_cnt[k] = goal_cnt.get(k, 0) + v
        nrew += data[m]["n_rew"]
    goals = sorted(k for k, v in goal_cnt.items() if v >= 0.15 * nrew)
    ref = data["sable"]; rows, cols = ref["extent"]
    meta = dict(task=task, seed=seed, rows=rows, cols=cols, T=ref["T"], n=ref["n"], A=ref["A"], S=ref["S"], goals=goals, title=title, methods=[])
    blobs = {}
    for m, name in METHODS:
        d = data[m]; ch = d["shelf_changes"]; offs = np.cumsum([0] + [len(c) for c in ch]); allch = np.concatenate(ch, axis=0)
        packed = np.zeros((len(allch), 6), np.uint8)
        packed[:, 0] = allch[:, 0] & 255; packed[:, 1] = allch[:, 0] >> 8; packed[:, 2] = allch[:, 1]; packed[:, 3] = allch[:, 2]; packed[:, 4] = allch[:, 3]; packed[:, 5] = allch[:, 4]
        meta["methods"].append(dict(key=m, name=name, step=d["step"], first=d["first"].tolist(), coll=d["coll"].tolist(), offs=offs.tolist()))
        blobs[m] = {k: b64(d[k]) for k in ("x", "y", "dir", "carry", "act", "probs", "rew")}; blobs[m]["shelf"] = b64(packed)
    return meta, blobs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="figures/07_rware_task/replay"); ap.add_argument("--envs", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "data"), exist_ok=True)
    manifest = []
    for label, key, task, dirs in CATALOG:
        seeds = []
        for seed in (1, 2, 3):
            r = build_dataset(dirs, task, seed, a.envs, f"{label}、seed {seed}、最良点の方策")
            if r is None: continue
            meta, blobs = r; k = f"{key}_s{seed}"
            open(os.path.join(a.out_dir, "data", k + ".js"), "w").write("window.RWARE_DATA=window.RWARE_DATA||{};window.RWARE_DATA[" + json.dumps(k) + "]=" + json.dumps(dict(meta=meta, blobs=blobs), ensure_ascii=False) + ";")
            seeds.append(seed); print(f"  {k}: {os.path.getsize(os.path.join(a.out_dir, 'data', k + '.js'))/1e6:.1f} MB  grid {meta['rows']}×{meta['cols']}  agents {meta['A']}  goals {meta['goals']}")
        if seeds: manifest.append(dict(label=label, key=key, seeds=seeds))
    open(os.path.join(a.out_dir, "index.html"), "w").write(TEMPLATE.replace("__MANIFEST__", json.dumps(manifest, ensure_ascii=False)))
    print(f"saved {a.out_dir}/index.html  データセット {sum(len(m['seeds']) for m in manifest)} 個")

TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><title>RWARE 再生ビューア</title>
<style>
body{font-family:-apple-system,'Hiragino Sans',sans-serif;margin:12px;background:#fafafa;color:#222}
h1{font-size:16px;margin:0 0 6px}
#ctl,#ctl2{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:6px;padding:8px;background:#fff;border:1px solid #ddd;border-radius:6px}
#ctl label,#ctl2 label{font-size:13px} #ctl button{padding:4px 12px;font-size:14px;cursor:pointer} #slider{width:360px}
#grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.panel{background:#fff;border:1px solid #ddd;border-radius:6px;padding:6px}
.panel h2{font-size:14px;margin:0 0 2px}
.stat{font-size:12px;margin-bottom:4px;min-height:32px}
canvas{display:block;margin:0 auto 4px auto;background:#fff;border:1px solid #ccc}
.bars{font-size:11px}
.row{display:flex;align-items:center;gap:4px;height:14px}
.row .lab{width:26px;text-align:right}
.row .bar{display:flex;width:150px;height:10px;border:1px solid #bbb}
.row .bar span{display:block;height:100%}
.row .act{width:90px;color:#555}
#legend{font-size:12px;margin-top:8px;color:#444}
#info{font-size:12px;color:#555;margin-bottom:6px}
.sw{display:inline-block;width:12px;height:12px;vertical-align:middle;margin:0 3px 0 10px;border:1px solid #888}
.end{color:#b00020;font-weight:bold}.ok{color:#2a7}
</style></head><body>
<h1 id="ttl">RWARE 再生ビューア</h1>
<div id="ctl2">
 <label>タスク・学習量 <select id="task"></select></label>
 <label>seed <select id="seed"></select></label>
 <label>環境 <select id="env"></select></label>
 <span id="loading" style="color:#c60"></span>
</div>
<div id="info"></div>
<div id="ctl">
 <button id="play">▶ 再生</button><button id="prev">◀ 1 コマ</button><button id="next">1 コマ ▶</button>
 <input type="range" id="slider" min="0" value="0"><span id="tlab">t = 0</span>
 <label>速さ <select id="speed"><option value="2">2 コマ/秒</option><option value="5">5</option><option value="10" selected>10</option><option value="20">20</option><option value="40">40</option></select></label>
 <label><input type="checkbox" id="showp" checked> 行動確率の棒</label>
</div>
<div id="grid"></div>
<div id="legend">
 <span class="sw" style="background:#ffd9a8"></span>要求された棚 <span class="sw" style="background:#d0d0d0"></span>要求されていない棚 <span class="sw" style="background:#bdeabd"></span>ゴール
 <span class="sw" style="background:rgba(255,170,60,0.55);border:2px solid #d96b00"></span>荷を持っている agent(マス全体を枠で囲む。オレンジ = 要求された棚、灰色 = 要求されていない棚)/ 黒い三角 = 向き。<br>そのコマで取る行動の結果(agent を囲む輪): <span class="sw" style="border:3px solid #1a9e3a;border-radius:50%"></span>荷を取った <span class="sw" style="border:3px solid #1f6fe0;border-radius:50%"></span>荷を下ろした <span class="sw" style="border:3px solid #d00;border-radius:50%"></span>無効な toggle(荷が変わらない。× 付き) <span class="sw" style="border:3px dashed #777;border-radius:50%"></span>NOOP。<br>行動確率の色:
 <span class="sw" style="background:#cccccc"></span>NOOP <span class="sw" style="background:#2a9d8f"></span>前進 <span class="sw" style="background:#e9c46a"></span>左 <span class="sw" style="background:#f4a261"></span>右 <span class="sw" style="background:#9b5de5"></span>荷の上げ下ろし(取る/下ろす)。
 <br>注: 保存済みの軌道の再生(各手法が同じ初期状態から実際に動かした 1 回の rollout)。報酬は、要求された棚を持った agent がゴールのマスに入ると出る。環境は終了(衝突/時間切れ)後に停止して表示。
</div>
<script>
const MANIFEST=__MANIFEST__;
const ACT=['NOOP','前進','左','右','荷'],ACOL=['#cccccc','#2a9d8f','#e9c46a','#f4a261','#9b5de5'];
const PAL=['#e6194b','#3cb44b','#4363d8','#f58231','#911eb4','#46f0f0','#f032e6','#bcf60c','#008080','#9a6324','#800000','#808000'];
function dec(s){const b=atob(s);const u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u;}
let META=null,D={},T=0,N=0,A=0,S=0,R=0,C=0,CELL=20,goals=new Set(),P={},t=0,timer=null;
const taskSel=document.getElementById('task'),seedSel=document.getElementById('seed'),envSel=document.getElementById('env'),slider=document.getElementById('slider'),grid=document.getElementById('grid');
MANIFEST.forEach((m,i)=>{const o=document.createElement('option');o.value=i;o.textContent=m.label;taskSel.appendChild(o);});
function fillSeeds(){seedSel.innerHTML='';MANIFEST[+taskSel.value].seeds.forEach(s=>{const o=document.createElement('option');o.value=s;o.textContent='seed '+s;seedSel.appendChild(o);});}
function loadDataset(){
  stop();const m=MANIFEST[+taskSel.value];const key=m.key+'_s'+seedSel.value;
  const go=()=>start(window.RWARE_DATA[key]);
  if(window.RWARE_DATA&&window.RWARE_DATA[key]){go();return;}
  document.getElementById('loading').textContent='読み込み中…';
  const sc=document.createElement('script');sc.src='data/'+key+'.js';sc.onload=()=>{document.getElementById('loading').textContent='';go();};
  sc.onerror=()=>{document.getElementById('loading').textContent='データが読み込めない: data/'+key+'.js';};document.head.appendChild(sc);
}
function start(data){
  META=data.meta;const BL=data.blobs;D={};for(const m of META.methods){const o={};for(const k in BL[m.key])o[k]=dec(BL[m.key][k]);D[m.key]=o;}
  T=META.T;N=META.n;A=META.A;S=META.S;R=META.rows;C=META.cols;goals=new Set(META.goals.map(g=>g[0]+','+g[1]));
  CELL=Math.max(12,Math.min(34,Math.floor(620/R),Math.floor(470/C)));
  document.getElementById('ttl').textContent=META.title;
  // 環境設定の表示: 地図の大きさ、agent 数、棚の数、要求された棚の数(初期)、ゴール、各手法の最良点
  const m0=META.methods[0];const [sx0,sy0,sr0]=shelfState(m0,0,0);let q=0;for(let s=0;s<S;s++)q+=sr0[s];
  document.getElementById('info').textContent=`地図 ${R}×${C} マス / agent ${A} / 棚 ${S} / 同時に要求される棚 ${q} / ゴール ${META.goals.map(g=>'('+g+')').join(' ')} / 最良点の step: `+META.methods.map(m=>m.name+' '+m.step.toLocaleString()).join('、');
  envSel.innerHTML='';for(let e=0;e<N;e++){const o=document.createElement('option');o.value=e;o.textContent='環境 '+e;envSel.appendChild(o);}
  slider.max=T-1;grid.innerHTML='';P={};
  for(const m of META.methods){const div=document.createElement('div');div.className='panel';
    div.innerHTML=`<h2>${m.name}</h2><div class="stat" id="st_${m.key}"></div><canvas id="cv_${m.key}" width="${C*CELL}" height="${R*CELL}"></canvas><div class="bars" id="br_${m.key}"></div>`;
    grid.appendChild(div);P[m.key]={cv:div.querySelector('canvas'),st:div.querySelector('.stat'),br:div.querySelector('.bars')};}
  t=0;render();
}
function shelfState(m,e,tt){const d=D[m.key].shelf;const a=m.offs[e],b=m.offs[e+1];const sx=new Int16Array(S).fill(-1),sy=new Int16Array(S).fill(-1),sr=new Uint8Array(S);
  for(let i=a;i<b;i++){const t2=d[i*6]|(d[i*6+1]<<8);if(t2>tt)break;const id=d[i*6+2];sx[id]=d[i*6+3];sy[id]=d[i*6+4];sr[id]=d[i*6+5];}return [sx,sy,sr];}
function idx(tt,e,g){return (tt*N+e)*A+g;}
function effOf(c0,c1){return c0===c1?0:(c1===1?1:2);}   // 0=無効、1=取る、2=下ろす
function effText(d,tt,e,g){const ai=idx(tt,e,g);const act=d.act[ai];if(act===4){const eff=effOf(d.carry[ai],d.carry[idx(Math.min(tt+1,T-1),e,g)]);return eff===1?'荷:取る':(eff===2?'荷:下ろす':'荷:無効');}return ACT[act]+(d.carry[ai]?' (荷持ち)':'');}
function draw(m,e,tq){
  const d=D[m.key];const first=m.first[e];const tend=Math.min(first+1,T-1);const tt=Math.min(tq,tend);const over=tq>first;
  const cv=P[m.key].cv,ctx=cv.getContext('2d');ctx.clearRect(0,0,cv.width,cv.height);
  for(let r=0;r<R;r++)for(let c=0;c<C;c++){ctx.fillStyle=goals.has(r+','+c)?'#bdeabd':'#fff';ctx.fillRect(c*CELL,r*CELL,CELL,CELL);ctx.strokeStyle='#eee';ctx.strokeRect(c*CELL,r*CELL,CELL,CELL);}
  const [sx,sy,sr]=shelfState(m,e,tt);
  for(let s=0;s<S;s++){if(sx[s]<0)continue;ctx.fillStyle=sr[s]?'#ffd9a8':'#d0d0d0';ctx.fillRect(sy[s]*CELL+2,sx[s]*CELL+2,CELL-4,CELL-4);if(sr[s]){ctx.strokeStyle='#e67e00';ctx.lineWidth=1.5;ctx.strokeRect(sy[s]*CELL+2,sx[s]*CELL+2,CELL-4,CELL-4);ctx.lineWidth=1;}}
  for(let g=0;g<A;g++){const i=idx(tt,e,g);const x=d.x[i],y=d.y[i],dir=d.dir[i],car=d.carry[i];const cx=y*CELL+CELL/2,cy=x*CELL+CELL/2,rad=CELL*(car?0.27:0.32);
    if(car){let req=0;for(let k=0;k<S;k++){if(sx[k]===x&&sy[k]===y&&sr[k]){req=1;break;}}   // 持っている棚が要求されたものか
      ctx.fillStyle=req?'rgba(255,170,60,0.55)':'rgba(120,120,120,0.45)';ctx.fillRect(y*CELL+1,x*CELL+1,CELL-2,CELL-2);
      ctx.strokeStyle=req?'#d96b00':'#555';ctx.lineWidth=Math.max(2,CELL*0.12);ctx.strokeRect(y*CELL+1.5,x*CELL+1.5,CELL-3,CELL-3);ctx.lineWidth=1;}
    ctx.beginPath();ctx.arc(cx,cy,rad,0,6.283);ctx.fillStyle=PAL[g%PAL.length];ctx.fill();ctx.lineWidth=1;ctx.strokeStyle='#333';ctx.stroke();
    const dv=[[-1,0],[0,1],[1,0],[0,-1]][dir];const ddx=dv[1],ddy=dv[0],ppx=-ddy,ppy=ddx;
    ctx.beginPath();ctx.moveTo(cx+ddx*rad*1.45,cy+ddy*rad*1.45);ctx.lineTo(cx+ddx*rad*0.55+ppx*rad*0.6,cy+ddy*rad*0.55+ppy*rad*0.6);ctx.lineTo(cx+ddx*rad*0.55-ppx*rad*0.6,cy+ddy*rad*0.55-ppy*rad*0.6);ctx.closePath();ctx.fillStyle='#111';ctx.fill();
    ctx.fillStyle='#fff';ctx.font=`${Math.max(8,CELL*0.32)}px sans-serif`;ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(g,cx,cy);}
  if(tq<=first){   // このコマで取る行動の結果(carry の変化で判定。行動 t の結果は t+1 の状態)
    for(let g=0;g<A;g++){const ai=idx(tt,e,g);const act=d.act[ai],c0=d.carry[ai],c1=d.carry[idx(Math.min(tt+1,T-1),e,g)];
      const cx=d.y[ai]*CELL+CELL/2,cy=d.x[ai]*CELL+CELL/2,rr=CELL*0.46;const lw=Math.max(2,CELL*0.1);
      if(act===4){const eff=effOf(c0,c1);ctx.lineWidth=lw;ctx.setLineDash([]);
        ctx.strokeStyle=eff===1?'#1a9e3a':(eff===2?'#1f6fe0':'#d00');ctx.beginPath();ctx.arc(cx,cy,rr,0,6.283);ctx.stroke();
        if(eff===0){ctx.beginPath();ctx.moveTo(cx-rr*0.6,cy-rr*0.6);ctx.lineTo(cx+rr*0.6,cy+rr*0.6);ctx.moveTo(cx+rr*0.6,cy-rr*0.6);ctx.lineTo(cx-rr*0.6,cy+rr*0.6);ctx.stroke();}
        ctx.lineWidth=1;}
      else if(act===0){ctx.lineWidth=lw;ctx.strokeStyle='#777';ctx.setLineDash([3,3]);ctx.beginPath();ctx.arc(cx,cy,rr,0,6.283);ctx.stroke();ctx.setLineDash([]);ctx.lineWidth=1;}
    }}
  if(over||(tt===first+1)){ctx.strokeStyle=m.coll[e]?'#d00':'#08c';ctx.lineWidth=4;ctx.strokeRect(1,1,cv.width-2,cv.height-2);ctx.lineWidth=1;}
  let cum=0;for(let k=0;k<tt;k++){cum+=d.rew[k*N+e];}
  const status=(tt>=first+1||tq>first)?(m.coll[e]?`<span class="end">終了(衝突)t=${first+1}</span>`:`<span class="ok">時間切れで終了 t=${first+1}</span>`):'進行中';
  P[m.key].st.innerHTML=`t=${tt}  累積報酬(配送数)= <b>${cum}</b>  ${status}`;
  const br=P[m.key].br;if(!document.getElementById('showp').checked){br.innerHTML='';return;}
  let h='';const ta=Math.min(tt,first);for(let g=0;g<A;g++){const base=((ta*N+e)*A+g)*5;const ch=d.act[idx(ta,e,g)];let bars='';for(let k=0;k<5;k++){bars+=`<span style="width:${d.probs[base+k]/255*100}%;background:${ACOL[k]};${k===ch?'outline:2px solid #000;outline-offset:-1px':''}"></span>`;}
    h+=`<div class="row"><span class="lab" style="color:${PAL[g%PAL.length]}">#${g}</span><div class="bar">${bars}</div><span class="act">${effText(d,ta,e,g)}</span></div>`;}
  br.innerHTML=h;
}
function render(){const e=+envSel.value;slider.value=t;document.getElementById('tlab').textContent='t = '+t;for(const m of META.methods)draw(m,e,t);}
function setT(v){t=Math.max(0,Math.min(T-1,v));render();}
document.getElementById('prev').onclick=()=>setT(t-1);document.getElementById('next').onclick=()=>setT(t+1);
slider.oninput=()=>setT(+slider.value);envSel.onchange=()=>{t=0;render();};document.getElementById('showp').onchange=render;
function stop(){if(timer){clearInterval(timer);timer=null;document.getElementById('play').textContent='▶ 再生';}}
function startPlay(){stop();const fps=+document.getElementById('speed').value;document.getElementById('play').textContent='⏸ 停止';timer=setInterval(()=>{if(t>=T-1){stop();return;}setT(t+1);},1000/fps);}
document.getElementById('play').onclick=()=>{if(timer)stop();else{if(t>=T-1)t=0;startPlay();}};
document.getElementById('speed').onchange=()=>{if(timer)startPlay();};
taskSel.onchange=()=>{fillSeeds();loadDataset();};seedSel.onchange=loadDataset;
fillSeeds();loadDataset();
</script></body></html>
"""

if __name__ == "__main__":
    main()
