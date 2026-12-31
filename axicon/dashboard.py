"""Self-contained operator site served by the worker under /dashboard only."""

import os
import time
from secrets import compare_digest
from fastapi import HTTPException, Depends
from fastapi.security import HTTPBasic
from fastapi.responses import HTMLResponse

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Axicon / Service monitor</title>
<style>
*{box-sizing:border-box}
:root{--ink:#192230;--sub:#586575;--rule:#d9dfe6;--blue:#087871;--bg:#fff}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 Arial,sans-serif;font-variant-numeric:tabular-nums}
main,.nav{width:min(1152px,92%);margin:auto}
header{border-bottom:1px solid var(--rule)}
.nav,.flex,.tools,footer{display:flex;align-items:center;justify-content:space-between;gap:14px}
.nav{min-height:54px}.tools{gap:18px}.brand{font-weight:bold;font-size:17px;letter-spacing:-.6px}
svg{vertical-align:-3px;margin-right:6px}
small,footer,.muted,summary{font-size:13px;color:var(--sub)}
button{background:white;border:1px solid #bfc8d4;border-radius:4px;padding:5px 11px;font:inherit;font-size:13px;color:inherit;cursor:pointer}
button:hover{background:#f2f5fa}
.title{padding:25px 0 20px;flex-wrap:wrap}
h1,h2{margin:0;line-height:1.2}
h1{font-size:32px;letter-spacing:-1.2px;overflow-wrap:anywhere}
h2{font-size:17px;letter-spacing:-.35px}
#context{margin-top:6px;overflow-wrap:anywhere}
#health{font-weight:bold;white-space:nowrap}#health:before{content:"";background:#14835f;width:8px;height:8px;display:inline-block;border-radius:50%;margin-right:8px}
#health.bad:before{background:currentColor}.bad{color:#b33221}
#stats{display:grid;grid-template-columns:repeat(5,1fr);padding:19px 0;border-block:1px solid var(--rule)}
article{border-left:1px solid var(--rule);padding-left:24px}
article:first-child{border:0;padding-left:0}
strong{display:block;font-size:30px;font-weight:500;letter-spacing:-1px;line-height:1.3;margin-top:4px}
.grid{display:grid;grid-template-columns:1.45fr 1fr;column-gap:4%}
section{min-width:0;padding:24px 0 20px;border-bottom:1px solid var(--rule)}
section>.flex{margin-bottom:15px}
#chart{display:block;width:100%;height:216px;cursor:crosshair}
.line{display:grid;grid-template-columns:145px minmax(30px,1fr) 86px;align-items:center;gap:10px;min-height:35px}
.line bdi{text-align:right;font:13px ui-monospace,monospace;overflow-wrap:anywhere}
.track{background:#eef1f5;height:8px}.track div{height:100%;background:#91a7c2}.peak div{background:var(--blue)}
#links .line{grid-template-columns:1fr 1.3fr;border-bottom:1px solid #edf0f3;min-height:33px}
#links .line:last-child{border:0}
#bars{min-height:171px}#bars .line:last-child{margin-bottom:8px}
#dist .line{min-height:30px;grid-template-columns:124px 1fr 58px}
#dist .track{height:13px;background:transparent}#dist .track div{background:#577cb7}
#dist .line:hover,.line:hover{background:#f6f8fb}
details{padding:16px 0;border-bottom:1px solid var(--rule)}summary{cursor:pointer;color:var(--ink)}
footer{padding:16px 0 26px;flex-wrap:wrap}
a{color:#315791;text-decoration:none}a:hover{text-decoration:underline}
@media(max-width:820px){
.grid{display:block}#stats{grid-template-columns:repeat(3,1fr);row-gap:18px}
article{padding-left:12px}article:nth-child(4){border:0;padding:0}strong{font-size:clamp(17px,5.6vw,24px);overflow-wrap:anywhere}h1{font-size:26px}
.tools{gap:9px}.nav{gap:5px}.brand{font-size:16px}.nav small{font-size:12px}
.line{grid-template-columns:130px 1fr 82px;gap:6px}
#bars{min-height:0}#chart{height:180px}#stats small{font-size:12px}
section{padding:19px 0}.title{gap:10px}#dist .line{grid-template-columns:104px 1fr 43px}
}
:root{--ink:#152238;--blue:#006d69;--sub:#596980;--rule:#dce3ec}
body{background:white;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}
header{background:#122433;color:white;border:0}.nav{min-height:52px}.nav small{color:#cbd6e6}.brand:after{content:"Live pod";font-size:13px;font-weight:400;color:#cbd6e6;letter-spacing:0;border-left:1px solid #536379;padding-left:16px;margin-left:16px}
#pause{background:transparent;border-color:#65768b;color:white}#pause:hover{background:#293b52}
.title{padding:23px 0 18px}h1{font-size:27px;letter-spacing:-.75px}
#summary{display:flex;align-items:center;gap:16px;padding:13px 18px;border-left:4px solid var(--accent);background:var(--wash);margin-bottom:16px}
#health{font-size:16px;color:var(--accent)}#health:before{background:currentColor}#reason{flex:1}#go{font-weight:600;background:none;color:var(--accent);border:0}
#workspace{background:white;border:1px solid var(--rule);border-radius:2px;overflow:hidden}
#stats{border-top:0;padding:0;grid-template-columns:repeat(4,1fr)}
#stats button{background:none;text-align:left;border:0;border-radius:0;padding:17px 22px;border-right:1px solid var(--rule);min-width:0}
#stats button:last-child{border:0}#stats button strong.bad{color:#b33221!important}#stats button:hover,.pick:hover{background:#f3f7fd}
#stats button[aria-pressed=true]{box-shadow:inset 0 -3px var(--blue);background:#edf7f6}
#stats button[aria-pressed=true] strong{color:var(--blue)}
strong{font-size:29px;font-weight:600;letter-spacing:-1px;margin:4px 0}#stats small{display:block}
.grid{gap:0;grid-template-columns:1.35fr 1fr}section{padding:21px 23px;border-bottom:0}
.grid>section+section{border-left:1px solid var(--rule)}
#bars .line{grid-template-columns:132px 1fr 82px}.track{height:7px}
#queue{font-size:12px}#chart{height:194px}h2{font-size:16px}
nav{display:flex;gap:20px;border-bottom:1px solid #ccd5e2;margin-top:14px}
nav button{background:none;border:0;border-radius:0;padding:12px 2px;font-weight:600;color:var(--sub);font-size:14px}
nav button[aria-selected=true]{box-shadow:inset 0 -2px var(--blue);color:var(--blue)}
[hidden]{display:none!important}
.panel{margin-top:15px;background:white;border:1px solid var(--rule);border-radius:2px;overflow:hidden}
#filterbar{padding:12px 18px;border-bottom:1px solid var(--rule);flex-wrap:wrap}
input,select{background:white;color:inherit;font:inherit;font-size:13px;padding:7px 9px;border:1px solid #becbdc;border-radius:4px;min-width:0}
#records{display:grid;grid-template-columns:1.65fr 1fr}
#list{max-height:327px;overflow:auto}#trace{background:#fafbfd;border-left:1px solid var(--rule);padding:16px 20px;min-width:0;overflow-wrap:anywhere}
#trace p{font-size:13px;color:var(--sub)}#trace .line{min-height:28px;font-size:13px}
.pick{font:13px ui-monospace,monospace;display:grid;width:100%;grid-template-columns:80px 1fr 78px 78px 94px;gap:8px;padding:11px 17px;text-align:left;border:0;border-radius:0;border-bottom:1px solid #e8edf4}
.pick span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.pick span:last-child{text-align:right}
.pick.active{background:#e8f5f2;box-shadow:inset 3px 0 var(--blue)}.ok{color:#087553}
.head{position:sticky;top:0;background:#f7f9fc;font:600 12px Arial;color:var(--sub)}
#filterbar .tools{gap:7px}#scope{font-size:12px}#help{margin-top:6px}
#trace h2{font-size:15px}#trace .line{grid-template-columns:125px 1fr 77px}
@media(max-width:900px){
#stats{grid-template-columns:1fr 1fr}#stats button{padding:13px;border-bottom:1px solid var(--rule)}
#stats strong{font-size:23px}#stats small{font-size:12px}
#records,.grid{display:block}.grid>section+section,#trace{border-left:none;border-top:1px solid var(--rule)}
section{padding:16px}.title{padding:17px 0}#summary{flex-wrap:wrap;gap:7px;padding:11px}#reason{order:3;flex-basis:100%}
#go{margin-left:auto}#list{max-height:214px}#trace{padding:14px}#filterbar .tools{width:100%}
#filterbar input{width:55%}.pick{grid-template-columns:61px 1fr 53px 72px;padding:10px;font-size:12px;gap:4px}
.pick span:nth-child(3){display:none}.brand:after{display:none}nav{gap:14px}nav button{font-size:13px}
#bars .line,#trace .line{grid-template-columns:118px 1fr 76px}
}
@media(max-width:460px){.nav small{display:none}.tools{gap:8px}.nav .tools{margin-left:auto}}
</style></head><body>
<header><div class="nav"><div class="brand"><svg width="24" height="18" viewBox="0 0 24 18" aria-hidden="true"><path d="M0 17L9 1H13L4 17ZM7 17L16 1H20L11 17ZM14 17L19 8L21 12L18 17Z" fill="#77e0cb"/></svg>Axicon</div>
<div class="tools"><small id="clock">Connecting</small><button id="pause">Pause</button></div></div></header>
<main>
<div class="flex title"><div><h1 id="name">Service monitor</h1><div id="context" class="muted"></div></div><small id="scope"></small></div>
<div id="summary" role="status"><span id="health">Connecting</span><span id="reason"></span><button id="go" hidden></button></div>
<div id="workspace"><div id="stats"></div>
<div class="grid">
<section><div class="flex"><h2 id="metric">Throughput</h2><small id="unit"></small></div>
<canvas id="chart" role="img" aria-label="Metric history"></canvas></section>
<section><div class="flex"><h2>Processing time</h2><small>Mean since startup</small></div>
<div id="bars"></div><small id="queue"></small></section>
</div></div>
<nav aria-label="Investigate"><button id="activity" aria-selected="true">Requests</button><button id="latency">Latency distribution</button><button id="details">Service details</button></nav>
<div id="activityPanel" class="panel">
<div id="filterbar" class="flex"><small id="showing"></small><div class="tools"><input type="search" id="search" placeholder="Find request ID" aria-label="Search"><select id="filter" aria-label="Filter records"></select></div></div>
<div id="records"><div id="list"></div><div id="trace"></div></div></div>
<section class="panel" id="latencyPanel" hidden><div class="flex"><h2 id="hist"></h2><small>Count since startup</small></div><div id="dist"></div></section>
<section class="panel" id="detailsPanel" hidden><h2>Service details</h2><div id="links"></div></section>
<details id="help"><summary>Troubleshooting</summary><div id="tips"></div></details>
<footer><span>One instance · Totals since startup · Refresh every 2 s</span><a href="/metrics">Prometheus metrics</a></footer>
</main>
<script>
const el=id=>document.getElementById(id);
function add(parent,tag,text){const n=document.createElement(tag);n.textContent=text;parent.append(n);return n}
const stamp=t=>new Date(t).toTimeString().slice(0,8);
let prev=null,points=[],paused=false,pending=false,hover=null;
function plot(){
 const a=el('chart'),w=a.clientWidth,h=a.clientHeight,c=a.getContext('2d'),ratio=devicePixelRatio;
 a.width=w*ratio;a.height=h*ratio;c.scale(ratio,ratio);c.font='12px Arial';c.fillStyle='#586575';
 const high=Math.max(1,...points.map(p=>p[key]||0),key==="p95"?latest?.diagnosis.target||0:0),step=10**Math.floor(Math.log10(high/4));
 const max=4*step*Math.ceil(high/(4*step));
 const y=v=>h-29-v/max*(h-44),x=i=>37+i*(w-48)/Math.max(1,points.length-1);
 for(let j=0;j<=4;j++){const v=j*max/4;c.fillStyle='#586575';c.fillText(+v.toFixed(2),0,y(v)+4);c.fillStyle='#e2e7ee';c.fillRect(37,Math.round(y(v)),w-48,1)}
 if(points.length<2){c.fillStyle='#586575';c.textAlign='center';c.fillText('Waiting for samples',w/2+12,h/2);return}
 if(key==='p95'&&latest.diagnosis.target){
 const ty=y(latest.diagnosis.target);c.strokeStyle='#b06618';c.setLineDash([4,4]);c.beginPath();c.moveTo(37,ty);c.lineTo(w-11,ty);c.stroke();c.setLineDash([])}
 c.beginPath();points.forEach((p,i)=>{if(p[key]!=null){if(points[i-1]?.[key]==null)c.moveTo(x(i),y(p[key]));else c.lineTo(x(i),y(p[key]))}});c.strokeStyle='#087871';c.lineWidth=2;c.stroke();

 c.fillStyle='#586575';const last=points.length-1,steps=Math.min(last,w>500?5:2);
 for(let j=0;j<=steps;j++){const i=Math.round(last*j/steps);c.textAlign=j===0?'left':j===steps?'right':'center';c.fillText(stamp(points[i].time),x(i),h-6)}
 let i=hover===null?last:Math.max(0,Math.min(last,Math.round((hover-37)*last/(w-48))));
 if(hover!==null){c.fillStyle='#596a81';c.fillRect(x(i),10,1,h-39);let left=Math.min(w-139,Math.max(0,x(i)-65));c.fillStyle='#192230';c.fillRect(left,0,139,24);c.textAlign='center';c.fillStyle='white';c.fillText(stamp(points[i].time)+'   '+(points[i][key]?.toFixed(2)??'—'),left+69,16)}
 if(points[i][key]==null)return; c.fillStyle='#087871';c.beginPath();c.arc(x(i),y(points[i][key]),3,0,2*Math.PI);c.fill()
}
el('chart').onpointermove=e=>{hover=e.offsetX;plot()};
el('chart').onpointerleave=()=>{hover=null;plot()};
function line(id,key,value,fraction,peak=false){
 const row=add(el(id),'div','');row.className='line';add(row,'span',key);
 if(fraction!=null){const track=add(row,'div','');track.className=peak?'track peak':'track';add(track,'div','').style.width=fraction*100+'%'}
 add(row,'bdi',value)
}
let latest=null,selected=null,key='rate',tab='activity',metrics=[];
const ms=n=>n==null?'—':n.toFixed(2)+' ms';
function switchTab(id){
 tab=id;
 for(const k of ['activity','latency','details']){
  el(k+'Panel').hidden=k!==id;el(k).setAttribute('aria-selected',k===id)
 }
}
for(const k of ['activity','latency','details'])el(k).onclick=()=>switchTab(k);
function banner(state,reason){
 const [fg,bg]=state==='Healthy'?['#08664c','#e0f4eb']:['Ready','Idle','Paused'].includes(state)?['#365273','#e4ecf5']:['Slow','Degraded'].includes(state)?['#92500a','#fff0d4']:['#a82b26','#fce4e4'];
 el('summary').style.cssText='--accent:'+fg+';--wash:'+bg;
 el('health').textContent=state;el('reason').textContent=reason;
 const button=el('go');button.hidden=!latest||state==='Disconnected'||state==='Paused';
 button.textContent=state==='Unavailable'?'Check service':latest?.video?'Inspect streams':state==='Slow'?'Inspect slow requests':latest?.diagnosis.failures?'Inspect failures':'Inspect requests';
 button.onclick=()=>{
  if(state==='Unavailable'){switchTab('details');el('help').open=true}
  else{switchTab('activity');el('search').value='';el('list').scrollTop=0;el('filter').value=latest.video?'All':state==='Slow'?'Over target':latest.diagnosis.failures?'Failed':'All';selected=null;records()}
  el(tab+'Panel').scrollIntoView({block:'nearest'})
 }
}
function records(){
 const d=latest;if(!d)return;
 const video=d.video,filter=el('filter').value,query=el('search').value.toLowerCase();
 let rows=video?Object.entries(d.streams).map(([id,v])=>({id,ms:v.p95_ms,failed:v.stale,counts:v.counts})):d.recent.slice().reverse();
 rows=rows.filter(r=>r.id.toLowerCase().includes(query)&&(filter==='All'||(filter==='Over target'?!r.failed&&r.ms>d.diagnosis.target:r.failed)));
 if(filter==='Over target')rows.sort((a,b)=>b.ms-a.ms);
 const list=el('list'),trace=el('trace'),offset=list.scrollTop;
 const id=r=>JSON.stringify([r.id,r.time,r.transport,r.ms]);
 const focused=document.activeElement?.dataset.record;
 let current=rows.find(r=>id(r)===selected)||rows[0];
 el('showing').textContent=video?rows.length+' streams':rows.length+' of '+d.recent.length+' recent requests';
 list.replaceChildren();trace.replaceChildren();
 function row(cells,r){
  const n=add(list,r?'button':'div','');n.className='pick'+(!r?' head':r===current?' active':'');
  for(let val of cells)add(n,'span',val);
  if(r){n.children[3].className=r.failed?'bad':'ok';n.dataset.record=id(r);
   n.onclick=()=>{selected=id(r);records();trace.scrollIntoView({block:'nearest'})};
   if(focused===id(r))n.focus({preventScroll:true})}
 }
 row(video?['Frames','Stream','Failed','Status','P95']:['Time','Request ID','Transport','Status','Duration']);
 for(const r of rows)row(video?[r.counts.inferred||0,r.id,r.counts.failed||0,r.failed?'Stale':'Live',ms(r.ms)]:[stamp(r.time),r.id,r.transport,r.code,ms(r.ms)],r);
 list.scrollTop=offset;
 if(!current){add(trace,'small',rows.length?'Select a row':'No matching records');return}
 const r=current;add(trace,'h2',r.id);
 if(video){add(trace,'p',r.failed?'No recent frames. Check the source connection.':'Stream is receiving frames.');for(const [k,v] of Object.entries(r.counts))line('trace',k,v);return}
 add(trace,'p',stamp(r.time)+' · '+r.transport+' · '+ms(r.ms));
 if(r.failed){
  add(trace,'b',r.failed+' failed ('+r.code+')').className='bad';
  add(trace,'p',({'Validation':'Verify source, tile dimensions, prompts and model version.','Admission':'Check worker capacity and incoming concurrency.','Image streamer':'Check the image path, access permissions and upstream availability.','Queue + inference':'Check batch wait, accelerator load and model logs.'})[r.failed]||'Find this request ID in the worker logs.')
 }
 const max=Math.max(.001,...Object.values(r.spans));
 for(const [k,v] of Object.entries(r.spans))line('trace',k,ms(v),v/max,v===max);
}
for(const k of ['search','filter'])el(k).oninput=()=>{selected=null;el('list').scrollTop=0;records()};
function trend(){
 const metric=metrics.find(m=>m[0]===key);if(!metric)return;
 el('metric').textContent=metric[1];el('chart').setAttribute('aria-label',metric[1]+' history');
 el('unit').textContent=metric[4]+' · '+(points.length>1?'last '+Math.round((points.at(-1).time-points[0].time)/1000)+' s':'live');
 for(const b of el('stats').children)b.setAttribute('aria-pressed',b.dataset.key===key);
 plot()
}
function render(d){
 const z=d.diagnosis,now=d.snapshot;
 if(prev&&(prev.pod!==d.pod||d.count<prev.count||now-prev.snapshot>8000))prev=null;
 const rate=prev&&now>prev.snapshot?(d.count-prev.count)*1000/(now-prev.snapshot):null;
 if(!prev)points=[];
 points.push({time:now,rate,p95:z.p95,errors:d.video?d.errors:z.failures,busy:d.busy});points=points.slice(-60);
 prev=latest=d;
 el('name').textContent=d.component;document.title=d.component+' / Axicon';
 el('context').textContent=[d.task,d.stage,d.pod===d.stage?'':d.pod].filter(Boolean).join('  /  ');
 el('clock').textContent='Updated '+stamp(now);
 el('scope').textContent=d.video?'Worst stream P95':'Last 60 s · '+z.samples+' requests · '+z.successful+' timed for P95';
 banner(z.state,z.reason);
 for(let id of ['bars','links','tips','dist'])el(id).replaceChildren();
 const s=d.stages,unit=d.video?'frames/s':'requests/s';
 metrics=[['rate','Throughput',rate===null?'—':rate.toFixed(2),unit+' · '+d.count+' completed',unit],
 ['p95','P95 latency',ms(z.p95),z.target?'Target ≤ '+z.target+' ms':'No target','ms'],
 ['errors',d.video?'Frame errors':'Failed requests',d.video?d.errors:z.failures,d.video?'Since startup':z.samples?(100*z.failures/z.samples).toFixed(1)+'% of requests':'No traffic','count'],
 ['busy',d.video?'Active streams':'In flight',d.busy,d.video?'of '+Object.keys(d.streams).length+' streams':'of '+d.capacity+' slots','count']];
 metrics.forEach(([id,label,value,hint],i)=>{
  let b=el('stats').children[i];
  if(!b){b=add(el('stats'),'button','');b.dataset.key=id;b.onclick=()=>{key=id;trend()};add(b,'small',label);add(b,'strong','');add(b,'small','')}
  b.children[1].textContent=value;b.children[2].textContent=hint;
  b.children[1].className=(id==='errors'&&value>0||id==='p95'&&z.target&&z.p95>z.target)?'bad':''
 });
 trend();
 if(!el('filter').children.length){
  el('activity').textContent=d.video?'Streams':'Requests';el('search').placeholder=d.video?'Find stream':'Find request ID';
  for(const option of ['All',d.video?'Stale':'Failed','Over target'])add(el('filter'),'option',option)
 }
 records();
 const max=Math.max(...d.individual);
 for(let [k,v] of Object.entries(s)){if(k==='Total'||k==='Queue + inference')continue;line('bars',k,ms(v),(v||0)/(max||1),v===max)}
 el('queue').textContent=s['Queue + inference']==null?'':('Queue and inference combined · '+ms(s['Queue + inference']));
 el('hist').textContent=d.video?'Inference latency':'Request latency';
 const bins=d.buckets.filter(b=>b.count>0),top=Math.max(1,...bins.map(b=>b.count));
 for(let b of bins)line('dist',b.label,b.count,b.count/top);
 if(!bins.length)add(el('dist'),'small','No observations yet');
 for(let [k,v] of Object.entries(d.links))line('links',k,v);
 for(let t of d.tips)add(el('tips'),'p',t);
 if(!d.ready)el('help').open=true
}
async function update(){
 if(paused||pending)return;pending=true;
 try{const res=await fetch('/dashboard/status',{cache:'no-store',signal:AbortSignal.timeout(6000)});if(!res.ok)throw Error();const data=await res.json();if(!paused)render(data)}
 catch(e){prev=null;banner('Disconnected','Showing the last snapshot. Check the service connection.')}
 finally{pending=false}
}
el('pause').onclick=()=>{paused=!paused;el('pause').textContent=paused?'Resume':'Pause';if(paused)banner('Paused','Updates are paused. Resume to see the latest status.');else update()};
window.addEventListener('resize',plot);update();setInterval(update,2000)
</script></body></html>"""


def diagnose(ready, recent, streams, target, now, video=False):
    """Recent request window, or the worst reported stream P95."""
    from math import ceil
    from collections import Counter

    rows = [r for r in recent if now - 60000 <= r["time"] <= now]
    failures = Counter(r["failed"] for r in rows if r["failed"])
    good = sorted(r["ms"] for r in rows if not r["failed"])
    stale = [k for k, v in streams.items() if v["stale"]]
    p95 = good[ceil(0.95 * len(good)) - 1] if good else None
    if video:
        p95 = max(
            (v["p95_ms"] for v in streams.values() if v["p95_ms"] is not None),
            default=None,
        )
    if not ready:
        state, reason = (
            "Unavailable",
            "Worker not ready. Check startup and broker connectivity.",
        )
    elif stale:
        state, reason = "Degraded", f"No recent frames from {', '.join(stale)}."
    elif failures:
        name, count = failures.most_common(1)[0]
        state, reason = (
            "Degraded",
            f"{sum(failures.values())} of {len(rows)} requests failed. {name} accounted for {count}.",
        )
    elif p95 is None:
        state, reason = "Idle", "Ready for traffic. No recent latency measurements."
    elif target and p95 > target:
        state, reason = (
            "Slow",
            f"P95 is {p95 - target:.1f} ms over the {target:g} ms target.",
        )
    elif target:
        state, reason = "Healthy", f"P95 is within the {target:g} ms target."
    else:
        state, reason = "Ready", "No latency target configured."
    return dict(
        state=state,
        reason=reason,
        p95=p95,
        target=target,
        failures=sum(failures.values()),
        samples=len(rows),
        successful=len(good),
    )


def mount(app, c, worker):
    auth = HTTPBasic(auto_error=False)

    def check(credentials=Depends(auth)):
        if not os.getenv("AXICON_STAGE") and not os.getenv("AXICON_LIVE_DNS"):
            return
        user = os.getenv("AXICON_DASH_USER", "")
        password = os.getenv("AXICON_DASH_PASSWORD", "")
        if not (
            credentials
            and user
            and password
            and compare_digest(credentials.username.encode(), user.encode())
            and compare_digest(credentials.password.encode(), password.encode())
        ):
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    fleet_enabled = bool(os.getenv("AXICON_LIVE_DNS"))
    if fleet_enabled:
        from .live import mount as mount_live

        mount_live(app, c, worker, check)

    if os.getenv("AXICON_LOKI_URL"):
        from .history import routes

        routes(app, c, check)

    @app.get(
        "/dashboard",
        response_class=HTMLResponse,
        dependencies=[Depends(check)],
        include_in_schema=False,
    )
    def page():
        if fleet_enabled:
            from .history_ui import fleet_page

            return fleet_page(True)
        return instance()

    @app.get(
        "/dashboard/instance",
        response_class=HTMLResponse,
        dependencies=[Depends(check)],
        include_in_schema=False,
    )
    def instance():
        html = PAGE
        if fleet_enabled:
            html = html.replace(
                '<small id="clock">',
                '<a href="/dashboard" style="color:white">Fleet</a><small id="clock">',
            )
        if os.getenv("AXICON_LOKI_URL"):
            html = html.replace(
                '<small id="clock">',
                '<a href="/dashboard/history" style="color:#91e6d8;white-space:nowrap">Fleet history</a><small id="clock">',
            )
        if os.getenv("AXICON_STAGE"):
            # OpenShift exposes only the dashboard route.
            return html.replace('<a href="/metrics">Prometheus metrics</a>', "")
        return html

    @app.get(
        "/dashboard/status", dependencies=[Depends(check)], include_in_schema=False
    )
    def status():
        samples = [s for family in worker.registry.collect() for s in family.samples]

        def total(metric, **labels):
            return sum(
                s.value
                for s in samples
                if s.name == metric
                and all(s.labels.get(k) == v for k, v in labels.items())
            )

        labels = {
            "fetch": "Image streamer",
            "pre": "Preprocessing",
            "queue_and_infer": "Queue + inference",
            "infer": "Inference",
            "post": "Postprocessing",
            "publish": "Publish",
            "total": "Total",
        }
        timings = {}
        for key, label in labels.items():
            n = total("axicon_stage_seconds_count", stage=key)
            timings[label] = (
                1000 * total("axicon_stage_seconds_sum", stage=key) / n if n else None
            )
        bucket_stage = "infer" if c.video else "total"
        buckets = []
        prev = 0
        lower = "0"
        for sample in sorted(
            (
                s
                for s in samples
                if s.name == "axicon_stage_seconds_bucket"
                and s.labels["stage"] == bucket_stage
            ),
            key=lambda s: float(s.labels["le"]),
        ):
            upper = float(sample.labels["le"]) * 1000
            buckets.append(
                dict(
                    label=f"{lower}–{upper:g} ms"
                    if upper != float("inf")
                    else f"> {lower} ms",
                    count=sample.value - prev,
                )
            )
            prev = sample.value
            lower = f"{upper:g}"
        links = {
            "Owner": os.getenv("AXICON_OWNER", "local"),
            "Pixel source": os.getenv("AXICON_SOURCE_LABEL", ", ".join(c.sources)),
            "RabbitMQ": os.getenv("AXICON_BROKER_LABEL", "—"),
            "Target rate / p95": os.getenv("AXICON_SLA", "—"),
        }
        ready = worker.ready
        streams = {}
        if c.video:
            count = total("axicon_video_frames_total", event="inferred")
            errors = total("axicon_video_frames_total", event="failed")
            busy = total("axicon_video_status", measure="active")
            if worker.started:
                streams = worker.summary()["streams"]
                for k, v in streams.items():
                    links["Video streamer · " + k] = (
                        "No recent frames"
                        if v["stale"]
                        else str(v["counts"].get("inferred", 0)) + " frames"
                    )
        else:
            count = total("axicon_requests_total", status="ok")
            errors = total("axicon_requests_total", status="error")
            busy = total("axicon_inflight")
            ready = ready and (
                not worker.connection or worker.connection.connected.is_set()
            )
        tips = []
        if not ready:
            tips.append(
                "Check the startup log for model loading, source availability and broker connection errors."
            )
        if errors:
            tips.append(
                "Use the request ID to check source permissions, pixel bounds and model version. Replay the request in integration."
            )
        tips.append(
            "For slow pixel reads, check upstream response times. For slow inference, compare batch size and available resources with the benchmark."
        )
        recent = list(getattr(worker, "recent", ()))
        now = int(time.time() * 1000)
        target = c.video.latency_ms if c.video else getattr(c, "p95_ms", None)
        return dict(
            snapshot=now,
            recent=recent,
            streams=streams,
            capacity=getattr(c, "capacity", None),
            diagnosis=diagnose(ready, recent, streams, target, now, bool(c.video)),
            individual=[
                timings[labels[k]] for k in ("fetch", "pre", "infer", "post", "publish")
            ],
            video=bool(c.video),
            buckets=buckets,
            component=c.name,
            task=c.native.task if c.native else c.engine,
            stage=os.getenv("AXICON_STAGE", "local"),
            pod=os.getenv("HOSTNAME", "local"),
            ready=ready,
            count=count,
            errors=errors,
            busy=busy,
            links=links,
            stages=timings,
            tips=tips,
        )
