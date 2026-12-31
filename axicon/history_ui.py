"""Offline-capable layout for the authenticated, same-origin Loki explorer."""

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fleet · Axicon</title>
<style>
*{box-sizing:border-box}
:root{--ink:#192533;--sub:#536578;--rule:#d8dfe4;--teal:#006d69;--red:#b53227;--pale:#e8f5f2;--mono:ui-monospace,'SFMono-Regular',Consolas,monospace}
body{margin:0;color:var(--ink);font:14px/1.45 Arial,sans-serif;font-variant-numeric:tabular-nums}
header{background:#122433;color:white}
.wrap,main{margin:auto;width:min(1450px,94%)}
.flex,.wrap{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.wrap{height:53px;justify-content:flex-start;gap:22px}.wrap b{font-size:17px;letter-spacing:-.6px}
.wrap a{color:#bdcbd5;text-decoration:none;padding:16px 0;font-size:13px}
.wrap a.active{color:white;box-shadow:inset 0 -3px #71d8ca}.wrap small{margin-left:auto;color:#c5d4de}
svg{vertical-align:middle;margin-right:7px}h1,h2,p{margin:0}h1{font-size:25px;letter-spacing:-.8px}h2{font-size:15px;letter-spacing:-.2px}
small,.muted{color:var(--sub);font-size:12px}.title{padding:22px 0 17px}
button,select,input{font:inherit;color:inherit;background:white;border:1px solid #bcc7d0;border-radius:4px;padding:7px 11px;cursor:pointer;font-size:13px;min-width:0}
button:hover,select:hover{background:#f1f6f7}button:disabled{opacity:.4;cursor:default}
button:focus-visible,a:focus-visible{outline:2px solid #087bb8;outline-offset:-2px}
input{cursor:text}#apply{background:var(--ink);color:white;border-color:var(--ink)}
#custom{padding-bottom:15px}#custom label{font-size:12px}#custom input{margin-left:6px}
[hidden]{display:none!important}#notice{background:#fff0de;color:#834406;padding:14px;margin-bottom:14px}
.layout{display:grid;grid-template-columns:minmax(232px,22%) minmax(0,1fr);border-block:1px solid #aebbc6}
aside{background:#f6f8f9;border-right:1px solid var(--rule)}
aside .flex{padding:16px}#pods{max-height:735px;overflow:auto}
.pod{width:100%;text-align:left;padding:15px 16px;border-radius:0;background:none;border:0;border-top:1px solid var(--rule)}
.pod b{display:block;overflow-wrap:anywhere;font:600 12px var(--mono);margin-bottom:8px}
.pod .flex{padding:0;font-size:12px;gap:3px}
.pod.active,.row.active{background:var(--pale);box-shadow:inset 3px 0 var(--teal)}
.pod:hover,.row:hover{background:#eef3f7}.error{color:var(--red);font-weight:bold}
.spark{display:flex;align-items:end;gap:1px;height:27px;margin-top:12px}
.spark i{flex:1;min-width:0;background:#899eac}.active .spark i{background:var(--teal)}.spark i.fail{background:#d6533e}
article{min-width:0}.inner{padding:16px 22px}
#crumb{font:600 14px var(--mono);overflow-wrap:anywhere}
#crumb button{border:none;font:inherit;color:var(--teal);padding:0}
#stats{display:grid;grid-template-columns:repeat(4,1fr);margin:19px 0}
.stat{padding-left:18px;border-left:1px solid var(--rule)}.stat:first-child{padding:0;border:0}
.stat strong{display:block;font-size:28px;font-weight:500;letter-spacing:-1px;margin-top:1px}
.legend{font-size:12px;color:var(--sub)}.legend i{display:inline-block;width:9px;height:9px;margin:0 5px 0 13px;background:var(--teal)}
.legend i:last-child{background:#df604a}
#plot{height:128px;position:relative;margin:16px 0 0 32px;display:flex;gap:2px;align-items:stretch;background:repeating-linear-gradient(to bottom,#dfe6ea 0 1px,transparent 1px 33.33%);border-bottom:1px solid #c0ccd2}
#plot label{position:absolute;right:calc(100% + 7px);transform:translateY(-50%);font:11px var(--mono);color:var(--sub)}
.bin{flex:1;padding:0;display:flex;flex-direction:column;justify-content:end;min-width:0;border:0;border-radius:0;background:none}
.bin i{background:#13817a;width:100%}.bin i:first-child{background:#df604a}.bin:hover,.bin:focus{background:#e6edf0}.bin:hover i:last-child{background:#065951}
#axis{display:flex;justify-content:space-between;margin:6px 0 0 32px;font:11px var(--mono);color:var(--sub)}
#hint{min-height:20px;font-size:12px;color:var(--sub);margin-top:9px}
#filters{border-block:1px solid var(--rule);padding:12px 22px}
#filters .flex,.title .flex{gap:7px}#query{width:175px}
#split{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(270px,1fr)}
#rows{max-height:347px;overflow:auto}
.row{width:100%;display:grid;grid-template-columns:72px 1fr 48px 80px;border:none;border-bottom:1px solid #e4e9ed;border-radius:0;text-align:left;gap:8px;font:12px var(--mono);padding:11px 15px}
.row span{white-space:nowrap;text-overflow:ellipsis;overflow:hidden}.row span:last-child{text-align:right}
.head{position:sticky;top:0;background:#f6f8f9;font:600 12px Arial;color:var(--sub)}
#trace{padding:17px;border-left:1px solid var(--rule);overflow-wrap:anywhere}
#trace h2{font-family:var(--mono);margin-bottom:5px}
#trace p{margin:8px 0;font-size:13px}#trace button{font:12px var(--mono);color:var(--teal);padding:0;border:none;overflow-wrap:anywhere;max-width:100%;text-align:left}
.timing{display:grid;grid-template-columns:116px 1fr 68px;gap:6px;align-items:center;font-size:12px;margin:12px 0}
.timing i{background:var(--teal);height:6px}.timing.error i{background:#df604a}.timing span:last-child{text-align:right;font:11px var(--mono)}
#paging{border-top:1px solid var(--rule);padding:10px 15px}
footer{padding:12px 0 22px}#empty{padding:28px}
@media(max-width:1000px){.layout{display:block}aside{border:0}aside .flex{padding:9px}#pods{display:flex;overflow:auto}.pod{min-width:205px;border-right:1px solid var(--rule);padding:12px}.spark{height:17px}.wrap small{display:none}}
@media(max-width:730px){#split{display:block}#trace{border:0;border-top:1px solid var(--rule)}#rows{max-height:215px}.inner,#filters{padding:13px 8px}#stats{grid-template-columns:1fr 1fr;row-gap:12px}.stat:nth-child(3){border:none;padding:0}.stat strong{font-size:22px}#query{width:130px}#plot{gap:1px}#axis{font-size:10px}.wrap{gap:16px}.row{padding:10px 7px;gap:3px;grid-template-columns:62px 1fr 38px 76px;font-size:11px}#custom input{width:200px}.title{gap:7px}#filters button{padding:7px}#filters select{max-width:95px}}
main a{color:var(--teal);text-underline-offset:3px}
#alerts{display:flex;align-items:center;flex-wrap:wrap;gap:10px;padding:10px 14px;background:var(--pale);border-left:3px solid var(--teal);margin-bottom:16px}
#alerts.alert{background:#fff5e4;border-color:#ca600e}
#alerts button{height:auto;text-align:left;padding:6px 10px;color:#843811;border-color:#ecc896}
#trace a{display:block;margin:12px 0}
[hidden]{display:none!important}
</style>
<header><div class="wrap"><b><svg width="24" height="20" viewBox="0 0 24 18"><path d="M0 17L9 1H13L4 17ZM7 17L16 1H20L11 17ZM14 17L19 8L21 12L18 17Z" fill="#77e0cb"/></svg>Axicon</b><a id="liveTab" href="/dashboard">Fleet live</a><a id="historyTab" href="/dashboard/history">History</a><small id="clock">OpenShift Logging</small></div></header>
<main>
<div class="flex title"><div><h1 id="component">Fleet history</h1><small id="period"></small></div><div class="flex" id="liveControls" hidden><button id="pause">Pause</button><a href="/dashboard/instance">Instance details</a></div><div class="flex" id="historyControls">
<button id="back" hidden>Reset zoom</button><select id="range" aria-label="Time range"><option value="15">Last 15 minutes</option><option value="60">Last hour</option><option value="360">Last 6 hours</option><option value="1440">Last 24 hours</option><option value="10080">Last 7 days</option><option value="custom">Custom range</option></select><button id="apply">Refresh</button></div></div>
<div id="custom" hidden><label>From<input type="datetime-local" id="from"></label> <label>To<input type="datetime-local" id="to"></label> <small>Local time</small></div>
<div id="alerts" hidden></div><p id="notice" role="alert" hidden></p>
<div id="board" hidden class="layout">
<aside><div class="flex"><h2>Pods</h2><small id="podCount"></small></div><div id="pods"></div></aside>
<article>
<div class="inner"><div id="crumb"></div><div id="stats"></div>
<div class="flex"><h2 id="traffic">Recorded traffic</h2><span class="legend"><i></i>Completed<i></i>Failed</span></div>
<div id="plot"></div><div id="axis"></div><div id="hint"></div></div>
<div id="filters" class="flex"><h2 id="events">Requests</h2><div class="flex"><select id="outcome" aria-label="Outcome"><option value="">All results</option><option value="failed">Failed</option><option value="ok">Completed</option></select><input type="search" id="query" aria-label="Exact request ID" placeholder="Exact request ID"><button id="find">Find</button></div></div>
<div id="split"><div><div id="rows"></div><div class="flex" id="paging"><small id="page"></small><div><button id="prev">Previous</button> <button id="next">Next</button></div></div></div><div id="trace"></div></div>
</article></div><footer><small id="foot">Log timestamps in local time. Only pods with recorded activity appear. Counts may lag while logs arrive.</small></footer></main>
<script>
const $=id=>document.getElementById(id),sum=arr=>arr.reduce((a,b)=>a+b,0),fmt=x=>x.toLocaleString('en-US');
const stamp=t=>new Date(t).toTimeString().slice(0,8),when=t=>new Date(t).toLocaleDateString('en-GB',{day:'numeric',month:'short'})+' '+stamp(t);
const local=t=>new Date(t-new Date(t).getTimezoneOffset()*60000).toISOString().slice(0,16);
const add=(p,tag,text,cls='')=>{const n=document.createElement(tag);n.textContent=text;n.className=cls;p.append(n);return n};
const total=p=>sum(p.ok)+sum(p.failed),fail=p=>sum(p.failed);
let data,pod='',pages=[''],index=0,version=0,request=0,original,filters={};
const live=LIVE_FLAG,withHistory=HISTORY_FLAG,ctx=new URLSearchParams(location.hash.slice(1));
let paused=false,polling=false;
pod=ctx.get('pod')||'';
$('query').value=ctx.get('id')||'';$('outcome').value=ctx.get('outcome')||'';
function link(toLive,where=pod,id=$('query').value,start=0,end=0){
 const values=new URLSearchParams({pod:where,id,outcome:$('outcome').value});
 if(start&&end){values.set('start',start);values.set('end',end)}
 return (toLive?'/dashboard':'/dashboard/history')+'#'+values
}
function sync(){
 $('liveTab').href=link(true);$('historyTab').href=link(false);
}
function pause(value){
 paused=value;$('pause').textContent=value?'Resume live':'Pause';
 $('clock').textContent=value?'Paused':'Live · 2s';if(!value)sync();
}
function liveRows(q){
 const rows=data.pods.filter(p=>!q.pod||p.name===q.pod).flatMap(p=>p.rows.map(r=>({...r,version:p.version,pod:p.name,ts:r.time*1e6})))
 .filter(r=>(!q.outcome||q.outcome===(r.failed?'failed':'ok'))&&(!q.request_id||q.request_id===r.id)).sort((a,b)=>b.time-a.time);
 const offset=Number(q.cursor||0);
 return {rows:rows.slice(offset,offset+100),cursor:offset+100<rows.length?String(offset+100):''}
}
function fleetStatus(){
 const a=$('alerts');a.replaceChildren();const trouble=data.pods.filter(p=>p.alerts.length);
 const eligible=data.pods.filter(p=>p.compared);
 const risks=data.pods.filter(p=>p.p95>data.target||fail(p)>0);
 a.className=trouble.length||data.missing||risks.length?'alert':'';
 const message=data.missing?'Partial coverage':trouble.length?'Replica alerts':risks.length?'Service warnings':eligible.length?'No outliers detected':'Waiting for comparable traffic';
 add(a,'b',message);
 if(data.missing)add(a,'span',data.missing+' missing · '+data.pods.length+' responding');
 if(!trouble.length)add(a,'span',risks.length?risks.length+' pods with failures or P95 above target':eligible.length?eligible.length+' pods compared · same model version':'Need 3 ready replicas with at least 20 events each');
 for(const p of trouble){
  const b=add(a,'button',p.name+' · '+p.alerts.join(' / '));
  b.onclick=()=>{$('outcome').value=fail(p)?'failed':'';$('query').value='';choose(p.name)}
 }
}
async function poll(){
 if(paused||polling||document.hidden)return;
 polling=true;
 try{
  const res=await fetch('/dashboard/fleet',{cache:'no-store',signal:AbortSignal.timeout(7000)});
  if(!res.ok)throw Error('Fleet unavailable. Check DNS and peer connectivity.');
  const snapshot=await res.json();if(paused)return;
  data=snapshot;
  $('component').textContent=data.component;
  $('period').textContent=stamp(data.start)+' – '+stamp(data.end)+' · Last 30 complete seconds · P95 target '+data.target+' ms';
  $('board').hidden=false;fleetStatus();warn();
  const offset=$('rows').scrollTop,left=$('pods').scrollLeft,top=$('pods').scrollTop;
  choose(pod);
  $('rows').scrollTop=offset;$('pods').scrollLeft=left;$('pods').scrollTop=top
 }catch(e){warn('Disconnected · '+e.message+' Showing the last available sample.')}
 finally{polling=false}
}
function init(){
 $('clock').textContent=live?'Live · 2s':'OpenShift Logging';
 $('liveTab').classList.toggle('active',live);$('historyTab').classList.toggle('active',!live);
 $('historyTab').hidden=!withHistory;$('historyControls').hidden=live;$('liveControls').hidden=!live;
 $('alerts').hidden=!live;
 if(live){
  $('traffic').textContent='Events per second';
  $('foot').textContent='30-second totals · P95 from successful samples (up to 512/s per pod) · Latest 256 traces per pod · Select a request to freeze the view.';
  $('pause').onclick=()=>{pause(!paused);if(!paused)poll()};
  $('component').textContent='Reading live replicas…';
  poll();setInterval(poll,2000)
 }else if(ctx.has('start')&&ctx.has('end')){
  const start=Number(ctx.get('start')),end=Number(ctx.get('end'));
  original={start:end-900000,end};load(start,end)
 }else refresh()
}
function warn(text=''){$('notice').hidden=!text;$('notice').textContent=text}
async function fetchData(path,params){
 const r=await fetch('/dashboard/history/'+path+'?'+new URLSearchParams(params),{cache:'no-store',signal:AbortSignal.timeout(20000)});
 if(!r.ok){let detail;try{detail=(await r.json()).detail}catch{}throw Error(typeof detail==='string'?detail:'History unavailable. Check access and logging configuration.')}
 return r.json()
}
function refresh(){
 const minutes=$('range').value,end=minutes==='custom'?Date.parse($('to').value):Math.floor(Date.now()/1000)*1000;
 const start=minutes==='custom'?Date.parse($('from').value):end-Number(minutes)*60000;
 if(!Number.isFinite(start)||!Number.isFinite(end)||end<=start){warn('Select a valid start and end time.');return}
 original={start,end};load(start,end)
}
async function load(start,end){
 const id=++version;request++;warn();$('board').hidden=true;$('period').textContent='Reading logs…';
 try{
  const result=await fetchData('summary',{start,end});if(id!==version)return;
  data=result;data.pods.sort((a,b)=>fail(b)-fail(a)||total(b)-total(a));
  $('component').textContent=data.component;
  $('period').textContent=when(start)+' – '+when(end)+' · '+Intl.DateTimeFormat().resolvedOptions().timeZone;
  $('back').hidden=start===original.start&&end===original.end;
  if(!data.pods.length){warn('No recorded events. Check the time range, forwarding and retention.');return}
  $('board').hidden=false;
  choose(pod)
 }catch(e){if(id===version){$('period').textContent='No data loaded';warn(e.message)}}
}
function choose(name){
 pod=name;const pods=data.pods,all={name:'',ok:[],failed:[]};
 for(const k of ['ok','failed'])all[k]=pods[0][k].map((_,i)=>sum(pods.map(p=>p[k][i])));
 const absent=name&&!pods.some(p=>p.name===name);if(absent)pod='';
 const active=pods.find(p=>p.name===name)||all;
 $('podCount').textContent=pods.length+(live?' responding':' recorded');$('pods').replaceChildren();
 for(const p of [all,...pods]){
  const b=add($('pods'),'button','','pod'+(p===active?' active':''));
  b.onclick=()=>choose(p.name);b.setAttribute('aria-pressed',p===active);
  add(b,'b',p.name||'All pods');const sub=add(b,'div','','flex');
  add(sub,'span',fmt(total(p))+' events');add(sub,'span',fmt(fail(p))+' failed',fail(p)?'error':'muted');
  if(live&&p.name)add(b,'small',(p.alerts.length?'⚠  ':'')+'P95 '+(p.p95==null?'—':p.p95.toFixed(1)+' ms'),p.alerts.length?'error':'');
  const spark=add(b,'div','','spark'),top=Math.max(...p.ok.map((n,i)=>n+p.failed[i]),1);
  p.ok.forEach((n,i)=>add(spark,'i','',p.failed[i]?'fail':'').style.height=(n+p.failed[i])*100/top+'%')
 }
 const crumb=$('crumb');crumb.replaceChildren();add(crumb,'button',data.component).onclick=()=>choose('');
 add(crumb,'span','  /  '+(pod||'All pods'));
 const count=total(active),bad=fail(active);
 $('stats').replaceChildren();
 const worst=pod?active.p95:Math.max(...pods.map(p=>p.p95||0));
 const metrics=live?[['Events / s · 30s',(count/30).toFixed(1)],[pod?'P95':'Worst pod P95',worst?worst.toFixed(1)+' ms':'—',worst>data.target]]:[['Total events',fmt(count)],['Completed',fmt(count-bad)]];
 for(const [title,value,red] of [...metrics,['Failed',fmt(bad),bad],['Failure rate',count?(bad*100/count).toFixed(2)+'%':'—',bad]]){
  const n=add($('stats'),'div','','stat');add(n,'small',title);add(n,'strong',value,red?'error':'')
 }
 const plot=$('plot');plot.replaceChildren();
 const high=Math.max(3,Math.ceil(Math.max(...active.ok.map((v,i)=>v+active.failed[i]))/3)*3);
 for(let n=1;n<=3;n++)add(plot,'label',fmt(n*high/3)).style.top=(3-n)*100/3+'%';
 const hint=()=>$('hint').textContent=live?(withHistory?'Select a second to open it in history.':'Each bar represents one second.'):data.width>=1000?'Select a time bucket to zoom in.':'Each bar represents '+data.width+' ms.';
 hint();plot.onmouseleave=hint;
 active.ok.forEach((v,i)=>{
  const n=active.failed[i],b=add(plot,'button','','bin'),start=data.start+i*data.width;
  add(b,'i','').style.height=n*100/high+'%';add(b,'i','').style.height=v*100/high+'%';
  const desc=when(start)+' – '+stamp(start+data.width)+' · '+v+' completed · '+n+' failed';
  b.setAttribute('aria-label',desc);b.onmouseenter=b.onfocus=()=>$('hint').textContent=desc;
  b.onclick=()=>{if(live){if(withHistory)location.href=link(false,pod,$('query').value,start,start+data.width);return}if(data.width>=1000)load(start,start+data.width)}
 });
 $('axis').replaceChildren();for(let i=0;i<=4;i++){
  let t=data.start+i*(data.end-data.start)/4;
  add($('axis'),'span',data.end-data.start>=86400000?when(t).slice(0,-3):stamp(t))
 }
 search();if(absent)warn(name+' unavailable in this window. Showing all pods.')
}
function search(){
 sync();
 pages=[''];filters={start:data.start,end:data.end,pod,outcome:$('outcome').value,request_id:$('query').value};list(0)
}
async function list(i){
 const id=++request;warn();$('rows').replaceChildren();$('trace').replaceChildren();$('page').textContent='Loading…';$('prev').disabled=$('next').disabled=true;
 try{
  const res=live?liveRows({...filters,cursor:pages[i]}):await fetchData('requests',{...filters,cursor:pages[i]});if(id!==request)return;
  index=i;pages[i+1]=res.cursor;
  $('page').textContent='Page '+(i+1)+' · '+res.rows.length+' records';
  $('prev').disabled=!i;$('next').disabled=!res.cursor;
  const host=$('rows');host.scrollTop=0;
  function row(values,r){
   const n=add(host,r?'button':'div','','row'+(r?'':' head'));
   values.forEach((v,j)=>add(n,'span',v,r?.failed&&j===2?'error':''));
   if(!r)return;
   n.onclick=e=>{if(live&&e.isTrusted){pause(true);$('historyTab').href=link(false,r.pod,r.id)}if(!live&&e.isTrusted)$('liveTab').href=link(true,r.pod,r.id);host.querySelector('.active')?.classList.remove('active');n.classList.add('active');trace(r)};
   if(!host.querySelector('.active'))n.click()
  }
  row(['Time','Request / frame','Code','Duration']);
  if(!res.rows.length)add(host,'div','No matching requests.','inner');
  for(const r of res.rows)row([stamp(Number(r.ts)/1e6),r.id,r.code,r.ms==null?'—':r.ms.toFixed(2)+' ms'],r)
 }catch(e){if(id===request){$('page').textContent='Query failed';warn(e.message)}}
}
function trace(r){
 const panel=$('trace');panel.replaceChildren();add(panel,'h2',r.id);
 if(live&&withHistory)add(panel,'a','Open in history').href=link(false,r.pod,r.id);
 if(!live&&FLEET_FLAG)add(panel,'a','Find in live window').href=link(true,r.pod,r.id);
 add(panel,'button',r.pod).onclick=()=>{choose(r.pod);$('query').value=r.id;search()};
 add(panel,'p',when(Number(r.ts)/1e6)+' · '+r.transport+' · v'+r.version,'muted');
 add(panel,'p',r.failed?r.failed+' failed · '+r.code:'Completed · '+r.code,r.failed?'error':'');
 const max=Math.max(.001,...Object.values(r.spans));
 for(const [k,v] of Object.entries(r.spans)){
  const n=add(panel,'div','','timing'+(r.failed===k?' error':''));
  add(n,'span',k);add(n,'i','').style.width=v/max*100+'%';add(n,'span',v.toFixed(2)+' ms')
 }
 if(r.failed)add(panel,'p',({'Validation':'Check the model version, source and tile dimensions.','Image streamer':'Check source availability and pixel access.','Admission':'Check capacity and client concurrency.','Video streamer':'Check camera connectivity and reconnect logs.'})[r.failed]||'Use this request ID to inspect the worker logs.','muted')
}
$('range').onchange=()=>{const custom=$('range').value==='custom';$('custom').hidden=!custom;$('apply').textContent=custom?'Apply':'Refresh';if(!custom)refresh()};
$('apply').onclick=refresh;$('back').onclick=()=>load(original.start,original.end);
$('find').onclick=$('outcome').onchange=search;$('query').onkeydown=e=>{if(e.key==='Enter')search()};
$('prev').onclick=()=>list(index-1);$('next').onclick=()=>{if(live)pause(true);list(index+1)};
$('from').value=local(Date.now()-3600000);$('to').value=local(Date.now());sync();init()
</script></html>"""


def fleet_page(live):
    import os

    fleet = bool(os.getenv("AXICON_LIVE_DNS"))
    return (
        PAGE.replace("LIVE_FLAG", str(live).lower())
        .replace("HISTORY_FLAG", str(bool(os.getenv("AXICON_LOKI_URL"))).lower())
        .replace("FLEET_FLAG", str(fleet).lower())
        .replace(">Fleet live<", ">Fleet live<" if fleet else ">Live pod<")
    )
