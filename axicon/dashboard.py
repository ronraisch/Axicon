"""Self-contained operator site served by the worker under /dashboard only."""

import os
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
:root{--ink:#192230;--sub:#586575;--rule:#d9dfe6;--blue:#245bd4;--bg:#fff}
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
</style></head><body>
<header><div class="nav"><div class="brand"><svg width="24" height="18" viewBox="0 0 24 18" aria-hidden="true"><path d="M0 17L9 1H13L4 17ZM7 17L16 1H20L11 17ZM14 17L19 8L21 12L18 17Z" fill="currentColor"/></svg>Axicon</div>
<div class="tools"><small id="clock">Connecting</small><button id="pause">Pause</button></div></div></header>
<main>
<div class="flex title"><div><h1 id="name">Service monitor</h1><div class="muted" id="context"></div></div><span id="health" role="status" class="bad">Connecting</span></div>
<div id="stats"></div>
<div class="grid">
<section><div class="flex"><h2>Throughput</h2><small id="unit"></small></div>
<canvas id="chart" role="img" aria-label="Throughput over time"></canvas></section>
<section><div class="flex"><h2>Processing time</h2><small>Mean per stage</small></div>
<div id="bars"></div><small id="queue"></small></section>
<section><div class="flex"><h2 id="hist">Request latency</h2><small>Count by interval</small></div><div id="dist"></div></section>
<section><div class="flex"><h2>Service details</h2></div><div id="links"></div></section>
</div>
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
 const high=Math.max(1,...points.map(p=>p.rate)),step=10**Math.floor(Math.log10(high/4));
 const max=4*step*Math.ceil(high/(4*step));
 const y=v=>h-29-v/max*(h-44),x=i=>37+i*(w-48)/Math.max(1,points.length-1);
 for(let j=0;j<=4;j++){const v=j*max/4;c.fillStyle='#586575';c.fillText(+v.toFixed(2),0,y(v)+4);c.fillStyle='#e2e7ee';c.fillRect(37,Math.round(y(v)),w-48,1)}
 if(points.length<2){c.fillStyle='#586575';c.textAlign='center';c.fillText('Waiting for throughput samples',w/2+12,h/2);return}
 c.beginPath();points.forEach((p,i)=>c.lineTo(x(i),y(p.rate)));c.strokeStyle='#245bd4';c.lineWidth=2;c.stroke();
 c.lineTo(w-11,y(0));c.lineTo(37,y(0));c.fillStyle='#245bd40d';c.fill();
 c.fillStyle='#586575';const last=points.length-1,steps=Math.min(last,w>500?5:2);
 for(let j=0;j<=steps;j++){const i=Math.round(last*j/steps);c.textAlign=j===0?'left':j===steps?'right':'center';c.fillText(stamp(points[i].time),x(i),h-6)}
 let i=hover===null?last:Math.max(0,Math.min(last,Math.round((hover-37)*last/(w-48))));
 if(hover!==null){c.fillStyle='#596a81';c.fillRect(x(i),10,1,h-39);let left=Math.min(w-139,Math.max(0,x(i)-65));c.fillStyle='#192230';c.fillRect(left,0,139,24);c.textAlign='center';c.fillStyle='white';c.fillText(stamp(points[i].time)+'   '+points[i].rate.toFixed(2)+'/s',left+69,16)}
 c.fillStyle='#245bd4';c.beginPath();c.arc(x(i),y(points[i].rate),3,0,2*Math.PI);c.fill()
}
el('chart').onpointermove=e=>{hover=e.offsetX;plot()};
el('chart').onpointerleave=()=>{hover=null;plot()};
function line(id,key,value,fraction,peak=false){
 const row=add(el(id),'div','');row.className='line';add(row,'span',key);
 if(fraction!=null){const track=add(row,'div','');track.className=peak?'track peak':'track';add(track,'div','').style.width=fraction*100+'%'}
 add(row,'bdi',value)
}
function render(d){
 const now=Date.now(),rate=prev&&prev.pod===d.pod&&d.count>=prev.count&&now>prev.time?(d.count-prev.count)*1000/(now-prev.time):null;
 if(rate===null)points=[];else points.push({rate,time:now});points=points.slice(-60);prev={...d,time:now};
 el('name').textContent=d.component;document.title=d.component+' / Axicon';
 el('context').textContent=[d.task,d.stage,d.pod===d.stage?'':d.pod].filter(Boolean).join('  /  ');
 el('clock').textContent='Updated '+stamp(now);el('health').textContent=d.ready?'Ready':'Not ready';el('health').className=d.ready?'':'bad';
 for(let id of ['stats','bars','links','tips','dist'])el(id).replaceChildren();
 const ms=n=>n==null?'—':n.toFixed(2)+' ms',s=d.stages,unit=d.video?'Frames/s':'Requests/s';
 el('unit').textContent=unit+' · '+(points.length>1?'last '+Math.round((now-points[0].time)/1000)+' s':'live');plot();
 const latency=s[d.video?'Inference':'Total'];
 for(let [k,v] of [[unit,rate===null?'—':rate.toFixed(2)],[d.video?'Mean inference':'Mean latency',ms(latency)],['Completed',d.count],[d.video?'Active streams':'In flight',d.busy],['Errors',d.errors]]){
 const a=add(el('stats'),'article','');add(a,'small',k);let n=add(a,'strong',v);if(k==='Errors'&&v)n.className='bad'}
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
 catch(e){prev=null;el('health').textContent='Disconnected';el('health').className='bad'}
 finally{pending=false}
}
el('pause').onclick=()=>{paused=!paused;el('pause').textContent=paused?'Resume':'Pause';prev=null;if(!paused)update()};
window.addEventListener('resize',plot);update();setInterval(update,2000)
</script></body></html>"""


def mount(app, c, worker):
    auth = HTTPBasic(auto_error=False)

    def check(credentials=Depends(auth)):
        if not os.getenv("AXICON_STAGE"):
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

    @app.get(
        "/dashboard",
        response_class=HTMLResponse,
        dependencies=[Depends(check)],
        include_in_schema=False,
    )
    def page():
        if os.getenv("AXICON_STAGE"):
            # OpenShift exposes only the dashboard route.
            return PAGE.replace('<a href="/metrics">Prometheus metrics</a>', "")
        return PAGE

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
        if c.video:
            count = total("axicon_video_frames_total", event="inferred")
            errors = total("axicon_video_frames_total", event="failed")
            busy = total("axicon_video_status", measure="active")
            if worker.started:
                for k, v in worker.summary()["streams"].items():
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
        return dict(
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
