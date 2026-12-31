"""Self-contained operator site served by the worker under /dashboard only."""

import os
from secrets import compare_digest
from fastapi import HTTPException, Depends
from fastapi.security import HTTPBasic
from fastapi.responses import HTMLResponse

PAGE = """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Axicon · מצב השירות</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101114;color:#ecedef;font:15px Arial,sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1260px;margin:auto;padding:0 4%}header{border-bottom:1px solid #38393d;background:#18191c}
header>div,.row,.line{display:flex;align-items:center;justify-content:space-between;gap:14px}
header>div{height:57px;direction:ltr}header b{letter-spacing:2px;font-size:16px}i{color:#d2fa60;font:bold italic 23px monospace;letter-spacing:-3px;margin-right:10px}
small,#env,.muted,summary{color:#acb1bb;font-size:14px}#health{color:#bfe981;font-weight:bold;margin-right:16px}#health.bad,.warn{color:#ff9976}
h1{font-size:clamp(26px,4vw,39px);letter-spacing:-1.5px;margin:0 0 6px;overflow-wrap:anywhere}
.title{padding:28px 0 24px}#env{direction:ltr;text-align:right;overflow-wrap:anywhere}
button{color:#ddd;background:transparent;border:1px solid #505257;padding:9px 16px;font:inherit;cursor:pointer;border-radius:4px;white-space:nowrap}
button:hover{background:#303236}section,.strip,details{background:#191a1e;border:1px solid #35363c;border-radius:4px}
.strip{display:grid;grid-template-columns:repeat(4,1fr);padding:18px 0}
article{padding:0 23px;border-left:1px solid #383940}article:last-child{border:0}
strong{display:block;font:500 35px/1.3 monospace;direction:ltr;text-align:right;margin-top:5px;letter-spacing:-1px}
article:first-child strong{color:#d2fa60}.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:14px;margin:14px 0}
section,details{padding:20px;min-width:0}h2{font-size:17px;margin:0 0 6px}
.line{padding:11px 0;border-bottom:1px solid #303136;font-size:14px}.line:last-child{border:0}bdi{overflow-wrap:anywhere}
#bars .line{display:grid;grid-template-columns:1.55fr 1fr 96px;gap:8px}#bars bdi{direction:ltr;text-align:left;font:13px monospace}
.bar{background:#303137;height:7px;direction:ltr}.bar div{height:100%;background:#76a9ff}.hot div{background:#ffbb6b}
#bars,#links{margin-top:12px}summary{cursor:pointer}details{margin-bottom:14px}footer{padding:4px 0 25px}
#chart{width:100%;height:238px;display:block;margin-top:10px}#dist{display:flex;align-items:end;height:110px;gap:4px;direction:ltr;margin:17px 0 10px;border-bottom:1px solid #494b51}
#dist div{flex:1;background:#82acd9;min-width:0;position:relative}#dist div:hover{background:#d2fa60}#dist span{position:absolute;top:-18px;width:100%;text-align:center;font:12px monospace}
.axis{font:12px monospace;color:#a8a9ae;direction:ltr}
@media(max-width:800px){.grid{grid-template-columns:1fr}.strip{grid-template-columns:1fr 1fr;padding:0}article{padding:12px}article:nth-child(2){border:0}strong{font-size:27px}section{padding:15px}header small{font-size:12px}#bars .line{grid-template-columns:1.7fr .5fr 80px}#bars bdi{font-size:12px}.title{flex-wrap:wrap}}
</style>
<header><div><b><i>///</i> AXICON</b><div dir="rtl"><small id="clock"></small><span id="health" role="status">מתחבר</span></div></div></header>
<main><div class="row title"><div><h1 id="name" dir="auto"></h1><div id="env"></div></div><button id="pause">השהיית עדכונים</button></div>
<div class="strip" id="cards"></div>
<div class="grid"><section><h2>קצב עיבוד</h2><small id="window"></small><canvas id="chart" role="img" aria-label="קצב לפי זמן"></canvas></section>
<section><h2>זמן לפי שלב</h2><small>ממוצע במופע הנוכחי · השלבים עשויים לחפוף</small><div id="bars"></div></section>
<section><h2 id="hist"></h2><small>מספר תצפיות בכל טווח מאז הפעלת המופע</small><div id="dist"></div><div class="row axis"><span>≤5 ms</span><span>100–250 ms</span><span>&gt;10 s</span></div></section>
<section><h2>חיבורים ואחריות</h2><div id="links"></div></section></div>
<details id="help"><summary>אבחון תקלות</summary><div id="tips"></div></details>
<footer><small>נתוני מופע יחיד · עדכון כל שתי שניות · היסטוריה מלאה ב־Grafana</small></footer></main>
<script>
const el=id=>document.getElementById(id),add=(p,t,x)=>{let n=document.createElement(t);n.textContent=x;p.append(n);return n};
let prev=null,historyPoints=[],paused=false,pending=false;
function plot(){
 const a=el('chart'),w=a.clientWidth,h=a.clientHeight,c=a.getContext('2d'),ratio=devicePixelRatio;
 a.width=w*ratio;a.height=h*ratio;c.scale(ratio,ratio);c.direction='ltr';c.font='12px monospace';c.fillStyle='#aeb2bc';
 const data=historyPoints,max=Math.max(1,Math.ceil(Math.max(...data.map(p=>p.rate))*1.1));
 const y=v=>h-28-v/max*(h-46),x=i=>42+i*(w-54)/Math.max(1,data.length-1);
 for(let j=0;j<=4;j++){let v=j*max/4;c.fillText(+v.toFixed(2),1,y(v)+4);c.fillRect(42,y(v),w-54,.27)}
 if(data.length<2){c.textAlign='center';c.fillText('ממתין לדגימות קצב',w/2+15,h/2);return}
 c.beginPath();data.forEach((p,i)=>c.lineTo(x(i),y(p.rate)));c.strokeStyle='#d2fa60';c.lineWidth=2;c.stroke();
 c.lineTo(w-12,y(0));c.lineTo(42,y(0));c.fillStyle='#d2fa6018';c.fill();
 c.fillStyle='#aeb2bc';for(let i of [0,data.length-1]){c.textAlign=i?'right':'left';c.fillText(new Date(data[i].time).toTimeString().slice(0,8),x(i),h-5)}
}
function line(id,k,v){let n=add(el(id),'div','');n.className='line';add(n,'span',k);add(n,'bdi',v);return n}
async function update(){
 if(paused||pending)return;pending=true;
 try{let res=await fetch('/dashboard/status',{cache:'no-store',signal:AbortSignal.timeout(6000)});if(!res.ok)throw Error();
 let d=await res.json(),now=Date.now(),rate=prev&&prev.pod===d.pod&&d.count>=prev.count&&now>prev.time?(d.count-prev.count)*1000/(now-prev.time):null;
 if(rate===null)historyPoints=[];else historyPoints.push({rate,time:now});historyPoints=historyPoints.slice(-60);prev={...d,time:now};
 el('name').textContent=d.component;el('env').textContent=[d.stage,d.task,d.pod].join('  /  ');
 el('clock').textContent='עודכן '+new Date().toLocaleTimeString('he-IL');
 el('health').textContent=d.ready?'● מוכן':'● לא מוכן';el('health').className=d.ready?'':'bad';
 for(let id of ['cards','bars','links','tips','dist'])el(id).replaceChildren();
 let unit=d.video?'פריימים לשנייה':'בקשות לשנייה';
 el('window').textContent=unit+' · עד 60 דגימות אחרונות בדפדפן';plot();
 for(let [k,v] of [[unit,rate===null?'—':rate.toFixed(2)],['הושלמו',d.count],['שגיאות',d.errors],[d.video?'זרמים פעילים':'בטיפול',d.busy]]){
 let a=add(el('cards'),'article','');add(a,'small',k);let num=add(a,'strong',v);if(k==='שגיאות'&&v)num.className='warn'}
 const max=Math.max(...Object.values(d.stages)),slow=Math.max(...d.individual);
 for(let [k,v] of Object.entries(d.stages)){if(v===null)continue;let n=line('bars',k,v.toFixed(2)+' ms'),track=document.createElement('div');track.className='bar'+(v===slow&&v>0?' hot':'');n.insertBefore(track,n.lastChild);add(track,'div','').style.width=100*v/(max||1)+'%'}
 if(!el('bars').childElementCount)add(el('bars'),'p','עדיין אין מדידות');
 el('hist').textContent=d.video?'התפלגות זמן ההסקה':'התפלגות זמן הבקשה';
 let top=Math.max(1,...d.buckets.map(r=>r.count));
 for(let b of d.buckets){let n=add(el('dist'),'div','');n.style.height=85*b.count/top+'%';n.title=b.label+' · '+b.count;if(b.count)add(n,'span',b.count)}
 if(!d.buckets.length)el('dist').textContent='ממתין למדידות';
 for(let [k,v] of Object.entries(d.links))line('links',k,v);
 for(let t of d.tips)add(el('tips'),'p',t);
 if(!d.ready)el('help').open=true;
 }catch(e){prev=null;el('health').textContent='אין תקשורת';el('health').className='bad'}finally{pending=false}}
el('pause').onclick=()=>{paused=!paused;el('pause').textContent=paused?'חידוש עדכונים':'השהיית עדכונים';prev=null;if(!paused)update()};
window.addEventListener('resize',plot);update();setInterval(update,2000)</script></html>"""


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
            "fetch": "Image streamer · שליפת פיקסלים",
            "pre": "הכנת קלט",
            "queue_and_infer": "המתנה והסקה",
            "infer": "הרצת האלגוריתם",
            "post": "עיבוד תוצאות",
            "publish": "שליחה ליעד",
            "total": "משך בקשה כולל",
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
                dict(label=f"{lower} – {upper:g} ms", count=sample.value - prev)
            )
            prev = sample.value
            lower = f"{upper:g}"
        links = {
            "צוות אחראי": os.getenv("AXICON_OWNER", "local"),
            "Image streamer · מקור פיקסלים": os.getenv(
                "AXICON_SOURCE_LABEL", ", ".join(c.sources)
            ),
            "RabbitMQ · תור הודעות": os.getenv("AXICON_BROKER_LABEL", "—"),
            "יעד קצב / P95": os.getenv("AXICON_SLA", "—"),
        }
        ready = worker.ready
        if c.video:
            count = total("axicon_video_frames_total", event="inferred")
            errors = total("axicon_video_frames_total", event="failed")
            busy = total("axicon_video_status", measure="active")
            if worker.started:
                for k, v in worker.summary()["streams"].items():
                    links["Video streamer · " + k] = (
                        "אין פריימים חדשים"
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
                "בדקו טעינת משקולות, זמינות המקור וחיבור לתור. פתחו את לוג האתחול של המופע."
            )
        if errors:
            tips.append(
                "בדקו מזהה בקשה, הרשאות מקור, חלון פיקסלים וגרסת מודל. שחזרו עם נתוני בדיקה בסביבת אינטגרציה."
            )
        tips.append(
            "שליפה איטית? בדקו זמני API והרשאות S3. הסקה איטית? השוו לגודל האצווה ולמשאבים בדוח המחקר."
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
