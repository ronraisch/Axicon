"""Self-contained operator site served by the worker under /dashboard only."""

import os
from secrets import compare_digest
from fastapi import HTTPException, Depends
from fastapi.security import HTTPBasic
from fastapi.responses import HTMLResponse

PAGE = """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Axicon · מצב השירות</title>
<style>
body{margin:0;background:#f2f6f8;color:#152e40;font:16px system-ui}main{max-width:1100px;margin:auto;padding:4vw}
header,.line{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
header{border-bottom:1px solid #cddce1;padding-bottom:15px}b{color:#007968}
section,article{border-radius:15px;background:white;padding:20px;margin:18px 0;box-shadow:0 1px 5px #183c5010}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}article{margin:5px 0}
strong{display:block;font-size:28px;margin-top:9px;direction:ltr;text-align:right}
small{color:#425d6c}h1{margin-bottom:8px}h2{font-size:19px}.line{padding:14px 0;border-bottom:1px solid #e2ebed}
em{font-style:normal;background:#d4f7ee;color:#046551;padding:7px 15px;border-radius:25px}
.bad{background:#ffe7db;color:#8d2600}#bars .line span{min-width:140px}progress{accent-color:#087a71;width:25%}
</style><main><header><b>AXICON &nbsp; / &nbsp; תפעול</b><small id="clock">טוען נתונים</small><em id="health">מתחבר</em></header>
<h1 id="name"></h1><p id="env"></p><div class="cards" id="cards"></div>
<section><h2>מסלול הבקשה</h2><small>זמן ממוצע מאז עליית המופע. שלבים חופפים אינם מצטברים.</small><div id="bars"></div></section>
<section><h2>חיבורים ואחריות</h2><div id="links"></div></section>
<section><h2>איפה להתחיל לבדוק?</h2><div id="tips"></div></section>
<small>המדדים הם של מופע יחיד. להשוואה בין מופעים ולמגמות לאורך זמן יש להשתמש ב־Grafana.</small></main>
<script>
const el=id=>document.getElementById(id),add=(p,t,x)=>{let n=document.createElement(t);n.textContent=x;p.append(n);return n};
let prev=null;
async function update(){
try{let res=await fetch('/dashboard/status',{cache:'no-store'});if(!res.ok)throw Error();
let d=await res.json(),now=Date.now(),fps=prev&&prev.pod===d.pod&&d.count>=prev.count?(d.count-prev.count)*1000/(now-prev.time):null;
prev={...d,time:now};el('name').textContent=d.component;el('env').textContent=[d.stage,d.pod,d.task].join('   ·   ');
el('clock').textContent='עדכון אחרון '+new Date().toLocaleTimeString('he-IL');
el('health').textContent=d.ready?'מוכן':'לא מוכן';el('health').className=d.ready?'':'bad';
for(let id of ['cards','bars','links','tips'])el(id).replaceChildren();
for(let [k,v] of [['קצב לשנייה',fps==null?'—':fps.toFixed(1)],['הושלמו',d.count],['שגיאות',d.errors],['פעילים',d.busy]]){
let c=add(el('cards'),'article','');add(c,'small',k);add(c,'strong',v)}
function line(id,k,v){let n=add(el(id),'div','');n.className='line';add(n,'span',k);add(n,'bdi',v);return n}
for(let [k,v] of Object.entries(d.stages)){let n=line('bars',k,v==null?'ממתין לנתונים':v.toFixed(2)+' ms');let bar=add(n,'progress','');bar.max=Math.max(1,...Object.values(d.stages));bar.value=v||0}
for(let [k,v] of Object.entries(d.links))line('links',k,v);
for(let t of d.tips)add(el('tips'),'p',t)
}catch(e){el('health').textContent='אין תקשורת';el('health').className='bad'}}
update();setInterval(update,4000)</script></html>"""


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
