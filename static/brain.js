'use strict';
(() => {
  const canvas = document.querySelector('canvas'), ctx = canvas.getContext('2d');
  const cloud = document.createElement('canvas'), bg = cloud.getContext('2d');
  const $ = id => document.getElementById(id);
  const colors = {hermes:'#FFD400',gpt:'#FFFFFF',claude:'#FF8A00',agy:'#2F8BFF'};
  let data = {points:[],sectors:[],agents:[],events:[],built:[],errors:[]};
  let points = new Map(), nodes = new Map(), particles = [], seen = new Set(), grid = new Map();
  let width=0,height=0,cx=0,cy=0,radius=0,selected=null,lastFrame=0,lastAmbient=0,raf=0,timer=0,inflight=null;
  let cloudKey='',lastPanel=0;
  const removedAt=new Map(), lastOps=new Map();
  const hash = value => {let h=2166136261; for(const ch of value) h=Math.imul(h^ch.charCodeAt(0),16777619); return (h>>>0)/4294967296;};
  const filename = path => (path||'').split('/').pop();
  const elapsed = seconds => {seconds=Number.isFinite(seconds)?Math.min(359999,Math.max(0,Math.floor(seconds))):0;return [Math.floor(seconds/3600),Math.floor(seconds/60)%60,seconds%60].map(n=>String(n).padStart(2,'0')).join(':');};
  const xy = p => ({x:cx+p.x*radius,y:cy+p.y*radius});
  function resize(){
    width=innerWidth;height=innerHeight;
    const dpr=Math.min(devicePixelRatio||1,2), side=document.querySelector('aside').offsetWidth;
    canvas.width=width*dpr;canvas.height=height*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);
    cloud.width=canvas.width;cloud.height=canvas.height;bg.setTransform(dpr,0,0,dpr,0,0);
    cx=(width-side)/2;cy=height*.53;radius=Math.max(45,Math.min((width-side)*.43,height*.40));
    cacheCloud();
  }
  function cacheCloud(){
    bg.clearRect(0,0,width,height);grid=new Map();
    bg.fillStyle='rgba(145,164,181,.25)';
    for(const p of data.points){
      const q=xy(p);bg.fillRect(q.x,q.y,1,1);
      const key=`${Math.floor(q.x/16)},${Math.floor(q.y/16)}`;
      if(!grid.has(key))grid.set(key,[]);grid.get(key).push({p,...q});
    }
    bg.font='9px ui-monospace, monospace';bg.textAlign='center';bg.fillStyle='#536473';
    for(const s of data.sectors){
      const x=cx+Math.cos(s.angle)*radius*1.05,y=cy+Math.sin(s.angle)*radius*.98;
      bg.fillText(s.label.toUpperCase(),x,y);
    }
  }
  function nodePosition(id){const angle=hash(id)*Math.PI*2;return {x:cx+Math.cos(angle)*radius*.97,y:cy+Math.sin(angle)*radius*.88};}
  function burst(event,count=6){
    const p=points.get(event.path),a=nodes.get(event.agent_id);if(!p||!a)return;
    const file=xy(p),agent=nodePosition(a.id),from=event.op==='read'?file:agent,to=event.op==='read'?agent:file;
    for(let i=0;i<count;i++)particles.push({aid:a.id,color:a.color,from,to,born:performance.now()+i*36,duration:800+Math.random()*650,bend:(Math.random()-.5)*50,jitter:Math.random()*6});
    if(particles.length>600)particles.splice(0,particles.length-600);
  }
  function element(tag,text,cls){const el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;return el;}
  function panels(){
    const now=Date.now()/1000,agents=$('agents');agents.replaceChildren();
    const ordered=[],visited=new Set();
    function add(a){if(visited.has(a.id))return;visited.add(a.id);ordered.push(a);for(const child of nodes.values())if(child.parent===a.id)add(child);}
    for(const a of nodes.values())if(!nodes.has(a.parent))add(a);
    for(const a of nodes.values())add(a);
    for(const a of ordered){
      const row=element('div',undefined,'row'+(a.parent?' sub':'')+(selected===a.id?' selected':''));
      if(a.status==='idle')row.style.opacity='.45';
      if(a.gone)row.style.opacity=String(Math.max(0,1-(performance.now()-a.gone)/2000));
      row.tabIndex=0;row.setAttribute('role','button');row.setAttribute('aria-label',`Isolate ${a.label}`);
      const select=()=>{selected=selected===a.id?null:a.id;panels();};row.onclick=select;row.onkeydown=e=>{if(e.key==='Enter'||e.key===' ')select();};
      const name=element('div',undefined,'name'),dot=element('i',undefined,'dot');dot.style.background=a.color;name.append(dot,document.createTextNode(a.label));
      const meta=element('div',undefined,'meta');meta.append(element('span',`${a.family} / ${a.status}`),element('span',elapsed(Math.min(86399,now-a.started))));
      const target=element('div',filename(a.current)||'Awaiting file activity','target');target.title=a.current||'';
      row.append(name,meta,target,element('div',a.last_tool||'—','tool'));agents.append(row);
    }
    if(!ordered.length)agents.append(element('div','No live agents. Waiting for activity.','empty'));
    $('agentCount').textContent=String(data.agents.length).padStart(2,'0');
    const files=$('files');files.replaceChildren();
    for(const b of [...data.built].sort((a,b)=>b.last_t-a.last_t).slice(0,100)){
      const row=element('div',filename(b.path),'build'+(!b.exists?' removed':''));row.title=b.path;
      if(!b.exists)row.style.opacity=String(Math.max(0,.5*(1-(performance.now()-removedAt.get(b.path))/10000)));
      row.append(element('small',`${nodes.get(b.agent_id)?.label||b.agent_id.split(':')[0]} · ${elapsed(now-b.last_t)} ago`));files.append(row);
    }
    if(!data.built.length)files.append(element('div','Files written by agents appear here.','empty'));
    const rate=data.events.filter(e=>now-e.t<60).length;
    $('hud').textContent=`${data.points.length.toLocaleString()} FILES  /  ${data.sectors.length} SECTORS\n${rate} EVENTS/MIN  /  ${particles.length} PARTICLES\nPOLL ${data.ts?new Date(data.ts*1000).toLocaleTimeString():'—'}`;
    $('errors').textContent=data.errors.length?`${data.errors.length} COLLECTOR ERROR${data.errors.length===1?'':'S'}`:'';
    $('errors').title=data.errors.map(e=>`${e.collector}: ${e.error}`).join('\n');
  }
  async function poll(){
    if(document.hidden)return;
    inflight=new AbortController();
    try{
      const response=await fetch('/api/brain',{signal:inflight.signal});if(!response.ok)throw Error(response.status);
      data=await response.json();if(document.hidden)return;
      if(data.clusters){
        data.sectors=data.clusters.map((c,i)=>({id:c.id,label:c.label,angle:(i+.5)*Math.PI*2/data.clusters.length}));
        data.points=data.nodes.map((n,i)=>{const s=data.sectors.find(s=>s.id===n.cluster),r=.35+.45*((i*0.61803398875)%1),a=s.angle+.25*Math.sin(i);return {id:n.id,sector:n.cluster,x:r*Math.cos(a),y:r*Math.sin(a)};});
        data.agents=data.agents.map(a=>({...a,current:a.target}));
      }
      points=new Map(data.points.map(p=>[p.id,p]));
      const builtPaths=new Set(data.built.map(b=>b.path));
      for(const b of data.built){if(!b.exists&&!removedAt.has(b.path))removedAt.set(b.path,performance.now());if(b.exists)removedAt.delete(b.path);}
      for(const path of removedAt.keys())if(!builtPaths.has(path))removedAt.delete(path);
      const key=JSON.stringify([data.points,data.sectors]);if(key!==cloudKey){cloudKey=key;cacheCloud();}
      const current=new Set(data.agents.map(a=>a.id));
      for(const a of data.agents)nodes.set(a.id,{...a,gone:0});
      for(const [id,a]of nodes)if(!current.has(id)&&!a.gone)a.gone=performance.now();
      const nextSeen=new Set();
      for(const e of data.events){lastOps.set(e.agent_id,e.op);const key=JSON.stringify([e.t,e.agent_id,e.path,e.op]);nextSeen.add(key);if(!seen.has(key)&&Date.now()/1000-e.t<120)burst(e);}
      seen=nextSeen;panels();
    }catch(error){if(error.name!=='AbortError')$('errors').textContent='CONNECTION LOST · RETRYING';}
    finally{inflight=null;if(!document.hidden)timer=setTimeout(poll,2000);}
  }
  function glow(x,y,color,size,alpha){
    ctx.globalAlpha=alpha;ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,size*2.7,0,Math.PI*2);ctx.globalAlpha=alpha*.06;ctx.fill();
    ctx.beginPath();ctx.arc(x,y,size*1.6,0,Math.PI*2);ctx.globalAlpha=alpha*.14;ctx.fill();
    ctx.beginPath();ctx.arc(x,y,size,0,Math.PI*2);ctx.globalAlpha=alpha;ctx.fill();ctx.globalAlpha=1;
  }
  function frame(t){
    if(document.hidden){raf=0;return;}raf=requestAnimationFrame(frame);if(t-lastFrame<1000/30)return;lastFrame=t;
    ctx.clearRect(0,0,width,height);ctx.drawImage(cloud,0,0,width,height);
    for(const b of data.built){const p=points.get(b.path);if(p){const q=xy(p);glow(q.x,q.y,nodes.get(b.agent_id)?.color||colors[b.agent_id.split(':')[0]]||'#a1acb9',2,b.exists?.85:Math.max(0,.85*(1-(t-removedAt.get(b.path))/10000)));}}
    for(const [id,a]of nodes){
      const fade=a.gone?Math.max(0,1-(t-a.gone)/2000):1;
      if(!fade){nodes.delete(id);if(selected===id)selected=null;continue;}
      const q=nodePosition(id),target=points.get(a.current),alpha=fade*(a.status==='idle'?.45:1)*(selected&&selected!==id?.15:1);
      if(target){const p=xy(target);ctx.strokeStyle=a.color;ctx.globalAlpha=.17*alpha;ctx.lineWidth=.6;ctx.beginPath();ctx.moveTo(q.x,q.y);ctx.lineTo(p.x,p.y);ctx.stroke();ctx.globalAlpha=1;}
      glow(q.x,q.y,a.color,a.status==='working'?5.5+Math.sin(t/450+hash(id)*6)*.7:5,alpha);
      if(t-lastAmbient>450&&a.status==='working'&&!a.gone&&a.current)burst({agent_id:id,path:a.current,op:lastOps.get(id)||(/write|edit|patch/i.test(a.last_tool)?'write':'read')},1);
    }
    if(t-lastAmbient>450)lastAmbient=t;
    particles=particles.filter(p=>t-p.born<p.duration);
    for(const p of particles){
      if(selected&&p.aid!==selected)continue;
      const u=(t-p.born)/p.duration;if(u<0)continue;
      const dx=p.to.x-p.from.x,dy=p.to.y-p.from.y,len=Math.hypot(dx,dy)||1,curve=Math.sin(u*Math.PI)*p.bend;
      const x=p.from.x+dx*u-dy/len*curve,y=p.from.y+dy*u+dx/len*curve+Math.sin(u*15+p.jitter)*1.4;
      ctx.fillStyle=p.color;ctx.globalAlpha=Math.sin(u*Math.PI)*.9;ctx.fillRect(x,y,1.5,1.5);
    }
    ctx.globalAlpha=1;if(t-lastPanel>1000){lastPanel=t;panels();}
  }
  canvas.addEventListener('mousemove',e=>{
    const gx=Math.floor(e.clientX/16),gy=Math.floor(e.clientY/16);let closest=null,distance=7;
    for(let x=gx-1;x<=gx+1;x++)for(let y=gy-1;y<=gy+1;y++)for(const p of grid.get(`${x},${y}`)||[]){const d=Math.hypot(p.x-e.clientX,p.y-e.clientY);if(d<distance){closest=p;distance=d;}}
    const tip=$('tip');tip.style.display=closest?'block':'none';if(closest){tip.textContent=closest.p.id;tip.style.left=Math.min(e.clientX+12,width-490)+'px';tip.style.left=Math.max(8,parseInt(tip.style.left))+'px';tip.style.top=Math.min(e.clientY+12,height-65)+'px';}
  });
  canvas.addEventListener('mouseleave',()=>{$('tip').style.display='none';});
  canvas.addEventListener('click',e=>{let hit=null;for(const a of nodes.values()){const p=nodePosition(a.id);if(Math.hypot(p.x-e.clientX,p.y-e.clientY)<12)hit=a.id;}selected=selected===hit?null:hit;panels();});
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden){cancelAnimationFrame(raf);raf=0;clearTimeout(timer);inflight?.abort();particles=[];}
    else{lastFrame=0;if(!raf)raf=requestAnimationFrame(frame);if(!inflight)poll();}
  });
  addEventListener('resize',resize);resize();if(!document.hidden){poll();raf=requestAnimationFrame(frame);}
})();
