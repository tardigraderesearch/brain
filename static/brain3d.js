/* Brain v2: standalone WebGL1 renderer. No server or framework dependencies. */
(function () {
  'use strict';
  const COLORS = Object.freeze({hermes:'#FFD400', gpt:'#FFFFFF', claude:'#FF8A00', agy:'#2F8BFF'});
  const MAX_PARTICLES = 600;
  const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
  const mix = (a,b,t) => a.map((v,i)=>v+(b[i]-v)*t);
  const basename = p => String(p || '').split('/').pop();
  function colorFor(family) { return COLORS[family] || '#FFFFFF'; }
  function rgb(hex) { return [1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)/255); }
  function formatElapsed(seconds) {
    const s=Math.max(0,Math.floor(Number(seconds)||0));
    return [Math.floor(s/3600),Math.floor(s/60)%60,s%60].map(v=>String(v).padStart(2,'0')).join(':');
  }
  function dedupeEvents(events, seen) {
    const fresh=[];
    for (const e of events) {
      const key=e.id||JSON.stringify([e.t,e.agent_id,e.path]);
      if (!seen.has(key)) { seen.add(key); fresh.push(e); }
    }
    return fresh;
  }
  function bezierPoint(a,b,c,d,t) {
    const u=1-t;
    return a.map((v,i)=>u*u*u*v+3*u*u*t*b[i]+3*u*t*t*c[i]+t*t*t*d[i]);
  }
  function capParticles(current, added, limit=MAX_PARTICLES) { return current.concat(added).slice(-limit); }
  const standInStarted=Date.now()/1000-125;
  function makeStandIn(now) {
    const clusters=[{id:'vault',label:'Notes vault',kind:'vault',anchor:[0,0,0]},
      {id:'alpha',label:'alpha',kind:'project',anchor:[-3,0.4,0]},
      {id:'beta',label:'beta',kind:'project',anchor:[2.4,0.7,-2]},
      {id:'tools',label:'tools',kind:'project',anchor:[1.6,-0.6,2.8]}];
    const nodes=[],links=[];
    clusters.forEach((c,k)=>{
      for(let i=0;i<(k?30:60);i++) {
        const id=`/${c.id}/${i===0?'README.md':`file-${i}.${k?'js':'md'}`}`;
        nodes.push({id,cluster:c.id,label:basename(id),deg:2+(i%7)});
        if(i) links.push({s:id,t:`/${c.id}/${i<=2?'README.md':`file-${Math.floor((i-1)/2)}.${k?'js':'md'}`}`,kind:k?'import':'wikilink'});
      }
      if(k)links.push({s:`/${c.id}/README.md`,t:'/vault/README.md',kind:'cross'});
    });
    const agents=Object.keys(COLORS).map((family,i)=>({id:family,family,color:COLORS[family],label:['Hermes','Codex','Claude','Antigravity'][i],parent:null,status:'working',started:standInStarted-i*57,elapsed_s:now-standInStarted+i*57,target:nodes[(Math.floor(now/2)+i*37)%150].id,last_tool:i%2?'write_file':'read_file'}));
    const events=agents.map((a,i)=>({t:Math.floor(now/2)*2+i*.01,agent_id:a.id,op:i%2?'write':'read',path:a.target}));
    return {ts:now,unreal_test_running:false,clusters,nodes,links,agents,events,built:agents.filter((_,i)=>i%2).map(a=>({path:`/${clusters[Object.keys(COLORS).indexOf(a.family)].id}/README.md`,agent_id:a.id,first_t:standInStarted+35,last_t:standInStarted+115,exists:true})),errors:[]};
  }
  // Match graphdata.project_anchors, also used by native/model.py. Server-added
  // worktrees may carry legacy placeholder anchors far outside the galaxy.
  function compactClusters(clusters, nodes) {
    const weights=new Map(), groups=[[],[],[],[]], anchors=new Map();
    for(const n of nodes) weights.set(n.cluster,(weights.get(n.cluster)||0)+1);
    for(const c of clusters.filter(c=>c.kind!=='vault').sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)){
      const id=c.id, sum=[...new TextEncoder().encode(id)].reduce((a,b)=>a+b,0);
      const arm=sum%4;
      groups[arm].push(id);
    }
    groups.forEach((names,arm)=>{names.sort((a,b)=>(weights.get(b)||0)-(weights.get(a)||0)||(a<b?-1:a>b?1:0));names.forEach((id,i)=>{
      const radius=1.15+Math.min(3.65,.28*i+.08*arm), angle=arm*Math.PI/2+4*Math.log(radius/1.15);
      anchors.set(id,[radius*Math.cos(angle),.08*Math.sin(i*2.4+arm),radius*Math.sin(angle)]);
    });});
    return clusters.map(c=>({...c,anchor:c.kind==='vault'?[0,0,0]:anchors.get(c.id)}));
  }
  const exported={compactClusters,COLORS,MAX_PARTICLES,colorFor,formatElapsed,dedupeEvents,bezierPoint,capParticles,makeStandIn};
  if(typeof module!=='undefined') module.exports=exported;
  if(typeof document==='undefined')return;

  const $=id=>document.getElementById(id), canvas=$('scene');
  const gl=canvas.getContext('webgl',{alpha:false,antialias:true,powerPreference:'low-power'});
  if(!gl){$('fatal').textContent='WebGL is unavailable. Enable hardware acceleration to view the graph.';return;}
  const vertex=`attribute vec3 position; attribute vec4 color; attribute float size;
    uniform mat4 matrix; uniform float pixelRatio; varying vec4 tint;
    void main(){gl_Position=matrix*vec4(position,1.);gl_PointSize=clamp(size*pixelRatio*6./gl_Position.w,1.,96.);tint=color;}`;
  const fragment=`precision mediump float; varying vec4 tint; uniform float roundPoint;
    void main(){float a=1.;if(roundPoint>0.5){float r=length(gl_PointCoord-vec2(.5))*2.;if(r>1.)discard;a=exp(-r*r*3.)*(1.-smoothstep(.75,1.,r));}gl_FragColor=vec4(tint.rgb,tint.a*a);}`;
  function shader(type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;}
  let program;
  try{program=gl.createProgram();gl.attachShader(program,shader(gl.VERTEX_SHADER,vertex));gl.attachShader(program,shader(gl.FRAGMENT_SHADER,fragment));gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));}
  catch(e){$('fatal').textContent=`WebGL initialization failed: ${e.message}`;return;}
  gl.useProgram(program);
  const attrs=['position','color','size'].map(n=>gl.getAttribLocation(program,n));
  const uniforms=Object.fromEntries(['matrix','pixelRatio','roundPoint'].map(n=>[n,gl.getUniformLocation(program,n)]));
  const buffers={lines:gl.createBuffer(),nodes:gl.createBuffer(),agents:gl.createBuffer(),particles:gl.createBuffer()};
  const capacities={};
  gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.clearColor(.024,.031,.047,1);
  const nodes=new Map(), agents=new Map(), built=new Map(), seen=new Set();
  let clusters=[],links=[],particles=[],eventTimes=[],labels=[],snapshot=null,pollTime=0,pollError='',source='',clusterKey='';
  let paused=false,raf=0,lastFrame=0,lastStep=0,simTime=0,lastAmbient=0,receivedAt=0;
  const camera={yaw:0,pitch:1.45,distance:12,target:[0,0,0],goal:[0,0,0],goalDistance:12};
  let lastInput=performance.now(),matrix=[],dpr=1;
  const viewWidth=()=>Math.max(1,canvas.clientWidth), viewHeight=()=>Math.max(1,canvas.clientHeight);
  const palette=['#8fb8b0','#ba998a','#87a6c9','#b8a675','#b38fb3','#9cb885'];
  function clusterColor(c){if(!c||c.kind==='vault')return rgb('#b8b0d8');return rgb(palette[Math.max(0,clusters.filter(x=>x.kind!=='vault').sort((a,b)=>a.id.localeCompare(b.id)).findIndex(x=>x.id===c.id))%palette.length]);}
  function clusterFor(path){
    let best=clusters.find(c=>c.kind==='vault')||clusters[0],score=0;
    for(const n of nodes.values()){
      let i=0;const a=path.split('/'),b=n.id.split('/');while(i<Math.min(a.length-1,b.length-1)&&a[i]===b[i])i++;
      const length=a.slice(0,i).join('/').length;if(length>score){score=length;best=clusters.find(c=>c.id===n.cluster)||best;}
    }
    for(const c of clusters)if(c.root&&(path===c.root||path.startsWith(c.root+'/'))&&c.root.length>score){best=c;score=c.root.length;}
    for(const c of clusters)if(path.split('/').includes(c.id)&&c.id.length>score){best=c;score=c.id.length;}
    return best;
  }
  const drawable=path=>typeof path==='string'&&!path.split('/').some(p=>['.gemini','.hermes','.codex','.claude'].includes(p));
  const deletedPaths=new Set();
  function ensureNode(id,desc){
    if(nodes.has(id)){if(desc)Object.assign(nodes.get(id),desc);return nodes.get(id);}
    const c=desc?clusters.find(c=>c.id===desc.cluster):clusterFor(id);
    let anchor=c?c.anchor:[0,0,0],angle=Math.atan2(anchor[2],anchor[0])+Math.atan(4), hash=[...id].reduce((h,c)=>Math.imul(h^c.charCodeAt(0),16777619)>>>0,2166136261), random=()=>{hash=(Math.imul(hash,1664525)+1013904223)>>>0;return (hash+.5)/4294967296;}, normal=()=>Math.sqrt(-2*Math.log(random()))*Math.cos(2*Math.PI*random()), along=normal()*.38,across=normal()*.12,p=[anchor[0]+along*Math.cos(angle)-across*Math.sin(angle),anchor[1]+normal()*.04,anchor[2]+along*Math.sin(angle)+across*Math.cos(angle)];
    const n=Object.assign({id,label:basename(id),cluster:c?c.id:'vault',deg:1,p,prev:p.slice(),draw:p.slice(),v:[0,0,0],phase:Math.random()*100,flash:0},desc);
    nodes.set(id,n);return n;
  }
  function apply(data){
    if(!data||!Array.isArray(data.clusters)||!Array.isArray(data.nodes)||!Array.isArray(data.agents))throw Error('Invalid brain contract');
    const now=performance.now();snapshot=data;receivedAt=now;clusters=compactClusters(data.clusters,data.nodes);
    for(const b of data.built||[])if(!b.exists)deletedPaths.add(b.path);else deletedPaths.delete(b.path);
    for(const n of data.nodes)deletedPaths.delete(n.id);
    const visible=path=>drawable(path)&&!deletedPaths.has(path);
    const active=new Set(data.nodes.filter(n=>visible(n.id)).map(n=>n.id));
    // Only the server adds file nodes; events, targets and changed files never invent one.
    for(const n of data.nodes)if(visible(n.id))ensureNode(n.id,n);
    for(const [id,n] of nodes)if(!active.has(id))nodes.delete(id);
    links=(data.links||[]).filter(l=>nodes.has(l.s)&&nodes.has(l.t));
    const agentIds=new Set(data.agents.map(a=>a.id));
    for(const a of data.agents){
      let old=agents.get(a.id);
      if(!old){const p=nodes.has(a.target)?nodes.get(a.target).p.slice():[0,1,0];old={p,touches:[]};agents.set(a.id,old);}
      Object.assign(old,a);old.rgb=rgb(colorFor(a.family));
    }
    for(const id of agents.keys())if(!agentIds.has(id))agents.delete(id);
    for(const id of built.keys())if(!(data.built||[]).some(b=>b.path===id))built.delete(id);
    for(const b of data.built||[]){
      const old=built.get(b.path);
      built.set(b.path,{...b,rgb:agents.get(b.agent_id)?.rgb||old?.rgb||rgb('#FFFFFF'),deletedAt:b.exists?null:(old&&old.deletedAt!=null?old.deletedAt:now)});
    }
    for(const e of dedupeEvents(data.events||[],seen)){
      const a=agents.get(e.agent_id);if(!a)continue;
      a.touches.push(e.path);a.touches=a.touches.slice(-10);
      spawn(e,4+Math.floor(Math.random()*5),now);eventTimes.push(e.t);
    }
    // Retain dedupe keys for the rolling event window, plus a safety margin.
    if(seen.size>20000){const keep=new Set((data.events||[]).map(e=>JSON.stringify([e.t,e.agent_id,e.path])));for(const k of seen){if(seen.size<=10000)break;if(!keep.has(k))seen.delete(k);}}
    eventTimes=eventTimes.filter(t=>t>(data.ts||Date.now()/1000)-60);
    const key=JSON.stringify(clusters.map(c=>[c.id,c.anchor]));
    if(key!==clusterKey){clusterKey=key;rebuildLabels();fit();}
    paused=pauseTests&&!!data.unreal_test_running;updateHUD();syncLoop();
  }
  function spawn(e,count,now){
    const a=agents.get(e.agent_id),n=nodes.get(e.path);if(!a||!n||e.ok===false||e.activity_only||!['read','write'].includes(e.op))return;
    const add=[];
    for(let i=0;i<count;i++)add.push({agent:a.id,node:n.id,op:e.op,start:now+i*55,duration:1000+Math.random()*800,bend:[(Math.random()-.5)*1.1,.5+Math.random()*.8,(Math.random()-.5)*1.1],color:a.rgb});
    particles=capParticles(particles,add);
  }
  function rebuildLabels(){ $('labels').replaceChildren();labels=clusters.map(c=>{const el=document.createElement('div');el.className='cluster-label';el.textContent=c.label;el.addEventListener('dblclick',()=>focus(c.anchor,3.5));$('labels').append(el);return {c,el};}); }
  function fit(){
    const radius=Math.max(2,...clusters.map(c=>Math.hypot(c.anchor[0],c.anchor[2])))+.8;
    const points=clusters.map(c=>c.anchor).concat([...nodes.values()].map(n=>n.p),[[radius,0,0],[-radius,0,0],[0,0,radius],[0,0,-radius]]);if(!points.length)return;
    const lo=[0,1,2].map(i=>Math.min(...points.map(p=>p[i]))),hi=[0,1,2].map(i=>Math.max(...points.map(p=>p[i])));
    camera.goal=mix(lo,hi,.5);
    const cy=Math.cos(camera.yaw),sy=Math.sin(camera.yaw),cp=Math.cos(camera.pitch),sp=Math.sin(camera.pitch);
    const right=[cy,0,-sy],up=[-sy*sp,cp,-cy*sp],back=[sy*cp,sp,cy*cp];
    const tanY=Math.tan(.45),tanX=tanY*viewWidth()/viewHeight();
    let distance=3;
    for(const p of points){const q=p.map((v,i)=>v-camera.goal[i]),dot=v=>q.reduce((s,x,i)=>s+x*v[i],0);
      distance=Math.max(distance,dot(back)+Math.max((Math.abs(dot(right))+.75)/tanX,(Math.abs(dot(up))+.75)/tanY));}
    camera.goalDistance=distance*1.1;camera.fitDistance=camera.goalDistance;lastInput=performance.now();
  }
  function focus(p,d){camera.goal=p.slice();camera.goalDistance=d;lastInput=performance.now();}
  function step(now){simTime=now;}
  const familyName={hermes:'Hermes',gpt:'Codex',claude:'Claude',agy:'Antigravity'};
  const ago=s=>s==null?'?':s<60?`${Math.max(0,Math.floor(s))}s`:s<3600?`${Math.floor(s/60)}m`:`${Math.floor(s/3600)}h${Math.floor(s%3600/60)}m`;
  const num=v=>Number.isFinite(v)?v.toFixed(1):'?';
  const clock=t=>t?new Date(t*1000).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}):'--:--';
  const acked=new Set();let selected=null,hudSignature='',pauseTests=false,rotating=false;
  function add(parent,tag,text,cls){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;parent.append(e);return e;}
  function detail(title,row){$('detail-title').textContent=title;$('detail-body').textContent=typeof row==='string'?row:JSON.stringify(row,null,2);if(!$('detail').open)$('detail').showModal();}
  $('close-detail').onclick=()=>$('detail').close();
  function agentDetail(a){selected=a.id;detail(`${a.label} · ${a.lane||'Unknown lane'}`,{model:a.model||'Model not reported',state:a.state||a.status,action:a.action||a.command,task:a.task,cwd:a.cwd,target:a.target,updated:clock(a.last_evidence),tokens:a.tokens,recent_files:(snapshot.events||[]).filter(e=>e.agent_id===a.id&&e.path).slice(-12),result:(snapshot.receipts||[]).filter(r=>r.agent_id===a.id).slice(-3)});}
  function line(parent,text,cls,row){const e=add(parent,row?'button':'p',text,`line ${cls||''}`);e.title=text;if(row)e.dataset.key=row.id||row.path||text;if(row)e.onclick=()=>detail(text,row);return e;}
  function bar(parent,value,color){const e=add(parent,'div',null,'bar');e.style.setProperty('--color',color);e.style.setProperty('--used',`${clamp(value||0,0,100)}%`);add(e,'i');}
  function wave(parent,a){const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 100 50');svg.setAttribute('aria-label','Activity over the last two minutes');const vals=a.activity?.values||[];let d='M0 49';vals.forEach((v,i)=>{const x=(i+1)*100/Math.max(1,vals.length);d+=`H${x.toFixed(1)}V${(49-clamp(v,0,1)*46).toFixed(1)}`;});const grid=document.createElementNS(ns,'path');grid.setAttribute('d','M0 25H100M25 0V50M50 0V50M75 0V50');grid.setAttribute('stroke','#23364b');svg.append(grid);const path=document.createElementNS(ns,'path');path.setAttribute('d',d);path.setAttribute('fill','none');path.setAttribute('stroke',colorFor(a.family));svg.append(path);parent.append(svg);}
  function updateHUD(){
    const age=pollTime?(Date.now()-pollTime)/1000:0;
    $('source').textContent=source||'Connecting to /api/brain';
    $('errors').textContent=pollError?`Connection lost · ${pollError} · retrying`:snapshot?.errors?.map(e=>`${e.collector}: ${e.error}`).join(' · ')||'';
    if(!snapshot)return;
    const now=(snapshot.ts||Date.now()/1000)+(performance.now()-receivedAt)/1000,m=snapshot.mission||{};
    $('counts').textContent=`${nodes.size} nodes · ${links.length} links · ${agents.size} agents`;
    $('poll').textContent=`${(snapshot.events||[]).filter(e=>e.t>now-60).length} events/min · last poll ${age.toFixed(1)}s ago`;
    $('pause').textContent=snapshot.unreal_test_running?(paused?'Graph paused · Unreal test running':'Unreal test running'):'';
    const needs=(m.needs||snapshot.needs_you||[]).filter(n=>!acked.has(n.id));
    $('map-needs').textContent=$('needs-title').textContent=`NEEDS YOU · ${needs.length||'nothing'}`;
    // Retain focus and scroll position between timer ticks; only countdown text changes.
    for(const el of document.querySelectorAll('[data-next]'))el.textContent=el.dataset.enabled==='false'?'paused':el.dataset.next==='?'?'next ?':`${el.dataset.estimated==='true'?'~':''}${formatElapsed(Number(el.dataset.next)-now)}`;
    const sig=JSON.stringify([snapshot,Array.from(acked)]);if(sig===hudSignature)return;hudSignature=sig;
    const retained=['agents','built','crons','needs','activity','tokens'].map(id=>[id,$(id).scrollTop]);
    const focusKey=document.activeElement?.dataset.key;
    const machine=m.machine||{},budget=machine.budget||{},cost=m.cost||{};
    $('machine').replaceChildren();
    line($('machine'),`RAM gate: ${num(budget.free_ram)} GB free of ${num(budget.total||machine.mem_total_gb)} · reserved ${num(budget.reserved)} · OS avail ${num(machine.mem_available_gb)}`);
    bar($('machine'),budget.total?100*(1-budget.free_ram/budget.total):0,'#78c8ff');
    line($('machine'),`VRAM gate: ${num(budget.free_vram)} GB free · used ${num(budget.vram_used)} · reserved ${num(budget.vram_reserved)}`);
    for(const [key,label] of [['home','home'],['data','data']]){const disk=machine.disk?.[key];line($('machine'),`Disk free · ${label} ${disk?.free_gb??snapshot.usage?.disk?.[key+'_gb']??'?'} GB`);if(disk)bar($('machine'),100*(1-disk.free_gb/disk.total_gb),'#8c9bb0');}
    line($('machine'),`ADMISSION QUEUE · ${(machine.rows||[]).length}`,'dim');
    if(machine.error)line($('machine'),machine.error,'warn');
    if(!machine.rows?.length)line($('machine'),'Gate: nothing running or waiting','dim');
    for(const r of machine.rows||[])line($('machine'),`${r.state} ${r.name} · ${r.kind} · ${num(r.now_gb)}/${num(r.ram_gb)} GB · ${ago(r.seconds)} · ${r.reason||''}`,r.state==='RUN'?'ok':'warn',r);
    $('usage').replaceChildren();
    const usage=snapshot.usage||{}, agy=usage.agy||{};
    const plans=[['Claude',usage.claude,'claude'],['Codex',usage.codex,'gpt'],['Antigravity · Gemini models',agy.pools?.gemini,'agy'],['Antigravity · Claude/GPT models',agy.pools?.claude_gpt,'agy']];
    const duration=seconds=>{const hours=Math.ceil(Math.max(0,seconds)/3600);return `${Math.floor(hours/24)}d ${hours%24}h`;};
    for(const [label,plan,id] of plans){const row=add($('usage'),'div');if(id==='agy' && agy.age_s>7200)row.style.opacity='.5';
      add(row,'p',label+(id==='agy' && agy.age_s!=null?` · as of ${Math.floor(agy.age_s/3600)}h ago`:''));
      for(const [key,name] of [['weekly','Weekly'],['five_hour','5-hour']]){const w=plan?.[key],left=w?.left,color=left!=null&&left<=10?'#ff786e':colorFor(id);add(row,'p',`${name} · ${left==null?'n/a':num(left)+'% left'}${w?.resets_at!=null?' · resets in '+duration(w.resets_at-Date.now()/1000):''}`);bar(row,left,color);}}

    $('tokens').replaceChildren();if(cost.tokens?.length)line($('tokens'),'Tokens per agent (from transcripts)','dim');
    for(const t of cost.tokens||[])line($('tokens'),`${t.lane||t.task||t.id} · ${familyName[t.family]||t.family} · ${t.model||'?'} · ${t.tokens?.in||0} in · ${t.tokens?.out||0} out`,'',t);
    $('needs').replaceChildren();for(const n of needs){const row=add($('needs'),'div');row.style.display='flex';const b=line(row,n.text,n.level||'warn',n);b.style.flex='1';const clear=add(row,'button','clear');clear.setAttribute('aria-label',`Clear locally: ${n.text}`);clear.onclick=()=>{acked.add(n.id);updateHUD();};}
    $('activity-title').textContent=`ACTIVITY · newest first · ${(m.log||[]).length} in 24h`;$('activity').replaceChildren();for(const r of m.log||[])line($('activity'),`${clock(r.t)} ${r.text}`,r.level==='fail'?'fail':r.kind==='handback'?'handback':r.kind==='watch'?'dim':'ok',r);
    $('agents-title').textContent=`AGENTS · ${agents.size}`;const scroll=$('agents').scrollTop;$('agents').replaceChildren();
    for(const a of agents.values()){const row=add($('agents'),'button',null,`card agent ${['cancelled','finished','failed'].includes(a.state)?'ended':''}`);row.style.setProperty('--color',colorFor(a.family));row.dataset.key=a.id;row.onclick=()=>agentDetail(a);const text=add(row,'div');add(text,'p',`${a.label} · ${a.lane||'Unknown lane'}`,'agent-name');add(text,'p',a.model||'Model not reported','dim');add(text,'p',a.action||a.command||a.last_tool||'No action reported');add(text,'p',`${(a.state||a.status||'unknown').toUpperCase()} · update ${ago(now-a.last_evidence)} ago`,'state');wave(row,a);}
    $('agents').scrollTop=scroll;
    $('files-title').textContent=`CHANGED FILES · ${built.size}`;$('built').replaceChildren();for(const b of [...built.values()].sort((a,b)=>b.last_t-a.last_t))line($('built'),`${b.exists?'':'deleted · '}${basename(b.path)} · ${agents.get(b.agent_id)?.label||b.agent_id} · ${ago(now-b.last_t)} ago`,'built',b);
    const crons=m.crons?.rows||snapshot.crons||[];$('crons-title').textContent=`CRONS · ${crons.length}`;$('crons').replaceChildren();if(m.crons?.errors?.length)line($('crons'),`Unavailable: ${m.crons.errors.join(', ')}`,'warn');
    for(const c of crons){const row=add($('crons'),'button',null,'card');row.dataset.key=c.id;row.onclick=()=>detail(c.name||c.id,c);add(row,'p',`${c.owner||''} · ${c.name||c.id}`);add(row,'p',`${c.model||'?'} / ${(c.provider||'?').replace('claude-subscription-directsdk-experimental','Claude subscription')}`,'dim');const p=add(row,'p',`${c.schedule||'?'} · `,c.status==='failed'||c.status==='error'?'fail':'dim');const count=add(p,'span',c.enabled===false?'paused':c.next==null?'next ?':`${c.estimated?'~':''}${formatElapsed(c.next-now)}`);count.dataset.next=c.next??'?';count.dataset.enabled=c.enabled;count.dataset.estimated=!!c.estimated;p.append(document.createTextNode(` · last ${clock(c.last)} ${c.running?'RUNNING':c.status||'unknown'}`));}
    const worktrees=m.worktrees||[];$('board-title').textContent=`WORKTREES · ${worktrees.length} · review trunk ${m.trunk?.ahead_main??'?'} ahead of main${m.trunk?.last?' · tip: '+m.trunk.last.subject:''}`;
    const offsets=[...$('columns').children].map(e=>e.scrollTop);$('columns').replaceChildren();
    const columns=['queued','working',...(worktrees.some(c=>c.column==='waiting')?['waiting']:[]),'review','merge-ready','merged'];
    $('columns').style.setProperty('--columns',columns.length);
    columns.forEach((col,i)=>{const list=worktrees.filter(c=>c.column===col).sort((a,b)=>a.admission&&b.admission?a.admission.order-b.admission.order:a.admission?-1:b.admission?1:Math.max(b.last?.t||0,b.handback?.t||0,b.brief_t||0)-Math.max(a.last?.t||0,a.handback?.t||0,a.brief_t||0));const column=add($('columns'),'div',null,'column');column.style.setProperty('--color',({queued:'#8c96a5',working:'#78dc96',waiting:'#ffc86e',review:'#82afff','merge-ready':'#6ee1d7',merged:'#788291'})[col]);add(column,'h2',`${col.toUpperCase()} · ${list.length}`);for(const c of list){const row=add(column,'button',null,'card');if(c.agent)row.style.setProperty('--color',colorFor(c.agent.family));row.dataset.key=c.id;row.onclick=()=>detail(c.name||c.id,c);const a=c.admission;if(a){for(const s of [`${a.state==='RUN'?'slot ':'#'}${a.position} · ${c.name||c.id}`,`${a.kind} · priority ${a.prio}`,`${a.state==='RUN'?'reserved':'needs'} ${a.ram_gb} GB RAM · ${num(a.budget?.free_ram)} free`,`VRAM ${a.vram_gb} GB · ${num(a.budget?.free_vram)} free`,`${a.state==='RUN'?'running':'waited'} ${ago(a.seconds)}`])add(row,'p',s);}else{add(row,'p',`${c.id} · +${c.ahead||0} ahead${c.disk_gb!=null?' · '+num(c.disk_gb)+' GB own':''}`);add(row,'p',c.task||'(no brief)');add(row,'p',c.agent?`${familyName[c.agent.family]||c.agent.family}: ${c.agent.action||c.agent.state}`:c.why||'no worker','dim');add(row,'p',c.verdict?`${c.verdict.word} · ${c.verdict.blockers||0} blockers${c.verdict.stale?' · stale':''}`:c.last?`last: ${c.last.subject} · ${ago(now-c.last.t)} ago`:'no commits',c.verdict?'warn':'dim');add(row,'p',c.handback&&!c.handback.empty?`hand-back ${ago(now-c.handback.t)} ago · ${c.handback.line||c.handback.title}`:'no hand-back','handback');}}column.scrollTop=offsets[i]||0;});
    for(const [id,top] of retained)$(id).scrollTop=top;
    if(focusKey){const target=[...document.querySelectorAll('[data-key]')].find(e=>e.dataset.key===focusKey);target?.focus({preventScroll:true});}
  }
  $('fit').onclick=()=>fit();$('rotate').onclick=()=>{rotating=!rotating;$('rotate').setAttribute('aria-pressed',rotating);};
  $('pause-toggle').onclick=()=>{pauseTests=!pauseTests;$('pause-toggle').setAttribute('aria-pressed',pauseTests);$('pause-toggle').textContent=`Pause during Unreal tests: ${pauseTests?'ON':'OFF'}`;paused=pauseTests&&!!snapshot?.unreal_test_running;syncLoop();updateHUD();};
  // Column-major view/projection matrix, built directly from the orbit basis.
  function cameraMatrix(){
    const cy=Math.cos(camera.yaw),sy=Math.sin(camera.yaw),cp=Math.cos(camera.pitch),sp=Math.sin(camera.pitch);
    const right=[cy,0,-sy],up=[-sy*sp,cp,-cy*sp],back=[sy*cp,sp,cy*cp];
    const eye=camera.target.map((v,i)=>v+back[i]*camera.distance),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
    const f=1/Math.tan(.45),aspect=viewWidth()/viewHeight(),near=.02,far=1000,A=(far+near)/(near-far),B=2*far*near/(near-far);
    const m=[];for(let i=0;i<3;i++)m.push(f/aspect*right[i],f*up[i],A*back[i],-back[i]);
    m.push(-f/aspect*dot(right,eye),-f*dot(up,eye),-A*dot(back,eye)+B,dot(back,eye));return m;
  }
  function project(p){const m=matrix,w=m[3]*p[0]+m[7]*p[1]+m[11]*p[2]+m[15];if(w<=0)return null;return [(m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12])/w*viewWidth()/2+viewWidth()/2,viewHeight()/2-(m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13])/w*viewHeight()/2];}
  function drawBuffer(name,data,mode,round){
    gl.bindBuffer(gl.ARRAY_BUFFER,buffers[name]);const array=new Float32Array(data);
    if(!capacities[name]||array.byteLength>capacities[name]){capacities[name]=Math.max(array.byteLength,256)*2;gl.bufferData(gl.ARRAY_BUFFER,capacities[name],gl.DYNAMIC_DRAW);}
    gl.bufferSubData(gl.ARRAY_BUFFER,0,array);
    attrs.forEach((a,i)=>{gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,[3,4,1][i],gl.FLOAT,false,32,[0,12,28][i]);});
    gl.uniform1f(uniforms.roundPoint,round);gl.drawArrays(mode,0,data.length/8);
  }
  let labelTime=0;
  function mapText(now){
    if(now-labelTime<500)return;labelTime=now;
    for(const el of $('labels').querySelectorAll('.map-text'))el.remove();
    const occupied=[],w=viewWidth(),h=viewHeight();
    function label(text,p,cls=''){
      const xy=project(p);if(!xy||xy[0]<0||xy[0]>w||xy[1]<0||xy[1]>h)return;
      const x=clamp(xy[0]+8,8,Math.max(8,w-Math.min(260,text.length*6))),y=clamp(xy[1]-16,50,h-40),box=[x,y,x+Math.min(260,text.length*6),y+16];
      if(occupied.some(b=>x<b[2]&&box[2]>b[0]&&y<b[3]&&box[3]>b[1]))return;
      occupied.push(box);const el=add($('labels'),'div',text.length>44?text.slice(0,43)+'…':text,'map-text '+cls);el.style.left=x+'px';el.style.top=y+'px';
    }
    for(const a of agents.values())if(a.id===selected||['failed','lost'].includes(a.state))label(`${a.state==='lost'?'LOST CONTACT · ':a.state==='failed'?'FAILED · ':''}${a.task||a.label}`,a.p,'agent-label');
    if(camera.distance<camera.fitDistance/2){const recent=new Map((snapshot?.events||[]).map(e=>[e.path,e.t]));for(const n of [...nodes.values()].sort((a,b)=>(recent.get(b.id)||0)-(recent.get(a.id)||0)).slice(0,150))label(n.label,n.draw);}
  }
  function render(now,dt){
    dpr=Math.min(devicePixelRatio||1,1.5);const w=Math.round(viewWidth()*dpr),h=Math.round(viewHeight()*dpr);
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    gl.viewport(0,0,Math.round(viewWidth()*dpr),h);
    const smooth=1-Math.exp(-dt*4);camera.target=mix(camera.target,camera.goal,smooth);camera.distance+=(camera.goalDistance-camera.distance)*smooth;
    if(rotating)camera.yaw+=dt*.035;
    matrix=cameraMatrix();gl.uniformMatrix4fv(uniforms.matrix,false,new Float32Array(matrix));gl.uniform1f(uniforms.pixelRatio,dpr);gl.clear(gl.COLOR_BUFFER_BIT);
    const t=clamp((now-simTime)/(1000/15),0,1);
    const points=[],lineData=[],agentData=[],particleData=[];
    for(const n of nodes.values()){
      n.draw=mix(n.prev,n.p,t);let color=clusterColor(clusters.find(c=>c.id===n.cluster));
      const b=built.get(n.id);if(b){const fade=b.exists?1:clamp(1-(now-b.deletedAt)/2000,0,1);color=mix(color,b.rgb,fade*.85);}
      if(n.flash>now)color=mix(color,n.flashColor,(n.flash-now)/650);
      const opacity=b&&!b.exists?clamp(1-(now-b.deletedAt)/2000,0,1):1;
      points.push(...n.draw,...color,.85*opacity,1.4);
    }
    for(const l of links){const a=nodes.get(l.s),b=nodes.get(l.t),c=clusterColor(clusters.find(c=>c.id===a.cluster)),alpha=l.kind==='cross'?.005:.002;lineData.push(...a.draw,...c,alpha,1,...b.draw,...c,alpha,1);}
    for(const a of agents.values()){
      const index=[...agents.keys()].indexOf(a.id),angle=index/Math.max(1,agents.size)*Math.PI*2;
      const radius=Math.max(2,...clusters.map(c=>Math.hypot(c.anchor[0],c.anchor[2])))+.8;
      a.p=[Math.cos(angle)*radius,0,Math.sin(angle)*radius];
      for(const id of new Set([...a.touches,a.target])){const n=nodes.get(id);if(n)lineData.push(...a.p,1,1,1,.16,1,...n.draw,1,1,1,.05,1);}
      agentData.push(...a.p,...a.rgb,a.status==='working'?1:.45,34,...a.p,...a.rgb,1,12);
    }

    particles=particles.filter(p=>{
      const a=agents.get(p.agent),n=nodes.get(p.node);if(!a||!n)return false;
      const u=(now-p.start)/p.duration;if(u<0)return true;if(u>=1){n.flash=now+650;n.flashColor=p.color;return false;}
      const from=p.op==='write'?a.p:n.draw,to=p.op==='write'?n.draw:a.p;
      const b=mix(from,to,.33).map((v,i)=>v+p.bend[i]),c=mix(from,to,.66).map((v,i)=>v+p.bend[i]);
      particleData.push(...bezierPoint(from,b,c,to,u),...p.color,.9,7);return true;
    });
    drawBuffer('lines',lineData,gl.LINES,0);drawBuffer('nodes',points,gl.POINTS,0);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE);drawBuffer('agents',agentData,gl.POINTS,1);drawBuffer('particles',particleData,gl.POINTS,1);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    mapText(now);
    for(const {c,el} of labels){const pos=project(c.anchor.map((v,i)=>v+(i===1?-.85:0)));el.hidden=!pos||camera.distance>camera.fitDistance/1.35||camera.distance<camera.fitDistance/5;if(pos){el.style.left=`${pos[0]}px`;el.style.top=`${pos[1]}px`;}}
  }
  function frame(now){
    raf=0;if(document.hidden||paused)return;
    if(now-lastFrame>=1000/30){const dt=Math.min(.1,(now-lastFrame)/1000||.033);lastFrame=now;if(now-lastStep>=1000/15){step(now);lastStep=now;}render(now,dt);}
    raf=requestAnimationFrame(frame);
  }
  function syncLoop(){
    if(document.hidden||paused){if(raf)cancelAnimationFrame(raf);raf=0;}
    else if(!raf){const now=performance.now();lastFrame=now;lastStep=now;simTime=now;raf=requestAnimationFrame(frame);}
  }
  document.addEventListener('visibilitychange',syncLoop);
  const pointers=new Map();let gesture=null;
  function gestureState(){const p=[...pointers.values()];return {x:p.reduce((s,v)=>s+v.x,0)/p.length,y:p.reduce((s,v)=>s+v.y,0)/p.length,d:p.length>1?Math.hypot(p[0].x-p[1].x,p[0].y-p[1].y):0};}
  canvas.addEventListener('contextmenu',e=>e.preventDefault());
  canvas.addEventListener('pointerdown',e=>{pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});gesture={...gestureState(),startX:e.clientX,startY:e.clientY,moved:pointers.size>1};canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{if(!pointers.has(e.pointerId))return;pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});const next=gestureState(),dx=next.x-gesture.x,dy=next.y-gesture.y;
    if(next.d&&gesture.d)camera.goalDistance=clamp(camera.goalDistance*gesture.d/next.d,.6,300);
    const scale=camera.distance*.9/viewHeight();camera.goal[0]-=dx*Math.cos(camera.yaw)*scale+dy*Math.sin(camera.yaw)*scale;camera.goal[2]+=dx*Math.sin(camera.yaw)*scale-dy*Math.cos(camera.yaw)*scale;
    Object.assign(gesture,next,{moved:gesture.moved||Math.hypot(e.clientX-gesture.startX,e.clientY-gesture.startY)>5});});
  function release(e){if(e.type==='pointerup'&&gesture&&!gesture.moved){const r=canvas.getBoundingClientRect();let best=null,distance=24;for(const a of agents.values()){const p=project(a.p);if(p){const d=Math.hypot(p[0]-(e.clientX-r.left),p[1]-(e.clientY-r.top));if(d<distance){best=a;distance=d;}}}if(best)agentDetail(best);}
    pointers.delete(e.pointerId);gesture=pointers.size?{...gestureState(),moved:true}:null;}
  for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,release);
  canvas.addEventListener('wheel',e=>{e.preventDefault();camera.goalDistance=clamp(camera.goalDistance*Math.exp(e.deltaY*.001),.6,300);},{passive:false});
  document.addEventListener('keydown',e=>{if($('detail').open||e.target.closest('button,input,textarea'))return;if(e.key.toLowerCase()==='f')fit();if(e.code==='Space'){e.preventDefault();$('rotate').click();}});
  window.addEventListener('resize',fit);
  async function getJSON(url){const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),1800);try{const res=await fetch(url,{cache:'no-store',signal:controller.signal});if(!res.ok)throw Error(`${url}: HTTP ${res.status}`);return await res.json();}finally{clearTimeout(timeout);}}
  let polling=false;
  async function poll(){
    if(polling)return;polling=true;
    try{
      let data;pollError='';
      {
        try{data=await getJSON('/api/brain');source='LIVE /api/brain';}catch(e){pollError=e.message;}
      }
      if(!data)throw Error(pollError||'No live snapshot available');
      pollTime=Date.now();apply(data);
    }catch(e){pollError=e.message;updateHUD();}finally{polling=false;}
  }
  setInterval(poll,2000);setInterval(updateHUD,1000);poll();
})();
