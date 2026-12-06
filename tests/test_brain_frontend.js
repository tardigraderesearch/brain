// Dependency-free behavioral smoke test; this is not a browser rendering test.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
let now = 0, nextId = 0, draws = 0, fetches = 0;
const rafs = new Map(), timers = new Map(), listeners = new Map();
const context = new Proxy({}, {get: (_, key) => key === 'drawImage' ? () => draws++ : () => {}, set: () => true});
class Element {
  constructor() {this.style={};this.children=[];this.offsetWidth=300;this.textContent='';}
  append(...items) {this.children.push(...items);}
  replaceChildren() {this.children=[];}
  setAttribute() {}
  addEventListener(name, callback) {this[name]=callback;}
  getContext() {return context;}
}
const ids=new Map(), canvas=new Element();
const document={hidden:false,querySelector:selector=>selector==='canvas'?canvas:new Element(),
  getElementById:id=>{if(!ids.has(id))ids.set(id,new Element());return ids.get(id);},
  createElement:()=>new Element(),createTextNode:text=>text,
  addEventListener:(name,callback)=>listeners.set(name,callback)};
const stamp=Date.now()/1000;
let data={points:[{id:'/workspace/a.md',x:.5,y:0,sector:'other'}],sectors:[{id:'other',label:'other',angle:0}],
  agents:[{id:'gpt:test',family:'gpt',color:'#FFFFFF',label:'Test',started:stamp-22*86400,status:'idle',current:'/workspace/a.md',last_tool:'Read'}],
  events:Array.from({length:300},(_,i)=>({t:stamp-i/1000,agent_id:'gpt:test',path:'/workspace/a.md',op:'read'})),built:[],errors:[],ts:stamp};
const sandbox={document,innerWidth:1440,innerHeight:900,devicePixelRatio:1,performance:{now:()=>now},
  Date,Math,Map,Set,JSON,AbortController,console,
  requestAnimationFrame:cb=>{rafs.set(++nextId,cb);return nextId;},cancelAnimationFrame:id=>rafs.delete(id),
  setTimeout:cb=>{timers.set(++nextId,cb);return nextId;},clearTimeout:id=>timers.delete(id),
  addEventListener:()=>{},fetch:async()=>{fetches++;return {ok:true,json:async()=>JSON.parse(JSON.stringify(data))};}};
const flush=()=>new Promise(resolve=>setImmediate(resolve));
function frame(at){now=at;const callbacks=[...rafs.values()];rafs.clear();for(const cb of callbacks)cb(at);}
(async()=>{
  vm.runInNewContext(fs.readFileSync('static/brain.js','utf8'),sandbox);
  await flush();
  const row=ids.get('agents').children[0];
  assert.equal(row.style.opacity,'.45');
  assert.equal(row.children[1].children[1].textContent,'23:59:59');
  assert.match(ids.get('hud').textContent,/600 PARTICLES/);
  for(let i=0;i<120;i++)frame(i*1000/60);
  assert(draws<=60,`30 fps cap exceeded: ${draws}`);
  frame(3000);assert.match(ids.get('hud').textContent,/0 PARTICLES/);
  const poll=[...timers.values()][0];timers.clear();await poll();await flush();
  assert.match(ids.get('hud').textContent,/0 PARTICLES/,'events should not replay');
  document.hidden=true;listeners.get('visibilitychange')();
  assert.equal(rafs.size,0);assert.equal(timers.size,0);
  const before=fetches;frame(5000);assert.equal(fetches,before);
  document.hidden=false;listeners.get('visibilitychange')();await flush();
  assert.equal(fetches,before+1);assert.equal(rafs.size,1);
  console.log('PASS: idle dimming, elapsed cap, 600-particle cap, 30 fps cap, event deduplication, hidden pause, visible resume');
})().catch(error=>{console.error(error);process.exitCode=1;});
