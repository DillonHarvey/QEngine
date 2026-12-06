// Dependency-free UI regression smoke test. Run from repository root:
//   node tests/test_dashboard_ui.js
// Uses simulated DOM/canvas/SSE; does not replace real browser or GPU testing.
"use strict";
const fs=require("node:fs");
const path=require("node:path");
const assert=require("node:assert/strict");
const html=fs.readFileSync(path.join(__dirname,"..","server","dashboard.html"),"utf8");
let passed=0;
function check(condition,label){assert.ok(condition,label);passed++;console.log("PASS "+label)}
(async()=>{

const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
check(ids.length===new Set(ids).size,"Unique HTML IDs");
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
check(scripts.length===1,"Self-contained dashboard script");
const script=scripts[0][1];
const byId=new Map(),translated=[],series=[],ranges=[],links=[];
const canvasOps=[];
const context=new Proxy({createLinearGradient:()=>({addColorStop(){}})},{
  get(o,k){if(k in o)return o[k];return (...args)=>{if(args.some(x=>typeof x==="number"&&!Number.isFinite(x)))throw Error("Non-finite canvas coordinate");canvasOps.push(k)}},
  set(o,k,v){o[k]=v;return true}
});
class Element{
  constructor(attrs={}){this.attrs={...attrs};this.dataset={};for(const [k,v] of Object.entries(attrs))if(k.startsWith("data-"))this.dataset[k.slice(5).replace(/-([a-z])/g,(_,c)=>c.toUpperCase())]=v;this.style={};this.hidden=false;this.disabled=false;this.textContent="";this.innerHTML="";this.events={};this.clientWidth=800;this.clientHeight=270;this.value="all";this.open=false}
  setAttribute(k,v){this.attrs[k]=String(v)}
  getAttribute(k){return this.attrs[k]??null}
  removeAttribute(k){delete this.attrs[k];if(k==="data-theme")delete this.dataset.theme}
  addEventListener(k,fn){this.events[k]=fn}
  getContext(){return context}
  getBoundingClientRect(){return {left:0,top:0,width:this.clientWidth,height:this.clientHeight}}
  showModal(){this.open=true}
  close(){this.open=false}
  focus(){this.focused=true}
}
for(const m of html.matchAll(/<([a-z][\w-]*)\b([^<>]*)>/gi)){
  const attrs=Object.fromEntries([...m[2].matchAll(/([\w-]+)="([^"]*)"/g)].map(a=>[a[1],a[2]]));
  const el=new Element(attrs);
  if(attrs.id)byId.set(attrs.id,el);
  if(attrs["data-i18n"])translated.push(el);
  if(attrs["data-series"])series.push(el);
  if(attrs["data-range"])ranges.push(el);
  if(m[1]==="a"&&attrs.href?.startsWith("#"))links.push(el);
}
const get=id=>{if(!byId.has(id))throw Error("Missing element "+id);return byId.get(id)};
const root=new Element({"data-theme":"dark"}),storage=new Map(),winEvents={};
const document={getElementById:get,documentElement:root,querySelectorAll:q=>q==="[data-i18n]"?translated:q==="[data-series]"?series:q==="[data-range]"?ranges:q==="#nav a"?links:[]};
const window={devicePixelRatio:2,location:{hash:""},addEventListener:(k,fn)=>{winEvents[k]=fn},matchMedia:()=>({addEventListener(){}})};
const localStorage={getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,v)};
let stream,requests=[],responseMode="success";
class EventSource{constructor(url){this.url=url;stream=this}}
class ResizeObserver{observe(){}}
const fetch=async(url,opts)=>{requests.push([url,opts.method]);if(responseMode==="network")throw Error("Network down");return {ok:responseMode!=="http",json:async()=>({ok:responseMode==="success"})}};
const getComputedStyle=()=>({getPropertyValue:k=>k==="--line"?"#293744":"#46d8c2"});
const timers=[];
new Function("document","window","localStorage","EventSource","ResizeObserver","fetch","getComputedStyle","setInterval",script)(document,window,localStorage,EventSource,ResizeObserver,fetch,getComputedStyle,fn=>timers.push(fn));
const emit=s=>stream.onmessage({data:JSON.stringify(s)});
const now=Math.floor(Date.now()/1000);
const counters={requests:20,errors:1,prompt_tokens:100000,cached_tokens:90000,prefill_tokens:10000,prefill_s:2,gen_tokens:3000,decode_s:20,images:0,image_tokens:0,energy_j:3600000,uptime_s:3600,cache_src:{ram:12,disk:4,none:4}};
const records={peak_tok_s:220,max_agents:3,longest_context:1000000};
const job={label:'<script>alert("x")</script>',state:"decode",slot:0,prompt:100000,cached:90000,gen:45,prefill_tok:10000,prefill_tps:5000,tps_now:210,tps:200,age_s:30};
const snapshot={name:"Qwen test fixture",version:"test",build:"abc",time:now,runs:2,rate:{tok_s_1:220.5,tok_s_10:208.3,tok_s_60:199,step_ms:8.4,tokens_per_step:2.5},
  session:counters,global:{...counters,requests:50},records,session_records:records,
  jobs:[job,{label:"Queued request",state:"queued",slot:-1,prompt:400,gen:0,wait_s:2,age_s:2},{label:"Prefill request",state:"prefill",slot:1,prompt:500,gen:0,elapsed_s:1,age_s:1}],
  ended:[{...job,label:"Just finished"}],recent:[{...job,label:"Done",error:"<img src=x onerror=alert(1)>",t:now-5}],
  engine:{pool_tokens:1000000,max_context:1000000,slots:[{off:0,cap:600000,pos:450000,active:true},{off:600000,cap:200000,pos:100000,active:false}],archives:{ram:4,disk:2,ram_bytes:40*2**30,disk_bytes:12*2**30},events:{grow:2,move:1,evict:0,pause:0,resume:0},paused:0},
  gpus:[{i:0,name:"NVIDIA GeForce RTX 3090",mem:20*2**30,mem_total:24*2**30,util:95,power:224,limit:325,temp:72,clock:9500},{i:1,name:"NVIDIA GeForce RTX 3090",mem:21*2**30,mem_total:24*2**30,util:93,power:226,limit:325,temp:75,clock:9500}],
  history:Array.from({length:300},(_,i)=>({t:now-300+i,dec:i%10===0?220:200,pre:i%30===0?5000:0,active:2,queued:1,power:440+i%10}))};
check(stream.url==="api/stream","Original SSE route preserved");
emit(snapshot);
check(get("connection").dataset.state==="live","Live snapshot accepted");
check(get("k-tps").textContent==="208.3"&&get("k-tps1").textContent==="220.5","Decode speed values");
check(get("k-act").textContent==="2"&&get("k-q").textContent==="1","Active and queued request totals");
check(get("k-hit").textContent==="90.0%"&&get("cache-session").textContent==="90.0%","Correct cache hit rate");
check(get("k-pow").textContent==="450","GPU total power");
check((get("gpus").innerHTML.match(/class="gpu"/g)||[]).length===2&&get("gpus").innerHTML.includes("24.0 GiB"),"Two GPU panels and VRAM units");
check(get("power-history").hidden===false&&get("power-peak").textContent.includes("449"),"GPU power history");
check(get("pool-content").hidden===false&&get("poollegend").innerHTML.includes("80.0%"),"KV allocation");
check(get("pool-archive").innerHTML.includes("40.0 GiB")&&get("cache-sources").innerHTML.includes("ram"),"Archive sizes and cache source counts");
check(get("jobs").innerHTML.includes("&lt;script&gt;")&&!get("jobs").innerHTML.includes("<script>"),"Untrusted request label escaped");
check(!get("recent").innerHTML.includes("<img")&&get("recent").innerHTML.includes("&lt;img"),"Untrusted recent error escaped");
check(get("records").innerHTML.includes("1.000 kWh")&&get("stats").innerHTML.includes("3,000"),"Lifetime and session statistics");
check(canvasOps.includes("stroke")&&get("spark-dec").getAttribute("d").startsWith("M"),"Chart and sparkline draw operations");
get("job-filter").value="queued";get("job-filter").onchange();check(get("jobs").innerHTML.includes("Queued request")&&!get("jobs").innerHTML.includes("Prefill request"),"Queue filter");
get("job-filter").value="all";get("job-filter").onchange();
ranges[0].onclick();check(ranges[0].getAttribute("aria-pressed")==="true"&&storage.get("qe_range")==="60","Time range control and persistence");
series[0].onclick();check(series[0].getAttribute("aria-pressed")==="false","Series visibility toggle");
get("chart").events.keydown({key:"Home",preventDefault(){}});check(get("chart-detail").innerHTML.includes("Decode tok/s"),"Keyboard chart inspection");
get("chart").clientWidth=320;get("chart").clientHeight=230;winEvents.resize();check(get("chart").width===640,"Mobile-size HiDPI canvas");
get("chart").clientWidth=800;winEvents.resize();
get("theme").onclick();check(root.dataset.theme==="light"&&storage.get("qe_theme")==="light","Light theme");
get("theme").onclick();check(root.dataset.theme===undefined&&storage.get("qe_theme")==="auto","System theme");
get("lang").onclick();check(root.lang==="pl"&&get("k-tps").textContent==="208,3","Polish localization");
get("lang").onclick();
stream.onerror();check(get("connection").dataset.state==="offline"&&!get("stale").hidden&&get("k-tps").textContent==="208.3","Offline retains last telemetry");
stream.onmessage({data:"invalid json"});check(get("connection").dataset.state==="offline","Malformed event handled");
emit(snapshot);check(get("connection").dataset.state==="live"&&get("stale").hidden,"Automatic reconnection snapshot");
emit({...snapshot,session:{...counters,prompt_tokens:0,cached_tokens:0,cache_src:{}},engine:{},gpus:[],jobs:[],ended:[],recent:[],history:[]});
check(get("k-hit").textContent==="—"&&get("k-pow").textContent==="—","Missing denominators and hardware not fabricated");
check(get("pool-content").hidden&&get("power-history").hidden&&get("gpus").innerHTML.includes("No NVML"),"Missing telemetry clears old panels");
check(!get("nojobs").hidden&&get("jobs").innerHTML.includes("Nothing yet"),"Idle request state");
emit({...snapshot,engine:{pool_tokens:100,slots:[]},gpus:[{i:0,mem_total:0}],history:[{t:now,dec:0,active:0}]});
check(get("connection").dataset.state==="live"&&!get("pool-content").hidden&&!get("gpus").innerHTML.includes("NaN"),"Partial snapshot without archives, events or complete GPU fields");
emit(snapshot);get("reset").onclick();check(get("reset-dialog").open&&requests.length===0,"Reset requires explicit confirmation");
get("reset-cancel").onclick();check(!get("reset-dialog").open&&requests.length===0,"Reset cancellation makes no request");
get("reset").onclick();await get("reset-confirm").onclick();check(requests.length===1&&requests[0][0]==="api/reset"&&requests[0][1]==="POST"&&get("reset-result").textContent==="Session reset","Successful reset");
responseMode="http";get("reset").onclick();await get("reset-confirm").onclick();check(get("reset-result").textContent.startsWith("Reset failed"),"HTTP reset failure reported");
responseMode="network";get("reset").onclick();await get("reset-confirm").onclick();check(get("reset-result").textContent.startsWith("Reset failed")&&!get("reset").disabled,"Network reset failure restores controls");
check(![...byId.values()].some(e=>/\bNaN\b|\bInfinity\b/.test(e.innerHTML)),"No non-finite values in rendered markup");

console.log("Dashboard smoke checks passed: "+passed);
})().catch(e=>{console.error(e);process.exitCode=1});
