// Dependency-free smoke test for the actual dashboard script.
// Run from anywhere: node tests/custom/test_dashboard.js
// The DOM and canvas below are deliberately minimal doubles, not a browser.
async function dashboardSmoke(html) {
  const check=(ok,message)=>{if(!ok)throw new Error(message)};
  let count=0;
  const assert=(ok,message)=>{check(ok,message);count++};
  const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
  assert(new Set(ids).size===ids.length,"Duplicate HTML IDs");
  const staticIds=[...script.matchAll(/(?:\$\(|txt\(|setHTML\()"([^"]+)"/g)].map(m=>m[1]);
  assert(staticIds.every(id=>ids.includes(id)),"Missing HTML IDs");
  const tabNames=["overview","activity","memory","hardware","statistics","codex"];
  const events=new Map(),storage=new Map(),frames=[],timers=[],nodes=new Map();
  class Element {
    constructor(id="") {
      this.id=id;this.dataset={};this.attributes={};this.style={};this.hidden=false;
      this.value="";this.childNodes=[];this.textContent="";this.innerHTML="";
      this.clientWidth=720;this.clientHeight=240;this.offsetWidth=180;
      this.classList={add(){},remove(){}};
    }
    addEventListener(name,callback){events.set(this.id+":"+name,callback)}
    setAttribute(key,value){this.attributes[key]=String(value)}
    focus(){this.focused=true}
    showModal(){this.open=true}
    close(){this.open=false}
    getBoundingClientRect(){return {left:0,top:0}}
    getContext(){return canvas}
    querySelector(selector){return this.buttons.find(b=>selector.includes('"'+b.dataset.page+'"'))}
    querySelectorAll(){return this.buttons}
  }
  const canvas=new Proxy({createLinearGradient:()=>({addColorStop(){}})},{get:(o,k)=>o[k]||(()=>{})});
  ids.forEach(id=>nodes.set(id,new Element(id)));
  const node=id=>{check(nodes.has(id),"Unknown DOM node "+id);return nodes.get(id)};
  const tabs=tabNames.map((n,i)=>{const b=node("tab-"+n);b.dataset.view=n;node(n).hidden=i!==0;return b});
  const ranges=[60,180,300].map(n=>{const e=new Element("range-"+n);e.dataset.range=String(n);return e});
  const series=["dec","pre","active"].map(n=>{const e=new Element("series-"+n);e.dataset.series=n;return e});
  const pagers=["jobs","recent","gpus"].map(n=>{const p=new Element("pager-"+n);p.dataset.pager=n;p.buttons=[-1,1].map(v=>{const e=new Element(n+"-"+v);e.dataset.page=String(v);return e});return p});
  const document={hidden:false,documentElement:new Element("root"),
    getElementById:node,querySelectorAll(s){return {"[data-icon]":[],"[data-view]":tabs,".view":tabNames.map(node),"[data-range]":ranges,"[data-series]":series,"[data-pager]":pagers}[s]||[]},
    querySelector:s=>pagers.find(p=>s.includes('"'+p.dataset.pager+'"')),addEventListener(n,cb){events.set("document:"+n,cb)}};
  const window={devicePixelRatio:1,addEventListener(n,cb){events.set("window:"+n,cb)},matchMedia(){return {matches:false,addEventListener(){}}}};
  let stream,resetOk=true,resetCalls=0,now=100000;
  class EventSource {
    constructor(url){this.url=url;stream=this}
    close(){this.closed=true}
  }
  const localStorage={getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,v)};
  const requestAnimationFrame=cb=>{frames.push(cb);return frames.length};
  const getComputedStyle=()=>({getPropertyValue:()=>"#888"});
  const setInterval=cb=>{timers.push(cb);return 1};
  const fetch=async(url,options)=>{assert(url==="api/reset"&&options.method==="POST","Reset endpoint changed");resetCalls++;return {ok:resetOk,json:async()=>({ok:resetOk})}};
  const clock=class extends Date{static now(){return now}};
  const api=new Function("document","window","EventSource","localStorage","requestAnimationFrame","getComputedStyle","setInterval","fetch","Date",script+"\nreturn {historyPoints,f,pct,ratio,esc,validSnapshot,syncChildren,kvPoolCell,reasoningCell};")(document,window,EventSource,localStorage,requestAnimationFrame,getComputedStyle,setInterval,fetch,clock);
  const flush=()=>{while(frames.length)frames.shift()()};
  const click=id=>events.get(id+":click")();
  const message=s=>{stream.onmessage({data:JSON.stringify(s)});flush()};
  const select=id=>{click("tab-"+id);flush();assert(tabNames.every(n=>node(n).hidden===(n!==id)),"Only "+id+" should be visible");assert(node("tab-"+id).attributes["aria-selected"]==="true","Selected tab state")};
  node("job-filter").value="all";
  assert(stream.url==="api/stream","SSE endpoint changed");flush();
  const sparse={time:100,rate:{},session:{},jobs:[]};
  message(sparse);assert(node("status-text").textContent==="Live","SSE not live");assert(node("k-tps").textContent==="—","Missing rate fabricated");
  for(const view of tabNames)select(view);
  assert(!node("codex-empty").hidden,"Missing Codex telemetry should show empty state");
  const counters={uptime_s:65,requests:20,errors:1,prompt_tokens:10000,cached_tokens:9000,prefill_tokens:1000,prefill_s:2,gen_tokens:500,decode_s:5,images:0,image_tokens:0,energy_j:100};
  const jobs=Array.from({length:8},(_,i)=>({label:i?"Agent "+i:'<img src=x onerror="bad">',state:"decode",slot:i,prompt:1000,cached:900,gen:100-i,tps:80,tps_now:90,prefill_tps:500,prefill_tok:100,age_s:15}));
  Object.assign(jobs[0],{reasoning_effort:"xhigh",kv_vram_tokens:1000,kv_ram_tokens:0,queue_wait_ms:7.5,engine_first_ready_ms:123.4,max_yield_gap_ms:45.6});
  Object.assign(jobs[1],{reasoning_effort:"none",kv_vram_tokens:0,kv_ram_tokens:1100});
  Object.assign(jobs[2],{reasoning_effort:"max",kv_vram_tokens:600,kv_ram_tokens:400});
  jobs.push({label:"Prefill test",state:"prefill",reasoning_effort:"medium",prompt:1000,cached:200,gen:0,prefill_tps:1200,prefill_tok:200,elapsed_s:1});
  jobs.push({label:"Queued test",state:"queued",reasoning_effort:"low",prompt:100,gen:0,wait_s:1});
  const sample={name:"Qwen",version:"1.2",build:"abc",time:100,runs:2,rate:{tok_s_10:250,tok_s_1:260,tokens_per_step:2.3,step_ms:4.5},session:counters,global:counters,records:{peak_tok_s:300,max_agents:10,longest_context:1000},session_records:{peak_tok_s:280,max_agents:9,longest_context:1000},jobs,ended:[],recent:jobs.slice(0,5),gpus:[{i:0,gpu_name:"NVIDIA GeForce RTX 5070",gpu_display_name:"Gigabyte AORUS GeForce RTX 5070 MASTER 12G",gpu_name_source:"Board part number",gpu_pci_id:"10de:2f04:1458:1234",gpu_part_number:"GV-N5070AORUS M-12GD",util:87,mem:12*2**30,mem_total:24*2**30,power:225,limit:350,temp:65,clock:1500,mem_temp:92,mem_temp_source:"NVML",pcie_gen:4,pcie_width:4,pcie_gen_max:4,pcie_width_max:16,pcie_bus_id:"00000000:05:00.0"}],history:[{t:99,dec:250,pre:1000,active:9}],engine:{pool_tokens:10000,max_context:8000,slots:[{cap:2000,off:0,pos:1500,active:true}],archives:{ram:1,disk:2,ram_bytes:1024,disk_bytes:2048},events:{grow:1,move:2,evict:0,pause:0,resume:0},kv_tiers:{mode:"hybrid",vram_used_tokens:1500,vram_tokens:2000,ram_used_tokens:1000,ram_tokens:8000,max_tokens:10000}},token_cache:{enabled:true,hits:9,misses:1,payload_bytes:50,budget_bytes:100,tokens_reused:900,entries:3,writes:3},codex:{requests:10,native_js_calls:6,bridge_calls:1,first_attempt_valid_native_tool_calls:4,first_attempt_tool_call_slots:5,logical_input_tokens:1000,cached_input_tokens:900,active_requests:2,delivery_mode:"code_mode",validated_calls:6,tool_recovery_rate:.5}};
  select("overview");message(sample);
  assert(node("k-tps").textContent==="250","Decode rate");
  assert(node("k-pre").textContent==="1,200","Live prefill rate");
  assert(node("k-act").textContent==="9"&&node("k-q").textContent==="1","Active vs queue");
  assert(node("k-hit").textContent==="90.0%","Session cache hit rate");
  assert(api.historyPoints(sample,2)[0].dec===null&&api.historyPoints(sample,2)[1].dec===250,"History gaps must not become zero");
  assert(api.f(null)==="—"&&api.f(0)==="0"&&api.pct(0,0)==="—"&&api.ratio(12,10)===100,"Missing and zero data");
  assert(api.esc('<script>')==="&lt;script&gt;","Escaping");
  const before=String(node("jobs").innerHTML);message({...sample,rate:{...sample.rate,tok_s_10:300}});
  assert(node("jobs").innerHTML===before,"Inactive view was rendered");
  click("range-60");flush();assert(ranges[0].attributes["aria-pressed"]==="true","Chart range");
  click("series-pre");flush();assert(series[1].attributes["aria-pressed"]==="false","Chart series toggle");
  select("activity");assert((node("jobs").innerHTML.match(/<tr/g)||[]).length===6,"Request page size");
  assert(node("scheduler-lines").innerHTML.includes("Scheduler telemetry unavailable"),"Old worker snapshot fallback");
  message({...sample,scheduler:{policy:"adaptive",telemetry:true,admission_limit:8,native_seats:16,blocked:"native slot or KV capacity",last_decode_slots:6,prefill_call_p95_ms:123.4}});
  assert(node("scheduler-lines").innerHTML.includes("adaptive")&&node("scheduler-lines").innerHTML.includes("native slot or KV capacity"),"Scheduler policy and wait reason");
  for(const id of ["jobs","recent"])assert(node(id).innerHTML.includes("123.4")&&node(id).innerHTML.includes("45.6"),id+" request scheduling timings");
  assert(!node("jobs").innerHTML.includes("<img")&&node("jobs").innerHTML.includes("&lt;img"),"Unsafe request label");
  assert(node("jobs").innerHTML.includes('class="kv-tier vram" title="1,000 live KV tokens in VRAM">VRAM')&&node("jobs").innerHTML.includes('class="kv-tier ram" title="1,100 live KV tokens in RAM">RAM'),"Request KV tier labels");
  for(const [effort,label] of Object.entries({none:"None",low:"Low",medium:"Medium",high:"High",xhigh:"Extra high",max:"Max",guard:"Guard"})){
    assert(api.reasoningCell({reasoning_effort:effort}).includes(">"+label+"</td>"),"Reasoning label "+effort);
  }
  assert(api.reasoningCell({}).includes(">—</td>"),"Missing reasoning is unknown, not None");
  assert(!api.reasoningCell({reasoning_effort:"<img src=x>"}).includes("<img"),"Unsafe reasoning label");
  for(const id of ["jobs","recent"]){
    assert(node(id).innerHTML.includes(">Extra high</td>")&&node(id).innerHTML.includes(">None</td>")&&node(id).innerHTML.includes(">Max</td>"),id+" reasoning levels");
  }
  const both=api.kvPoolCell({kv_vram_tokens:600,kv_ram_tokens:400},"decode");
  assert(both.includes(">VRAM<")&&both.includes(">RAM<"),"Mixed placement labels");
  assert(api.kvPoolCell({kv_vram_tokens:0,kv_ram_tokens:4},"prefill").includes(">RAM<"),"Prefill RAM");
  assert(!api.kvPoolCell(jobs[0],"queued").includes("kv-tier"),"Queued request must not show placement");
  assert(api.kvPoolCell(jobs[0],"ended").includes(">VRAM<")&&api.kvPoolCell(jobs[0],"ended").includes("last observed before completion"),"Completed VRAM placement");
  assert(api.kvPoolCell(jobs[1],"ended").includes(">RAM<")&&!api.kvPoolCell(jobs[1],"ended").includes(">VRAM<"),"Completed RAM-only placement");
  const completedBoth=api.kvPoolCell(jobs[2],"ended");
  assert(completedBoth.includes(">VRAM<")&&completedBoth.includes(">RAM<"),"Completed mixed placement");
  assert(!api.kvPoolCell({},"ended").includes("kv-tier"),"Unknown completed placement");
  assert(node("recent").innerHTML.includes("1,000 KV tokens in VRAM (last observed before completion)")&&node("recent").innerHTML.includes("1,100 KV tokens in RAM (last observed before completion)"),"Recently completed renders historical labels");
  message({...sample,jobs:[],ended:jobs.slice(0,3),recent:jobs.slice(0,3)});
  assert(node("jobs").innerHTML.includes('class="ended-row"')&&node("jobs").innerHTML.includes("1,000 KV tokens in VRAM (last observed before completion)")&&node("jobs").innerHTML.includes("1,100 KV tokens in RAM (last observed before completion)"),"Finished rows retain labels");
  assert(node("jobs").innerHTML.includes(">Extra high</td>")&&node("jobs").innerHTML.includes(">None</td>"),"Finished rows retain reasoning");
  message({...sample,jobs:[],ended:[],recent:jobs.slice(0,3),engine:{...sample.engine,slots:[]}});
  assert(node("recent").innerHTML.includes("1,000 KV tokens in VRAM (last observed before completion)"),"Historical labels survive slot removal");
  assert(node("recent").innerHTML.includes(">Extra high</td>")&&node("recent").innerHTML.includes(">Max</td>"),"Historical reasoning survives removal of live/finished rows");
  message(sample);
  assert(!api.kvPoolCell({},"decode").includes("kv-tier")&&!api.kvPoolCell({kv_vram_tokens:0,kv_ram_tokens:0},"decode").includes("kv-tier"),"Unknown and empty placement");
  message({...sample,jobs:jobs.map((j,i)=>i===0?{...j,kv_vram_tokens:0,kv_ram_tokens:1234}:j)});
  assert(node("jobs").innerHTML.includes("1,234 live KV tokens in RAM")&&!node("jobs").innerHTML.includes("1,000 live KV tokens in VRAM"),"Live tier change");
  message(sample);
  click("jobs-1");flush();assert(node("jobs-count").textContent==="7–10 of 10","Pagination");
  assert(node("jobs").innerHTML.includes(">Medium</td>")&&node("jobs").innerHTML.includes(">Low</td>"),"Prefill and queued reasoning");
  node("job-search").value="prefill";events.get("job-search:input")();flush();
  assert(node("jobs-count").textContent==="1–1 of 1"&&node("jobs").innerHTML.includes("Prefill test"),"Request search");
  node("job-filter").value="queued";events.get("job-filter:change")();flush();assert(node("jobs").innerHTML.includes("No matching requests"),"State filter");
  select("memory");assert(node("poollegend").innerHTML.includes("2,000")&&node("token-cache-meter").attributes["aria-valuenow"]==="50","Memory metrics");
  assert(node("live-kv-tiers").innerHTML.includes("RAM overflow tokens"),"Live overflow tier");
  select("hardware");assert(node("gpus").innerHTML.includes("87%")&&node("gpus").innerHTML.includes("225 W"),"GPU readings");
  assert(node("gpus").innerHTML.includes("Gigabyte AORUS GeForce RTX 5070 MASTER 12G")&&node("gpus").innerHTML.includes("Board part number")&&!node("gpus").innerHTML.includes("10de:2f04:1458:1234")&&!node("gpus").innerHTML.includes("Name source")&&!node("gpus").innerHTML.includes("PCI hardware ID"),"Full GPU name without diagnostic IDs");
  message({...sample,gpus:[sample.gpus[0],{i:1,gpu_display_name:"MSI RTX 3090 VENTUS 3X OC",gpu_name_source:"PCI subsystem database"},{i:2,gpu_name:"<img src=x>"}]});
  assert(node("gpus").innerHTML.includes("MSI RTX 3090 VENTUS 3X OC")&&node("gpus").innerHTML.includes("Gigabyte AORUS GeForce RTX 5070 MASTER 12G"),"Independent GPU names");
  assert(!node("gpus").innerHTML.includes("<img src=x>")&&node("gpus").innerHTML.includes("&lt;img src=x&gt;"),"GPU names escaped");
  message(sample);
  assert(node("gpus").innerHTML.includes("VRAM temperature")&&node("gpus").innerHTML.includes("92 °C"),"VRAM temperature");
  assert(node("gpus").innerHTML.includes("Gen 4 ×4")&&!node("gpus").innerHTML.includes("Gen 4 ×16")&&!node("gpus").innerHTML.includes("00000000:05:00.0")&&!node("gpus").innerHTML.includes("PCIe maximum")&&!node("gpus").innerHTML.includes("PCIe bus ID"),"PCIe current link only");
  message({...sample,gpus:[{...sample.gpus[0],pcie_gen:1,pcie_width:1,mem_temp:88,mem_temp_source:"NVAPI"}]});
  assert(node("gpus").innerHTML.includes("Gen 1 ×1")&&node("gpus").innerHTML.includes("88 °C")&&!node("gpus").innerHTML.includes("(NVAPI)"),"Live link and NVAPI temperature update");
  message({...sample,gpus:[{i:0,temp:65,clock:1500,pcie_gen:3,pcie_width:null}]});
  assert(node("gpus").innerHTML.includes("Gen 3")&&node("gpus").innerHTML.includes("N/A")&&!node("gpus").innerHTML.includes("92 °C")&&!node("gpus").innerHTML.includes("Gen 4 ×16"),"Missing or partial telemetry clears stale values");
  message({...sample,gpus:[]});assert(node("gpus").innerHTML.includes("No GPU telemetry"),"Stale GPU readings");
  message(sample);select("statistics");assert(node("stats").innerHTML.includes("90.0%")&&node("records").innerHTML.includes("Longest context"),"Session/all-time statistics");
  select("codex");assert(node("codex-empty").hidden&&!node("codex-details").hidden&&node("codex-kpis").innerHTML.includes("80.0%"),"Codex diagnostics");
  stream.onmessage({data:"broken JSON"});flush();assert(node("codex-details").hidden===false,"Malformed frame replaced good data");
  now+=6000;timers.forEach(t=>t());assert(node("status-text").textContent==="Data delayed","Staleness detection");
  stream.onerror();assert(node("status-text").textContent==="Reconnecting","Disconnect state");message(sample);
  click("theme");flush();assert(document.documentElement.dataset.theme==="light","Theme switch");
  document.hidden=true;message({...sample,codex:{...sample.codex,requests:99}});assert(!node("codex-kpis").innerHTML.includes(">99<"),"Background rendering");
  document.hidden=false;events.get("document:visibilitychange")();flush();assert(node("codex-kpis").innerHTML.includes(">99<"),"Resume rendering");
  click("reset");assert(node("reset-dialog").open&&resetCalls===0,"Reset needs confirmation");
  click("reset-cancel");assert(!node("reset-dialog").open&&resetCalls===0,"Reset cancel");
  click("reset");await events.get("reset-confirm:click")();assert(resetCalls===1&&node("reset-result").textContent==="Session reset","Reset success");
  resetOk=false;click("reset");await events.get("reset-confirm:click")();assert(resetCalls===2&&node("reset-result").textContent==="Reset failed","Reset HTTP failure");
  return count;
}
if(typeof require!=="undefined"&&require.main===module){
  const fs=require("node:fs"),path=require("node:path");
  dashboardSmoke(fs.readFileSync(path.join(__dirname,"../../server/dashboard.html"),"utf8"))
    .then(count=>console.log("Dashboard smoke: "+count+" assertions passed"))
    .catch(error=>{console.error(error);process.exitCode=1});
}
