'use strict';

// A plan preview never sends the user's question to a model or a tool.
const workflowStorage='dragonfly.workflow';
const modeTitles={auto:'Auto steps',steps:'Step by step',direct:'Direct reply'};
let workMode=sessionStorage.getItem(workflowStorage)||'auto';
let nextPlan=null;
if(!Object.hasOwn(modeTitles,workMode))workMode='auto';
function updateWorkflow(){
  $('workflowMode').textContent=modeTitles[workMode];
  $('workflow').title='Review steps and choose adapters';
  if(state)$('model').textContent=(workMode==='steps'?'Forge':'Atlas')+' · Gemma 4 12B · '+state.active;
  $('workflow').hidden=agentMode;
  const run=$('panel').querySelector('.planActions [data-ready]');
  if(run)run.disabled=!!state?.busy||pending;
}
function currentGoal(){
  return $('question').value.trim().replace(/^\/(?:steps|agent workflow)(?:\s+|$)/i,'').trim();
}
function routeDropdown(step,change){
  const select=node('select','','stepAdapter');
  const name=step.routing.model;
  select.setAttribute('aria-label','Adapter for '+step.title);
  const inherit=step.override?'Follow tab':(step.routing.mode==='auto'?'Auto · ':'Tab · ')+name;
  select.append(new Option(inherit,''));
  const catalog=state.routing;
  for(const entry of Object.values(catalog.items)){
    if(entry.approved)select.append(new Option('Use '+entry.name,'force:'+entry.name));
    else if(entry.specialties?.includes(step.topic))select.append(new Option('Specialist · '+entry.name,'force:'+entry.name));
  }
  for(const pair of catalog.hybrids.filter(s=>s.eligible))select.append(new Option(pair.title,'hybrid:'+pair.id));
  if(step.override)select.value=step.override.mode+':'+step.override.id;
  select.title=step.routing.reason;
  select.onchange=async()=>{
    const [mode,id]=select.value.split(':');
    select.disabled=true;
    try{await change(id?{mode,id}:null);}
    finally{select.disabled=false;}
  };
  return select;
}
async function openWorkflow(){
  if(!state?.routing)return;
  const body=panel('Workflow'),goal=currentGoal(),overrides={};
  let mode=/^\/(?:steps|agent workflow)\b/i.test($('question').value.trim())?'steps':workMode;
  let preview=[],version=0;
  const modes=node('div','','workModes'),info=node('p','','workHint'),list=node('div','','planList');
  const web=node('details','','workWeb'),query=node('input'),error=node('p','','danger'),actions=node('div','','row planActions');
  const apply=button('Save mode',()=>{setMode();$('panel').close();});
  const start=button('Run plan',()=>{
    if(!goal||goal!==currentGoal()||state.busy||pending)return;
    const settings={mode,overrides};
    if(preview.length&&query.value.trim()){
      if(!access.session||!access.modes.search){error.textContent='Enable Search in Tools before using a query.';return;}
      settings.search={query:query.value.trim(),session:access.session};
    }
    setMode();
    nextPlan=settings;
    $('panel').close();
    $('compose').requestSubmit();
  },'primary');
  function setMode(){
    workMode=mode;
    sessionStorage.setItem(workflowStorage,mode);
    updateWorkflow();
  }
  async function previewGoal(){
    const stamp=++version;
    const scroll=$('panel').scrollTop;
    for(const child of modes.children)child.setAttribute('aria-pressed',String(child.dataset.mode===mode));
    info.textContent={auto:'Atlas · Split multi-part requests into steps. Keep simple questions direct.',steps:'Forge · Plan the work, share results between steps and review the draft.',direct:'Atlas · Use one adapter to answer without a workflow.'}[mode];
    error.textContent='';web.hidden=true;delete start.dataset.ready;start.disabled=true;
    list.replaceChildren();
    if(!goal){list.append(node('p','Write your goal in chat, then reopen Workflow to preview tasks and choose adapters.'));return;}
    try{
      const response=await api('step-plan',{question:goal,hasImage:chatFiles.some(f=>f.picture),routing:selection(),workflow:{mode,overrides}});
      if(stamp!==version)return;
      preview=response.steps;
      if(preview.length){
        list.append(node('h3',preview.length+' steps · One Gemma base'));
        for(const [i,step] of preview.entries()){
          const row=node('div','','planRow'),title=node('details'),summary=node('summary',step.title);
          title.append(summary,node('p',step.task),node('small',step.routing.reason));
          const select=routeDropdown(step,async value=>{
            if(value)overrides[step.key]=value;else delete overrides[step.key];
            await previewGoal();
            list.querySelectorAll('select')[i]?.focus();
          });
          row.append(node('span',String(i+1)),title,select);list.append(row);
        }
        web.hidden=false;
        list.append(node('small','Review steps compare drafts. They do not execute generated code.'));
      }else list.append(node('p','One direct reply for this request.'));
      $('panel').scrollTop=scroll;
      start.dataset.ready='true';start.disabled=!!state.busy||pending;
      start.textContent=preview.length?'Run '+preview.length+' steps':'Send directly';
    }catch(e){error.textContent=e.message;}
  }
  for(const [kind,label] of [['auto','Auto'],['steps','Steps'],['direct','Direct']]){
    const b=button(label,()=>{
      if(mode===kind)return;
      mode=kind;
      for(const k of Object.keys(overrides))delete overrides[k];
      return previewGoal();
    });
    b.dataset.mode=kind;modes.append(b);
  }
  web.append(node('summary','Web search · Optional'));
  if(access.session&&access.modes.search){
    query.type='text';query.maxLength=300;query.placeholder='Enter the exact search query';
    query.setAttribute('aria-label','Workflow search query');
    web.append(node('p',access.modes.search==='manual'?'Approve this Bing search in the first step. Leave blank to stay local.':'Auto is on. Running the plan sends only this query to Bing. Leave blank to stay local.'),query);
  }else{
    web.append(node('p','Search is off. Enable Search in Tools, then reopen Workflow to add a query.'),button('Open Tools',()=>{$('panel').close();openTools('search');}));
  }
  actions.append(apply);
  if(goal)actions.append(start);
  body.append(modes,info,list,web,error,actions);
  await previewGoal();
}
function duration(start,end){
  if(!start||!end)return '';
  const n=Math.max(0,Math.round(end-start));
  return n>=60?Math.floor(n/60)+'m '+n%60+'s':n+'s';
}
async function controlStep(message,change,data={}){
  try{
    await api('step-control',{id:message.id,thread,run:message.workflow.run,change,...data});
    await refresh();
  }catch(e){warn(e.message);}
}
function webActivity(message){
  const search=message.workflow.search;
  const div=node('div','','webActivity');
  if(!search){div.append(node('small','Local sources only · No web search requested'));return div;}
  const states={waiting:'Waiting for approval',done:'Search complete',running:'Running search',pending:'Search queued',skipped:'Search skipped',failed:'Search unavailable',cancelled:'Search cancelled'};
  div.append(node('b',states[search.state]),node('p',search.query));
  if(search.note)div.append(node('small',search.note+' · Continuing with local evidence.'));
  if(search.state==='waiting'){
    div.append(node('small','Send this exact query to Bing? Approval expires in two minutes.'));
    for(const [change,label] of [['approve','Approve search'],['skip','Skip search']]){
      div.append(button(label,()=>controlStep(message,change,{session:access.session})));
    }
  }
  if(search.output){
    const source=node('details'),results=node('div','','stepText');
    appendLinks(results,search.output);source.append(node('summary','View search results'),results);div.append(source);
  }
  return div;
}
function timeline(message,open){
  const flow=message.workflow,steps=flow.steps;
  const running=flow.state==='running',live=steps.find(s=>s.state==='running');
  const warning=flow.state==='done'&&steps.some(s=>s.warning);
  const completed=steps.filter(s=>s.state==='done').length;
  const waiting=flow.search?.state==='waiting'&&running;
  const key=flow.run,group=node('div','','workGroup'),block=node('details','','workTrace');
  block.dataset.trace=key;block.open=open.has(key)||waiting;
  const label=running?(waiting?'Approve web search':live?.title||'Preparing workflow'):
    ({done:warning?steps.length+' steps · Review needed':'Completed '+steps.length+' steps',stopping:'Stopping after the current operation',cancelled:'Stopped · '+completed+' of '+steps.length+' complete',failed:'Step failed · '+completed+' of '+steps.length+' complete'}[flow.state]||'Workflow');
  const head=node('summary');
  head.append(node('span',warning?'!':flow.state==='done'?'✓':running?'':'–','workIcon '+(warning?'warning':flow.state)),
    node('span',label,'workLabel'),node('span',running?(completed+1)+'/'+steps.length+(live?' · '+live.routing.model:''):duration(flow.started,flow.finished),'workMeta'));
  if(running&&!waiting){
    const working=node('span','Working through '+steps.length+' steps','expandedWork');
    head.insertBefore(working,head.querySelector('.workMeta'));
  }
  if(running){
    const time=node('span','','workClock');
    time.dataset.runningSince=String(flow.started);
    time.textContent=duration(flow.started,Date.now()/1000);
    head.insertBefore(time,head.querySelector('.workMeta'));
  }
  block.append(head);
  if(waiting)block.append(webActivity(message));
  const list=node('div','','stepStack');
  for(const [i,step] of steps.entries()){
    const row=node('details','','workStep '+step.state);
    row.dataset.trace=key+step.key;
    row.open=open.has(row.dataset.trace);
    const summary=node('summary');
    const indicator=node('span',step.warning?'!':({done:'✓',failed:'!',cancelled:'–'})[step.state]||String(i+1),step.warning?'stepIcon warning':'stepIcon');
    const title=node('span',step.title,'stepTitle'),model=node('span',step.routing.model,'stepModel');
    indicator.setAttribute('aria-label',step.warning||step.state);
    summary.append(indicator,title,model);
    const detail=node('div','','workDetail');
    detail.append(node('p',step.task,'stepBrief'));
    if(step.state==='queued'&&running){
      detail.append(routeDropdown(step,value=>controlStep(message,'route',{key:step.key,selection:value})));
    }
    const note=(step.override?'Step override · ':'')+step.routing.reason;
    detail.append(node('small',note));
    const timing=duration(step.started,step.finished);
    const received=step.used||step.depends;
    if(received.length){
      const labels=received.map(k=>steps.findIndex(s=>s.key===k)+1);
      detail.append(node('small',(step.used?'Uses ':'Depends on ')+(labels.length===1?'step ':'steps ')+labels.join(', ')));
    }
    if(step.review){
      const target=steps.findIndex(s=>s.key===step.review);
      detail.append(node('small',(step.crossCheck?'Cross-adapter review':'Same-adapter review')+' · Step '+(target+1)+' by '+steps[target].routing.model+' · Model review only'));
    }
    if(step.attempts===2)detail.append(node('small',step.state==='running'?'Retrying review · Attempt 2':'Review retried once'));
    if(i===0&&!waiting)detail.append(webActivity(message));
    if(step.output){
      const product=node('div','','stepText');
      step.output.split('\x60\x60\x60').forEach((chunk,index)=>{
        if(index%2)product.append(node('pre',chunk.replace(/^[a-z0-9+#-]*\n/i,'')));
        else appendText(product,chunk);
      });
      detail.append(product);
    }else if(step.key==='final'&&step.state==='done')detail.append(node('p','The final answer appears below.'));
    if(step.error)detail.append(node('p',step.error,'danger'));
    if(timing)detail.append(node('small','Completed in '+timing));
    if(step.state==='queued')detail.append(node('small','Queued · You can still change this adapter.'));
    if(step.state==='running'){
      const elapsed=node('small');
      elapsed.dataset.runningSince=String(step.started);
      elapsed.dataset.operation=waiting?'Waiting for search approval':'In progress';
      elapsed.textContent=elapsed.dataset.operation+' · '+duration(step.started,Date.now()/1000);
      detail.append(elapsed);
    }
    row.append(summary,detail);list.append(row);
  }
  block.append(list);group.append(block);
  if(running){
    const stop=button('Stop',()=>controlStep(message,'stop'),'stopFlow');
    stop.setAttribute('aria-label','Stop workflow');group.append(stop);
  }
  return group;
}

setInterval(()=>{
  for(const el of document.querySelectorAll('[data-running-since]')){
    const prefix=el.dataset.operation?el.dataset.operation+' · ':'';
    el.textContent=prefix+duration(Number(el.dataset.runningSince),Date.now()/1000);
  }
},1000);
