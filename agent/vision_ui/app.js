'use strict';
const $ = id => document.getElementById(id);
let token, state, editing, selected, previewURL, page=0, pending=false, timer;
let thumbnails=[],waiting=[];
const make = (tag, text, cls='') => {
  const el=document.createElement(tag);
  el.textContent=text;
  el.className=cls;
  return el;
};
async function api(path, body={}) {
  const response=await fetch('/'+path, {method:'POST',headers:{'Content-Type':'application/json',Authorization:'Bearer '+token},body:JSON.stringify(body)});
  if (!response.ok) throw Error((await response.json()).error || 'Session expired. Reload the page.');
  return path==='image' ? response.blob() : response.json();
}
function message(text=''){
  $('message').hidden=!text;
  $('message').textContent=text;
  if(text) $('message').scrollIntoView({block:'nearest'});
}
function choose(file){
  if (editing) return;
  if(file && (file.size>8*1024*1024 || !['image/png','image/jpeg','image/webp'].includes(file.type))){
    message('Choose a still PNG, JPEG or WebP image under 8 MB.');
    return;
  }
  message();
  if(previewURL) URL.revokeObjectURL(previewURL);
  selected=file;
  $('hint').hidden=!!file;
  $('preview').hidden=!file;
  if(file) $('preview').src=previewURL=URL.createObjectURL(file);
  else $('preview').removeAttribute('src');
}
function showQueue(){
  $('queue').hidden=!selected||!!editing;
  $('queueStatus').textContent=selected?.name?selected.name+' · '+waiting.length+' more to label':'';
  $('save').textContent=waiting.length?'Save & next':'Add to dataset';
  $('clear').textContent=waiting.length?'Clear queue':'Clear';
}
function enqueue(files){
  if(editing||pending)return message('Finish the current edit first.');
  if(!files.length)return;
  if(files.length+waiting.length+Number(!!selected)>20)return message('Select up to 20 images at a time.');
  if(files.some(f=>!f.size||f.size>8*1024*1024||!['image/jpeg','image/png','image/webp'].includes(f.type))){
    return message('Use nonempty PNG, JPEG or WebP images up to 8 MiB each.');
  }
  waiting.push(...files);
  if(!selected&&waiting.length)choose(waiting.shift());
  showQueue();
}
function advance(){
  editing=null;
  $('add').reset();
  $('file').disabled=false;
  $('editor').textContent='Add an example';
  choose(waiting.shift());
  showQueue();
  if(selected)$('question').focus();
}
function clear(){
  waiting=[];
  $('queue').hidden=true;
  $('clear').textContent='Clear';
  editing=null;
  $('add').reset();
  $('editor').textContent='Add an example';
  $('save').textContent='Add to dataset';
  $('file').disabled=false;
  choose(null);
}
function renderList(){
  for(const url of thumbnails) URL.revokeObjectURL(url);
  thumbnails=[];
  const list=$('list'), filter=$('filter').value;
  const items=state.examples.filter(r=>filter==='all'||r.split===filter);
  page=Math.min(page,Math.max(0,Math.ceil(items.length/8)-1));
  list.replaceChildren();
  if(!items.length) list.append(make('p',filter==='all'?'Add your first image and expected response above.':'No images in this group.'));
  for(const row of items.slice(page*8,page*8+8)){
    const box=make('div','','row'), img=make('img',''), caption=make('div','');
    img.alt='Example '+row.id;
    const edit=make('button','Edit','plain'), remove=make('button','Delete','plain');
    edit.disabled=remove.disabled=state.busy || pending;
    caption.append(make('strong',row.question),make('small',row.split==='test'?'Test only':'Training'));
    box.append(img,caption,edit,remove);
    list.append(box);
    api('image',{id:row.id}).then(blob=>{
      if(!img.isConnected) return;
      img.src=URL.createObjectURL(blob);
      thumbnails.push(img.src);
    }).catch(e=>message(e.message));
    edit.onclick=async()=>{
      if(waiting.length||(selected&&!editing))return message('Save or clear the queued images before editing.');
      try {
        const blob=await api('image',{id:row.id});
        clear();
        choose(blob);
        editing=row.id;
        $('editor').textContent='Edit example #'+row.id;
        $('file').disabled=true;
        $('question').value=row.question;
        $('answer').value=row.answer;
        $('split').value=row.split;
        $('save').textContent='Save changes';
        $('question').focus();
      } catch(e){message(e.message);}
    };
    remove.onclick=()=>{
      if(confirm('Delete this image and its labels from the dataset? Existing runs will remain.')){
        perform(async()=>{await api('delete',{id:row.id});if(editing===row.id) clear();$('approved').checked=false;});
      }
    };
  }
  $('pages').hidden=items.length<=8;
  $('prev').disabled=!page;
  $('next').disabled=(page+1)*8>=items.length;
  $('page').textContent=(page+1)+' / '+Math.ceil(items.length/8);
}
function controls(){
  if(!state) return;
  const train=state.examples.filter(r=>r.split==='train').length;
  const tests=state.examples.length-train;
  $('count').textContent='· '+state.examples.length;
  $('trainCount').textContent=train;
  $('testCount').textContent=tests;
  $('estimate').textContent=Math.ceil(train/2)*Number($('epochs').value)+' optimizer steps · Rank 16 · 4-bit NF4';
  const [free,total]=state.gpu;
  $('gpu').textContent=total ? (free/1024).toFixed(1)+' / '+(total/1024).toFixed(1)+' GiB free' : 'GPU unavailable';
  const blocked=state.busy||pending;
  for(const id of ['save','epochs','approved','skip','clear']) $(id).disabled=blocked;
  const reason=state.busy?'':state.locked?'GPU in use. Close the other training or interactive session.':!train?'Add at least one training image.':free<16500?'Free at least 16,500 MiB of GPU memory.':'';
  $('train').disabled=blocked||!!reason||!$('approved').checked;
  $('reason').textContent=reason||(!tests && train?'Add a test image for before and after answers.':'');
}
function renderRuns(){
  $('running').hidden=!state.busy;
  const history=$('history');
  history.replaceChildren();
  for(const r of state.runs){
    if(r.state==='Running'){
      $('phase').textContent=(r.phase||'Starting worker')+(r.phase?.startsWith('Testing') && r.testCount ? ' · '+(r.reviewed+1)+' of '+r.testCount : '');
      if(r.phase==='Training'){
        $('bar').max=r.total;
        $('bar').value=r.step;
      }else $('bar').removeAttribute('value');
      $('stats').textContent=r.parent?'Comparing current test images':(r.step||0)+' / '+(r.total||'…')+' steps'+(r.loss!=null?' · Loss '+r.loss+' · Peak '+r.peakMiB+' MiB':'');
      continue;
    }
    const box=make('details','','run');
    box.append(make('summary',r.state+' · '+new Date(r.started*1000).toLocaleString()),
      make('p',r.parent?'Retest · '+(r.comparisons||[]).length+' images':r.count+' images · '+r.epochs+' epoch(s) · '+(r.step||0)+' steps'));
    if(r.error) box.append(make('p',r.error,'error'));
    if(r.state==='Completed'){
      box.append(make('h3','Saved adapter'),make('code',r.path));
      const retest=make('button','Compare on current test images');
      retest.disabled=state.busy||pending||!state.examples.some(e=>e.split==='test');
      retest.onclick=()=>perform(async()=>{
        await api('compare',{parent:r.parent||r.id});
        $('cancel').disabled=false;
      });
      box.append(retest);
      for(const c of r.comparisons||[]){
        box.append(make('h3','Test #'+c.id+' · '+c.question));
        for(const [label,key] of [['Expected','expected'],['Original','before'],['Fine-tuned','after']]){
          const line=make('p','');
          line.append(make('strong',label+'  '),document.createTextNode(c[key]||'(empty)'));
          box.append(line);
        }
      }
    }
    history.append(box);
  }
  if(!history.childElementCount) history.append(make('p','Completed runs and test responses will appear here.'));
}
async function refresh(){
  clearTimeout(timer);
  try{
    const previous=state;
    state=await api('state');
    $('root').textContent=state.root;
    controls();
    if(!previous || state.busy!==previous.busy || JSON.stringify(state.examples)!==JSON.stringify(previous.examples) || pending || previous.runs[0]?.id!==state.runs[0]?.id){
      if(previous && JSON.stringify(state.examples)!==JSON.stringify(previous.examples)) $('approved').checked=false;
      renderList();
      renderRuns();
    } else if(state.busy) renderRuns();
  }catch(e){message(e.message);}
  finally{timer=setTimeout(refresh,state?.busy?3000:20000);}
}
async function perform(action){
  if(pending)return;
  pending=true;
  controls();
  message();
  try{await action();}
  catch(e){message(e.message);}
  finally{pending=false;await refresh();controls();}
}
$('file').onchange=e=>{enqueue([...e.target.files]);e.target.value='';};
$('skip').onclick=()=>{if(!pending)advance();};
document.addEventListener('paste',e=>{
  if(!e.clipboardData?.files.length)return;
  e.preventDefault();
  enqueue([...e.clipboardData.files]);
});
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('drag');};
$('drop').ondragleave=()=>$('drop').classList.remove('drag');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('drag');enqueue([...e.dataTransfer.files]);};
$('add').onsubmit=e=>{
  e.preventDefault();
  perform(async()=>{
    const data={question:$('question').value,answer:$('answer').value,split:$('split').value,id:editing};
    if(!editing){
      if(!selected) throw Error('Choose an image first.');
      data.image=await new Promise((resolve,reject)=>{
        const reader=new FileReader();
        reader.onload=()=>resolve(reader.result.split(',')[1]);
        reader.onerror=()=>reject(Error('Could not read that image.'));
        reader.readAsDataURL(selected);
      });
    }
    await api('save',data);
    advance();
    page=0;
    $('filter').value='all';
    $('approved').checked=false;
  });
};
$('clear').onclick=clear;
$('refresh').onclick=()=>{message();refresh();};
$('filter').onchange=()=>{page=0;renderList();};
$('prev').onclick=()=>{page--;renderList();};
$('next').onclick=()=>{page++;renderList();};
$('epochs').onchange=$('approved').onchange=controls;
$('train').onclick=()=>perform(async()=>{
  await api('train',{approved:$('approved').checked,epochs:Number($('epochs').value)});
  $('approved').checked=false;
  $('cancel').disabled=false;
});
$('cancel').onclick=()=>perform(async()=>{
  await api('cancel',{id:state.runs[0].id});
  $('cancel').disabled=true;
  $('phase').textContent='Stopping after the current operation';
});
api('session').then(s=>{token=s.token;return refresh();}).catch(e=>message(e.message));
