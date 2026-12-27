const $=s=>document.querySelector(s)
const search=$('#search')
document.documentElement.lang=t('en','zh')
document.querySelectorAll('.home').forEach(a=>a.href=globalThis.standalone?'#setup':home)
if(globalThis.standalone)$('.bottom .home').textContent=t('← Start here','← 安装 MoveAnyX')
$('#foot').textContent=t('Tutorials and API','使用教程与接口参考')
$('#lang').textContent=t('中文','English')
search.placeholder=t('Search','搜索')
search.setAttribute('aria-label',search.placeholder)
function drawer(on){
  document.body.classList.toggle('open',on)
  $('#toggle').setAttribute('aria-expanded',on)
}
$('#toggle').onclick=()=>drawer(!document.body.classList.contains('open'))
$('#veil').onclick=()=>drawer(false)
document.addEventListener('keydown',e=>{if(e.key==='Escape')drawer(false)})
const snippetLanguages = {
  Python: 'python',
  JSON: 'json',
  Bash: 'bash',
  Terminal: 'bash',
  PowerShell: 'powershell',
}

globalThis.Prism?.languages.insertBefore('bash', 'function', {
  'local-command': {
    pattern: /^([ \t]*)\.\.?\/[\w./-]+(?=[ \t\r\n]|$)/m,
    lookbehind: true,
    alias: 'function',
  },
})

globalThis.Prism?.languages.insertBefore('python', 'keyword', {
  'module-name': {
    pattern: /(\b(?:from|import)[ \t]+)\.*[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*/,
    lookbehind: true,
  },
})

globalThis.Prism?.languages.insertBefore('python', 'operator', {
  'constant-name': { pattern: /\b[A-Z][A-Z0-9_]+\b/, alias: 'constant' },
  'type-name': { pattern: /\b[A-Z][a-z]\w*\b/, alias: 'class-name' },
  'function-call': { pattern: /\b[A-Za-z_]\w*(?=[ \t]*\()/, alias: 'function' },
})

function* syntaxParts(tokens, styles = []) {
  for (const token of tokens) {
    if (typeof token === 'string') {
      yield {text: token, styles}
    } else {
      const classes = ['token', token.type, ...[token.alias ?? []].flat()]
      yield* syntaxParts([token.content].flat(), [classes, ...styles])
    }
  }
}

function renderCodeLines(pre, tokens) {
  const fragment = document.createDocumentFragment()
  const marked = new Set((pre.dataset.highlightLines || '').split(',').map(Number))
  let line
  for (const {text, styles} of syntaxParts(tokens)) {
    const parts = text.split('\n')
    for (const [index, part] of parts.entries()) {
      const endsLine = index < parts.length - 1
      if (!part && !endsLine) continue
      if (!line) {
        line = document.createElement('span')
        line.className = 'code-line'
        if (marked.has(fragment.childElementCount + 1)) line.classList.add('is-highlighted')
        fragment.append(line)
      }
      if (part) {
        let content = document.createTextNode(part)
        for (const classes of styles) {
          const span = document.createElement('span')
          span.classList.add(...classes)
          span.append(content)
          content = span
        }
        line.append(content)
      }
      if (endsLine) {
        // Keep real newlines in the DOM for the copy button and selection.
        line.append('\n')
        line = null
      }
    }
  }
  const digits = String(fragment.childElementCount).length
  pre.style.setProperty('--line-number-width', `${digits + 2}ch`)
  pre.replaceChildren(fragment)
  pre.classList.add('numbered-code')
}

function formatSnippets(article) {
  const prism = globalThis.Prism
  for (const pre of article.querySelectorAll('.snippet[data-language] > pre')) {
    const language = snippetLanguages[pre.parentElement.dataset.language]
    const grammar = prism?.languages[language]
    const source = pre.textContent
    renderCodeLines(pre, grammar ? prism.tokenize(source, grammar) : [source])
  }
}

function setupPushViews(box){
 const buttons=[...box.querySelectorAll('button[data-view]')]
 let serial=0
 for(const button of buttons)button.onclick=()=>{
  const old=box.querySelector('.take:not([hidden])')
  const target=box.querySelector('[data-take="'+button.dataset.view+'"]')
  if(target===old)return
  const video=target.querySelector('video'),previous=old.querySelector('video')
  const time=previous.currentTime,playing=!previous.paused&&!previous.ended,version=++serial
  previous.pause()
  old.hidden=true
  target.hidden=false
  for(const b of buttons)b.setAttribute('aria-pressed',String(b===button))
  const change=()=>{
   if(version!==serial)return
   const fps=button.dataset.view==='export'?16:30
   video.currentTime=Math.max(0,Math.min(Math.round(time*fps)/fps,video.duration-1/fps))
   video.playbackRate=previous.playbackRate
   if(playing)video.play().catch(()=>{})
  }
  if(video.readyState>=1)change()
  else if(time>0||playing){
   video.addEventListener('loadedmetadata',change,{once:true})
   video.load()
  }
 }
}
function route(){
 const [original,section]=location.hash.slice(1).split('/')
 const part=({start:'setup',episode:'locomotion',capture:'locomotion',api:'locomotion',
   'ue-linux':'install-ue',windows:'install-ue',deploy:'setup',
   'contact-prep':'hoi',retarget:'replay','ue-record':'replay',animation:'replay',
   bank:'locomotion',navigation:'locomotion',terrain:'locomotion',loaded:'hoi',search:'hoi',
   native:'hoi',cases:'hoi',backends:'locomotion',explorer:'replay',trouble:'structure',sources:'install-ue'})[original]||original
 const backend=section==='isaac'?'isaac':'ue'
 const index=backend==='ue'?section:undefined
 const i=Math.max(0,pages.findIndex(p=>p.id===part)),page=pages[i]
 const title=page.title
 $('#lang').href=t('?lang=zh','?lang=en')+location.hash
 document.title=title+' — MoveAnyX'
 document.querySelector('.crumb').innerHTML='<span><a href="#setup">⌂ '+t('Tutorials','使用教程')+'</a>'+(i===0?'':'　»　'+title)+'</span><a href="'+home+'">'+t('Project home','项目首页')+' ↗</a>'
 if(globalThis.standalone) $('.crumb > a')?.remove()
 const article=$('article')
 article.innerHTML='<h1>'+title+'</h1>'+page.html
 formatSnippets(article)
 article.querySelectorAll('[data-example]').forEach(panel=>panel.hidden=panel.dataset.example!==backend)
 article.querySelectorAll('[data-choice]').forEach(a=>a.setAttribute('aria-current',String(a.dataset.choice===backend)))
 const choices=article.querySelectorAll('[data-system]')
 function selectSystem(system){
   choices.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.system===system)))
   article.querySelectorAll('[data-panel]').forEach(p=>p.hidden=p.dataset.panel!==system)
 }
 if(choices.length){
   selectSystem(original==='windows'?'windows':'linux')
   choices.forEach(b=>b.onclick=()=>selectSystem(b.dataset.system))
 }
 article.querySelectorAll('.push-player').forEach(setupPushViews)
 const subs=[...article.querySelectorAll('h2')].map((el,k)=>{
   const name=el.textContent,link=links.get(name)?.startsWith('#'+page.id+'/')?links.get(name):'#'+page.id+'/'+k
   el.innerHTML+='<a href="'+link+'" aria-label="Permalink">¶</a>'
   return '<a class="child" '+(index===String(k)||index?.split('.')[0]===name?'aria-current="location"':'')+' href="'+link+'">'+name+'</a>'
 }).join('')
 let last=''
 $('nav').innerHTML=pages.map((p,j)=>{
   let head=p.group===last?'':'<strong>'+p.group+'</strong>'
   last=p.group
   return head+'<a '+(i===j?'class="selected" aria-current="page"':'')+' href="#'+p.id+'">'+p.title+'</a>'+(i===j?subs:'')
 }).join('')
 $('.pager').innerHTML=(i?'<a href="#'+pages[i-1].id+'">❮ '+t('Previous','上一页')+'</a>':'<span></span>')+(i<pages.length-1?'<a href="#'+pages[i+1].id+'">'+t('Next','下一页')+' ❯</a>':'')
 const next=$('.pager a:last-child'),prev=$('.pager a:first-child')
 if(part==='install-ue')next.href='#minimal'
 if(part==='install-isaac'){prev.href='#setup';next.href='#minimal/isaac'}
 if(part==='sensors'&&backend==='isaac')prev.href='#minimal/isaac'
 if(part==='minimal'){
   prev.href='#install-'+backend
   if(backend==='isaac')next.href='#sensors/isaac'
 }
 function expandCode(button,expanded){
   button.closest('.snippet').classList.toggle('is-collapsed',!expanded)
   button.setAttribute('aria-expanded',String(expanded))
   const count=button.dataset.lines
   button.textContent=expanded?t('Collapse code','收起代码'):t('Show full code ('+count+' lines)','展开完整代码（'+count+' 行）')
 }
 article.querySelectorAll('.code-toggle').forEach(b=>b.onclick=()=>{
   const expanded=b.getAttribute('aria-expanded')==='true'
   expandCode(b,!expanded)
   if(expanded)b.closest('.snippet').scrollIntoView({block:'nearest'})
 })
 article.querySelectorAll('.copy').forEach(b=>b.onclick=async()=>{
   const pre=b.nextElementSibling
   const toggle=b.closest('.snippet').querySelector('.code-toggle')
   try{await navigator.clipboard.writeText(pre.textContent);b.textContent=t('Copied','已复制')}
   catch{
     const input=document.createElement('textarea')
     input.value=pre.textContent
     input.readOnly=true
     input.style.cssText='position:fixed;top:0;left:0;opacity:0;width:1px;height:1px;pointer-events:none'
     document.body.append(input)
     input.focus({preventScroll:true})
     input.select()
     let copied=false
     try{copied=document.execCommand('copy')}catch{}
     input.remove()
     b.focus({preventScroll:true})
     if(copied)b.textContent=t('Copied','已复制')
     else{
       if(toggle)expandCode(toggle,true)
       const range=document.createRange();range.selectNodeContents(pre)
       const selection=getSelection();selection.removeAllRanges();selection.addRange(range)
       b.textContent=t('Press Ctrl+C','请按 Ctrl+C')
     }
   }
   clearTimeout(b.copyTimer)
   b.copyTimer=setTimeout(()=>b.textContent=toggle?t('Copy all','复制全部'):t('Copy','复制'),2200)
 })
 const target=index&&([...article.querySelectorAll('h3')].find(x=>x.dataset.symbol===index||x.id===index)||[...article.querySelectorAll('h2')].find(x=>x.firstChild.textContent===index)||article.querySelectorAll('h2')[index])
 if(target)target.scrollIntoView()
 else scrollTo(0,0)
 const sub=$('nav [aria-current=location]')||$('nav .selected')
 if(sub)$('nav').scrollTop=Math.max(0,sub.offsetTop-$('nav').offsetTop-135)
 search.value=''
 drawer(false)
}
const corpus=pages.map(p=>(p.title+' '+p.html.replace(/<[^>]+>/g,' ')).toLowerCase())
const searchIndex=symbols.map(([key,link,words])=>({key,link,name:key.toLowerCase(),terms:(key+' '+words).toLowerCase()}))
search.oninput=()=>{
 const q=search.value.trim().toLowerCase()
 if(!q){let open=document.body.classList.contains('open');route();drawer(open);return}
 const hits=pages.filter((_,j)=>q.split(/\s+/).every(w=>corpus[j].includes(w)))
 const words=q.split(/\s+/)
 const rank=x=>x.name===q?0:x.name.startsWith(q)?1:x.name.includes(q)?2:3
 const matches=searchIndex.filter(x=>words.every(w=>x.terms.includes(w))).sort((a,b)=>rank(a)-rank(b)||a.name.length-b.name.length)
 const link=x=>'<a href="'+x.link+'">'+x.key+'</a>'
 $('nav').innerHTML='<strong>'+t('Search results','搜索结果')+' ('+(hits.length+matches.length)+')</strong>'+matches.filter(x=>rank(x)<3).map(link).join('')+hits.map(p=>'<a href="#'+p.id+'">'+p.title+'</a>').join('')+matches.filter(x=>rank(x)===3).map(link).join('')
 $('nav').scrollTop=0
}
$('form').onsubmit=e=>{e.preventDefault();$('nav a')?.click()}
$('nav').onclick=e=>{if(e.target.hash===location.hash)route();drawer(false)}
addEventListener('hashchange',route)
route()

