(() => {
'use strict'
const T=THREE, V=(x=0,y=0,z=0)=>new T.Vector3(x,y,z)
const vec=(a,i=0)=>V(a[i],a[i+2],a[i+1])
const host=$('#space'), viewport=$('#viewport'), player=$('.player'), seek=$('#seek')
const labels={
 g1:'Unitree G1',smplx:'SMPL-X',unitree_h2_plus:'H2 Plus',agibot_a3_ultra_t3d0:'A3 Ultra',
 carry:'Carry',lift:'Lift',drag:'Drag',pull:'Pull',push:'Push',locomotion:'Locomotion',
 none:'None','object-free':'Object-free',
 original:'Original',large:'Larger · 1.25×',small:'Smaller · 0.8×',
 planar:'Planar shift',height_up:'Raise',height_down:'Lower'
}
const order=Object.keys(labels), keys=['rig','task','object','src','variant']
const {catalog:archive,names}=release143
for(const c of archive)c.object=releaseObjects[c.src]
const requested=archive.find(x=>x.file===params.get('clip'))
const featuredRigs=['g1','unitree_h2_plus','agibot_a3_ultra_t3d0']
const sourceOptions=locomotionDisplay.length?[...featuredSources,'object-free']:featuredSources
const catalog=[...featuredSources.flatMap(src=>archive.filter(c=>c.src===src&&featuredRigs.includes(c.rig))),...locomotionDisplay]
if(featuredMotionResults.index!==release143.index)throw Error('Featured pose index mismatch')
const initial=catalog.find(c=>c.file===params.get('clip')||c.legacyFiles?.includes(params.get('clip')))
  ||requested&&catalog.find(c=>c.file===requested.file)
  ||requested&&catalog.find(c=>c.src===requested.src&&c.rig==='g1'&&c.variant===requested.variant)
  ||catalog.find(c=>c.src===featuredSources[0]&&c.rig==='g1'&&c.variant==='original')
const current={...initial}
const objectTypes={Box:'Box',ScoccerBall:'Football',StepStool:'Step stool',Chair:'Chair',Table:'Table'}
function label(v){
 if(labels[v])return labels[v]
 const [type,letter,no]=v.split('_')
 if(objectTypes[type])return objectTypes[type]+' '+letter+no
 return v.replace(/^(Bringing|Cause_motion)-[a-z]+_/,'').replace('_cycle_',' · ').replace('_','–')
}
let token = 0
const pending = new Map()
function fetchAsset(key) {
  if (pending.has(key)) return pending.get(key)
  const request = fetch('assets/clips/' + key + '.bin').then(async response => {
    if (!response.ok || !response.body) throw Error('Cannot load ' + key)
    const payload = new Response(response.body.pipeThrough(new DecompressionStream('gzip')))
    return /^(rt|object-free)/.test(key) ? payload.arrayBuffer() : payload.json()
  }).finally(() => pending.delete(key))
  pending.set(key, request)
  return request
}

// The packer groups float32 bytes by significance to improve compression.
function unpackMotion(buffer) {
  const bytes = new Uint8Array(buffer)
  if (bytes.length % 4 !== 0) throw Error('Invalid motion buffer')
  const values = new Float32Array(bytes.length / 4)
  const interleaved = new Uint8Array(values.buffer)
  for (let i = 0; i < values.length; i++) {
    for (let byte = 0; byte < 4; byte++) {
      interleaved[4 * i + byte] = bytes[byte * values.length + i]
    }
  }
  return values
}
const unpack=(s,Type=Float32Array)=>{
 if(Uint8Array.fromBase64)return new Type(Uint8Array.fromBase64(s).buffer)
 const raw=atob(s),bytes=new Uint8Array(raw.length)
 for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i)
 return new Type(bytes.buffer)
}
function applyHandRefinement(poses,patch,choice,result){
 const nBones=names[choice.rig].length
 if(patch.file!==choice.file||patch.base!==choice.hash||result.hash!==choice.hash||patch.delta!==result.delta)
   throw Error('Featured pose version mismatch')
 const ids=patch.ids
 if(new Set(ids).size!==ids.length||ids.some(i=>!Number.isInteger(i)||i<0||i>=nBones))
   throw Error('Featured bone index mismatch')
 const values=unpackMotion(unpack(patch.world,Uint8Array).buffer)
 if(values.length!==choice.n*ids.length*10)throw Error('Featured pose length mismatch')
 for(let f=0;f<choice.n;f++){
   const poseOffset=f*(nBones+1)*10
   const deltaOffset=f*ids.length*10
   for(let i=0;i<ids.length;i++){
     const start=deltaOffset+i*10
     poses.set(values.subarray(start,start+10),poseOffset+ids[i]*10)
   }
 }
}
const picks=['body','task','object','prop','route']
const select=k=>$('#'+k+'Pick')
let run,frame=0,playing=false,visible=true,mode='follow',speed=1,dirty=true,previous=0,rig,prop,center,span,route,focus=V()
let renderer
try{renderer=new T.WebGLRenderer({antialias:true,alpha:false})}catch(e){viewport.classList.add('fallback')}
const scene=new T.Scene(), camera=new T.PerspectiveCamera(36,1,2,4500)
const controls=renderer?new T.OrbitControls(camera,renderer.domElement):null
const setOn=(id,on)=>$(id).setAttribute('aria-pressed',on)
const stage=new T.Group(),skeleton=new T.Group()
const initialView=V()
const material=(color,roughness=.7,metalness=0)=>new T.MeshStandardMaterial({color,roughness,metalness,side:T.DoubleSide})
function mesh(parent,geometry,mat){
  const o=new T.Mesh(geometry,mat);o.castShadow=true;o.receiveShadow=true;parent.add(o);return o
}
function line(parent,points,color,dashed=false){
  const mat=dashed?new T.LineDashedMaterial({color,dashSize:8,gapSize:5}):new T.LineBasicMaterial({color})
  const obj=new T.Line(new T.BufferGeometry().setFromPoints(points),mat);parent.add(obj);obj.computeLineDistances();return obj
}
function dispose(parent){
  parent.traverse(o=>{if(o.geometry)o.geometry.dispose();if(o.material)o.material.dispose()})
  parent.clear()
}
let sun,track,pelvis,points,active,previousTarget=V(),segments=[],segmentIndex=-1
if(renderer){
 host.append(renderer.domElement)
 renderer.setPixelRatio(Math.min(devicePixelRatio,1.6))
 renderer.shadowMap.enabled=true
 renderer.shadowMap.type=T.PCFShadowMap
 controls.minDistance=35;controls.maxDistance=1850;controls.maxPolarAngle=Math.PI*.497
 controls.addEventListener('change',()=>dirty=true)
 scene.background=new T.Color(0xf1f2f3)
 scene.add(new T.HemisphereLight(0xfffefa,0xdfe4ee,1.85))
 sun=new T.DirectionalLight(0xfff9eb,2.5);sun.castShadow=true
 Object.assign(sun.shadow.camera,{near:40,far:1700,left:-175,right:175,bottom:-175,top:175})
 sun.shadow.mapSize.set(1024,1024);sun.shadow.normalBias=.22;sun.shadow.bias=-.0002
 scene.add(sun,sun.target,stage,skeleton)
 skeleton.visible=false
 const floor=mesh(scene,new T.PlaneGeometry(16000,16000),new T.ShadowMaterial({opacity:.21}))
 floor.rotation.x=-Math.PI/2;floor.castShadow=false
 const grid=new T.GridHelper(7000,140,0xd7dbdf,0xd7dbdf);grid.position.y=-.05
 scene.fog=new T.Fog(0xf1f2f3,625,1750)
 scene.add(grid)
 new ResizeObserver(resize).observe(host)
}
function resize(){
 if(!renderer||!host.clientHeight)return
 camera.aspect=host.clientWidth/host.clientHeight;camera.updateProjectionMatrix()
 renderer.setSize(host.clientWidth,host.clientHeight,false)
 if(active)view(mode)
}
function makeRig(data,id){
 if(data.names.join('|')!==names[id].join('|'))throw Error('rig mismatch')
 const root=new T.Group(),bones=names[id].map(()=>new T.Group())
 root.add(...bones)
 const meshFrames=bones.map(b=>{
   const group=new T.Group();group.matrixAutoUpdate=false;b.add(group);return group
 })
 const white=material(0xe2e5e7,.48,.16),black=material(0x34383f,.44,.24),human=material(0xa19bd3,.66)
 let deform=null
 for(const part of data.parts){
   const g=new T.BufferGeometry(),pos=unpack(part.pos)
   g.setIndex(new T.BufferAttribute(unpack(part.tri,Uint32Array),1))
   g.setAttribute('position',new T.BufferAttribute(pos,3))
   if(part.bone!==undefined){
     const name=names[id][part.bone]
     g.setAttribute('normal',new T.BufferAttribute(unpack(part.norm),3))
     const dark=id==='g1'?part.section===0:/wrist|ankle|palm|hand|thumb|finger|index|middle|ring|pinky|elbow|head|waist/i.test(name)
     mesh(meshFrames[part.bone],g,dark?black:white)
   }else{
     // All eight LOD0 skin channels, including fingers. World matrices already contain parent transforms.
     const inv=part.inv.map(v=>new T.Matrix4().fromArray(v)),mat=bones.map(()=>new T.Matrix4())
     const src=pos.slice(),w=unpack(part.weights),idx=unpack(part.idx,Uint8Array)
     mesh(root,g,human).frustumCulled=false
     deform=()=>{
       bones.forEach((b,i)=>{b.updateMatrix();mat[i].multiplyMatrices(b.matrix,inv[i])})
       for(let i=0,k=0;i<src.length;i+=3){
         const x=src[i],y=src[i+1],z=src[i+2]
         let a=0,b=0,c=0
         for(let j=0;j<8;j++,k++){
           const weight=w[k];if(!weight)continue
           const e=mat[idx[k]].elements
           a+=weight*(e[0]*x+e[4]*y+e[8]*z+e[12])
           b+=weight*(e[1]*x+e[5]*y+e[9]*z+e[13])
           c+=weight*(e[2]*x+e[6]*y+e[10]*z+e[14])
         }
         pos[i]=a;pos[i+1]=b;pos[i+2]=c
       }
       g.attributes.position.needsUpdate=true;g.computeVertexNormals()
     }
   }
 }
 return {root,bones,meshFrames,deform,id}
}
function applyFrame(o,k,scale=1){
 const a=track
 o.position.set(a[k],a[k+2],a[k+1])
 o.quaternion.set(-a[k+3],-a[k+5],-a[k+4],a[k+6]).normalize()
 o.scale.set(a[k+7]*scale,a[k+9]*scale,a[k+8]*scale)
}
function samplePose(){
 const offset=Math.floor(frame)*(rig.bones.length+1)*10
 rig.bones.forEach((b,i)=>{
    applyFrame(b,offset+i*10)
    b.position.toArray(points.array,3*i)
 })
 points.needsUpdate=true
 rig.deform?.()
 focus.copy(rig.bones[pelvis].position)
 if(run.locomotion){
   const index=run.continuous?0:run.sections.findIndex(s=>frame<s.end)
   const changed=index!==segmentIndex
   if(changed){
     segmentIndex=index
     segments.forEach((part,i)=>part.root.visible=i===index)
     const part=segments[index]
     route=part.route;route.visible=$('#routeLine').getAttribute('aria-pressed')==='true'
     center=part.center;span=part.span
     initialView.set(.18,.48,.98)
     previousTarget.copy(focus)
     view(mode)
   }
 }else{
   applyFrame(prop,offset+rig.bones.length*10,run.scale)
   focus.lerp(prop.position,.3)
   focus.y=run.rig==='g1'?68:89
 }
 if(mode==='follow'){
   const delta=focus.clone().sub(previousTarget)
   controls.target.add(delta);camera.position.add(delta)
 }
 previousTarget.copy(focus)
 sun.target.position.copy(focus)
 sun.position.copy(focus).add(V(280,530,-300))
}
function view(next){
 if(!active||!renderer)return
 mode=next
 for(const k of ['orbit','follow','overhead'])setOn('#'+k,k===mode)
 const follow=mode==='follow',target=follow?focus:center
 const courseDist=Math.max(405,span*1.12/(2*Math.tan(T.MathUtils.degToRad(camera.fov/2))*Math.max(.7,camera.aspect)))
 const dist=follow?(run.locomotion?(run.rig==='g1'?355:420):(run.rig==='g1'?304:384)):run.continuous?courseDist:Math.max(405,span*1.9+200)
 scene.fog.near=run.continuous&&!follow?dist*.9:625
 scene.fog.far=run.continuous&&!follow?dist*2.5:1750
 const direction=mode==='overhead'?V(.001,1,0):initialView.clone()
 camera.position.copy(target).addScaledVector(direction.normalize(),dist*Math.max(1,.88/camera.aspect))
 controls.target.copy(target);controls.update();dirty=true
}
function buildRig(model){
 if(rig?.id!==run.rig){
   if(rig){scene.remove(rig.root);dispose(rig.root)}
   rig=makeRig(model,run.rig);scene.add(rig.root)
 }
 // Native UE readbacks and HOI tracks use different local skin bases for the same LOD0 meshes.
 const bindings=run.locomotion?locomotionBindings[run.rig]:null
 rig.meshFrames.forEach((group,i)=>{
   if(bindings)group.matrix.fromArray(bindings[i]);else group.matrix.identity()
   group.matrixWorldNeedsUpdate=true
 })
 dispose(stage)
 prop=null;route=null;segments=[];segmentIndex=-1
 dispose(skeleton)
 const n=rig.bones.length
 pelvis=names[run.rig].findIndex(k=>/^pelvis(_link)?$/.test(k))
 if(pelvis<0)throw Error('Missing pelvis bone')
 points=new T.BufferAttribute(new Float32Array(n*3),3)
 const marks=new T.Points(new T.BufferGeometry().setAttribute('position',points),new T.PointsMaterial({size:3,color:0x0768ae,depthTest:false}))
 marks.frustumCulled=false;marks.renderOrder=5;skeleton.add(marks)
}
function build(model,object){
 buildRig(model)
 const coords=unpack(object.xyz),tri=unpack(object.tri,Uint32Array)
 for(let i=0;i<coords.length;i+=3){const y=coords[i+1];coords[i+1]=coords[i+2];coords[i+2]=y}
 // Two reflections from source to UE to Three restore the original triangle winding.
 const g=new T.BufferGeometry()
 g.setAttribute('position',new T.BufferAttribute(coords,3));g.setIndex(new T.BufferAttribute(tri,1));g.computeVertexNormals()
 prop=mesh(stage,g,material(0x76b7cb,.63))
 const n=rig.bones.length
 const path=[],box=new T.Box3()
 for(let i=0;i<run.n;i++){
   const k=i*(n+1)*10,v=vec(track,k+n*10)
   path.push(v);box.expandByPoint(v);box.expandByPoint(vec(track,k+pelvis*10))
 }
 center=box.getCenter(V());center.y=75;span=box.getSize(V()).length()
 // Set the camera once from the recorded interaction, without rotating the scene.
 const mid=Math.floor(run.n*.46)
 initialView.copy(path[mid]).sub(vec(track,(mid*(n+1)+pelvis)*10))
 initialView.y=0
 if(initialView.lengthSq()<1)initialView.set(.94,.31,.39)
 else{
   initialView.normalize().applyAxisAngle(V(0,1,0),Math.PI*.38)
   initialView.y=.31
 }
 route=line(stage,path,0xa35d2a,true);route.visible=$('#routeLine').getAttribute('aria-pressed')==='true'
}
function buildLocomotion(model){
 buildRig(model)
 const stride=(rig.bones.length+1)*10
 const layouts=run.continuous?[{start:0,end:run.n,blocks:run.blocks}]:run.sections
 for(const section of layouts){
   const root=new T.Group(),bounds=new T.Box3(),path=[]
   root.visible=false;stage.add(root)
   for(const block of section.blocks){
     const [x,y,z]=block.center,[w,d,h]=block.size
     const obstacle=mesh(root,new T.BoxGeometry(w,h,d),material(0x9fb0b7,.82))
     obstacle.position.set(x,z,y)
     bounds.expandByObject(obstacle)
   }
   for(let i=section.start;i<section.end;i++){
     const v=vec(track,i*stride+pelvis*10)
     bounds.expandByPoint(v);path.push(v)
   }
   const trail=line(root,path,0xa35d2a,true)
   segments.push({root,route:trail,center:bounds.getCenter(V()),span:bounds.getSize(V()).length()})
 }
}
function options(){
 let pool=catalog
 keys.forEach((key,i)=>{
   const input=select(picks[i])
   const values=[...new Set(pool.map(x=>x[key]))]
   if(key!=='task')values.sort((a,b)=>order.indexOf(a)-order.indexOf(b))
   if(!values.includes(current[key]))current[key]=values[0]
   const display=key==='src'&&current.task!=='locomotion'?sourceOptions:values
   input.replaceChildren(...display.map(v=>new Option(label(v),v)))
   input.disabled=display.length<2
   input.value=current[key]
   pool=pool.filter(x=>x[key]===current[key])
 })
 $('#sourceCount').textContent='Clip '+(sourceOptions.indexOf(current.src)+1)+' / '+sourceOptions.length
 return pool[0]
}
function chooseSource(src){
 const item=catalog.find(c=>c.src===src)
 Object.assign(current,{src,task:item.task,object:item.object})
 loadCase()
}
function stepSource(delta){
 const i=sourceOptions.indexOf(current.src)
 chooseSource(sourceOptions[(i+delta+sourceOptions.length)%sourceOptions.length])
}
$('#previousSource').onclick=()=>stepSource(-1)
$('#nextSource').onclick=()=>stepSource(1)
async function loadCase(){
 if(!renderer){
   $('.phase').textContent='3D playback requires WebGL'
   player.setAttribute('aria-busy','false')
   return
 }
 const resume=playing
 const seq=++token,choice=options()
 active=false;play(false)
 player.setAttribute('aria-busy','true')
 $('.phase').textContent='Loading…'
 try{
   const result=choice.locomotion?null:featuredMotionResults.rows[choice.file]
   if(!choice.locomotion&&(!result||result.hash!==choice.hash))throw Error('Missing featured output')
   const [poses,model,object,patch]=await Promise.all([fetchAsset(choice.file),rig?.id===choice.rig?null:fetchAsset('mesh'+choice.rig),choice.locomotion?null:fetchAsset(choice.prop),result?.asset?fetchAsset(result.asset):null])
   if(seq!==token)return
   run=choice;frame=run.locomotion?0:Math.floor(run.n*.46);seek.max=run.n-1
   track=unpackMotion(poses)
   if(track.length!==run.n*(names[run.rig].length+1)*10)throw Error('pose length')
   if(patch)applyHandRefinement(track,patch,choice,result)
   if(run.locomotion)buildLocomotion(model);else build(model,object)
   player.dataset.pose=run.continuous?'display_baked':run.locomotion?'native_readback':patch?'extra_hand':'143'
   active=true
   update();view(mode)
   player.dataset.clip=choice.file
   if(resume)play(true)
   startOnView()
   if(seq>1&&location.protocol!=='file:'){
     const url=new URL(location);url.searchParams.set('clip',choice.file);url.hash='studio'
     history.replaceState(null,'',url)
   }
   player.setAttribute('aria-busy','false')
 }catch(e){
   if(seq!==token)return
   console.error(e);$('.phase').textContent='Cannot load clip'
   player.setAttribute('aria-busy','false')
 }
}
function update(){
  const i=Math.floor(frame)
  seek.value=i
  $('#count').textContent=String(i+1).padStart(3,'0')+' / '+run.n
  $('.phase').textContent=run.locomotion?run.sections.find(s=>i<s.end).label:run.effective==='planar_fallback'?'Planar fallback':run.src.replace('Cause_motion-','').replace('Bringing-','')
  if(renderer)samplePose()
  dirty=true
}
function play(value){
  if(value&&!active)return
  playing=value;previous=performance.now()
  $('#go').textContent=value?'Ⅱ':'▶'
  if(!value && active)update()
}
function move(n){if(!active)return;firstView=false;play(false);frame=Math.max(0,Math.min(run.n-1,n));update()}
picks.forEach((key,i)=>select(key).onchange=e=>{
 if(keys[i]==='src')return chooseSource(e.target.value)
 current[keys[i]]=e.target.value;loadCase()
})
for(const id of ['orbit','follow','overhead'])$('#'+id).onclick=()=>view(id)
$('#go').onclick=()=>{firstView=false;play(!playing)}
$('#prevFrame').onclick=()=>move(Math.floor(frame)-1)
$('#nextFrame').onclick=()=>move(Math.floor(frame)+1)
$('#speed').onchange=e=>speed=Number(e.target.value)
seek.oninput=()=>move(+seek.value)
$('#xray').onclick=()=>{skeleton.visible=!skeleton.visible;setOn('#xray',skeleton.visible);dirty=true}
$('#routeLine').onclick=()=>{if(!route)return;route.visible=!route.visible;setOn('#routeLine',route.visible);dirty=true}
$('#full').onclick=()=>{player.classList.toggle('expanded');setOn('#full',player.classList.contains('expanded'))}
document.addEventListener('keydown',e=>{if(e.key==='Escape'){player.classList.remove('expanded');setOn('#full',false)}})
host.onkeydown=e=>{
 if([' ','ArrowRight','ArrowLeft'].includes(e.key))e.preventDefault()
 if(e.key===' '){e.preventDefault();play(!playing)}
 if(e.key==='ArrowRight')move(Math.floor(frame)+1)
 if(e.key==='ArrowLeft')move(Math.floor(frame)-1)
}
document.addEventListener('visibilitychange',()=>{
 previous=performance.now()
})
function tick(now){
  if(visible&&active&&!document.hidden){
    if(playing){
      frame=(frame+Math.min(.2,Math.max(0,(now-previous)/1000))*30*speed)%run.n
      update()
    }
    if(dirty&&renderer){controls.update();renderer.render(scene,camera);dirty=false}
  }
  previous=now;requestAnimationFrame(tick)
}
let firstView=!matchMedia('(prefers-reduced-motion: reduce)').matches
function startOnView(){
 if(firstView&&active&&visible&&inView&&renderer){
   firstView=false
   play(true)
 }
}
let inView=false
new IntersectionObserver(([v])=>{
 visible=v.isIntersecting
 inView=v.intersectionRatio>=.45
 startOnView()
},{threshold:[0,.45]}).observe(player)
setOn('#routeLine',false)
loadCase(true)
requestAnimationFrame(tick)
})()

