group=t('Project','项目')
page('structure','Project layout','项目结构')
h('From a task to a frame','从任务到画面')
output(`moveanyx/
  episodes/     model.py  resources.py  runner.py
  tasks/        runtime.py
  retarget/
  motion/       articulation.py
  capture/      session.py  recording.py
  interactions/ model.py  fetch.py
  contact/      geometry and constraint solvers
  hoi/          pipeline.py  search.py  planning/
  replay/       tracks.py
  backend/      spear/  isaac/
  robots/       embodiment profiles and kinematics
  simulator.py  scene.py
MoveAnyX-UE/
  install.py
  Plugins/MoveAnyX/Source/SimCapture/
examples/
docs/
tests/`)
table([t('Responsibility','职责'),t('Module','模块')],[
 [t('Actors, cameras and tasks','实体、相机和任务'),'episodes/model.py'],
 [t('Motion selection and preparation','动作选择与准备'),'episodes/resources.py'],
 [t('World creation, video and result','创建世界、录像与结果'),'episodes/runner.py'],
 [t('Scheduling and task state','调度和任务状态'),'tasks/runtime.py'],
 [t('Motion conversion','动作转换'),'retarget/'],
 [t('Joint motion data and sampling','关节动作与逐帧采样'),'motion/articulation.py'],
 [t('HOI Nav execution and planning','HOI Nav 执行与规划'),'hoi/'],
 [t('Engine bridges','引擎连接'),'backend/'],
 [t('Scene capture','场景采集'),'MoveAnyX-UE/Plugins/MoveAnyX/Source/SimCapture/']
])
h('Call order','调用顺序')
output(`Episode.validate()
prepare_episode(episode, environment)
run_episode(prepared)
  simulator.load_world()
  world.spawn_all()
  world.run()
  world.close()`)
group=t('Python API','Python 接口')
const groups=[
 ['episodes','Episodes','任务声明',/episodes\//],
 ['tasks','Tasks & scheduling','任务与调度',/tasks\//],
 ['retarget-api','Motion & retargeting','动作与重定向',/retarget\//],
 ['interaction','Interactions','交互控制',/interaction|fetch/],
 ['nav-api','Navigation & search','导航与检索',/hoi\/|hoi_nav|relative|quality|locomotion|navigation/],
 ['sensors-api','Sensors & capture','传感器与采集',/sensor|capture|calibration/],
 ['backend','Backend protocol','后端协议',/backend\/base/],
 ['spear','SPEAR backend','SPEAR 后端',/backend\/spear/],
 ['isaac','Isaac backend','Isaac 后端',/backend\/isaac/],
 ['world','World & entities','世界与实体',/.*/]
]
const descriptions={
 Episode:['A runnable description of actors, assets, tasks and cameras. Use a nonempty Sequence.','组合实体、资源、任务和相机。tasks 需要非空 Sequence。'],
 Assets:['Register animation names, fixed clips and searchable collections under unique keys.','登记动画、指定片段与检索集合，三类资源不能重名。'],
 Person:['Ground position in UE centimetres. Use the name as actor in tasks.','position 是地面起点，单位为厘米。任务通过 actor 引用 name。'],
 Box:['Position is the centre. Size follows UE X, Y, Z in centimetres.','position 指中心，size_cm 按 UE 的 X、Y、Z 排列。'],
 Camera:['Omit target for a fixed camera. For a body mount, name a Person and choose first_person or third_person.','固定相机留空 target。挂载相机指定 Person 名称和 first_person 或 third_person。'],
 Capture:['Set image dimensions and a positive sampling interval in world frames.','指定图像宽高及采样步长，every_n_frames 为正整数。'],
 HiPHIReference:['Resolve a sample relative to the resource directory and choose a motion cycle.','sample 相对于资源根目录，cycle 指定动作周期。'],
 HiPHICollection:['Match the object mesh against a dataset under size, height and standoff limits.','按尺寸比例、高差和站位距离限制，在数据集中检索与物体网格匹配的片段。'],
 prepare_episode:['Validate assets and resolve motion before launching simulation. Returns PreparedEpisode.','启动前校验声明、解析资源并准备动作，返回 PreparedEpisode。'],
 run_episode:['Execute one prepared sequence and write trace and result JSON. Returns TaskResult or raises TaskError. An injected simulator remains caller-owned.','执行已准备的任务并写出轨迹与结果。成功返回 TaskResult，失败抛出 TaskError。外部传入的模拟器由调用方关闭。'],
 Navigate:['Move the actor to a ground point. Speed is in cm/s and the arrival tolerance in cm.','前往地面目标点。速度用厘米每秒，到达半径用厘米。'],
 Reference:['Select a declared animation or reference by key.','按键名选择已声明的动画或固定参考。'],
 Search:['Resolve a collection key during preparation.','准备阶段按集合键名检索候选动作。'],
 Sequence:['Run child tasks one by one, in tuple order.','按元组顺序逐个执行子任务。'],
 Parallel:['Schedule independent children concurrently. Check for conflicting resource ownership.','并行执行独立子任务，注意避免资源占用冲突。'],
 Play:['Play a queue of animation references on one actor.','让同一角色依次播放一组动作引用。'],
 Interact:['Name the actor, target and kind of interaction. Supply the goal for that kind.','指定发起角色、目标、交互类型和对应目标。'],
 Route:['Object points include both centres. humanoid_ground points are ground waypoints.','object 模式包含起终点中心。humanoid_ground 模式指定人形地面途经点。'],
 ObjectMotionGoal:['Set the final centre of the object and its route.','指定物体终点中心与路线。'],
 TaskSpec:['Bind a task to motion selection and execution options.','绑定任务、动作选择和执行参数。'],
 TaskResult:['Inspect succeeded, completed_frames and recordings. On failure use error_code and error.','检查 succeeded、completed_frames 与 recordings。失败时读取 error_code 和 error。'],
 'World.run':['Run a task until termination. Supply capture, on_step and max_frames as keyword options. Returns TaskResult.','执行任务至结束。可传入 capture、on_step 和 max_frames 关键字参数，返回 TaskResult。'],
 'Episode.validate':['Raise ValueError on invalid names, camera mounts, task structure or sampling intervals.','名称、相机挂点、任务结构或采样间隔无效时抛出 ValueError。'],
 Environment:['Bundle simulator configuration, map, embodiment and preparation context.','组合模拟器配置、地图、本体和准备上下文。'],
 PreparationContext:['Provide resource and output roots, embodiment and motion provider to the adapter.','向适配器传递资源目录、输出目录、本体和动作提供函数。']
}
const symbols=[],links=new Map(),byName=new Map(apiItems.map(x=>[x.name,x]))
const groupOf=x=>groups.find(g=>g[3].test(x.source))[0]
for(const x of apiItems){
 const link='#'+groupOf(x)+'/'+x.name
 links.set(x.name,link)
 for(const m of x.members)links.set(x.name+'.'+m.name,link+'.'+m.name)
}
const method=(name,k)=>byName.get(name)?.members.find(m=>m.name===k)
const forwarded={
 'World.run':['run','prepare'],'World.prepare':['prepare'],'World.submit':['prepare'],
 'TaskScheduler.run':['prepare'],'TaskScheduler.submit':['prepare']
}
const extraErrors={
 prepare_episode:[['FileExistsError',t('Output path already exists. Use a new name.','输出目录已存在。换一个新路径。')],['TaskError',t('Read result.error when asset preparation fails.','准备资源失败，查看 result.error。')]],
 run_episode:[['TaskError',t('Read result.json and trace.json in the task directory.','任务执行失败，查看输出目录的 result.json 与 trace.json。')]],
 'SensorFrame.data':[['KeyError',t('The frame lacks this channel. Check frame.arrays.keys().','该帧没有这个通道。检查 frame.arrays.keys()。')]],
 'World.run':[['ValueError',t('Check max_frames and which world owns the handle.','检查 max_frames 和句柄所属世界。')],['TaskError',t('Read error.result. An unfinished task is cancelled when the frame limit is reached.','读取异常的 result。达到帧数上限时未完成的任务会被取消。')]],
 'World.prepare':[['TaskPreparationError',t('Check entity names, motion keys and backend support.','核对实体名称、动作键名和后端能力。')]],
 'World.submit':[['ValueError',t('A prepared plan may only be submitted once.','准备好的计划只可提交一次。')]],
 retarget_motion:[['RetargetBackendUnavailable',t('Check the configured solver and its dependencies.','核对求解器和依赖路径。')]]
}
const exampleLinks={
 minimal:'Simulator World SensorConfig',
 sensors:'SensorConfig SensorPose Camera SensorMount SensorFrame SensorFrame.data Recording ImuSensorConfig LidarSensorConfig RadarSensorConfig GnssSensorConfig OpticalFlowSensorConfig capture_point_tracks',
 locomotion:'Navigate Sequence Person NavigationStatus ExpertNavigationPolicy',
 replay:'MotionSource MotionSourceAdapter PreparedMotionSource prepare_motion_source RetargetRequest ContactInterval HoiRetargetBackend retarget_motion Play Playback Reference',
 hoi:'Episode Person HiPHIReference Box Route ObjectMotionGoal Interact TaskSpec HiphiHoiNavRequest HiPHICollection Search SearchedHoiNavQuery prepare_episode run_episode World.run TaskResult',
}
function ref(key,label=key){
 return links.has(key)?'<a href="'+links.get(key)+'">'+esc(label)+'</a>':esc(label)
}
function types(value){
 return esc(value).replace(/\b[A-Z][a-zA-Z0-9_]*\b/g,key=>ref(key))
}
for(const [id,names] of Object.entries(exampleLinks)){
 const article=pages.find(p=>p.id===id)
 article.html+='<h2>'+t('Related interfaces','相关接口')+'</h2><div class="methodlist">'+names.split(' ').map(k=>ref(k)).join(' ')+'</div>'
}
const unitHints=[
 [/_cm_s$|_cm_per_second$/,'cm/s'],[/_m_s2$/,'m/s²'],[/_cm$/,'cm'],[/_degrees$|_deg$/,'°'],[/_seconds$/,'s'],[/_hz$/,'Hz'],[/_kg$/,'kg'],[/_newtons$/,'N'],[/_m$/,'m']
]
function params(x,key){
 const list=x.args.filter(p=>!p.name.startsWith('_'))
 const extra=forwarded[key]
 if(!extra)return list
 return list.filter(p=>p.name!=='options').concat(extra.flatMap(name=>method('TaskScheduler',name).args.filter(p=>p.mode==='KEYWORD_ONLY')))
}
function parameter(p,key){
 const vararg=p.mode.startsWith('VAR_')
 const type=p.type?types(p.type):''
 const n=p.name
 const info=argHelp[key+'.'+n]||argHelp[n]||unitHints.find(([re])=>re.test(n))?.[1]
 const label=p.mode==='KEYWORD_ONLY'?t('keyword only','仅限关键字'):p.mode==='POSITIONAL_ONLY'?t('positional only','仅限位置'):''
 const value='default' in p?t('default','默认')+' <code>'+esc(p.default)+'</code>':vararg?'':t('required','必填')
 return '<div><dt><code>'+esc((vararg?p.mode==='VAR_KEYWORD'?'**':'*':'')+n)+'</code></dt><dd>'+
 [type,label,value].filter(Boolean).join(' / ')+(info?'<div>'+esc(info)+'</div>':'')+'</dd></div>'
}
function describe(x,key){
 const text=contracts[key]||descriptions[key]?.[zh?1:0]||contracts[x.name]
 const kind={property:t('Property','属性'),method:t('Method','方法'),classMethod:t('Class method','类方法'),staticMethod:t('Static method','静态方法'),function:t('Function','函数'),class:t('Class','类'),enum:t('Enumeration','枚举')}[x.kind]
 const out=x.unavailable?'':x.out||resultTypes[key]||resultTypes[x.name]
 const isProp=x.kind==='property'
 const long=x.sig.length>240
 const signature=x.name+(isProp?'':long?'(…)':x.sig)+(out&&out!=='None'?' → '+out:'')
 add('<div class="sig"><b>'+kind+'</b> '+types(signature)+'</div>')
 if(x.unavailable)add('<p class="unsupported">'+t('This implementation raises NotImplementedError.','该实现直接抛出 NotImplementedError，当前无法调用。')+'</p>')
 else if(x.abstract)add('<p class="abstract">'+t('Abstract method. Select a concrete backend or adapter.','抽象方法。请使用具体后端或适配器。')+'</p>')
 if(text)add('<p>'+esc(text)+'</p>')
 if(long)add('<details><summary>'+t('Full signature','完整签名')+'</summary><pre class="result">'+types(x.name+x.sig)+'</pre></details>')
 if(x.values)code(JSON.stringify(x.values,null,2))
 const args=params(x,key)
 const expanded=['World.run','World.prepare','World.submit','Episode','Navigate','prepare_episode','run_episode','SensorFrame.data','RetargetRequest'].includes(key)
 if(args.length){
  add('<details class="params"'+(expanded?' open':'')+'><summary>'+t('Parameters','参数')+' ('+args.length+')</summary>')
  if(forwarded[key])add('<p>'+t('Pass the named options directly as keywords.','展开的可选参数可直接按关键字传入。')+'</p>')
  add('<dl>'+args.map(p=>parameter(p,key)).join('')+'</dl></details>')
 }
 if(out&&!['class','enum'].includes(x.kind))add('<p class="out"><b>'+(isProp?t('Value','属性值'):t('Returns','返回'))+'</b>　'+types(out)+'</p>')
 const errors=extraErrors[key]||x.raises||[]
 if(errors.length)add('<details class="errors"'+(expanded?' open':'')+'><summary>'+t('Exceptions','异常')+' / '+[...new Set(errors.map(e=>e[0]))].map(n=>ref(n)).join(', ')+'</summary><ul>'+errors.map(([n,s])=>'<li><code>'+ref(n)+'</code> '+esc(s)+'</li>').join('')+'</ul></details>')
 if(x.doc)add('<details class="native"><summary>'+t('Python docstring','Python 原文')+'</summary><div class="docstr">'+esc(x.doc)+'</div></details>')
 if(x.source)add('<small>'+esc(x.source)+' / L'+x.line+'</small>')
 const related=Object.entries(exampleLinks).filter(([id,names])=>names.split(' ').includes(key))
 if(related.length)add('<div class="recipes">'+t('Examples','示例')+'　'+related.map(([id])=>'<a href="#'+id+'">'+pages.find(p=>p.id===id).title+'</a>').join(' / ')+'</div>')
 symbols.push([key,links.get(key),[text,...args.map(p=>p.name)].join(' ').toLowerCase()])
}
for(const [id,en,cn] of groups){
 page(id,en,cn)
 const entries=apiItems.filter(x=>groupOf(x)===id)
 add('<div class="methodlist index">'+entries.map(x=>ref(x.name)).join(' ')+'</div>')
 for(const x of entries){
   h(x.name,x.name)
   describe(x,x.name)
   code('from '+x.module+' import '+x.name)
   if(x.members.length)add('<div class="methodlist">'+x.members.map(m=>ref(x.name+'.'+m.name,m.name)).join(' ')+'</div>')
   for(const m of x.members){
     const key=x.name+'.'+m.name
     add('<h3 data-symbol="'+key+'">'+ref(key)+'</h3>')
     describe(m,key)
   }
 }
}
