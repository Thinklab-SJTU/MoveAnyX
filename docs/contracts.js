// Keys shared across backends describe their common contract. Class-qualified entries take precedence.
function bilingual(rows){
 const entries=Object.create(null)
 for(const row of rows.trim().split('\n')){
   const [names,en,cn]=row.split('|')
   if(!en||!cn)throw Error('Incomplete reference note '+names)
   for(const name of names.split(' '))entries[name]=t(en,cn)
 }
 return entries
}
const contracts=bilingual(`
Adaptation|Set mode to authored to keep the source motion or contact to fit task contacts.|mode 取 authored 时保留原动作，取 contact 时适配任务接触。默认使用 contact。
Playback|Set repetitions and speed. continue_root preserves root progression and force_origin resets the origin.|设置播放次数和速率。continue_root 延续根运动，force_origin 强制回到原点。
EntityRef|Identify an entity by world, generation and name. Resolve it again after reloading a world.|按世界标识、代次和名称定位实体。重载世界后应重新取得引用。
PreparedTask|A single-use plan returned by prepare. Submit once in its original world, or discard it before submission.|prepare 返回的一次性计划。只能在原世界提交一次，未提交时可丢弃。
Resources|Register named animations, collections or execution profiles before preparing a task.|准备任务前在这里登记动作、检索集合或执行配置。
TaskError|Catch this exception and inspect its result for the error code and completed frame count.|捕获异常后从 result 读取错误码和已完成帧数。
TaskPreparationError|A task failed while resolving entities, resources or backend support. Read result.error_code.|解析实体、资源或后端能力时失败。检查 result.error_code。
TaskStatus|A snapshot of the current phase, state, error and number of committed frames.|记录任务当前阶段、状态、错误和已确认的帧数。
TaskState|Compare with SUCCEEDED, FAILED or CANCELLED to distinguish terminal outcomes.|用 SUCCEEDED、FAILED、CANCELLED 区分三种结束状态。
TaskHandle|Returned by submit. Advance the world, inspect status and read result only after done becomes true.|submit 返回的句柄。通过世界步进推动任务，读取 status，等 done 为真再取 result。
TaskScheduler|Coordinates prepared plans and claims on world resources. Usually accessed through world.tasks.|通过 world.tasks 管理计划和资源占用，协调同一世界的任务。
NativeInteractionProfile|Wrap an existing native interaction for use in a declarative Interact task.|把原生交互封装成声明式 Interact 的执行配置。
HoiNavExecutionProfile|Configure walking speed, lower-body assets, hand pose and foot constraints for a selected HOI motion.|设置交互动作的步速、下肢动画、手姿与足部约束。
HiphiRetargetConfig|Choose the original sample, object mesh, body model, time window, stage and fresh output folder.|指定原始样本、物体网格、人体模型、时间段、求解阶段与新输出目录。
HiphiRetargetResult|Inspect the output directory and report before opening the contact replay.|通过 output 和 report 查找产物，再读取接触回放。
ObjectAppearance|Specify colour, texture, roughness, metalness and UV mapping for a scene object.|为场景物体配置颜色、贴图、粗糙度、金属度及纹理坐标。
FetchInteraction|Choose an object category and hand, then define the destination, hold time and placement behaviour.|指定物体类别和用手，设置目的地、持有时长与放下方式。
HiphiHoiNavRequest|Combine a source action and embodiment with object endpoints, route, speed and camera mounts.|将源动作、本体与物体起终点、路径、速度及相机挂点组合成回放请求。
HiphiHoiNavResult|Read the outputs and observations of a fixed-source HiPHI navigation run.|通过此结果读取指定 HiPHI 样本的导航产物与观测信息。
HoiNavEmbodiment|Choose the body and resources used to interpret an interaction plan.|指定执行交互计划的本体与相关资源。
HoiNavReplayPlan|Contains the prepared route and playback settings. Check total_distance_cm before execution.|包含已准备的路线和回放参数。执行前可读 total_distance_cm 检查长度。
SearchedHiphiHoiNavResult|Pairs a search selection with the execution result and its report path.|把检索命中与执行结果关联起来，通过 report 取得报告路径。
SearchedHoiNavSelection|Inspect the chosen sample, cycle and matching information. Export it with to_dict().|读取选中的样本、周期与匹配信息，可通过 to_dict() 导出。
MapCheckReport|Use format() to read the results of the map checks together.|用 format() 汇总查看地图各项检查结果。
AnimationStatus|Inspect animation playback state and progress after stepping the world.|世界步进后读取动画播放状态与进度。
InteractionStatus|Read the running interaction state, progress and error to decide what to do next.|读取交互状态、进度和错误，决定下一步操作。
NavigationStatus|Compare the current position and remaining distance to the requested destination.|比较当前位置、目标与剩余距离，判断导航进度。
LocomotionStatus|Inspect terrain mode, animation and requested versus applied walking speed.|检查地形模式、动作以及请求速度和实际采用的速度。
SpearBackend|Bridge an existing SPEAR instance to the common world, humanoid and sensor interfaces.|把已有 SPEAR 实例接到统一的世界、人形和传感器接口。
SensorCaptureFuture|A pending sensor read. Resolve it with get() when the frame is needed.|表示待完成的传感器读取，需要该帧时调用 get()。
HumanoidInstance|World-owned humanoid reference used for navigation, animation queues and interactions.|在世界中引用人形，通过它导航、编排动画和发起交互。
SensorInstance|Use this world reference to mount a sensor, read a frame or control a recording.|用世界中的传感器引用设置挂点、读取单帧或管理录制。
SimulatorConfig|Set the launch mode, project, backend, RPC port and fixed time step in seconds.|配置启动方式、工程、后端、RPC 端口及固定时间步长，步长单位为秒。
ActorResource|Describe the asset or geometry, size and collision settings used when spawning an actor.|描述生成场景实体所用的资产或几何、尺寸与碰撞设置。
EntityPose|Specify X, Y, Z in centimetres and pitch, yaw, roll in degrees.|X、Y、Z 以厘米为单位，俯仰、偏航、滚转以度为单位。
EntityState|Combine the entity pose with visibility, collision and validity flags.|把实体位姿、可见性、碰撞开关和有效标记组合到一起。
CaptureConfig|Group recordings to be sampled on the same world clock during run().|将多个录制配置组合起来，在 run() 中按同一个世界时钟采样。
Recording|Write one sensor channel to a path. Match fps to the world frequency divided by every_n_frames.|把一个传感器通道写入指定路径。fps 应等于世界频率除以采样间隔。
action|Load the selected sample and cycle with this context’s action loader.|调用上下文的动作加载函数，传入样本路径和周期。
path|Resolve a resource inside the bundle. Reject missing files and paths outside resource_root.|在资源包内解析相对路径，文件不存在或超出资源根目录会报错。
collection|Register a collection and return a Search selector for its key.|注册检索集合并返回引用该键的 Search。
motion|Register a motion provider and return a Reference for its key.|登记动作提供者并返回引用该键的 Reference。
profile|Register an execution profile and return its key for TaskSpec.|登记执行配置，返回可传给 TaskSpec 的键名。
succeeded|True only when the final state is TaskState.SUCCEEDED.|仅在最终状态为 TaskState.SUCCEEDED 时为真。
done|True when the task has succeeded, failed or been cancelled.|任务成功、失败或取消后为真。
result|Read the final TaskResult. Reading it before completion raises RuntimeError.|取得最终 TaskResult。任务未结束时读取会触发 RuntimeError。
TaskHandle.status|Latest TaskStatus snapshot. Reading it does not advance the world.|读取最近的 TaskStatus 快照。该操作不会推进世界时钟。
metrics|Read a copy of the driver’s current metrics.|获取执行器当前指标的副本。
provenance|Read a copy of the active driver’s source and preparation metadata.|取得当前执行器的来源与准备信息副本。
TaskHandle.cancel TaskScheduler.cancel|Cancel a live task and release its claims. Cancelling a finished task returns the existing result.|取消进行中的任务并释放资源。任务已完成时直接返回已有结果。
has_claims|True while any submitted plan still owns resources.|只要还有已提交计划占用资源就返回真。
entity|Resolve a name, reference or instance in this world and reject stale references.|把名称、引用或实例解析为当前世界的实体，拒绝过期引用。
normalize_leaf|Resolve a single task and return its canonical form, claims, actor and target.|解析单个任务，返回规范化任务、占用资源、角色及目标。
normalize_intent|Normalize nested tasks and collect their resource claims before scheduling.|规范化嵌套任务，并汇总调度前需要占用的资源。
World.prepare TaskScheduler.prepare|Bind entities and motion sources without advancing the simulation. Reuse the resulting plan for one submission only.|解析实体和动作资源，准备期间不推进仿真。返回的计划只能提交一次。
submit|Claim resources and return a TaskHandle. Call world.step() to advance it or world.run(handle) to wait.|占用所需资源并返回 TaskHandle。调用 world.step() 推进，或用 world.run(handle) 等待结束。
take_child_plan|Mark each child plan as consumed to prevent a second submission.|把各子计划标记为已使用，防止二次提交。
discard|Release an unused plan. Cancel submitted tasks through their handle instead.|释放未提交计划。已提交的任务通过句柄取消。
before_step|Start ready tasks and run the active drivers before the next world frame.|在下一世界帧之前启动就绪任务并运行执行器。
after_step|Count a committed world frame and process each running driver’s verdict.|计入已确认的世界帧并处理各执行器返回的状态。
fail_uncommitted_step|Fail running tasks after a world update that could not be committed.|世界步进未能确认时，将执行中的任务标记为失败。
TaskScheduler.run World.run|Advance a task or handle until completion or max_frames. on_step receives a handle. With raise_on_failure=False inspect the returned TaskResult for task failures.|执行任务或句柄，直到结束或达到 max_frames。on_step 接收句柄。设置 raise_on_failure=False 后可从返回的 TaskResult 检查任务失败信息。
TaskScheduler.close|Cancel active handles and discard outstanding plans.|取消活动句柄并释放未使用计划。
wait_existing|Wait for an existing animation, interaction or navigation action and return its native status.|等待已发起的动画、交互或导航操作，返回对应的原生状态。
TaskSpec|Pair a task with motion selection, optional execution profile and adaptation settings.|为任务绑定动作选择方式、执行配置与适配策略。
prepare|Resolve the requested actors, action and execution options before starting the interaction.|在开始交互前解析所需实体、动作与执行参数。
supports|Check whether the backend accepts this request format. Runtime dependencies are checked later.|判断后端是否支持请求格式，运行环境依赖会在执行时另行检查。
retarget|Validate the job and run the configured solver for the selected target skeleton.|校验任务，调用配置的求解器为指定目标骨架重定向。
from_environment|Read solver executable, paths and environment settings from the current process.|读取当前进程提供的求解器程序、路径和环境配置。
to_request|Build a RetargetRequest with the source, one object track and contact intervals.|用源动作、一条物体轨迹和接触区间构建 RetargetRequest。
HiphiRetargetExecutor.run|Invoke the configured HiPHI preparation and retargeting process and return its output report.|调用配置好的 HiPHI 准备和重定向流程，返回输出报告。
contact_replay|Resolve the contact replay file from the solver report.|从求解报告定位接触回放文件。
adapt|Convert the source in the supplied working directory and return the adapted motion.|在指定工作目录中转换源动作并返回适配结果。
normalize_root|Convert root coordinates to the adapter’s canonical basis before writing the motion.|写出动作前按适配器约定转换根节点坐标系。
from_payload|Construct the appearance from serializable material fields.|从可序列化的材质字段构造外观配置。
to_payload|Convert this configuration to plain values for the backend.|将配置转换为可传递给后端的普通数据。
sample|Draw one appearance using the supplied random seed.|使用传入的随机种子抽取一套物体外观。
matrix|Build the 3 × 3 camera intrinsic matrix from focal lengths and principal point.|用焦距和主点坐标构造 3 × 3 相机内参矩阵。
`)
Object.assign(contracts,bilingual(`
validate|Check the supplied fields before use. Invalid input raises an exception.|使用前检查当前配置的字段，输入无效时抛出异常。
ObjectMotionGoal.get|Read destination or route, falling back to default for an unknown key.|按键取得 destination 或 route。键不存在时返回 default。
items keys values|Iterate over the destination and route entries in this goal.|按映射接口访问目标点和路线的键值、键或值。
object_size_cm|Read the target geometry dimensions along UE X, Y and Z in centimetres.|读取目标几何沿 UE 三轴的尺寸，单位为厘米。
HoiNavCollection.resolve|Resolve the collection before starting the world and return a copy with the prepared selection.|启动世界前解析候选库，返回带有准备结果的集合副本。
name|Read the registered identifier for this object.|读取对象注册名称。
kind|Read the interaction or resource kind used for dispatch.|读取用于选择执行方式的交互或资源类别。
navigation_phase_times|Calculate the time boundaries of the navigation phases.|计算各导航阶段的时间边界。
normalized_hold_direction|Resolve the configured carrying direction to its enum value.|把抱持方向转换为对应枚举值。
normalized_mode|Convert the configured interaction mode to its canonical representation.|将交互模式转换为标准表示。
normalized_playback_mode|Resolve how the source motion will be replayed.|解析源动作的回放模式。
normalized_physics_backend|Resolve the configured interaction physics provider.|解析交互使用的物理后端。
original_motion|Read the source playback plan with its original frame indices.|读取含原始帧索引的回放计划。
prepare_retarget_job|Assemble object tracks and contacts into a retargeting job.|把物体轨迹和接触区间组装成重定向任务。
resolved_carry_height|Determine the effective hold height in centimetres.|确定实际采用的抱持高度，单位为厘米。
resolved_runtime_contact_policy|Resolve the runtime contact constraints for the playback mode.|根据回放方式确定执行时使用的接触策略。
resolved_transition_seconds|Resolve the effective transition duration in seconds.|取得实际采用的过渡时长，单位为秒。
split_motion|Split the motion into entry, repeating transport and exit phases.|将动作拆为起始、循环运输和结束三个阶段。
validate_original_asset|Check that original playback has a suitable source animation.|校验原始回放所需的动作资产。
validate_phase_assets|Validate the animation assets used by the individual playback phases.|检查各阶段使用的动画资产。
move_backward|Whether the travel direction requires backward locomotion.|读取当前行进方向是否需要倒走。
path_facing_offset_degrees|Read the facing offset relative to the route tangent in degrees.|读取朝向相对于路径切线的角度偏移。
travel_direction|Resolve the travel direction of the selected motion.|取得当前动作的行进方向。
duration_seconds|Playback duration in seconds computed from the source timing.|按源动作时间信息计算的时长，单位为秒。
frame_count|Number of frames in the selected interval.|所选片段包含的帧数。
from_source|Declare a raw HiPHI source, object mesh and model for preparation.|从原始 HiPHI 片段、物体网格和人体模型构造动作声明。
resolve_replay|Resolve the replay path for this action using its configured executor.|根据动作配置与执行器解析回放文件路径。
retarget_config|Build the HiPHI solver configuration from this action.|按当前动作构造 HiPHI 重定向配置。
for_source_track|Construct a request using the original source trajectory.|使用源动作中的原始轨迹构造请求。
prepared_for_playback|Finalize the source and route settings needed for replay.|在回放前确定所需的动作与路线设置。
embodiment_name|Identifier of the body selected by the replay plan.|回放计划选用的本体标识。
total_distance_cm|Sum of the route segment lengths in centimetres.|路线各段长度之和，单位为厘米。
build|Index clips from hiphi_root for a specific action and object category.|按动作与物体类别从 hiphi_root 建立样本索引。
search|Find a suitable source clip for the object, heights and speed constraints.|按物体、起终点高度和速度约束检索合适的源片段。
with_camera_mounts|Return a prepared request with replacement camera mounts.|替换相机挂点并返回新的准备结果。
query|Convert the target mesh size, poses and route into a search query.|把目标网格尺寸、位置与路线转成检索条件。
SearchedHiphiHoiNavRequest.prepare|Search and prepare the selected source for playback before entering the world.|进入世界前检索并准备所选回放动作。
SearchedHiphiHoiNavRequest.resolve|Select a clip and construct a playback request with the resolved waypoints.|选择片段，并按解析后的途经点构造回放请求。
search_speed_cm_s|Use the requested speed or derive it from route length and walking time.|优先使用指定速度，也可从路线长度与行走时长计算检索速度。
report|Locate the search report associated with this result.|定位与当前结果对应的检索报告。
relative_heights_cm|Read the start and end heights relative to the ground in centimetres.|读取起终点相对地面的高度，单位为厘米。
to_dict|Serialize the matching decision for inspection or storage.|把检索选择信息转成便于查看或保存的字典。
check|Run registered checks for this map, optionally building navigation data.|运行已注册的地图检查，可选择构建导航数据。
register|Add a map validation rule to this checker.|向检查器登记一条地图校验规则。
require_valid|Return the map report or raise RuntimeError if validation fails.|通过时返回地图报告，校验失败时抛出 RuntimeError。
rules|Read the map validation rules registered with this checker.|查看当前检查器登记的地图规则。
format|Format the map report as a readable diagnostic string.|将地图报告整理为可读的诊断字符串。
from_backend|Convert backend map diagnostics to a MapCheckReport.|把后端的地图诊断数据转为 MapCheckReport。
animation_status|Read the current animation status without starting a new animation.|查询当前动画状态，保留现有播放进度。
animation_status_async|Request the animation status and resolve it later with get().|异步请求动画状态，稍后通过 get() 取回。
attach_sensor attach|Mount a sensor at the specified target and relative pose.|按挂载目标与相对位姿安装传感器。
call|Invoke the supplied callable through this backend and return its value.|经当前后端调用传入函数并返回其结果。
cancel_navigation cancel|Cancel active navigation and read the resulting navigation status.|取消正在进行的导航并读取操作后的导航状态。
capture_sensor Sensor.capture SensorInstance.capture|Read the sensor’s current channels in one SensorFrame.|把传感器当前各通道读入一个 SensorFrame。
capture_sensor_async capture_async|Request capture now and collect the SensorFrame with get().|异步发起采集，稍后调用 get() 取得 SensorFrame。
capture_sensor_trajectory capture_trajectory|Sample each supplied pose in sequence. Set relative for coordinates local to the parent.|依次在给定位姿上采样。使用相对父对象的坐标时设置 relative。
check_hoi_entity_binding|Check whether the active actor and target can be bound for this interaction.|检查角色和目标能否绑定到当前交互。
destroy_actor destroy_humanoid destroy_sensor destroy|Release this runtime object. Reacquire it before issuing more commands.|释放运行时对象。继续操作前需要重新获取实例。
disable_automatic_locomotion|Stop automatic selection of walking animations.|关闭行走动作的自动选择。
enable_automatic_locomotion|Let the movement controller select locomotion animations automatically.|启用移动控制器自动选择移动动画。
entity_identity|Read the backend identity used to distinguish scene entities.|读取后端用于区分场景实体的标识。
find_actor find_humanoid find_interaction_target find|Look up an existing scene object by name without spawning it.|按名称查找已有场景对象，不会生成新对象。
get_entity_pose pose|Read the entity’s current position and rotation in world coordinates.|读取实体在世界坐标系中的当前位置和旋转。
get_entity_state state|Read pose, visibility, collision and validity together.|一起读取位姿、可见性、碰撞和有效性。
get_hoi_nav_replay_root_poses|Read the sequence of recorded root poses for a replay.|取得回放中的根节点位姿序列。
get_sensor_actor actor|Read the backend object associated with the sensor.|取得传感器对应的后端对象。
interaction_status|Inspect the current interaction state and any reported error.|查询当前交互状态及错误信息。
invalidate_humanoid invalidate_sensor invalidate|Mark a stale handle as unusable after its native object has been released.|原生对象释放后，将旧句柄标记为无效。
list_sensor_types|List the sensor types exposed by this backend.|列出当前后端提供的传感器类型。
load_world|Open the requested level. Simulator.load_world closes an existing world first.|加载指定关卡。Simulator.load_world 会先关闭已打开的世界。
locomotion_status|Inspect terrain mode, walking animation and foot support.|读取地形模式、当前行走动画及脚部支撑状态。
navigate_to start|Start navigation to the ground destination and return the initial status.|发起前往地面目标点的导航，返回初始状态。
navigation_status|Read arrival state, remaining distance and current position.|查看到达状态、剩余距离和当前位置。
play_animation|Start the requested animation and read its status.|开始播放指定动作并读取状态。
play_animation_async|Start an animation and return a future for its status.|启动动画，返回稍后获取状态的异步对象。
schedule_animations schedule|Queue actions in the supplied order for this humanoid.|按输入顺序为人形安排动作队列。
schedule_animations_async|Submit an ordered animation queue and resolve its status asynchronously.|异步提交动作队列并读取状态。
send_animation send_schedule send_stop_animation|Send the corresponding animation command without waiting for completion.|发送对应的动画指令，调用时不等待动作结束。
set_entity_pose|Update the position and orientation of a scene entity.|更新场景实体的位置和朝向。
set_entity_state set_state|Update the specified visibility or collision flags.|设置实体的可见性或碰撞开关。
set_hoi_nav_humanoid_appearance set_hoi_nav_object_appearance|Apply material settings to the humanoid or object used by the replay.|将材质配置应用到当前回放的人形或物体。
set_sensor_pose Sensor.set_pose|Set the sensor pose in world space or relative to its parent.|以世界坐标或相对父对象的坐标设置传感器位姿。
spawn_actor spawn_humanoid spawn_sensor spawn|Instantiate a runtime object using the supplied configuration.|按传入的配置创建运行时对象。
start_interaction interact|Begin the selected interaction with a target and return its initial state.|向目标发起指定交互并返回初始状态。
start_world World.start|Start world execution after the entities are ready.|在实体准备好后启动世界运行。
step_world step|Advance the requested number of simulation frames. Rendering depends on render and backend support.|推进指定帧数。是否渲染由 render 参数和后端支持情况决定。
stop_animation|Stop active animation playback and return its updated status.|停止当前动画并返回更新后的状态。
stop_animation_async|Request an animation stop and read the resulting status later.|异步请求停止动画，稍后读取状态。
stop_interaction|Stop the active interaction and inspect the returned state.|停止当前交互并读取返回的状态。
stop_world stop|Stop the active world’s execution.|停止当前世界运行。
validate_hoi_sensor_mount|Check whether the specified sensor mount works with this HOI replay.|检查传感器挂点是否适用于当前交互回放。
validate_step_options|Check whether this backend accepts the requested rendering mode for a step.|检查后端是否支持此次步进的渲染选项。
world_generation|Read the current scene generation used to detect stale handles.|读取当前场景代次，用于检测过期句柄。
status|Read both the navigation and locomotion status of the controlled humanoid.|同时读取受控人形的导航状态和移动状态。
`))
Object.assign(contracts,bilingual(`
get|Resolve the asynchronous request and return the captured frame or animation status.|等待异步请求完成，返回采集帧或动画状态。
attach_hoi_nav_replay_sensor|Bind the sensor to its selected replay mount.|把传感器绑定到回放中的指定挂点。
close|Release resources owned by this instance at the end of the session.|结束时释放当前实例管理的资源。
World.close|Tear down task execution, capture and owned entities for this world.|关闭任务、采集和由该世界管理的实体。
destroy_hoi_nav_replay|Release the backend’s replay actor and associated state.|释放后端中的交互回放对象与状态。
get_hoi_nav_articulated_replay|Return the articulated replay if one was created for this actor.|返回该角色的关节回放实例，未创建时返回 None。
get_hoi_nav_replay_representation|Read how this backend represents the replay body.|读取后端表示回放本体的方式。
hoi_nav_supports_ground_push_pull|Check backend support for grounded push and pull.|检查后端对贴地推拉的支持。
hoi_nav_supports_object_relative_pose|Check whether poses relative to an object are supported.|检查后端是否支持相对物体的位姿。
prepare_hoi_nav_task_plan|Prepare playback and collect task-space offsets for the route.|准备回放计划并计算路线上的任务空间偏移。
set_hoi_nav_replay_blend|Blend two indexed source frames at the requested weight.|根据给定权重混合两个指定源帧。
set_hoi_nav_replay_frame|Apply the selected replay frame to the runtime actor.|将选中的回放帧应用到角色。
set_hoi_nav_replay_root_offset|Apply a positional offset to the replay root in centimetres.|对回放根节点施加以厘米为单位的位置偏移。
set_hoi_nav_replay_task_offset|Apply the task-space displacement in centimetres.|在任务空间施加位移，单位为厘米。
spawn_hoi_nav_replay|Create the playback actor for the prepared HOI source.|为已准备的交互动作创建回放对象。
validate_hoi_nav_replay_sample|Verify the sampled poses against the expected replay data.|将采样位姿与预期回放数据进行核对。
python_path|Resolve the Python entry point used by the Isaac worker.|取得 Isaac 工作进程所使用的 Python 入口路径。
resolved_g1_usd|Resolve the configured G1 USD file path.|解析配置指定的 G1 USD 文件路径。
resolved_log_dir|Resolve the worker’s log directory.|解析工作进程的日志目录。
root_path|Read the configured installation directory.|读取配置指定的安装目录。
to_worker_payload|Serialize the configuration for the external worker.|把配置转换为工作进程接收的数据。
from_humanoid_config|Adapt a common humanoid configuration for this backend.|将通用人形配置转换为本后端的配置。
backend|Read the backend that owns this object.|读取管理此对象的后端。
config|Read this runtime object’s configuration.|读取当前运行时对象的配置。
is_valid|Check whether the wrapper still has a usable handle.|检查当前对象是否还持有有效句柄。
local_bounds_size_cm|Read the target size along its local axes in centimetres.|读取目标局部坐标系中的三轴包围盒尺寸，单位为厘米。
attach_sensor_to_component|Attach a sensor to the specified component and optional socket.|把传感器挂到指定组件，可进一步指定插槽。
attach_skeletal_sensor|Mount a sensor on the specified skeletal component.|将传感器挂载到指定骨骼组件。
attach_vertex_tag remove_vertex_tag|Add or remove the actor tag used to identify vertex capture targets.|添加或移除标记顶点采集目标的角色标签。
capture_point_tracks|Sample point tracks together with the camera observations.|同步采样点轨迹与相机观测。
clear_box_hand_grip|Release previously configured constraints for gripping the box.|解除之前设置的箱体抓握约束。
clear_navigation_hand_contact_ik|Clear hand targets used by navigation contact IK.|清除移动中手部接触逆运动学的目标。
clear_navigation_upper_body_overlay|Remove the upper-body animation layer from navigation.|移除导航中叠加的上身动画层。
configure_fetch_motion_library|Set the motion assets available to fetch interactions.|配置取物交互可选的动作资产。
game|Access the SPEAR game interface associated with this backend.|访问后端对应的 SPEAR 游戏接口。
get_hoi_nav_lower_body_locomotion_calibration|Read lower-body gait calibration values used during transport.|读取运输阶段使用的下肢步态标定值。
get_hoi_nav_object_relative_calibration|Read the active object-relative calibration when available.|读取当前可用的物体相对位姿标定结果。
get_hoi_nav_target_locomotion_reference_speed|Read the target gait’s reference speed.|读取目标步态的参考速度。
instance|Access the underlying SPEAR instance.|取得底层 SPEAR 实例。
make_hoi_entity_binding|Bind the world, actor, target and prepared interaction plan together.|关联世界、角色、目标和已准备的交互计划。
make_hoi_nav_ground_support|Construct the ground-support provider used during interaction playback.|创建交互回放所用的地面支撑查询对象。
make_profiled_hoi_binding|Create an entity binding for a motion with an explicit execution profile.|为指定执行配置的动作创建实体绑定。
map_check|Inspect the active map and its navigation prerequisites.|检查当前地图及导航所需条件。
navigation_upper_body_overlay_time|Read the playback time of the upper-body animation overlay.|读取导航时上身叠加动画的播放时间。
profiled_hoi_target_bounds|Read the full target dimensions used for profile matching.|读取执行配置匹配所需的目标完整尺寸。
refine_point_track_visibility|Recheck point visibility using camera depth and tolerance.|通过相机深度和容差重新判断各点的可见性。
reset_hoi_nav_replay_foot_lock_state|Clear carried-over foot-lock state before the next replay segment.|清除继承的锁脚状态，准备下一个回放片段。
sample_hoi_nav_approach_geometry|Sample approach geometry before interaction begins.|采样接近目标阶段的几何信息。
sample_hoi_nav_interaction_geometry|Sample actor and target geometry during interaction.|在交互过程中采样角色和目标的几何信息。
sample_hoi_nav_native_arm_geometry|Measure arm geometry on the native skeleton.|在原生骨架上测量手臂几何尺寸。
sample_hoi_nav_reference_poses|Read poses at the specified reference frames.|在指定参考帧上读取位姿。
set_box_hand_grip|Apply hand constraints for the supplied box geometry.|根据给定箱体几何设置双手抓握约束。
set_hoi_nav_continuous_foot_recovery|Configure continuous foot recovery across replay steps.|配置连续回放帧间的足部恢复。
set_navigation_hand_contact_ik|Set hand contact targets during locomotion.|设置移动时双手的接触目标。
set_navigation_hand_contact_ik_alpha|Adjust the blend weight of the active hand contact constraints.|调整当前手部接触约束的混合权重。
set_navigation_hand_surface_contact_ik|Set hand surface points and normals for contact IK.|为接触逆运动学设置手部表面点及法线。
set_navigation_upper_body_overlay|Layer an upper-body action on top of locomotion.|在移动动画上叠加上身动作。
spawn_skeletal_replay|Create a skeletal playback instance from the supplied animation.|用传入的动画创建骨骼回放实例。
transfer_hoi_sensor_mount|Move an existing sensor mount to the active HOI representation.|将已有传感器挂点转移到当前交互对象。
validate_hoi_nav_material_route|Check material handling for the requested replay route.|检查回放所用的材质配置。
validate_loaded_map|Check that the active level satisfies runtime requirements.|检查已加载的关卡是否满足运行条件。
channel_names|Read channel identifiers as strings for indexing frame data.|读取可用于索引采集帧的通道名称。
normalized_channels|Resolve the configured channels to SensorType values.|把配置中的通道名解析为 SensorType 枚举值。
data|Read the array for one captured channel. An absent channel raises KeyError.|按名称取得一个通道的数据数组。通道缺失会触发 KeyError。
from_value|Convert a supported pose or mapping into SensorPose.|将位姿对象或映射转换为 SensorPose。
location|Read the position components x, y and z in centimetres.|读取 x、y、z 三个位置分量，单位为厘米。
rotation|Read pitch, yaw and roll in degrees.|读取俯仰、偏航和滚转分量，单位为度。
bind_actor|Reserve a local name for an actor already present in the level.|为关卡中的已有角色登记本地名称。
ActorPool.resource|Reserve a world entity using an ActorResource descriptor.|根据 ActorResource 描述登记待生成的实体。
resource|Read the resource descriptor associated with this instance.|读取此实例关联的资源描述。
box button hinged_door sofa|Declare this object in the world’s actor pool before spawn_all().|在调用 spawn_all() 之前向世界实体池登记此类物体。
destroy_all|Release the entities created by the current actor pool.|释放当前实体池生成的实体。
humanoid|Reserve a named humanoid with configuration and initial pose.|登记指定名称、配置及初始位姿的人形。
mounted_sensors|Yield each declared sensor paired with its mount for this target.|逐个产生挂在该目标上的传感器及其挂载配置。
sensor|Reserve a named sensor and optionally attach a mount.|登记一台命名传感器，可指定挂载配置。
spawn_all|Create the entities previously declared in the actor pool.|生成实体池中已声明的实体。
as_interaction_target|Expose this scene actor as an interaction target.|将场景角色转换为交互目标。
owned|Whether the world owns the underlying object and manages its lifetime.|判断该对象的生命周期是否由世界管理。
ref|Get an EntityRef tied to this world generation.|取得与本次世界代次绑定的 EntityRef。
set_pose|Update the runtime entity’s position and orientation.|更新实体的位置与朝向。
spawned|Check whether a runtime object is available for this declaration.|检查声明是否已有对应的运行时实例。
value|Read the underlying runtime object after spawning.|在生成后取得底层运行时对象。
capturing|True while this sensor has an active recording.|传感器正在录制时为真。
start_capture|Begin writing a channel to the selected path at the requested interval.|开始按指定间隔将选中通道写入输出文件。
start_data_capture|Save all numeric arrays and render-frame metadata to a new directory during world steps. Use stop_capture to finish the recording.|在世界步进中将所有数值数组及渲染帧元数据保存到新目录，使用 stop_capture 结束采集。
stop_capture|Finish the active sensor recording and close its writer.|结束传感器当前录制并关闭写入器。
exit_world|Close the current world while keeping the simulator available.|关闭当前世界并保留模拟器。
World.capture|Create a capture session for a set of recordings. Use it as a context manager.|根据录制配置创建采集会话，使用 with 管理生命周期。
run_hiphi_hoi_nav|Execute interaction navigation with an explicitly selected HiPHI action.|使用指定的 HiPHI 动作执行交互导航。
run_searched_hiphi_hoi_nav|Resolve a candidate from the dataset and execute the resulting request.|在数据集中检索动作并执行所生成的请求。
run_until_animation_complete run_until_interaction_complete run_until_navigation_complete|Advance an existing operation until it ends. A timeout raises TimeoutError.|推进已有操作直到结束。超过帧数上限会抛出 TimeoutError。
start_sensor_comparison|Start the configured comparison of sensor views and return the output path.|启动传感器视角对照，返回输出路径。
`))
Object.assign(contracts,bilingual(`
ActorPool.actor|Declare an actor using its Unreal class path and optional transform.|用虚幻类路径和可选的初始变换登记角色。
Carry|Convenience constructor for Interact with a carry goal.|返回携带搬运目标的 Interact，便于兼容既有调用。
task_to_dict|Serialize intent without callbacks, runtime handles or nonfinite numbers.|将声明转成可序列化数据，不接受回调、运行时句柄及非有限数值。
HoiNavReference|Bind a fixed-source request to an interaction target.|把固定源请求绑定到一个交互目标。
HoiNavCollection|Resolve a searched motion against the target geometry and object motion goal.|根据目标几何与物体移动目标解析检索动作。
ContactInterval|Describe a source link in contact with a named object over a half-open frame range.|声明源骨骼与指定物体的接触区间，包含起帧，不含结束帧。
MotionSource|Describe a motion file, its adapter format and optional frame interval.|声明动作文件、适配器格式与可选帧区间。
ObjectTrack|Pair an object mesh with the trajectory for that same object.|为同一物体关联几何网格与运动轨迹。
RetargetBackend|Protocol for validating support and solving a retarget request.|定义能力检查和执行重定向的后端接口。
RetargetBackendUnavailable|Check the solver executable, dependencies and licensed assets.|检查求解器可执行文件、依赖和授权资产是否可用。
RetargetRequest|Group source, target skeleton, solver stage and contact constraints. Use a fresh output directory.|组合源动作、目标骨架、求解阶段和接触约束。每次使用新的输出目录。
RetargetResult|Read motion_path and manifest_path to locate the result and its provenance.|用 motion_path 与 manifest_path 定位动作文件和来源清单。
RetargetStage|KINEMATIC requests motion fitting. CONTACT also requests contact refinement.|KINEMATIC 进行运动学拟合，CONTACT 还要求接触优化。
RetargetStatus|Distinguish a completed run from a cache hit.|区分本轮计算完成和缓存命中。
retarget_motion|Check the request and backend support, then return a RetargetResult.|校验请求及后端能力，执行后返回 RetargetResult。
HoiRetargetBackend|Use the HOI-Retarget solver with one object track. Native contact jobs require explicit contact intervals.|通过 HOI-Retarget 求解单物体任务。原生接触求解需要明确接触区间。
HoiRetargetConfig|Locate the solver checkout, interpreter and assets.|指定求解器代码、解释器和资产路径。
HoiNavRetargetJob|Combine a prepared motion, mesh, trajectory and contacts before conversion to a request.|将已准备的动作、物体网格、轨迹和接触组装成可转换的作业。
retarget_hoi_nav|Run one prepared navigation job with the selected backend.|在指定后端执行已准备好的交互导航重定向作业。
prepare_and_retarget_hoi_nav|Convert SMPL-X and object arrays, then solve the contact motion.|转换 SMPL-X 与物体数组，然后求解接触动作。
prepare_hiphi_hoi_nav_job|Build a solver job from a HiPHI interaction, motion and observed object track.|从 HiPHI 交互、动作和观测轨迹组装求解作业。
retarget_hiphi_hoi_nav|Prepare a HiPHI task and return the solver result.|准备 HiPHI 交互导航任务并返回求解结果。
convert_smplx_npz_to_hoi_source|Combine an SMPL-X archive with synchronized object poses.|将 SMPL-X 存档与时间对齐的物体位姿合成输入文件。
write_smplx_hoi_source|Write the native container for synchronized body, object and contact arrays.|写出包含同步人体、物体与接触数组的原生输入文件。
HiphiRetargetExecutor|Configure the environment used to launch the HiPHI processing pipeline.|设置调用 HiPHI 处理流程所需的执行环境。
retarget_hiphi_action|Process a HiPHI sample according to the supplied solver configuration.|按传入的求解配置处理一段 HiPHI 动作。
AdaptedMotion PreparedMotionSource|Locate the converted parameters and the accompanying source receipt.|定位转换后的参数文件和来源信息。
MotionSourceAdapter|Implement source conversion and root-coordinate normalization for a motion format.|为动作格式实现源文件转换和根节点坐标归一化。
prepare_motion_source|Select the format adapter and write canonical.npz with preparation.json to a new directory.|按格式选择适配器，在新目录写出 canonical.npz 和 preparation.json。
ObjectAppearanceRandomizer|Choose and perturb a material using a reproducible seed.|按可复现的随机种子选择材质并扰动参数。
CameraLensConfig|Describe focal lengths, principal point and distortion for a camera.|设置相机焦距、主点和畸变参数。
HoiNavInteraction|Configure navigation with synchronized object motion, contact and playback settings.|配置交互导航的物体运动、接触策略与回放参数。
HoiNavMotionPlan|Describe approach, repeating motion and release around a chosen cycle.|用指定周期描述起始、循环和释放阶段。
HoiNavOriginalPlan|Preserve original frame indices and body, hand and object tracks.|记录源帧索引及人体、手部和物体轨迹。
HoiNavPlaybackMode|Select a supported playback strategy for interaction navigation.|选择交互导航支持的回放策略。
split_hoi_nav_motion|Create a segmented motion plan for the requested cycle.|按所选动作周期生成分段计划。
HiphiAction|Declare the source and the fitting options for one HiPHI action.|声明单个 HiPHI 动作的来源和拟合配置。
HoiNavCameraMount|Specify how an interaction camera follows the body.|设置交互相机跟随本体的方式。
HoiNavObjectPhysics|Describe the physical settings of the manipulated object.|声明交互物体的物理配置。
plan_hiphi_hoi_nav|Prepare poses and a route for a fixed-source interaction request.|为指定源动作的交互请求准备位姿与路线。
HiPHISearchedHoiNavIndex|Index clips by interaction type and object category to support repeated queries.|按交互类型与物体类别建立可重复查询的片段索引。
PreparedSearchedHiphiHoiNav|Hold a resolved search and playback request for execution.|保存解析后的检索结果与待执行请求。
SearchedHiphiHoiNavRequest SearchedHoiNavQuery|Define the object, placement, speed and geometric limits for candidate matching.|指定候选匹配的物体、位置、速度和几何限制。
MapCheck|Register and run diagnostics before entering the world.|在进入世界前登记和执行地图诊断。
AnimationRequest|Describe the animation to play, its timing and playback options.|声明待播放动画、时间及播放选项。
AnimationStatusFuture|Retrieve a previously requested animation status via get().|通过 get() 获取异步请求的动画状态。
Backend|Common interface for world, actor, humanoid and sensor operations.|规定世界、角色、人形及传感器操作的公共接口。
IsaacBackend IsaacBackendConfig IsaacHumanoidConfig|Configure or access Isaac integration. The unified example CLI currently targets UE.|用于配置或访问 Isaac 集成。当前统一示例命令行使用 UE 后端。
Humanoid HumanoidConfig|Configure or control a humanoid, its navigation and motion assets.|配置或控制人形及其导航与动作资产。
Interaction InteractionMode InteractionPhysicsBackend|Define interaction behaviour, control mode or physics provider.|声明交互行为、控制模式或物理后端。
InteractionTarget|Reference an existing object for a humanoid interaction.|将已有物体指定为人形交互目标。
BoxingInteraction KickInteraction|Set approach distance, impact height, timing and striking limb.|指定出拳或踢击的接近距离、击打高度、时间和执行肢体。
PressButtonInteraction|Specify hand, reach and hold settings for pressing a button.|设置按键动作的用手、前伸和停留参数。
CarryInteraction CarryHoldDirection|Configure the direction and behaviour of a carried object.|设置搬运过程中的抱持方向和行为。
DoorInteraction DoorMode|Set door opening and passage behaviour.|设置开门与通过门洞的行为。
PullInteraction PushInteraction|Configure push or pull contact, reach and movement settings.|配置推拉动作中的接触、触达范围与移动方式。
SitInteraction|Configure approach, sitting, hold duration and optional stand-up.|配置接近座位、坐下、停留时长与可选的起身动作。
ExpertNavigationPolicy|Control one humanoid with a destination, speed and arrival radius.|按目标点、速度和到达半径控制单个人形。
Sensor SensorConfig|Configure or operate a sensor with named output channels.|按输出通道名称配置或操作传感器。
GnssSensorConfig|Set the geographic origin for position measurements.|设置定位观测使用的地理原点。
ImuSensorConfig|Specify gravity, measurement noise and random seed for IMU samples.|指定惯性观测的重力、测量噪声与随机种子。
LidarSensorConfig RadarSensorConfig|Define the sensing range, angular coverage and point rate.|指定探测范围、角度覆盖与每秒点数。
OpticalFlowSensorConfig|Capture UE native backward pixel flow and prior-frame visibility. Image-pyramid parameters apply only to the optional Farneback method.|采集 UE 原生后向像素光流及上一帧可见性。图像金字塔参数仅用于可选的 Farneback 估计方法。
SensorFrame|Read a single observation through data(channel) and inspect its metadata.|通过 data(channel) 读取一帧观测，配合 metadata 查看元信息。
SensorMount|Choose a mount target and specify a component, socket or semantic camera view.|选择挂载目标，并指定组件、插槽或相机语义视角。
SensorPose|Specify camera position in centimetres and rotation in degrees.|指定相机位置与旋转，单位分别为厘米和度。
SensorType|Select the output channels requested from a sensor.|选择需要从传感器读取的输出通道。
ActorPool|Declare named entities before spawning them together in a world.|按名称登记实体后统一生成。
ActorInstance SceneInstance|Access a named entity through its owning world and generation.|通过所属世界及代次访问命名实体。
Simulator|Manage the backend session. Call load_world before using scene operations and close on exit.|管理后端会话，场景操作前先调 load_world，退出时调用 close。
World|Own actors, task scheduling and capture in a loaded level. Advance time with step or run.|管理已加载关卡的实体、任务调度和采集。通过 step 或 run 推进时间。
`))
const argHelp=bilingual(`
name|Unique identifier in the enclosing declaration.|当前声明范围内的唯一名称。
assets|Animation names, references and collections used by this episode.|任务使用的动画名称、指定片段与检索集合。
entities|Tuple of Person and Box declarations. Names must be unique across cameras and entities.|Person 与 Box 声明组成的元组。相机和实体不能重名。
tasks|Tasks to execute. An Episode expects a nonempty Sequence.|待执行的任务。Episode 需要非空 Sequence。
task|Task declaration or a plan prepared for this world.|任务声明或在当前世界准备的计划。
capture|Sampling settings. Use Capture for an Episode or CaptureConfig for World.run.|采样设置。Episode 使用 Capture，World.run 使用 CaptureConfig。
max_frames|Positive world-frame limit. Reaching the limit cancels an unfinished task with TIMEOUT.|正整数世界帧上限。到达上限会以 TIMEOUT 取消未完成任务。
animations|Unique action keys, one per bundled animation.|不重复的动作资源键名，每个键对应一段动画。
references|Map each key to a fixed HiPHIReference.|从指定动作的键名映射到 HiPHIReference。
collections|Map each search key to a HiPHICollection.|从检索键名映射到 HiPHICollection。
sample|Source clip. HiPHIReference resolves it relative to the resource bundle.|源片段。HiPHIReference 相对于资源包根目录解析路径。
cycle|Select the motion cycle within the source clip.|选择源片段内的动作周期。
Camera.target|Name of the tracked person. Leave unset for a fixed camera.|被跟随的人形名称。固定相机留空。
Camera.view|For a mount choose first_person or third_person.|挂载时选 first_person 或 third_person。
Person.position|Ground contact position in UE centimetres.|UE 世界中的地面起点，单位为厘米。
Box.position|Geometric centre of the box, in centimetres.|箱体几何中心，单位为厘米。
size_cm object_size_cm|Positive full extents along UE X, Y and Z in centimetres.|UE 三轴完整尺寸，单位为厘米，取正值。
position|XYZ coordinates in centimetres.|三维坐标，单位为厘米。
fov|Field of view in degrees.|视场角，单位为度。
pose|Position and orientation of the object or sensor.|对象或传感器的位置与旋转。
cameras|Tuple of cameras with distinct names.|相机声明元组，名称不能重复。
width height|Image size along this axis in pixels.|该方向上的图像尺寸，单位为像素。
every_n_frames|Sample once every N world frames. Must be at least one.|每 N 个世界帧采样一次，最小为 1。
fps|Frames per second.|每秒帧数。
foot_lock foot_lock_enabled|Enable foot locking during motion adaptation.|是否在动作适配时启用锁脚。
object_mesh object_mesh_path mesh_path|Object geometry matching the specified track or query.|与指定物体轨迹或查询对应的几何网格。
max_size_ratio|Upper limit on the allowed size ratio for search.|检索允许的尺寸比例上限。
max_height_error_cm|Maximum height adaptation allowed during search, in centimetres.|检索允许的高度适配上限，单位为厘米。
max_standoff_cm|Maximum distance to the object, in centimetres.|与目标物体之间允许的最大距离，单位为厘米。
actor|The acting character. In an Episode use its declared name.|执行动作的角色。在 Episode 中使用其声明名称。
object|Target object declared in this world.|当前世界中声明的目标物体。
motion|Action reference, queue or selection strategy required by the task.|任务所需的动作引用、播放队列或动作选择方式。
goal|For object motion use ObjectMotionGoal with centre and route.|物体移动任务使用含中心终点与路线的 ObjectMotionGoal。
destination|Goal coordinates. Navigate uses a ground point. ObjectMotionGoal uses an object centre.|目标坐标。Navigate 使用地面点，ObjectMotionGoal 使用物体中心。
points|Ordered XYZ triples in centimetres, interpreted according to anchor.|按路径顺序排列的三维坐标，单位为厘米，含义由 anchor 决定。
anchor|object includes both endpoints. humanoid_ground uses intermediate ground waypoints.|object 包括物体起终点，humanoid_ground 用角色地面的中间途经点。
route|Route with a declared anchor and waypoints.|带明确参考对象与途经点的路线。
speed speed_cm_s walking_speed_cm_s|Movement speed in centimetres per second.|移动速度，单位为厘米每秒。
acceptance_radius acceptance_radius_cm|Arrival tolerance in centimetres.|到达判定的容差半径，单位为厘米。
collection key|Name registered in the episode assets or world resources.|在任务资源或世界资源中登记的键名。
constraints|Additional constraints to pass to a matching provider.|交给检索资源提供器的附加约束。
playback|Repetitions, speed multiplier and root-motion policy.|播放次数、速率倍数与根运动策略。
root_motion|Choose continue_root or force_origin.|选用 continue_root 或 force_origin。
adaptation|Choose authored motion or contact adaptation using Adaptation.|通过 Adaptation 指定原动作或接触适配。
profile|Registered execution profile for this task.|当前任务使用的已注册执行配置。
play_rate|Playback speed multiplier.|播放速度倍数。
on_step|Callback invoked as on_step(handle) after each world step.|每次世界步进后调用 on_step(handle)。
raise_on_failure|Raise TaskError on a failed result. When false inspect result.state and error_code.|任务失败时抛出 TaskError。关闭时从结果的 state 和 error_code 获取原因。
render|Whether to render during the world step, subject to backend support.|步进时是否渲染，取决于后端支持。
frames|Number of frames.|帧数。
world|World that owns the current entities and resources.|管理当前实体和资源的世界实例。
simulator|Optional caller-owned simulator. Close it when the calling code is finished.|可选的外部模拟器，调用方负责关闭。
episode|Validated or declarative Episode containing the complete task graph.|包含完整任务图的 Episode 声明。
prepared|Return value of prepare_episode.|prepare_episode 返回的准备结果。
environment|Execution environment and offline preparation settings.|运行环境与离线准备设置。
resource_root|Directory containing the bundle manifest and relative sample paths.|含清单和相对样本路径的资源包目录。
output output_dir|Destination for this invocation. Choose a new path for each run.|本轮输出位置。每次执行都使用新路径。
dataset_root hiphi_root|Root directory of the original motion dataset.|原始动作数据集根目录。
backend|Explicit execution provider implementing the requested operation.|实现所需操作的后端对象。
rpc_port|Available port shared with the SPEAR process.|与 SPEAR 进程约定的空闲端口。
fixed_delta_time|Simulation time per step in seconds.|仿真每次步进对应的秒数。
level_name world_asset|Level asset path, for example a /Game/ path in UE.|地图资产路径，例如 UE 中的 /Game/ 路径。
project|Path to the .uproject produced by the build setup.|构建准备步骤输出的 .uproject 文件路径。
editor|Unreal Editor executable.|虚幻编辑器可执行程序。
relative|Interpret the pose in its parent coordinate frame when true.|启用后，相对于父对象解释位姿。
copy|Copy the sampled data. Keep this enabled if you need independent frame buffers.|复制采样数据。需要独立帧缓冲时保持启用。
channels channel|Select output by channel name or SensorType.|按通道名或 SensorType 选择输出。
mount|Parent, attachment point and relative pose described by SensorMount.|通过 SensorMount 指定父对象、挂点和相对位姿。
sensor|Sensor instance used for sampling or recording.|用于采样或录制的传感器实例。
recordings|Recording declarations sampled on the same simulation clock.|同一仿真时钟下采集的录制声明。
x y z|Coordinate in centimetres.|坐标分量，单位为厘米。
pitch yaw roll|Rotation in degrees.|旋转分量，单位为度。
format|Adapter identifier matching the input format.|与输入文件格式匹配的适配器标识。
start_frame|First included frame.|区间包含的第一帧。
end_frame|First frame outside the interval.|区间结束后的第一帧，不包含在区间内。
cache|Disable caching for a fresh solve.|从原始输入重新求解时关闭缓存。
RetargetRequest.target|Solver profile name, for example unitree_g1.|求解器的目标本体配置名，例如 unitree_g1。
objects|Object tracks. HoiRetargetBackend requires exactly one.|物体轨迹集合。HoiRetargetBackend 要求恰好一条。
contacts|Contact intervals must reference names from objects.|每个接触区间的物体名称必须与 objects 中对应的物体一致。
object_name|Name used to associate an object track and its contacts.|关联物体轨迹及接触区间的名称。
human_link|Source link such as left_hand or right_hand.|源骨骼名，例如 left_hand 或 right_hand。
trajectory_path object_trajectory_path|File containing the synchronized object track.|包含同步物体轨迹的文件路径。
object_pos|Object centres aligned with the source frames.|与源动作各帧对齐的物体中心坐标。
object_rot_wxyz|Per-frame quaternions ordered w, x, y, z.|按 w、x、y、z 排列的逐帧四元数。
object_rotvec|Per-frame rotation vectors as an alternative to quaternions.|逐帧旋转向量，与四元数输入二选一。
`)
const resultTypes={
 prepare_episode:'PreparedEpisode',run_episode:'TaskResult',task_to_dict:'dict / list / scalar',
 'PreparationContext.action':'HiphiAction','PreparationContext.path':'Path',validate:'None',succeeded:'bool',done:'bool',has_claims:'bool',
 'Resources.collection':'Search','Resources.motion':'Reference','Resources.profile':'str',
 'TaskHandle.status':'TaskStatus',result:'TaskResult',metrics:'dict',provenance:'dict',cancel:'TaskResult',
 'TaskScheduler.prepare':'PreparedTask','World.prepare':'PreparedTask',submit:'TaskHandle',run:'TaskResult',
 'TaskScheduler.entity':'SceneInstance','TaskScheduler.normalize_intent':'tuple','TaskScheduler.normalize_leaf':'tuple',
 'World.capture':'CaptureSession','SensorInstance.capture':'SensorFrame','World.run_hiphi_hoi_nav':'HiphiHoiNavResult',
 'World.run_searched_hiphi_hoi_nav':'SearchedHiphiHoiNavResult',
 'World.run_until_navigation_complete':'NavigationStatus','World.run_until_animation_complete':'AnimationStatus',
 'World.run_until_interaction_complete':'InteractionStatus',kind:'str',matrix:'numpy.ndarray',object_size_cm:'tuple[float, float, float]',
 'HoiNavCollection.resolve':'HoiNavCollection',set_state:'None',pose:'EntityPose',ref:'EntityRef',state:'EntityState',set_pose:'None',
 'ActorPool.resource':'ActorInstance',bind_actor:'ActorInstance',as_interaction_target:'InteractionTarget',
 animation_status:'AnimationStatus',stop_animation:'AnimationStatus',schedule:'AnimationStatus',
 navigate_to:'NavigationStatus',cancel_navigation:'NavigationStatus',navigation_status:'NavigationStatus',interaction_status:'InteractionStatus',
 interact:'InteractionStatus',stop_interaction:'InteractionStatus',locomotion_status:'LocomotionStatus',
 get_entity_pose:'EntityPose',get_entity_state:'EntityState',location:'dict',rotation:'dict',
 hoi_nav_supports_ground_push_pull:'bool',hoi_nav_supports_object_relative_pose:'bool'
}
Object.assign(resultTypes,{
 'ObjectMotionGoal.get':'Any',items:'ItemsView',keys:'KeysView',values:'ValuesView',
 after_step:'None',before_step:'None',close:'None',discard:'None',fail_uncommitted_step:'None',take_child_plan:'None',
 wait_existing:'AnimationStatus | InteractionStatus | NavigationStatus',
 'NativeInteractionProfile.prepare':'NativeDriver',prepare:'HoiNavDriver | ProfiledHoiDriver',
 from_payload:'ObjectAppearance',to_payload:'dict',prepare_retarget_job:'HoiNavRetargetJob',retarget:'RetargetResult',
 check_hoi_entity_binding:'None',destroy_actor:'None',disable_automatic_locomotion:'LocomotionStatus',enable_automatic_locomotion:'LocomotionStatus',
 entity_identity:'Any',find_actor:'Any | None',spawn_actor:'Any',set_entity_pose:'None',set_entity_state:'None',
 set_hoi_nav_humanoid_appearance:'None',set_hoi_nav_object_appearance:'None',
 'IsaacBackend.set_hoi_nav_humanoid_appearance':'Any','IsaacBackend.set_hoi_nav_object_appearance':'Any',
 prepare_hoi_nav_task_plan:'tuple',set_hoi_nav_replay_root_offset:'Any',set_hoi_nav_replay_task_offset:'Any',
 validate_hoi_nav_replay_sample:'dict',attach_sensor_to_component:'None',attach_skeletal_sensor:'None',
 configure_fetch_motion_library:'None',get_hoi_nav_object_relative_calibration:'Any | None',
 make_hoi_entity_binding:'SpearHoiEntityBinding',make_hoi_nav_ground_support:'_ReplayGroundSupport | None',
 make_profiled_hoi_binding:'SpearProfiledHoiBinding',profiled_hoi_target_bounds:'tuple[float, float, float]',
 refine_point_track_visibility:'Any',sample_hoi_nav_approach_geometry:'tuple[dict, float]',
 sample_hoi_nav_interaction_geometry:'dict',sample_hoi_nav_native_arm_geometry:'dict',sample_hoi_nav_reference_poses:'numpy.ndarray',
 spawn_skeletal_replay:'SpearSkeletalReplay',transfer_hoi_sensor_mount:'None',validate_hoi_nav_material_route:'dict',
 validate_hoi_sensor_mount:'None',mounted_sensors:'Iterator[tuple[SensorInstance, SensorMount]]',resource:'ActorResource | HumanoidConfig | SensorConfig | None',attach:'None'
})
Object.assign(argHelp,bilingual(`
World.run.task TaskScheduler.run.task|Accepts an intent, a prepared plan or a TaskHandle owned by this world.|接受任务声明、准备好的计划或当前世界中的 TaskHandle。
actor_config humanoid_config|Body asset and control configuration for the selected embodiment.|对应本体的角色资产和控制配置。
load_action|Callable accepting a source path, cycle and cache_dir.|接收源路径、cycle 和 cache_dir 的加载函数。
simulator_config|SimulatorConfig used to launch or attach to the backend.|启动或连接后端使用的 SimulatorConfig。
preparation|PreparationContext for paths, embodiment and source loading.|用于提供路径、本体及源加载函数的 PreparationContext。
embodiment|Body identifier. The unified demo accepts smplx and g1.|本体标识。统一示例命令行可选 smplx 或 g1。
dataset|Collection path relative to resource_root when no dataset_root is given.|未提供 dataset_root 时相对于 resource_root 的集合路径。
walking_seconds walking_time_seconds|Requested walking duration in seconds.|要求的行走时长，单位为秒。
cycle_index|Cycle selected from a clip.|从片段中选取的动作周期。
relative_path|Resource path relative to the bundle root.|相对于资源包根目录的路径。
PreparationContext.path.relative|Path inside the configured resource bundle.|资源根目录内的相对路径。
goal_cm start_cm|Object centre in world centimetres.|物体中心的世界坐标，单位为厘米。
placement|Destination of the object centre in centimetres.|放置后的物体中心位置，单位为厘米。
count|Number of repetitions.|重复播放次数。
code error_code|Machine-readable failure identifier.|用于程序判断的错误标识。
reason error|Failure or cancellation explanation.|失败或取消原因。
entity|An entity belonging to this world.|属于当前世界的实体。
plan|Single-use plan returned by the scheduler.|调度器返回的一次性计划。
render_step|Whether to render on this step.|本次步进是否进行渲染。
visible collision|A boolean flag. When optional, None leaves the existing state unchanged.|布尔开关。可选时传 None 保留现有值。
speed_cm_per_second|Movement speed in centimetres per second.|移动速度，单位为厘米每秒。
SensorFrame.data.channel|Key present in frame.arrays. The default is rgb.|frame.arrays 中存在的键名，默认 rgb。
SensorConfig.lens|Optional intrinsic parameters for the camera.|可选的相机内参配置。
SensorMount.target|The entity or component to which this sensor is attached.|要挂载传感器的实体或组件。
CameraLensConfig.fx CameraLensConfig.fy|Focal length along the corresponding image axis, in pixels.|对应图像轴上的焦距，以像素计。
CameraLensConfig.cx CameraLensConfig.cy|Principal point coordinate, in pixels.|主点坐标，单位为像素。
request|Input specification consumed by the selected backend.|交给所选后端处理的请求描述。
RetargetRequest.source|MotionSource with the actual input file and its format.|包含真实输入路径及格式的 MotionSource。
RetargetRequest.stage|Highest solver stage to execute.|本次求解需要执行到的最高阶段。
MotionSource.path|Path to the original file or supported source package.|原始文件或受支持的动作包目录。
MotionSource.metadata|Adapter-specific options such as coordinates and model files.|适配器专用参数，例如坐标约定和模型路径。
command_runner|Callable used to launch the external solver.|用于启动外部求解器的函数。
source_format|Format identifier supported by the selected backend.|当前后端支持的格式标识。
source|Input clip or motion declaration for the requested operation.|本次操作使用的输入片段或动作声明。
`))
