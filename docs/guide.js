const zh=new URLSearchParams(location.search).get('lang')==='zh'
const t=(en,cn)=>zh?cn:en
const pages=[],home='../index.html'+t('','?lang=zh')
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
let group
function page(id,en,cn){pages.push({id,title:t(en,cn),group,html:''})}
function add(html){pages.at(-1).html+=html}
function h(en,cn){add('<h2>'+t(en,cn)+'</h2>')}
function p(en,cn){add('<p>'+t(en,cn)+'</p>')}
function note(en,cn,warn=false){add('<div class="note '+(warn?'warn':'')+'"><b>ⓘ '+(warn?t('Important','重要'):t('Note','提示'))+'</b>'+t(en,cn)+'</div>')}
let snippetCount=0
function code(lines,language,filename,highlight=[]){
 const lang=language||(lines.trim().startsWith('{')?'JSON':'Python')
 const source=filename?lines:lines.trim()
 const sourceLines=source.trimEnd().split('\n')
 const lineCount=sourceLines.length
 const marked=sourceLines.flatMap((line,i)=>highlight.some(part=>line.includes(part))?[i+1]:[])
 const highlightAttr=marked.length?' data-highlight-lines="'+marked.join(',')+'"':''
 const fold=lineCount>8
 const id='code-'+ ++snippetCount
 add('<div class="snippet'+(fold?' has-fold is-collapsed':'')+'" data-language="'+lang+'"'+(filename?' data-filename="'+esc(filename)+'"':'')+'><span class="lang">'+esc(filename||lang)+'</span><button type="button" class="copy">'+(fold?t('Copy all','复制全部'):t('Copy','复制'))+'</button><pre id="'+id+'"'+highlightAttr+'>'+esc(source)+'</pre>'+(fold?'<button type="button" class="code-toggle" aria-controls="'+id+'" aria-expanded="false" data-lines="'+lineCount+'">'+t('Show full code ('+lineCount+' lines)','展开完整代码（'+lineCount+' 行）')+'</button>':'')+'</div>')}
function table(titles,rows){add('<table><thead><tr>'+titles.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>')}
function taskCards(items){
 add('<div class="task-grid">'+items.map(([target,file,en,cn])=>{
  const title=t(en,cn)
  return '<a class="task-card" href="#'+target+'">'+(globalThis.textOnly?'':'<img src="'+file+'.jpg" alt="'+esc(title)+'" loading="lazy" decoding="async">')+'<span>'+title+'</span></a>'
 }).join('')+'</div>')
}
function matrix(i){if(globalThis.standalone)return "";return '<a href="'+home+t('?','&')+'tab='+i+'#matrix">'+t('Explore this matrix','打开对应任务矩阵')+' →</a>'}

function output(text){add('<pre class="result">'+esc(text)+'</pre>')}
function film(file,en,cn,square=false){
 const caption=t(en,cn)
 if(globalThis.textOnly&&!(globalThis.pushMedia&&file.startsWith('hiphi_push_'))){
   add('<p class="media-note">'+t('Comparison guide','画面对照说明')+'　'+esc(caption)+'</p>')
   return
 }
 add('<figure class="compare'+(square?' square':'')+'"><video controls playsinline preload="none" aria-label="'+esc(caption)+'" poster="'+file+'.jpg" src="'+file+'.mp4"></video><figcaption>'+caption+'</figcaption></figure>')
}
function program(name,highlight){
 const filename=name+'.py'
 code(standalonePrograms[filename],'Python',filename,highlight)
}
const repos={
 python:'https://github.com/Thinklab-SJTU/MoveAnyX.git',

 spear:'https://github.com/spear-sim/spear.git',
 revision:'0ab245fd3573ebb076ea3929ce4416ccbd6a9267'
}
const shell=lines=>code(lines,'Terminal')
function platforms(){
 add('<div class="platform" role="group" aria-label="'+t('Operating system','操作系统')+'"><button type="button" data-system="linux" aria-pressed="true">Linux</button><button type="button" data-system="windows" aria-pressed="false">Windows</button></div><section data-panel="linux">')
}
group=t('Installation','安装')
page('setup','Install MoveAnyX','安装 MoveAnyX')
p('Install Git and Conda before proceeding. MoveAnyX uses a Conda environment with Python 3.11 on both Linux and Windows.','安装前请准备好 Git 和 Conda。Linux 和 Windows 均使用 Python 3.11 的 Conda 环境安装 MoveAnyX。')
h('1  Create a Conda environment','1　创建 Conda 环境')
shell(`conda create -n moveanyx python=3.11 pip
conda activate moveanyx`)
p('Keep the moveanyx environment active for the installation and subsequent tutorials.','后续安装及示例程序均在已激活的 moveanyx 环境中运行。')
h('2  Install from source','2　从源码安装')
shell(`git clone ${repos.python}
cd MoveAnyX
pip install -e .`)
h('3  Verify the installation','3　验证安装')
p('The editable install makes <code>moveanyx</code> importable from any directory in this environment. Test it outside the repository.','安装后可以在此环境的任意目录导入 <code>moveanyx</code>。退回上一级目录，检查导入是否成功。')
shell(`pip check
cd ..
python -c "from moveanyx import Navigate, Simulator; print(Navigate.__name__, Simulator.__name__)"`)
output('Navigate Simulator')
h('4  Download the tutorial assets','4　下载教程资源')
p('Download MoveAnyX-Assets from <a href="https://www.modelscope.cn/models/MeteotCollector/MoveAnyX-Assets">ModelScope</a> or <a href="https://huggingface.co/Telkwevr/MoveAnyX-Assets">Hugging Face</a>. See the <a href="assets.html">asset guide</a> for the directory layout.','从 <a href="https://www.modelscope.cn/models/MeteotCollector/MoveAnyX-Assets">ModelScope</a> 或 <a href="https://huggingface.co/Telkwevr/MoveAnyX-Assets">Hugging Face</a> 下载 MoveAnyX-Assets。目录结构见<a href="assets.html">资源清单</a>。')
p('Keep <code>MoveAnyX</code> and <code>MoveAnyX-Asset-Folders</code> beside each other. Run commands from the code repository root and save copied Python examples there. The resource folder contains original inputs. The tutorials generate their outputs locally.','将 <code>MoveAnyX</code> 和 <code>MoveAnyX-Asset-Folders</code> 放在同一目录下。在代码仓根目录运行命令，也把从网页复制的 Python 示例保存到这里。资源目录提供原始输入，教程的产物由程序在本地生成。')
h('5  Choose a backend','5　选择后端')
p('Choose the simulator you use.','选择正在使用的模拟器。')
table([t('Backend','后端'),t('Use it for','适用场景')],[
 ['<a href="#install-ue">'+t('UE backend','UE 后端')+'</a>',t('Use the MoveAnyX plugin and SPEAR in your own Unreal Engine 5.8 project.','在自己的 UE 5.8 工程中安装 MoveAnyX 插件，接入 SPEAR。')],
 ['<a href="#install-isaac">'+t('Isaac backend','Isaac 后端')+'</a>',t('Isaac Sim standalone. Load a USD scene and record the camera.','使用独立版 Isaac Sim 加载 USD 场景，录制相机画面。')]
])
group=t('Backend installation','后端安装')
page('install-ue','UE backend','UE 后端')
p('Add MoveAnyX to your own UE 5.8 C++ project. To run the first example, prepare a saved level with lighting and a humanoid character asset.','将 MoveAnyX 接入自己的 UE 5.8 C++ 工程。运行第一个示例前，准备一张带光照的关卡和一个人形角色资产。')
p('The MoveAnyX UE plugin integrates SimCapture, our sensor acquisition and recording module. Together with SPEAR, it supports synchronized sensor capture and ground-truth data export. SPEAR handles communication between Python and UE. Install MoveAnyX and SPEAR in your project.','MoveAnyX UE 插件整合了我们自主实现的传感器采集与录制模块 SimCapture，并与 SPEAR 配合提供同步数据采集和 Ground Truth 数据导出。SPEAR 负责 Python 与 UE 之间的通信。工程只需安装 MoveAnyX 和 SPEAR。')
h('1  Prepare your project','1　准备工程')
p('The MoveAnyX checkout includes the UE plugin and installer in <code>MoveAnyX-UE/</code>.','MoveAnyX 仓库的 <code>MoveAnyX-UE/</code> 已包含 UE 插件源码及安装器。')
p('Close the editor. If you have a Blueprint project, add an empty C++ class in UE first to generate the Editor target. Activate the <a href="#setup">MoveAnyX Python environment</a>.','如果使用纯蓝图工程，先在 UE 中添加一个空的 C++ 类，生成 Editor 构建目标。关闭编辑器，激活<a href="#setup">安装 MoveAnyX 的 Python 环境</a>。')
p('Replace <code>MyGame</code> with your project name and <code>MyGameEditor</code> with the target in Source. Your project can live anywhere. This example places the two directories side by side.','用你的工程名替换 <code>MyGame</code>，用 Source 中的编辑器目标名替换 <code>MyGameEditor</code>。工程可以放在其他位置，下面以两个目录相邻为例。')
output(`MoveAnyX/
    MoveAnyX-UE/
        install.py
        Plugins/
            MoveAnyX/
                MoveAnyX.uplugin
                Content/
                Source/
                Tools/
    moveanyx/
MyGame/
    MyGame.uproject
    Content/
    Source/
        MyGameEditor.Target.cs`)
p('The original sample is under <code>../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/SampleProject</code>. Copy it into <code>results/tutorial_ue_project</code> so the generated UE assets and build files stay with your working project. Its editor target is <code>CityparkWithEgoEditor</code>. To use your own project, change the descriptor path and build target together.','原始示例工程位于 <code>../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/SampleProject</code>。复制到 <code>results/tutorial_ue_project</code>，让 UE 生成的资产和构建文件留在工作工程里。Editor 构建目标是 <code>CityparkWithEgoEditor</code>。使用自己的工程时，同时修改工程文件路径和构建目标。')
shell('python -c "import shutil; shutil.copytree(\'../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/SampleProject\', \'results/tutorial_ue_project\')"')
h('2  Prepare SPEAR','2　准备 SPEAR')
p('Run the following in the MoveAnyX repository. Use a fresh SPEAR checkout for this step. The revision and patches must match.','在 MoveAnyX 仓库根目录运行。首次安装使用全新的 SPEAR 目录，让源码版本与补丁匹配。')
shell(`git -c core.autocrlf=false clone ${repos.spear} spear
git -C spear checkout --detach ${repos.revision}
git -C spear submodule update --init --recursive
git -C spear apply ../scripts/spear_setup/boost_path.patch ../scripts/spear_setup/rhi_initialization.patch ../scripts/spear_setup/rhi_dependencies.patch
python MoveAnyX-UE/apply_spear_sensor_patch.py --spear-root spear --check-only
python MoveAnyX-UE/apply_spear_sensor_patch.py --spear-root spear
python -m pip install "cmake>=3.26,<4" ninja -e ./spear/python`)
h('3  Install the plugins and build your project','3　安装插件并构建工程')
p('Run the preflight with <code>--check</code> before installing. The installer installs one plugin in <code>Plugins/MoveAnyX</code>, backs up the descriptor and registers SPEAR in <code>AdditionalPluginDirectories</code>. Keep the SPEAR checkout in place. If a plugin conflicts, compare the two versions before continuing.','先用 <code>--check</code> 预检。安装器会将插件安装到工程的 <code>Plugins/MoveAnyX</code> 目录，备份工程描述文件，并将 SPEAR 的位置写入 <code>AdditionalPluginDirectories</code>。安装后保留 SPEAR 目录。若提示插件冲突，请先核对现有版本。')
platforms()
p('Install <a href="https://dev.epicgames.com/documentation/en-us/unreal-engine/linux-development-quickstart-for-unreal-engine">UE 5.8.2 for Linux</a>, GCC, G++, make and a Vulkan driver. Set UE_ROOT to the folder containing Engine. Apply the Linux compatibility patch to SPEAR before building.','安装 <a href="https://dev.epicgames.com/documentation/en-us/unreal-engine/linux-development-quickstart-for-unreal-engine">Linux 版 UE 5.8.2</a>、GCC、G++、make 和 Vulkan 驱动。将 UE_ROOT 设为包含 Engine 的目录。构建前为 SPEAR 应用 Linux 兼容补丁。')
code(`export UE_ROOT="$PWD/../UE_5.8.2"
export PROJECT="$(realpath results/tutorial_ue_project/CityparkWithEgo.uproject)"
git -C spear apply -p2 ../MoveAnyX-UE/linux.patch
python MoveAnyX-UE/install.py --project "$PROJECT" --check
python MoveAnyX-UE/install.py --project "$PROJECT"`,'Bash')
p('Build the Python extension with the system compiler. Keep its rpclib separate from the editor build.','先用系统编译器构建 Python 扩展，将其 rpclib 与引擎工具链生成的库分开存放。')
p('For skeletal retargeting, use a solver environment with MuJoCo installed. The bone-track exporter uses the active Python interpreter.','如需骨骼重定向，在安装 MuJoCo 的求解环境运行转换程序。骨骼轨道导出器使用当前 Python 解释器。')
code(`cd spear
export SPEAR_BOOST_DIR="$PWD/third_party/boost"
cmake -G Ninja -S third_party/rpclib -B client/rpc -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build client/rpc --parallel 4
CC=gcc CXX=g++ LDFLAGS="-L$PWD/client/rpc" python -m pip install ./python_ext
python tools/build_third_party_libs.py --unreal-engine-dir "$UE_ROOT"
"$UE_ROOT/Engine/Build/BatchFiles/Linux/Build.sh" CityparkWithEgoEditor Linux Development "-Project=$PROJECT" -WaitMutex
cd ..`,'Bash')
p('Use <code>Engine/Binaries/Linux/UnrealEditor</code> as the editor. For offscreen rendering, pass the following option to <code>SimulatorConfig</code>.','编辑器选择 <code>Engine/Binaries/Linux/UnrealEditor</code>。如需无窗口渲染，可向 <code>SimulatorConfig</code> 传入以下参数。')
code(`command_line_args = {"vulkan": None, "RenderOffscreen": None}`)
p('On the first launch, allow time for shader compilation. SPEAR connects when UE has started and the map is ready. Keep the derived data cache between runs.','首次启动需要等待 Shader 编译。UE 完成启动并准备好地图后，SPEAR 才能进入采集。保留引擎的 Derived Data Cache 可加速后续运行。')
add('</section><section data-panel="windows" hidden>')
p('Install UE 5.8 with the <a href="https://www.unrealengine.com/download">Epic Games Launcher</a>. Install Visual Studio 2022 with Game development with C++, MSVC v143 and the Windows SDK. Use the x64 developer terminal, activate your environment and start in the MoveAnyX directory.','通过 <a href="https://www.unrealengine.com/download">Epic Games Launcher</a> 安装 UE 5.8。为 Visual Studio 2022 安装使用 C++ 的游戏开发、MSVC v143 和 Windows SDK。在 x64 开发者终端激活 Python 环境，进入 MoveAnyX 目录。')
code(`$ue = Read-Host "UE 5.8 installation directory"
$project = (Resolve-Path results/tutorial_ue_project/CityparkWithEgo.uproject).Path
python MoveAnyX-UE/install.py --project "$project" --check
python MoveAnyX-UE/install.py --project "$project"
Set-Location spear
$env:SPEAR_BOOST_DIR = (Resolve-Path ./third_party/boost).Path
python tools/check_terminal_windows.py
python tools/build_third_party_libs.py
python tools/install_python_extension.py
& "$ue/Engine/Build/BatchFiles/Build.bat" CityparkWithEgoEditor Win64 Development "-Project=$project" -WaitMutex
Set-Location ..`,'PowerShell')
p('Use the editor executable under <code>Engine/Binaries/Win64/UnrealEditor.exe</code>.','将 <code>editor</code> 指向安装目录中的 <code>Engine/Binaries/Win64/UnrealEditor.exe</code>。')
add('</section>')
h('4  Check the connection','4　验证接入')
shell(`pip check
python -c "import spear, spear_ext; print(spear.__can_import_spear_ext__)"`)
output('True')
p('This checks the Python extension. Open your project, verify MoveAnyX and SpCore in the Plugins window, and close the editor. The next example uses SPEAR to create a humanoid, a box and a camera.','这一步检查 Python 扩展。打开工程，在插件窗口确认 MoveAnyX 和 SpCore 已启用，再关闭编辑器。下一步通过 SPEAR 创建人形、箱子和相机。')
add('<p class="continue"><a href="#minimal">'+t('Record your first UE video','运行 UE 最小示例')+' →</a></p>')
h('Using MoveAnyX in a level','在关卡里使用 MoveAnyX')
p('The <a href="assets.html#ue">sample asset guide</a> lists the portable UE project and inputs needed for each tutorial.', '请查看<a href="assets.html#ue">示例资源清单</a>，其中列出了 UE 示例工程与每个教程所需的输入。')
add('<div class="resource-table" tabindex="0" role="region" aria-label="'+t('Sample UE resources','UE 示例资源')+'">')
table([t('Task','任务'),t('Provided assets and location','自带资源及位置'),t('Using your own assets','接入自己的资源')],[
 ['<a href="#minimal">'+t('Minimal world','最小场景')+'</a>',t('The <a href="assets.html#ue">UE sample project</a> contains the flat level and the G1 mesh and skeleton.','<a href="assets.html#ue">UE 示例工程</a>含平地关卡和 G1 网格与骨骼。'),t('Bind a compatible G1 walk animation and navigation profile.','绑定匹配的 G1 步态与导航配置。')],
 ['<a href="#sensors">'+t('Three sensor rigs','三机位传感器')+'</a>',t('The sample level and the plugin sensor actors.','示例关卡及插件提供的传感器。'),t('Reuse the gait from the minimal example. Mount sensors using <code>SensorMount</code>.','沿用最小实践的步态，用 <code>SensorMount</code> 安装传感器。')],
 ['<a href="#locomotion">'+t('Robot locomotion','机器人移动')+'</a>',t('The sample provides the G1 skeletal mesh.','示例工程提供 G1 骨骼网格。'),t('Supply the motion source and registrations. For other robots, also provide the corresponding model and joint mapping.','提供动作源和登记文件。更换本体时，同时提供对应的模型与关节映射。')],
 ['<a href="#hoi">'+t('Object interaction','物体交互')+'</a>',t('The shared objects pack contains primitive meshes.','共用物体包提供基础物体网格。'),t('For a captured motion, obtain the source BVH, metadata, object trajectory and matching mesh from the dataset.','使用采集动作时，从原数据集获取 BVH、元数据、物体轨迹和对应网格。')],
])
add('</div>')
p('For the walking examples, follow the <a href="assets.html#walk">sample walk preparation</a> if you do not already have a compatible walk animation and navigation profile.','运行行走示例前，若没有匹配的行走动画和导航配置，请按<a href="assets.html#walk">示例步态准备说明</a>生成。')

h('Set the simulation step rate','设置仿真步进频率')
p('Set <code>fixed_delta_time</code> (seconds) in the example’s <code>SimulatorConfig</code>. The default <code>1/30</code> gives 30 world steps per simulated second. To use 60 Hz, add <code>fixed_delta_time=1/60</code> to the existing config.','在示例的 <code>SimulatorConfig</code> 中设置 <code>fixed_delta_time</code>（秒）。默认 <code>1/30</code> 表示每仿真秒推进 30 个世界步。要改用 60 Hz，在现有配置中加入 <code>fixed_delta_time=1/60</code>。')

page('install-isaac','Isaac backend','Isaac 后端')
p('Start with the <a href="#setup">moveanyx environment</a>. This backend launches a standalone Isaac Sim process. You can skip the Unreal Engine project and SPEAR.','先完成 <a href="#setup">MoveAnyX 安装</a>。该后端会启动独立的 Isaac Sim 进程，可以跳过 UE 工程和 SPEAR。')
h('1  Install Isaac Sim','1　安装 Isaac Sim')
platforms()
p('The Linux recordings use the <a href="https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html">Isaac Sim 5.1.0 standalone build</a> and a matching MoveAnyX fixed-time camera runtime. Its camera capture renders without advancing physics between sensor reads.','Linux 实录采用 <a href="https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html">Isaac Sim 5.1.0 独立版</a>和配套的 MoveAnyX 固定时间相机后端。该后端在同一仿真步读取各相机，中间不推进物理。')
p('Run these commands from the extracted directory. Keep the absolute path to the directory containing <code>python.sh</code>.','在解压目录中执行以下命令，记下 <code>python.sh</code> 所在目录的绝对路径。')
code(`./post_install.sh
./isaac-sim.sh`,'Bash')
add('</section><section data-panel="windows" hidden>')
p('Download the <a href="https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/download.html">Isaac Sim 6.0.1 standalone archive</a>. See the <a href="https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/requirements.html">NVIDIA hardware and driver requirements</a>.','下载 <a href="https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/download.html">Isaac Sim 6.0.1 独立版</a>，并核对 <a href="https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/requirements.html">NVIDIA 的硬件与驱动要求</a>。')
p('Run these commands from the extracted directory. Keep the absolute path to the directory containing <code>python.bat</code>.','在解压目录中执行以下命令，记下 <code>python.bat</code> 所在目录的绝对路径。')
code(`.\\post_install.bat
.\\isaac-sim.bat`,'PowerShell')
add('</section>')
p('Wait for the first scene to open, then close the application. If startup fails, follow the <a href="https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_workstation.html">workstation guide</a> before continuing.','首次启动时等待场景加载完成，再关闭程序。如果启动失败，请先按<a href="https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_workstation.html">工作站安装指南</a>排查。')
h('2  Check the launcher and scene','2　检查启动器和场景')
p('Run this Python snippet in the moveanyx environment. Enter the path you saved. The backend uses the interpreter shipped with Isaac Sim to load Kit.','在 moveanyx 环境中运行以下 Python 代码，输入刚才记录的目录。后端会用 Isaac Sim 自带的解释器加载 Kit。')
code(`import os
from pathlib import Path
import moveanyx.backend.isaac as isaac

root = Path(input("Isaac Sim directory: ").strip()).expanduser()
launcher = root / ("python.bat" if os.name == "nt" else "python.sh")
scene = Path(isaac.__file__).parent / "assets" / "demo_task_world.usda"
for path in (launcher, scene):
    if not path.is_file():
        raise FileNotFoundError(path)
print(scene.name)`)
output('demo_task_world.usda')
p('This checks the files. Use the camera example to check rendering.','检查通过后，用相机示例验证场景渲染。')
h('3  Prepare the G1 scene','3　准备 G1 场景')
p('The walk scene and visual layer are under <code>../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets</code>. The command below binds them to the supplied Isaac Sim 6.0.1 articulation and writes <code>results/tutorial_isaac/G1-ready.usda</code>. On Isaac Sim 5.1.0, either set <code>ISAAC_G1_USD</code> to your compatible native G1 USD or pass that file as <code>--physics-usd</code>. Use the 29-joint configuration for the walking examples.','直行场景和可视模型在 <code>../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets</code>。下方命令将可视模型绑定到自带的 Isaac Sim 6.0.1 本体，生成 <code>results/tutorial_isaac/G1-ready.usda</code>。使用 Isaac Sim 5.1.0 时，把 <code>ISAAC_G1_USD</code> 指向安装里匹配的原生 G1 USD，也可以用 <code>--physics-usd</code> 将该文件交给绑定脚本。步行示例用 29 个可控关节。')
p('Run the command below for Isaac Sim 5.1.0. Replace the sample path with your local 29-joint G1 file and keep its companion USD layers in place. For the supplied Isaac Sim 6.0.1 physics files, omit <code>--physics-usd</code>.','Isaac Sim 5.1.0 使用下面的命令。将示例路径换成你本地的 29 关节 G1 文件，并保留同目录中它所引用的 USD 层。使用自带的 6.0.1 本体时，省略 <code>--physics-usd</code>。')
shell('python -m scripts.prepare_tutorial_assets isaac --physics-usd ../isaac-g1-5.1/g1.usd')
p('Follow the <a href="assets.html#walk">sample walk preparation</a> if needed. If you prepared the walk for UE already, reuse <code>results/tutorial_walk/g1_walk_forward.npz</code>.','如需生成关节轨迹，请参阅<a href="assets.html#walk">示例步态准备说明</a>。如果已经为 UE 准备好动作，直接沿用 <code>results/tutorial_walk/g1_walk_forward.npz</code>。')
h('Using assets with Isaac Sim','在 Isaac Sim 中使用资源')
p('MoveAnyX includes USD test scenes under <code>moveanyx/backend/isaac/assets/</code>. See the <a href="assets.html#isaac">Isaac sample asset guide</a> for the walking scene, G1 assets and gait requirements.', '<code>moveanyx/backend/isaac/assets/</code> 提供 USD 测试场景。直行场景、G1 资源和步态要求见<a href="assets.html#isaac">Isaac 示例资源清单</a>。')
add('<div class="resource-table" tabindex="0" role="region" aria-label="'+t('Sample Isaac resources','Isaac 示例资源')+'">')
table([t('Task','任务'),t('Provided assets and location','自带资源及位置'),t('Using your own assets','接入自己的资源')],[
 ['<a href="#minimal/isaac">'+t('Minimal world','最小场景')+'</a>',t('<code>../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets/WalkScene.usda</code> supplies the floor and cube. <code>G1.usda</code> is the G1 template and <code>g1_walk_forward.npz</code> is the expected path for your gait.','<code>../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets/WalkScene.usda</code> 提供平地与箱子，<code>G1.usda</code> 是 G1 模板，<code>g1_walk_forward.npz</code> 是供你放置步态的路径。'),t('Pass your USD scene to <code>sim.load_world()</code>. If replacing the robot, supply its USD and a walking clip for its joint layout.','把自建 USD 场景传给 <code>sim.load_world()</code>。更换人形时，提供对应的 USD 和匹配关节布局的步态。')],
 [t('Object and motion inputs','物体与动作输入'),t('Get HiPHI motions and matching meshes from the official dataset. Obtain the other source motions separately.','HiPHI 动作及对应网格从官方数据集获取，其他动作源也请从原作者处获取。'),t('Keep the object and trajectory from the same source and generate the replay for the selected embodiment.','物体和轨迹应来自同一条原始动作。根据选定本体生成回放。')],
 [t('Humanoid assets','人形资产'),t('The first example uses a matching G1 model and walk trajectory.','最小实践使用相互匹配的 G1 模型和步态。'),t('For a different robot, import matching visual and articulated assets and register its joint layout.','使用其他人形时，请分别导入与关节布局匹配的资产，并登记关节配置。')]
])
add('</div>')
h('Set the simulation step rate','设置仿真步进频率')
p('Set <code>control_delta_time</code> in <code>IsaacBackendConfig</code>, passed into <code>SimulatorConfig(isaac=...)</code>. The default <code>1/30</code> gives 30 world steps per simulated second. The control period must be an integer multiple of <code>physics_delta_time</code> (default <code>1/120</code> second). For 60 Hz world steps, set <code>control_delta_time=1/60</code> and keep <code>physics_delta_time=1/120</code> (two physics substeps per world step). <code>rendering_delta_time</code> configures the rendering step, not the sensor sampling interval.','在传入 <code>SimulatorConfig(isaac=...)</code> 的 <code>IsaacBackendConfig</code> 中设置 <code>control_delta_time</code>。默认 <code>1/30</code> 表示每仿真秒推进 30 个世界步。控制步长必须是物理子步长 <code>physics_delta_time</code>（默认 <code>1/120</code> 秒）的整数倍。要改用 60 Hz，设置 <code>control_delta_time=1/60</code>，保留 <code>physics_delta_time=1/120</code>（每个世界步包含两个物理子步）。<code>rendering_delta_time</code> 设置渲染步长，不是传感器采样间隔。')
add('<p class="continue"><a href="#minimal/isaac">'+t('Record your first Isaac Sim video','运行 Isaac 最小示例')+' →</a></p>')
group=t('Getting started','快速上手')
page('task-index','Tutorial index','任务索引')
p('Follow the tutorials in order or open the task you need. Copy the Python example and edit its paths and task parameters. Each run uses the directory named in <code>OUTPUT</code>. Set a new directory to run again and keep the earlier result.','可以按顺序学习，也可以直接进入需要的任务。复制 Python 示例并修改其中的路径与任务参数。每次运行写入 <code>OUTPUT</code> 指定的目录。重跑时换一个目录名即可保留前一次的结果。')
h('Getting started','快速上手')
taskCards([
 ['minimal','ue_minimal_scene','Minimal example','最小实践'],
 ['sensors','ue_g1_sensor_rigs','Sensors','传感器']
])
h('Task tutorials','任务教程')
taskCards([
 ['locomotion','bank_turns','Locomotion','Locomotion'],
 ['replay','view_retarget','Multi-source and multi-humanoid replay','多源动作及多种人形回放'],
 ['sequence','view_retarget','Play a sequence of motions','连续播放一组动作'],
 ['hoi','ue_g1','HOI Nav and search-based HOI Nav','HOI Nav 与搜索式 HOI Nav']
])
page('minimal','Minimal example','最小实践')
p('Use <code>Navigate</code> to walk a Unitree G1 2.7 m past a stationary cube. Both backends use the same MoveAnyX gait and camera framing. In the shared scene coordinates, the 60 cm cube is centred at <code>(0, 100, 30)</code> in centimetres.','用 <code>Navigate</code> 让 Unitree G1 沿直线走过一个固定箱子，目标距离为 2.7 米。两个后端使用同一条 MoveAnyX 步态和相同机位。箱子边长 60 厘米，在共用场景坐标中的中心是 <code>(0, 100, 30)</code>，单位为厘米。')
function chooseBackend(id){
 add('<div class="platform backend-choice" role="group" aria-label="'+t('Backend','后端')+'"><a href="#'+id+'" data-choice="ue">UE</a><a href="#'+id+'/isaac" data-choice="isaac">Isaac Sim</a></div>')
}
chooseBackend('minimal')
add('<section data-example="ue">')
p('Complete the <a href="#install-ue">UE backend installation</a> and use the <a href="assets.html#ue">sample project</a> or an equivalent level. Install your walk animation and profile at the paths below or change their paths in the script. Set <code>EDITOR</code> and <code>PROJECT</code>.','完成<a href="#install-ue">UE 后端安装</a>并打开<a href="assets.html#ue">示例工程</a>或等效关卡。把步态和导航配置安装到下方的路径，或修改脚本中的路径。填写 <code>EDITOR</code> 和 <code>PROJECT</code>。')
program('minimal')
film('ue_minimal_scene','UE 5.8.2 / SPEAR recording of G1 walking past the box.','UE 5.8.2 / SPEAR 实录，G1 直行经过箱子。')
add('</section><section data-example="isaac" hidden>')
p('Complete the <a href="#install-isaac">Isaac backend installation and G1 setup</a>. Set <code>ISAAC_ROOT</code> to your standalone installation and <code>ISAAC_G1_USD</code> to the prepared G1 USD.','完成 <a href="#install-isaac">Isaac 后端安装和 G1 资源准备</a>。将 <code>ISAAC_ROOT</code> 指向独立版安装目录，<code>ISAAC_G1_USD</code> 指向准备好的 G1 USD。')
program('minimal_isaac')
film('isaac_minimal_scene','Isaac Sim 5.1.0 on Linux. G1 walks past the box.','Linux 上的 Isaac Sim 5.1.0 实录，G1 直行经过箱子。')
add('</section>')
h('Check the result','检查结果')
p('The program prints <code>succeeded</code> and the path to <code>camera.mp4</code>. Open the video to see G1 pass the box and stop within 15 cm of the target.','程序打印 <code>succeeded</code> 与 <code>camera.mp4</code> 的路径。打开录像，确认 G1 走过箱子并在距目标 15 厘米以内停下。')
page('sensors','Sensors','传感器')
p('Choose a backend for the <a href="#minimal">G1 walk</a>. Each tab has a synchronized three-view example and a single-view recording example.','沿用 <a href="#minimal">G1 行走</a>任务。每个后端页签先讲三机位同步采集，再给出一个跟随机位的采集示例。')
table([t('Rig','机位'),t('Placement','安装位置')],[
 ['<code>first_person</code>',t('At eye height, facing forward and following G1.','位于视线高度，朝前并跟随 G1。')],
 ['<code>third_person</code>',t('Behind and above G1, following it along the route.','位于 G1 后上方，沿路线跟随。')],
 ['<code>fixed</code>',t('In world coordinates, framing the whole route.','固定在世界坐标中，覆盖整条路线。')]
])
h("Set the sampling rate for each sensor","设置各传感器的采样率")
p("The sensor examples save data arrays as NPZ, not video. Set <code>every_n_frames</code> on each sensor's <code>start_data_capture()</code> call. The saved rate is <strong>world steps per simulated second ÷ <code>every_n_frames</code></strong>. The default interval is <code>1</code>; separate sensor instances can use different intervals.","传感器示例把数据数组保存为 NPZ，而不是视频。在每个传感器的 <code>start_data_capture()</code> 调用中设置 <code>every_n_frames</code>。<strong>保存采样率 = 每仿真秒的世界步数 ÷ <code>every_n_frames</code></strong>。默认每步采一次（<code>1</code>）；不同传感器实例可以使用不同的间隔。")
table([t("Sensor or channel","传感器或通道"),t("How to set its rate","如何调采样率")],[
 [t("RGB, depth, normals, instance IDs","RGB、深度、法线、实例 ID"),t("Each camera has its own interval. Channels in one <code>SensorConfig</code> are sampled together.","可按相机分别设置间隔。同一个 <code>SensorConfig</code> 声明的通道一起采样。")],
 [t("Optical flow","光流"),t("Keep <code>every_n_frames=1</code> for consecutive samples and check <code>optical_flow_valid</code>. In UE, keep the paired camera and flow sensor in sync.","要保留连续帧时，用 <code>every_n_frames=1</code>，并检查 <code>optical_flow_valid</code>。UE 中让配对的相机和光流传感器同步采样。")],
 [t("Mesh vertices / point tracking","网格顶点／点跟踪"),t("Set the interval on the sensor that saves the data. The separate UE mesh stream uses <code>15</code> (2 samples/s at 30 Hz); point tracks recorded with the camera share its interval.","在保存这些数据的传感器上设间隔。UE 的独立网格流设为 <code>15</code>（默认 30 Hz 下每秒 2 次）；随相机记录的点轨迹沿用相机的间隔。")],
 [t("LiDAR and radar","LiDAR 和雷达"),t("Set <code>every_n_frames</code> for saved point-cloud or detection snapshots. <code>points_per_second</code> in <code>LidarSensorConfig</code> and <code>RadarSensorConfig</code> controls the ray-sampling budget; LiDAR's <code>rotation_frequency_hz</code> controls scan rotation. Neither sets the saved rate.","用 <code>every_n_frames</code> 控制点云或检测结果的保存频率。<code>LidarSensorConfig</code> 和 <code>RadarSensorConfig</code> 的 <code>points_per_second</code> 控制射线采样预算；LiDAR 的 <code>rotation_frequency_hz</code> 控制扫描转速。它们不控制保存频率。")],
 [t("IMU and GNSS","IMU 和 GNSS"),t("Set <code>every_n_frames</code> for each stream. There is no separate <code>fps</code> setting in <code>ImuSensorConfig</code> or <code>GnssSensorConfig</code>.","分别用 <code>every_n_frames</code> 设置保存间隔。<code>ImuSensorConfig</code> 和 <code>GnssSensorConfig</code> 没有独立的 <code>fps</code> 参数。")],
])
p("For example, in the UE single-rig example at 30 Hz, set <code>every_n_frames=2</code> on the LiDAR capture call to save 15 snapshots/s and <code>every_n_frames=6</code> on GNSS to save 5 fixes/s. Start streams on the same world step and use the same interval if they need to line up one-to-one. With different intervals, file numbers alone no longer identify the same step. The Isaac Sim full-channel example puts all channels on one sensor, so they share one interval; use separate sensor instances for different rates, or record together and subsample offline.","例如，UE 单机位示例用默认 30 Hz 时，LiDAR 的采集调用设 <code>every_n_frames=2</code>，每仿真秒保存 15 份数据；GNSS 设 <code>6</code>，每仿真秒保存 5 次定位。需要逐帧对齐的流，应在同一步开始并用相同间隔。间隔不同时，不能仅凭文件编号对齐。Isaac Sim 全通道示例把所有通道放在同一个传感器实例里，因此共用一个间隔。若要不同采样率，可用独立的传感器实例，或先一起采集再离线降采样。")
h('Set the capture length','设置采集长度')
p('See the <a href="#install-ue/5">UE</a> or <a href="#install-isaac/4">Isaac Sim</a> backend page to change the simulation step rate. <code>world.run(task, max_frames=240)</code> caps the run at 240 world steps (8 simulated seconds at 30 Hz, or 4 at 60 Hz). If the task finishes sooner, fewer samples are recorded. An unfinished task is cancelled at the limit.','要调整仿真步进频率，请参阅 <a href="#install-ue/5">UE</a> 或 <a href="#install-isaac/4">Isaac Sim</a> 后端说明。<code>world.run(task, max_frames=240)</code> 最多推进 240 个世界步（30 Hz 下为 8 秒仿真时间，60 Hz 下为 4 秒）。任务提前完成会少录，达到上限仍未完成则取消。')
p('For a fixed 120-sample window, start the world and the initialized sensor’s data capture with <code>every_n_frames=1</code>. Call <code>world.submit(task)</code> if a task should run during that window, advance with <code>world.step(120)</code>, then call <code>sensor.stop_capture()</code>. Check <code>frames.json</code> for the saved samples.','要固定采集 120 份数据，先启动世界，再用初始化好的传感器以 <code>every_n_frames=1</code> 开始数据采集。若要在窗口内执行任务，先调用 <code>world.submit(task)</code>；然后用 <code>world.step(120)</code> 推进，最后调用 <code>sensor.stop_capture()</code>。实际保存的样本可查 <code>frames.json</code>。')
h("Set image quality and optional video playback","设置画质和可选的视频播放帧率")
p("Set <code>width</code>, <code>height</code> (pixels), and <code>fov</code> (horizontal degrees) in <code>SensorConfig</code>. Edit <code>add_sensor_rigs()</code> for three views or <code>WIDTH, HEIGHT, FOV</code> for a single rig. The examples default to 480 × 270. In UE, keep the paired <code>OpticalFlowSensorConfig</code> at the same size and FOV. For rendering appearance, edit UE's <code>RENDER_ARGS</code> in <code>SimulatorConfig.command_line_args</code> or the Kit settings selected by <code>IsaacBackendConfig.experience</code>. There is no shared low/medium/high preset.","在 <code>SensorConfig</code> 中设置 <code>width</code>、<code>height</code>（像素）和 <code>fov</code>（水平视场角，单位为度）。三机位示例改 <code>add_sensor_rigs()</code>，单机位示例改 <code>WIDTH, HEIGHT, FOV</code>；示例默认 480 × 270。UE 中配对的 <code>OpticalFlowSensorConfig</code> 应使用相同尺寸和视场角。渲染效果在 UE 的 <code>RENDER_ARGS</code>（传入 <code>SimulatorConfig.command_line_args</code>）或 Isaac Sim 的 Kit 配置（由 <code>IsaacBackendConfig.experience</code> 指定）中调整；没有统一的低／中／高画质档位。")
p("Video is optional. When using <code>Recording</code> or <code>sensor.start_capture()</code>, <code>every_n_frames</code> still sets the capture interval, while <code>fps</code> sets only the playback rate. For normal-speed playback at 60 world steps/s with one sample every four steps, set <code>fps=15, every_n_frames=4</code>. The examples that export video use MP4; the built-in writer uses <code>mp4v</code> and has no bitrate or compression-quality argument. This does not apply to NPZ capture.","视频是可选输出。使用 <code>Recording</code> 或 <code>sensor.start_capture()</code> 时，仍用 <code>every_n_frames</code> 控制采样，<code>fps</code> 只控制播放速度。比如世界步进为 60 Hz、每四步采一帧，按原速播放就设 <code>fps=15, every_n_frames=4</code>。导出视频的示例使用 MP4，内置写入器采用 <code>mp4v</code>，不提供码率或压缩画质参数；这些限制与 NPZ 采集无关。")
chooseBackend('sensors')
h('Capture examples','采集示例')
const sensorOutput=[
 'Open <code>first_person/camera/</code> and match the <code>.npz</code> file numbers across rigs to compare the same world step.',
 '打开 <code>first_person/camera/</code>，按 <code>.npz</code> 文件编号对齐同一仿真步的三个机位。']
add('<section data-example="ue">')
add('<h3>'+t('Three synchronized viewpoints','三机位同步采集')+'</h3>')
p('Use the same <code>EDITOR</code> and <code>PROJECT</code> as in the <a href="#minimal">UE minimal example</a>. Each rig records RGB, depth, instance IDs, surface normals, native optical flow, LiDAR, radar, GNSS and IMU.','沿用 <a href="#minimal">UE 最小实践</a>中的 <code>EDITOR</code> 和 <code>PROJECT</code>。每个机位采集 RGB、深度、实例 ID、表面法线、原生光流、LiDAR、雷达、GNSS 和 IMU。')
program('sensors_ue')
film('ue_g1_sensor_rigs','UE synchronized RGB, depth and native optical flow from all three rigs.','UE 三个机位同步采集的 RGB、深度和原生光流。')
p(...sensorOutput)
p('Optical flow points from the current frame to the previous frame, in pixels. <code>world/vertex/</code> contains G1 mesh vertices in world coordinates, sampled every 15 steps.','光流以像素为单位，方向从当前帧指向上一帧。<code>world/vertex/</code> 每隔 15 步保存一次 G1 网格顶点的世界坐标。')
add('<h3 id="modalities">'+t('Single-rig full-channel capture','单机位全通道')+'</h3>')
p('Mount one sensor rig behind and above G1. Use the table below to read the arrays saved by the example.','在 G1 后上方挂载一套传感器。示例保存的数组及其读法见下表。')
program('sensors_single_ue')
film('ue_g1_full_sensor_channels','Unreal Engine 5.8.2 G1 walking capture from the single-rig example. The panels use the recorded camera arrays, optical flow, geometric point tracks and spatial sensor readings from the same steps.','Unreal Engine 5.8.2 单机位示例的 G1 行走实录。联览画面使用同一仿真步实际采集的相机通道、光流、几何点轨迹和空间传感器数据。')
table([t('Channel','通道'),t('Output','输出')],[
 ['<code>rgb</code>',t('UE color image in RGB order, saved in <code>camera/</code>.','UE 彩色图像，按 RGB 顺序保存到 <code>camera/</code>。')],
 ['<code>depth</code>',t('Distance along the camera ray, in metres.','沿相机射线从相机到表面的距离，单位为米。')],
 ['<code>normal</code>',t('UE world-space surface normals in the native SPEAR render buffer.','UE 世界坐标系中的表面法线，保留 SPEAR 渲染缓冲的原始格式。')],
 ['<code>instance</code>',t('SPEAR object IDs packed as BGRA bytes. Decode to <code>uint32</code> with <code>spear.rendering.get_object_ids_bgra_uint8_as_uint32</code>. Background has ID 0. To map IDs to scene geometry, read <code>get_mesh_proxy_geometry_descs</code> from the SPEAR segmentation service.','以 BGRA 字节编码的 SPEAR 实例 ID。用 <code>spear.rendering.get_object_ids_bgra_uint8_as_uint32</code> 解码为 <code>uint32</code>，背景 ID 为 0。通过 SPEAR 分割服务的 <code>get_mesh_proxy_geometry_descs</code> 查询 ID 对应的场景几何体。')],
 ['<code>optical_flow</code>',t('UE motion vectors converted to pixel displacement from the current image to the previous one. Use <code>optical_flow_valid</code> to select usable pixels. <code>optical_flow_occluded</code> and <code>optical_flow_out_of_view</code> mark pixels whose correspondences were occluded or outside the previous image. <code>optical_flow_depth</code> and <code>optical_flow_previous_depth</code> give current and reprojected previous view depths in metres.','由 UE 原生运动矢量转换得到的像素位移，方向从当前图像指向上一帧。用 <code>optical_flow_valid</code> 筛选可用像素。<code>optical_flow_occluded</code> 和 <code>optical_flow_out_of_view</code> 分别标记对应点在上一帧被遮挡或落在画面外。<code>optical_flow_depth</code> 和 <code>optical_flow_previous_depth</code> 分别保存当前视图深度和重投影到上一帧的视图深度，单位为米。')],
 ['<code>vertex</code> / <code>point_tracking</code>',t('<code>vertex</code> and <code>track_world_cm</code> store G1 mesh XYZ in UE world centimetres. <code>point_tracking</code> stores projected pixel coordinates. Match points across frames by chunk key and vertex index within the chunk, using <code>track_chunk_keys</code> and <code>track_chunk_offsets</code>. Read <code>track_visible</code> where <code>track_visibility_valid</code> is true.','<code>vertex</code> 和 <code>track_world_cm</code> 保存 G1 网格顶点在 UE 世界坐标系中的 XYZ，单位为厘米。<code>point_tracking</code> 保存投影像素坐标。跨帧用 <code>track_chunk_keys</code> 和 <code>track_chunk_offsets</code> 找到同一网格分块内的同一顶点。仅在 <code>track_visibility_valid</code> 为真时读取 <code>track_visible</code> 的可见性判断。')],
 ['<code>lidar</code>',t('Four columns in order. Sensor-local X, Y and Z hit positions in metres, then simulated return intensity.','四列依次为传感器局部坐标系中的命中点 X、Y、Z（米）以及模拟回波强度。')],
 ['<code>radar</code>',t('Four columns in order. Radial velocity (m/s), azimuth (rad), elevation (rad) and distance (m). Positive radial velocity means the target is moving away from the sensor.','四列依次为径向速度（米每秒）、方位角（弧度）、仰角（弧度）和距离（米）。径向速度为正表示目标正在远离传感器。')],
 ['<code>imu</code>',t('Seven values in order. Sensor-local XYZ specific force (m/s²), XYZ angular velocity (rad/s), then compass heading (rad, clockwise from north).','七个值依次为传感器局部坐标系的 XYZ 比力（米每二次方秒）、XYZ 角速度（弧度每秒）和罗盘航向角（弧度，从北顺时针计）。')],
 ['<code>gnss</code>',t('Three values in order. Simulated WGS84 latitude and longitude in degrees, then ellipsoid height in metres. With the configured origin, UE +X, +Y and +Z map to east, north and up.','三个值依次为模拟 WGS84 纬度、经度（度）及椭球高（米）。相对设定的原点，UE 的 +X、+Y 和 +Z 分别对应东、北、上。')],
])
p('The example writes one numbered NPZ per step in each of <code>camera/</code>, <code>flow/</code>, <code>lidar/</code>, <code>radar/</code>, <code>imu/</code> and <code>gnss/</code>. All six streams start together and record every step, so <code>000000.npz</code> in each directory belongs to the same sample. Each <code>frames.json</code> lists its files. The flow manifest also has <code>frame_id</code>, <code>previous_frame_id</code> and <code>history_available</code>. The first flow sample has no saved history, so its validity mask is false throughout.','示例每步分别往 <code>camera/</code>、<code>flow/</code>、<code>lidar/</code>、<code>radar/</code>、<code>imu/</code> 和 <code>gnss/</code> 写入一份编号 NPZ。六路同步开始并逐步采样，各目录的 <code>000000.npz</code> 对应同一次采样。每个 <code>frames.json</code> 列出本路文件。光流清单还记录 <code>frame_id</code>、<code>previous_frame_id</code> 和 <code>history_available</code>。首个光流样本没有已保存的历史，因此有效掩码全为假。')
add('</section><section data-example="isaac" hidden>')
add('<h3>'+t('Three synchronized viewpoints','三机位同步采集')+'</h3>')
p('Use the same <code>ISAAC_ROOT</code>, <code>ISAAC_G1_USD</code> and G1 assets as in the <a href="#minimal/isaac">Isaac Sim minimal example</a>. Each camera records RGB and depth.','沿用 <a href="#minimal/isaac">Isaac Sim 最小实践</a>中的 <code>ISAAC_ROOT</code>、<code>ISAAC_G1_USD</code> 和 G1 资源。每台相机同步采集 RGB 和深度。')
program('sensors_isaac')
film('isaac_g1_sensor_rigs','Isaac Sim 5.1.0 on Linux. Synchronized RGB and depth from all three rigs.','Linux 上的 Isaac Sim 5.1.0 实录，三个机位同步采集 RGB 和深度。')
p(...sensorOutput)
add('<h3 id="isaac-modalities">'+t('Single-rig full-channel capture','单机位全通道')+'</h3>')
p('Use Isaac Sim 6.0.1 for the full-channel example and set <code>ISAAC_ROOT</code> and <code>ISAAC_G1_USD</code> as in the <a href="#install-isaac">Isaac backend setup</a>. Declare the ten channels in one <code>SensorConfig</code>, mount the rig behind G1 with <code>SensorMount</code>, and use <code>World.actors.sensor</code> to register it. After initializing the render products, start data capture and let <code>World.run</code> advance the task and sample the rig.','全通道示例使用 Isaac Sim 6.0.1。按 <a href="#install-isaac">Isaac 后端安装</a>设置 <code>ISAAC_ROOT</code> 和 <code>ISAAC_G1_USD</code>。在一份 <code>SensorConfig</code> 中声明十个通道，用 <code>SensorMount</code> 将机位固定在 G1 后上方，再通过 <code>World.actors.sensor</code> 注册。初始化渲染后开始录制，由 <code>World.run</code> 推进任务并采样。')
p('To record your own retargeted G1 walk, set <code>WALK_CLIP</code> to its joint-motion NPZ. The recording below used a clip freshly prepared from the original motion.','要采集新重定向的 G1 步态，把 <code>WALK_CLIP</code> 指向对应的关节动作 NPZ。下方实录使用本轮从原始动作重新处理得到的步态。')
program('sensors_single_isaac')
film('isaac_g1_full_sensor_channels','Isaac Sim 6.0.1 G1 straight walk. The following rig records ten channels in 32 frames. RGB-D is synchronized across all three viewpoints, with optical-flow history in 31 frames.','Isaac Sim 6.0.1 的 G1 直行实录。跟随机位采集十个通道，共 32 帧。三路 RGB-D 同步，其中 31 帧有连续光流历史。')
table([t('Channel','通道'),t('Output','输出')],[
 ['<code>rgb</code>',t('RTX color image.','RTX 彩色图像。')],
 ['<code>depth</code>',t('Depth along the OpenCV camera’s Z axis, in metres.','沿 OpenCV 相机 Z 轴的深度，单位为米。')],
 ['<code>normal</code>',t('RTX surface normals in Isaac scene XYZ.','RTX 表面法线，以 Isaac 场景 XYZ 表示。')],
 ['<code>instance</code>',t('Unsigned instance IDs. Background is 0. <code>instance_id_to_prim_path</code> maps IDs to USD paths for this scene.','无符号整数实例 ID，背景为 0。<code>instance_id_to_prim_path</code> 记录当前场景中 ID 对应的 USD 路径。')],
 ['<code>optical_flow</code>',t('Backward pixel motion from the current image to the previous one. Invalid history is NaN. <code>optical_flow_native</code> preserves the RTX buffer and <code>optical_flow_valid</code> marks usable samples.','从当前图像指向上一帧的后向光流，单位为像素。无效历史为 NaN。<code>optical_flow_native</code> 保留 RTX 原始缓冲，<code>optical_flow_valid</code> 标记可用样本。')],
 ['<code>vertex</code>',t('Projected coordinates of USD surface points, in pixels. The accompanying arrays store world positions in metres, stable point IDs and visibility.','USD 表面采样点投影后的像素坐标。配套数组保存米制世界坐标、稳定点索引与可见性。')],
 ['<code>lidar</code>',t('Ray hits in local XYZ metres, followed by simulated intensity from 0 to 1.','局部坐标系中的射线命中点 XYZ，单位为米。第四列是 0 到 1 的模拟强度。')],
 ['<code>radar</code>',t('Radial velocity in m/s, azimuth and elevation in radians, and distance in metres. Positive velocity means the target moves away.','径向速度（米每秒）、方位角和仰角（弧度）、距离（米）。径向速度为正表示目标远离。')],
 ['<code>imu</code>',t('Specific force in m/s², angular velocity in rad/s, and compass angle in radians.','比力（米每二次方秒）、角速度（弧度每秒）和罗盘角（弧度）。')],
 ['<code>gnss</code>',t('Simulated WGS84 latitude and longitude in degrees, and ellipsoid height in metres. Scene +X, +Y and +Z map to east, north and up.','模拟 WGS84 纬度和经度（度）及椭球高（米）。场景的 +X、+Y 和 +Z 分别对应东、北、上。')],
])
p('Each step writes one NPZ with all requested arrays. Use <code>frames.json</code> to match <code>frame</code> (PhysX step), <code>timestamp</code> (simulation seconds) and <code>render_group</code> (shared render batch) across rigs. The first frame has no motion history. Geometric track visibility and optical-flow validity are recorded separately.','每个采样步把通道数组写进同一份 NPZ。跨机位对照时，用 <code>frames.json</code> 比对 <code>frame</code>（PhysX 步号）、<code>timestamp</code>（仿真秒数）和 <code>render_group</code>（共用的渲染批次）。首帧没有光流历史。几何点可见性和光流有效性分别记录。')
p('Use the same capture setup with <a href="#locomotion">G1 straight walking</a> or <a href="#hoi">HiPHI carrying</a>.','这套采集配置也可用于 <a href="#locomotion">G1 直行</a>和 <a href="#hoi">HiPHI 搬运</a>。')
add('</section>')

group=t('Task tutorials','任务教程')
page('locomotion','Locomotion','Locomotion')
p('Use the G1 trajectory prepared from the original FBX to walk to a goal or follow several waypoints. Navigate defines the goal and speed. Sequence runs the legs in order.','使用从原始 FBX 生成的 G1 步态走到目标点或经过多个路点。Navigate 定义终点和速度，Sequence 按顺序执行各段路线。')
film('bank_straight','Unitree G1 walking straight.','Unitree G1 直行实录。')
film('bank_turns','Unitree G1 walking through several turns.','Unitree G1 转弯行走实录。')
h('Set the route','设置路线')
p('Both backends use <code>start</code> and <code>waypoints</code> in <code>locomotion.py</code>. The example walks from <code>[-150, 0, 0]</code> to <code>[120, 0, 0]</code>. Positions are in centimetres. Add points to <code>waypoints</code> to extend the route.','两个后端都在 <code>locomotion.py</code> 的 <code>start</code> 和 <code>waypoints</code> 设置路线。示例从 <code>[-150, 0, 0]</code> 走到 <code>[120, 0, 0]</code>，坐标单位为厘米。需要延长路线时，在 <code>waypoints</code> 中增加路点。')
h('Select the backend and gait','选择后端和步态')
p('Both backends run the same <code>locomotion.py</code>. Generate the gait once using <code>scripts.prepare_tutorial_assets walk</code>. Edit <code>SETTINGS</code> and place any configuration block below immediately after that definition.','两个后端共用 <code>locomotion.py</code>。先用 <code>scripts.prepare_tutorial_assets walk</code> 生成步态，再修改 <code>SETTINGS</code>。下方的配置片段紧接在 <code>SETTINGS</code> 定义之后。')
add('<h3>Unreal Engine</h3>')
p('Install the walk and navigation profile using <code>scripts.prepare_tutorial_assets ue</code> in the UE setup. The level must provide a navigation mesh along the route.','按 UE 后端安装页运行 <code>scripts.prepare_tutorial_assets ue</code>，生成步态和导航配置。关卡的导航网格应覆盖路线。')
code(`SETTINGS.update(
    backend="spear",
    editor="../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor",
    project="results/tutorial_ue_project/CityparkWithEgo.uproject",
    level="/Game/MoveAnyXMinimal/MinimalFloor",
    bank="",
)
SETTINGS["animations"]["walk_forward"] = "/Game/MoveAnyXMinimal/g1/Clips/walk.walk"`)
add('<h3>Isaac Sim</h3>')
p('Prepare the USD and gait in the <a href="#install-isaac">Isaac backend installation</a>. Set <code>isaac_humanoid["usd_path"]</code> to the articulation you prepared. If the model has alternative articulation variants, select the one that matches the gait in the USD or set <code>isaac_humanoid["usd_variants"]</code>.','按 <a href="#install-isaac">Isaac 后端安装</a>准备 USD 和步态，再把 <code>isaac_humanoid["usd_path"]</code> 指向你准备的关节模型。 如果模型提供多个关节配置，在 USD 中选用与步态匹配的变体，或在 <code>isaac_humanoid["usd_variants"]</code> 中显式指定。')
code(`SETTINGS.update(
    backend="isaac",
    isaac_root="../isaac-sim-standalone-5.1.0-linux-x86_64",
    isaac_level="../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets/WalkScene.usda",
    bank="",
)
SETTINGS["isaac_humanoid"]["usd_path"] = "results/tutorial_isaac/G1-ready.usda"
SETTINGS["isaac_humanoid"]["animation_assets"]["walk_forward"] = "results/tutorial_walk/g1_walk_forward.npz"`)
h('Run the task','运行任务')
p('Save the script as <code>locomotion.py</code> and run <code>python locomotion.py</code> from the checkout root. <code>make_simulator</code> selects the backend and level, and <code>make_humanoid</code> binds the motion assets.','保存为 <code>locomotion.py</code>，在仓库根目录运行 <code>python locomotion.py</code>。<code>make_simulator</code> 根据设置准备模拟器和关卡，<code>make_humanoid</code> 绑定本体和动作资源。')
program('locomotion')
p('The program prints the task state and the path to <code>rgb.mp4</code>. Open the video to check that G1 passes the waypoints in order. The reference recordings were made in UE.','程序打印任务状态和 <code>rgb.mp4</code> 的路径。打开录像，确认 G1 依次经过路点。上方视频为 UE 实录。')
h('Prepare your own gait','使用自己的动作')
p('To use a new gait in Isaac Sim, follow <a href="#replay">motion conversion and retargeting</a>, then set <code>animation_assets["walk_forward"]</code> to the joint-motion NPZ, for example <code>results/retarget/unitree_g1.npz</code>. The NPZ must include dof_names in column order. These names must match the USD joints or be explicitly mapped with joint_aliases.','要在 Isaac Sim 使用新步态，按<a href="#replay">动作转换与重定向</a>生成关节动作 NPZ，再把 <code>animation_assets["walk_forward"]</code> 改成相应路径，例如 <code>results/retarget/unitree_g1.npz</code>。NPZ 要包含按列排列的 dof_names。关节名应与 USD 匹配，也可以通过 joint_aliases 显式映射。')
p('For a different generated joint clip, pass its file to <code>scripts.prepare_tutorial_assets ue --clip</code>. Give the new animation and navigation profile their own asset paths, then use those paths in <code>locomotion.py</code>.','要使用不同的关节动作，通过 <code>scripts.prepare_tutorial_assets ue --clip</code> 指定该文件。给新动画和导航配置设置独立的 UE 资源路径，再填入 <code>locomotion.py</code>。')

page('replay','Multi-source and multi-humanoid replay','多源动作及多种人形回放')
p('For hand contact measurements, see <a href="#retarget-evaluation">Retargeting evaluation</a>.','手物接触的评测方法和分数见<a href="#retarget-evaluation">重定向评测与复现</a>。')
p('This workflow has three steps. Convert the original motion to a common SMPL-X human-motion file, retarget that file to the joints of the selected robot, then bind and play the target clip in your simulator.','动作回放分三步。先把原始动作转换成统一的 SMPL-X 人体动作，再将人体动作重定向到所选机器人的关节，最后在模拟器中绑定并回放目标动作。')
h('Recommended motion sources','推荐动作数据')
table([t('Dataset','数据集'),t('Adapter format','适配格式'),t('Input','输入')],[
 ['AMASS','amass-npz',t('SMPL-X parameter NPZ','SMPL-X 参数 NPZ')],['BEDLAM2','bedlam2-npz',t('SMPL-X parameters and root trajectory NPZ','含 SMPL-X 参数和根轨迹的 NPZ')],['Mixamo','mixamo-fbx',t('FBX with skeleton and animation','带骨架与动画的 FBX')],['HiPHI','hiphi-bvh',t('Original sample with actor BVH and matching object mesh','含人物 BVH 和配套物体网格的原始样本')]
])
h('Convert raw motion to SMPL-X','将原始动作转换为 SMPL-X')
p('<code>prepare_motion.py</code> writes the intermediate <code>canonical.npz</code>. It contains the human root position and orientation, body and hand poses, body shape and frame rate. This is where all four adapters converge. Retarget the same file once per target skeleton.','<code>prepare_motion.py</code> 生成中间态 <code>canonical.npz</code>，其中保存人体根节点的位置与朝向、身体与手部姿态、体型和帧率。四种来源都汇合到这个格式。选择不同目标骨架时，可用同一份中间态分别重定向。')
p('The MoveAnyX repository includes <code>scripts/prepare_motion.py</code>. Open that file, replace <code>SETTINGS</code> and <code>OUTPUT</code> with the block for your dataset, and fill in your paths. In the MoveAnyX environment, run <code>python scripts/prepare_motion.py</code> from the repository root. Relative paths start at that directory.','仓库已提供 <code>scripts/prepare_motion.py</code>，可直接修改。按下方的数据源示例填写 <code>SETTINGS</code> 和 <code>OUTPUT</code>，激活 MoveAnyX 环境后，在仓库根目录运行 <code>python scripts/prepare_motion.py</code>。相对路径以仓库根目录为基准。')
program('prepare_motion')
p('Use a fresh output directory per clip. The script prints the path to <code>canonical.npz</code> and then the path to <code>preparation.json</code>. Set <code>canonical_motion</code> in the retargeting example below to the first path.','每段动作使用新的输出目录。脚本依次打印 <code>canonical.npz</code> 和 <code>preparation.json</code> 的路径。把第一条路径填入下方重定向示例的 <code>canonical_motion</code>。')
p('For AMASS and BEDLAM2, the NPZ needs root translation, pose parameters, shape coefficients (<code>betas</code>) and frame rate. Both adapters can read packed <code>poses</code> or separate root and body arrays.','AMASS 和 BEDLAM2 的 NPZ 需要包含根位移、姿态参数、体型系数 <code>betas</code> 和帧率。两种适配器都能读取合在一起的 <code>poses</code>，也能读取分开的根姿态与身体姿态数组。')
add('<h3>AMASS</h3>')
p('Use an AMASS release with SMPL-X parameters. The adapter reads the pose and root arrays; specify <code>y-up</code> only for a clip whose vertical axis is Y.','选择包含 SMPL-X 参数的 AMASS 文件。适配器直接读取姿态和根轨迹。下面以 Z 轴朝上的文件为例，Y 轴朝上的数据改用 <code>y-up</code>。')
code(`SETTINGS = {
    "motion_source": "../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/AMASS/C5_-_walk_to_run_stageii.npz",
    "source_format": "amass-npz",
    "source_options": {"coordinates": "z-up"},
}
OUTPUT = Path("results/sources/amass")`)
add('<h3>BEDLAM2</h3>')
p('Use the NPZ containing body parameters and root trajectory. The adapter rotates the original BEDLAM2 scene coordinates into the common Z-up convention. Use <code>z-up</code> if the root has already been converted to Z-up.','选择含人体参数和根轨迹的 NPZ。适配器会把 BEDLAM2 原始场景坐标转到统一的 Z 轴朝上约定。如果输入的根轨迹已转换成 Z 轴朝上，则用 <code>z-up</code>。')
code(`SETTINGS = {
    "motion_source": "../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/BEDLAM2/it_4248_M_2001.npz",
    "source_format": "bedlam2-npz",
    "source_options": {"coordinates": "bedlam-scene"},
}
OUTPUT = Path("results/sources/bedlam2")`)
add('<h3>Mixamo</h3>')
p('Use an FBX containing both the skeleton and its animation. Install Blender and the fitting dependencies from <code>scripts/requirements-motion.txt</code>. The adapter calls Blender to extract the animated skeleton and fits the resulting motion to the neutral SMPL-X model.','使用同时包含骨架和动画的 FBX。安装 Blender，并在当前 Python 环境安装 <code>scripts/requirements-motion.txt</code> 中的拟合依赖。适配器调用 Blender 提取逐帧骨架，再用中性 SMPL-X 模型拟合人体动作。')
code(`SETTINGS = {
    "motion_source": "../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/Mixamo/walk_forward.fbx",
    "source_format": "mixamo-fbx",
    "source_options": {
        "blender": "../blender-4.5.12-linux-x64/blender",
        "model": "../MoveAnyX-Asset-Folders/external-models/smplx/SMPLX_NEUTRAL.npz",
    },
}
OUTPUT = Path("results/sources/mixamo")`)
add('<h3>HiPHI</h3>')
p('Use the original sample folder or its <code>motion_actor.bvh</code>. Supply the matching object mesh, neutral SMPL-X model and a configured HOI-Retarget checkout. The adapter fits the human poses from the selected segment to SMPL-X. Select a segment from the sample annotations using <code>start_seconds</code> and <code>seconds</code>. The times below are examples.','指向原始样本目录或其中的 <code>motion_actor.bvh</code>，填入匹配的物体网格、中性 SMPL-X 模型和已配置的 HOI-Retarget 源码目录。适配器将指定片段的人体姿态拟合到 SMPL-X。根据样本标注填写 <code>start_seconds</code> 和 <code>seconds</code>。下方的时间仅作配置示例。')
code(`SETTINGS = {
    "motion_source": "../MoveAnyX-Asset-Folders/motion-sources/resources/HiPHI/motions/Bringing-carry_0162",
    "source_format": "hiphi-bvh",
    "source_options": {
        "mesh": "../MoveAnyX-Asset-Folders/motion-sources/resources/HiPHI/object_meshes/Box_H_1.obj",
        "model": "../MoveAnyX-Asset-Folders/external-models/smplx/SMPLX_NEUTRAL.npz",
        "solver": "../HOI-Retarget",
        "start_seconds": 0.0,
        "seconds": 2.0,
    },
}
OUTPUT = Path("results/sources/hiphi")`)
h('Choose the target skeleton and bind the animation','选择目标骨架并绑定动画')
p('Set canonical_motion to the NPZ just generated, retarget_robot to the target solver identifier and models to the SMPL-X model directory. The default profile uses the supplied Unitree G1 MJCF and joint mapping. For a different target already registered in the solver, clear <code>retarget_profile</code> and set its identifier. To register your own target, provide robot_xml and ik_profile in retarget_profile, for example robots/my_robot.xml and robots/smplx_to_my_robot.json. A profile can also select solver_package, source_profile and root_heading_degrees.','将 canonical_motion 指向上一步输出的 NPZ，retarget_robot 填目标机器人的求解器标识，models 填 SMPL-X 模型目录。默认配置使用自带的 Unitree G1 MJCF 和关节映射。使用求解器中已登记的其他本体时，可以清空 <code>retarget_profile</code> 并填写其标识。若要注册自己的本体，在 retarget_profile 填写 robot_xml 和 ik_profile，例如 robots/my_robot.xml 和 robots/smplx_to_my_robot.json。也可通过配置选择 solver_package、source_profile 和 root_heading_degrees。')
program('retarget_clip')
p('The output NPZ contains the root position and orientation, joint names, joint angles and frame rate. The adjacent JSON records the conversion. The motion data is independent of the simulator. Isaac reads the NPZ as an articulation clip, and UE uses an animation imported for the target skeleton.','输出 NPZ 包含根节点位置与朝向、关节名称、关节角度及帧率，相邻 JSON 记录转换结果。动作数据与模拟器无关。Isaac 把 NPZ 读取为关节动作，UE 使用导入到目标骨架上的动画。')
p('The supplied robot descriptions and joint mappings are under <code>ue/MoveAnyX-SampleAssets/resources/registration/models</code> in the asset folder. Retarget separately for each embodiment. Unreal uses the project skeletal mesh. Isaac needs a USD articulation matching the joint names of the selected motion.','机器人源模型与关节映射位于资源目录的 <code>ue/MoveAnyX-SampleAssets/resources/registration/models</code>。每种本体分别重定向。UE 使用示例工程中的骨骼网格，Isaac 使用关节名称与动作匹配的 USD 本体。')
p('For G1 replay in UE, install the output of <code>retarget_clip.py</code> as the replay animation below. For a different robot, pass its matching <code>--mesh</code>, <code>--robot-xml</code> and calibrated local rotations through <code>--reference</code>.','在 UE 回放 G1 时，用下方命令导入 <code>retarget_clip.py</code> 的输出。如果换机器人，同时配置匹配的 <code>--mesh</code>、<code>--robot-xml</code> 和 <code>--reference</code> 局部旋转标定。')
shell('python -m scripts.prepare_tutorial_assets ue --editor ../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor --clip results/retarget/unitree_g1.npz --animation /Game/MoveAnyX/Replay/G1Replay --animation-only --output results/tutorial_replay_ue')
h('Play the chosen animation','回放目标动作')
p('Use the same program for every dataset and embodiment. Set backend and embodiment, then map the action name clip to the newly generated target animation in the configuration. For UE, specify the target mesh in spear_humanoid and its asset reference in animations. For Isaac, bind it in isaac_humanoid.animation_assets.','各数据集和本体均使用同一程序。填写 backend 与 embodiment，将动作名 clip 绑定到本次生成的目标动画。UE 在 spear_humanoid 配置目标网格，在 animations 绑定资产。Isaac 在 isaac_humanoid.animation_assets 绑定动作。')
program('replay')
p('Open the generated <code>rgb.mp4</code> to check the target humanoid and compare its movement with your original clip.','打开本次生成的 <code>rgb.mp4</code>，确认目标人形正确，并对照你使用的原始动作。')
h('Finger and palm contact refinement','指尖与手掌接触修正')
p('For two-handed carrying poses, extra finger and palm refinement can improve how the hands fit the object. Enable it by passing <code>enabled=True</code> to <code>refine_final_poses</code>.','对于双手搬运姿势，可以使用 extra 指掌优化来获得更好的动作质量。开启方式是在 <code>refine_final_poses</code> 中设置 <code>enabled=True</code>。')
code(`from moveanyx.retarget.extra_hand import refine_final_poses

# Use the calibration and geometry for the exported pose sequence.
poses_to_play, report = refine_final_poses(
    "results/carry/poses.npz",
    "results/carry/refined/poses.npz",
    enabled=True,
    rig=rig,
    skins=hand_skin_binding,
    surface=tracked_surface,
    arm_intersections=check_arm_intersections,
)
print(poses_to_play, report["applied"])`,'Python',undefined,['enabled=True'])
p('Export the final 30 Hz motion with <code>export_final_poses</code> from your calibrated capture. Use its hand poses and per-frame contact flags together with the matching hand skin binding, object surface and arm-intersection callback. This advanced example expects the calibration from your articulated-hand asset. Pass <code>hand_skin_binding</code> as that binding file or the loaded skin models.','从自己的标定采集调用 <code>export_final_poses</code> 导出最终 30 Hz 动作。将导出的手部姿态和逐帧接触标记，与对应的手部蒙皮、物体表面和手臂相交检测一起传入。这个进阶示例需要你所用可动手资产的标定。<code>hand_skin_binding</code> 填对应的绑定文件或已读取的手部蒙皮模型。')
add('<h3>'+t('Complete playback example','完整回放示例')+'</h3>')
p('Refinement runs offline and uses the same inputs for UE and Isaac Sim. The highlighted lines enable it and pass the resulting pose file to the selected backend. Both backends record the humanoid and prop on the same frame clock.','指掌优化离线运行，UE 和 Isaac Sim 共用同一套输入。高亮处开启优化，并将返回的姿态文件交给所选后端。两个后端都在同一时间轴上记录人形和物体。')
program('replay_refined_carry',['enabled=True','enabled=enabled','world.backend, poses_to_play,','spear_pose_frames(world, poses_to_play,'])
p('For Isaac Sim, use an export with body and finger joint tracks (<code>qpos</code>, <code>finger_angles</code>, <code>finger_joint_names</code>) and a USD articulation with matching joint axes and rest poses, for example a G1 with articulated hands. Use <code>joint_aliases</code> if only the names differ. Isaac uses the local prop geometry already provided in <code>tracked_surface</code>. Replace the example USD paths with your own assets.','Isaac Sim 使用含身体与手指关节轨迹的导出文件（<code>qpos</code>、<code>finger_angles</code>、<code>finger_joint_names</code>），并加载关节轴和零位匹配的 USD 本体，例如带可动手指的 G1。如果仅关节名称有差异，用 <code>joint_aliases</code> 映射。Isaac 直接使用 <code>tracked_surface</code> 中的物体局部网格。请将示例中的 USD 路径换成自己的资产。')
code(`from moveanyx import SimulatorConfig
from moveanyx.backend.isaac import IsaacBackendConfig, IsaacHumanoidConfig

simulator_config = SimulatorConfig(
    backend="isaac",
    isaac=IsaacBackendConfig(isaac_root="../isaac-sim-standalone-5.1.0-linux-x86_64"),
)
humanoid_config = IsaacHumanoidConfig(
    robot="g1", usd_path=hand_articulation_usd,
)

video, report = record_refined_carry(
    simulator_config, "../MoveAnyX-Asset-Folders/isaac/MoveAnyX-G1-Assets/WalkScene.usda", humanoid_config, camera_pose,
    rig=rig, skin_binding=hand_skin_binding,
    tracked_surface=tracked_surface,
    check_arm_intersections=check_arm_intersections,
    enabled=True,
)
print(video, report["applied"])`,'Python',undefined,['enabled=True'])
p('For UE, pass the simulator and humanoid settings from your UE setup and set <code>ue_object_mesh</code> to the matching project asset. Both calls record to <code>results/carry/refined/rgb.mp4</code> by default.','UE 使用自己的模拟器和人形配置，并在 <code>ue_object_mesh</code> 中填写对应的工程资产。两种调用默认将录像保存到 <code>results/carry/refined/rgb.mp4</code>。')
code(`video, report = record_refined_carry(
    ue_config, "/Game/MoveAnyXMinimal/MinimalFloor", ue_humanoid, camera_pose,
    ue_object_mesh=matching_prop_asset,
    rig=rig, skin_binding=hand_skin_binding,
    tracked_surface=tracked_surface,
    check_arm_intersections=check_arm_intersections,
    enabled=True,
)
print(video, report["applied"])`,'Python',undefined,['enabled=True'])
p('When <code>report["applied"]</code> is true, the video uses the refined poses. With refinement disabled or no acceptable candidate, the same playback code uses the original poses.','<code>report["applied"]</code> 为真时，录像使用优化后的姿态。关闭优化或没有合格结果时，同一段回放代码使用原始姿态。')
page('sequence','Play a sequence of motions','连续播放一组动作')
p('Reuse the single-clip <a href="#replay">replay example</a>. Prepare a second clip for the same humanoid, using a separate output directory and, for UE, a different animation asset path. Keep the <code>clip</code> binding and add <code>second_clip</code> to <code>SETTINGS["animations"]</code> for UE (AnimSequence) or <code>SETTINGS["isaac_humanoid"]["animation_assets"]</code> for Isaac Sim (joint NPZ).','沿用<a href="#replay">单段回放示例</a>。为同一个人形准备第二段动作，使用不同的输出目录（UE 还要用不同的动画资产路径）。保留 <code>clip</code>，再绑定 <code>second_clip</code>：UE 在 <code>SETTINGS["animations"]</code> 中填 AnimSequence 路径，Isaac Sim 在 <code>SETTINGS["isaac_humanoid"]["animation_assets"]</code> 中填关节 NPZ 路径。')
p('Add <code>Sequence</code> to the <code>moveanyx</code> imports, then replace <code>task = Play(...)</code> inside <code>record()</code> with the snippet below. Keep the camera setup and <code>world.run(task, ...)</code> unchanged. Set <code>OUTPUT</code> to a new directory such as <code>results/replay_sequence</code>, then run your modified replay script.','在 <code>moveanyx</code> 的导入列表中加入 <code>Sequence</code>，再用下方代码替换 <code>record()</code> 中的 <code>task = Play(...)</code>。相机设置和 <code>world.run(task, ...)</code> 不变。将 <code>OUTPUT</code> 改为新目录，例如 <code>results/replay_sequence</code>，再运行修改后的回放脚本。')
code(`# Play each clip to completion on the same humanoid before starting the next.
task = Sequence((
    Play(actor, Reference("clip")),
    Play(actor, Reference("second_clip")),
))`,'Python')
p('Both clips are recorded in one <code>rgb.mp4</code>. To add another motion, bind it under a new name and append another <code>Play</code> to the tuple.','两段动作会录进同一个 <code>rgb.mp4</code>。需要更多动作时，先绑定新的动作名，再在元组末尾加一项 <code>Play</code>。')

page('hoi','HOI Nav and search-based HOI Nav','HOI Nav 与搜索式 HOI Nav')
p('A HOI Nav task combines a humanoid, a prop and a goal for that prop. This tutorial uses a HiPHI carrying motion to move a box between two positions.','HOI Nav 任务由人形、物体和物体目标组成。本教程用一段 HiPHI 搬运动作，把箱子从起点搬到目标位置。')
h('HOI Nav with a specified animation','指定动画文件的 HOI Nav')
p('Set <code>SOURCE_MOTION</code> in <code>convert_carry.py</code> to the HiPHI <code>motion_actor.bvh</code> path relative to <code>resources</code>. Keep the matching metadata and object track with the animation. The example uses cycle 3 of <code>Bringing-carry_0162</code>.','在 <code>convert_carry.py</code> 中把 <code>SOURCE_MOTION</code> 设为相对于 <code>resources</code> 的 HiPHI <code>motion_actor.bvh</code> 路径。动画所在目录应保留配套的元数据和物体轨迹。示例使用 <code>Bringing-carry_0162</code> 的第 3 个搬运周期。')
p('Run <code>python examples/convert_carry.py</code> to retarget that animation. With <code>backend="spear"</code>, the MoveAnyX plugin imports the generated skeletal animations into UE. With <code>backend="isaac"</code>, the script saves the joint and object tracks for Isaac Sim to read.','运行 <code>python examples/convert_carry.py</code> 重定向指定动画。选择 <code>backend="spear"</code> 时，MoveAnyX 插件会把生成的骨骼动画导入 UE。选择 <code>backend="isaac"</code> 时，脚本会保存供 Isaac Sim 读取的关节和物体轨迹。')
program('convert_carry',['SOURCE_MOTION =','CYCLE =','sample=','cycle='])
p('Set the same backend in <code>carry.py</code> and run <code>python examples/carry.py</code>. The script loads the motion referenced by <code>results/Carry_0162/replay_path.txt</code>, runs the carry and writes <code>results/hoi_nav/rgb.mp4</code>. To use another prepared motion, set <code>carry</code> to its replay directory and <code>box</code> to its matching OBJ.','在 <code>carry.py</code> 里选择相同后端，运行 <code>python examples/carry.py</code>。脚本读取 <code>results/Carry_0162/replay_path.txt</code> 指向的动作，执行搬运并输出 <code>results/hoi_nav/rgb.mp4</code>。使用其他已准备好的动作时，将 <code>carry</code> 指向它的回放目录，并让 <code>box</code> 指向配套的 OBJ。')
program('carry')

h('Search-based HOI Nav (Experimental)','搜索式 HOI Nav（实验性）')
p('Motion search and adaptation are still being improved. The example searches the original HiPHI recordings, retargets the selected clip, then runs and records it in UE.','动作搜索和适配仍在改进。下面的示例从 HiPHI 原片检索动作，对选中的片段做重定向，再在 UE 中执行和录制。')
p('The built-in search provider indexes HiPHI. It ranks candidates by interaction kind, prop dimensions, and pickup and placement heights. The tutorials default to UE through SPEAR. Place HiPHI in the resource directory and configure the solver and model before running them.','内置搜索提供器为 HiPHI 建立索引，并按交互类型、物体尺寸和拾放高度筛选候选。教程默认通过 SPEAR 在 UE 中运行。运行前将 HiPHI 放入资源目录，并配置求解器和模型。')
p('To use another collection, register a provider with <code>world.resources.collection</code>. The provider must supply the interaction phases and synchronized humanoid and object tracks required for execution. The general motion adapters prepare body motions for retargeting. Search over another dataset also needs a provider that understands that dataset’s interaction and object data.','接入其他动作集合时，通过 <code>world.resources.collection</code> 注册提供器。提供器需要为执行阶段提供交互阶段、同步的人形轨迹与物体轨迹。通用动作 adapter 负责准备重定向所需的身体动作；要检索另一个数据集，还需要能读取该数据集交互与物体数据的提供器。')
add('<h3>'+t('Carry a different prop between two heights','搬运不同物体并改变拾放高度')+'</h3>')
p('Set <code>object_mesh</code> to the target OBJ and choose <code>object_category</code> for the source recordings to search. The OBJ determines the task prop dimensions. <code>max_object_scale_ratio</code> limits which source sizes qualify for retrieval. The task keeps the target mesh dimensions during playback.','用 <code>object_mesh</code> 指定目标 OBJ，再用 <code>object_category</code> 选择要检索的源录制类别。目标 OBJ 决定任务物体的实际尺寸。<code>max_object_scale_ratio</code> 用来筛选源动作的物体尺寸，回放保留目标网格的尺寸。')
p('The XYZ endpoints are object centres in world centimetres. Set pickup and placement Z independently. For an upright prop on a support, set its centre to the support top plus half the prop height. <code>max_height_adaptation_cm</code> is the allowed source-to-task mismatch at each endpoint.','起终点的 XYZ 是物体中心的世界坐标，单位为厘米。拾取与放置的 Z 值可分别设置。物体直立放在台面上时，中心高度等于台面高度加上物体高度的一半。<code>max_height_adaptation_cm</code> 是每个端点的源动作高度与任务高度允许的差值。')
p('This UE example sets the bottom of <code>Ball_A_2</code> at 20 cm for pickup and 30 cm for placement. The route uses kinematic endpoints over an empty floor. The script adds the mesh radius to get the two centre heights.','这个 UE 示例将 <code>Ball_A_2</code> 的球底高度设为拾取 20 cm、放置 30 cm。场景只布置地面，两个高度由运动学任务指定。脚本加上网格半径得到两端的球心高度。')
p('The query searches original box carries for a similar size and pickup and placement heights. <code>travel_direction="forward"</code> requires more forward than lateral motion during transport. <code>stationary_pickup=True</code> checks that the recorded hands make contact before the prop starts moving. The selected clip goes through retargeting and UE animation import before recording.','示例从原始搬箱动作中按尺寸和拾放高度检索素材。<code>travel_direction="forward"</code> 要求搬运时向前的速度大于侧向速度。<code>stationary_pickup=True</code> 检查原片里手先接触、物体随后才移动。选出的原片经过重定向和 UE 动画导入后再录像。')
p('For stationary pickups, search reranks the shortlist by estimated wrist reach at the requested heights. UE measures the imported soles before applying foot grounding on the flat, straight route. The readback then checks footholds and contact with the actual target mesh.','静止拾取会按任务高度下估算的手腕可达性重排候选。对于平地直线路线，UE 先测导入动作的鞋底高度，再执行落脚修正。回读检查足底支撑以及手对实际目标网格的接触。')
program('search_platforms',['object_start_cm=','object_end_cm=','stationary_pickup=True','action_preparer=','world.run_searched_hiphi_hoi_nav'])
p('After setting up UE, set <code>EDITOR</code>, <code>PROJECT</code>, <code>ASSETS</code> and <code>SOLVER</code>, then run <code>python examples/search_platforms.py</code>. This example shows the SMPL-X performer; the current HiPHI conversion also generates a paired retargeted G1 track, so the UE importer binds both skeletons. It does not use the tutorial walking gait. The report and video go into <code>OUTPUT</code>; choose a new directory for another run.','完成 UE 后端安装后，设置 <code>EDITOR</code>、<code>PROJECT</code>、<code>ASSETS</code> 和 <code>SOLVER</code>，再运行 <code>python examples/search_platforms.py</code>。示例展示的是 SMPL-X 人形；当前 HiPHI 转换也会生成配对的 G1 重定向轨迹，因此 UE 导入时要绑定两套骨架，但不需要教程的单独行走步态。报告与录像写到 <code>OUTPUT</code>；重跑时设置新目录。')
add('<h3>'+t('Review the finger and palm contact refinement','检查指尖与手掌接触修正')+'</h3>')
p('The UE recording example uses the standard HOI Nav motion. The optional Search hand pass currently uses calibrated SMPL-X vertex readback in Isaac Sim. For that path, enable <code>extra_hand=True</code> on the search request or on <code>HiPHICollection</code> for a SMPL-X episode. The pass uses the task prop mesh and final route frame times.','UE 录像示例使用 HOI Nav 的常规动作。Search 的可选 extra 修正目前基于 Isaac Sim 中带标定的 SMPL-X 网格回读。使用这条路径时，在搜索请求或 SMPL-X episode 的 <code>HiPHICollection</code> 中设置 <code>extra_hand=True</code>。修正使用任务物体的实际网格和最终路线的逐帧时间。')
p('Inspect <code>result.json</code> after the run. <code>object_endpoint_geometry</code> reports the actual pickup and placement centres. <code>extra_hand.applied</code> tells you whether refinement met the grasp checks. For review, use the mesh sequence at <code>extra_hand.display_mesh</code>. The retained pose sequence falls back to the solved route if refinement finds no qualifying grip.','运行后查看 <code>result.json</code>。<code>object_endpoint_geometry</code> 记录实际拾放中心。<code>extra_hand.applied</code> 表示候选姿态是否通过抓握检查。审片时使用 <code>extra_hand.display_mesh</code> 指向的逐帧网格。没有合格抓握时，审片保留已经完成的路线和原姿态。')
p('In a separate low-platform test, both carries reached their requested endpoints. Extra refinement reduced the held-phase hand–object gap at the 95th percentile from 53.2 to 2.6 mm on pickup-to-higher placement, and from 292.7 to 47.6 mm on the reverse route. The reverse carry still had a visible gap. A 50 cm penguin reached its placement heights, but none of its refinements met the two-handed contact and support checks.','在单独的低台测试中，球的两条路线都到达了目标。持物阶段手物间隙 P95 上台由 53.2 mm 降到 2.6 mm，下台由 292.7 mm 降到 47.6 mm，下台仍有明显间隙。高 50 cm 的企鹅也到达了放置高度，但修正候选都未通过双手接触和抓握支撑检查。')
