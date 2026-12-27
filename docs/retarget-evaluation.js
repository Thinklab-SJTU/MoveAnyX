// The same 54 values are available in retarget-main.csv and in offline previews.
{
  group = t('Evaluation', '实验评测')
  page('retarget-evaluation', 'Retargeting evaluation', '重定向评测与复现')
  const labels = {
    g1:'G1', unitree_h2_plus:'H2 Plus', agibot_a3_ultra_t3d0:'A3 Ultra',
    original:t('Original','原始'), scale:t('Scale','尺寸'), shift:t('Shift','位移'),
    F10:'F1 ↑', Ref:t('Ref · mm ↓','参考距离 · mm ↓'), Depth:t('Depth · mm ↓','穿深 · mm ↓')
  }
  const rows = retargetScores.trim().split('\n').slice(1).map(line=>{
    const [,rig,method,setting,metric,n,value] = line.split(',')
    return {rig,method,setting,metric,n:+n,value:+value}
  })
  function renderMainResults() {
    const rigs = [...new Set(rows.map(r=>r.rig))]
    const metrics = ['F10','Ref','Depth']
    let html = '<div class="eval-table" role="region" tabindex="0" aria-label="'+t('Main results','主实验')+'"><table><thead><tr>'
    html += '<th scope="col">'+t('Setting','条件')+'</th><th scope="col">'+t('Robot','本体')+'</th>'
    html += metrics.map(m=>'<th scope="col" class="score">'+labels[m]+'</th>').join('')+'</tr></thead>'
    for (const setting of new Set(rows.map(r=>r.setting))) {
      html += '<tbody>'
      rigs.forEach((rig,i)=>{
        html += i===0?'<tr class="start"><th scope="rowgroup" rowspan="'+rigs.length+'">'+labels[setting]+'</th>':'<tr>'
        html += '<th scope="row">'+labels[rig]+'</th>'
        for (const metric of metrics) {
          const pair = rows.filter(r=>r.setting===setting && r.rig===rig && r.metric===metric)
          const baseline = pair.find(r=>r.method==='baseline')
          const current = pair.find(r=>r.method==='current')
          const digits = metric==='F10'?3:2
          const before = baseline.value.toFixed(digits)
          const after = current.value.toFixed(digits)
          const better = metric==='F10'?current.value>baseline.value:current.value<baseline.value
          const tone = before===after?'':better?'up':'down'
          html += '<td class="score" title="n = '+current.n+'"><span class="before">'+before+
            '<span class="arrow">→</span></span><span class="new '+tone+'">'+after+'</span></td>'
        }
        html += '</tr>'
      })
      html += '</tbody>'
    }
    add(html+'</table></div>')
  }

  h('Main results','主实验')
  p('Each cell compares <b>HOI-Retarget → default MoveAnyX refinement</b> on the same tasks. The run covers 80 HiPHI clips and three robots. Contact thresholds are <b>15 mm for the source and 10 mm for the robot</b>. Hover over a cell for the paired task count.',
    '每格按<b>HOI-Retarget → MoveAnyX 默认修正</b>排列，两种方法使用相同的任务。本轮重测覆盖 80 段 HiPHI 动作和三种本体，接触判定统一为<b>源手 ≤15 mm、机器人手 ≤10 mm</b>。悬停在分数上可查看有效配对任务数。')
  renderMainResults()
  h('Run from raw motion files','从原始动作重新评测')
  p('Use the MoveAnyX source checkout on Linux or WSL for a fresh run. Prepare licensed HiPHI and SMPL-X files, HOI-Retarget and robot calibrations as described in <code>scripts/retarget_evaluation/README.md</code>. Adjust the paths below and use a new output directory.',
    '在 Linux 或 WSL 中从原片重跑需要 MoveAnyX 源码仓库。按 <code>scripts/retarget_evaluation/README.md</code> 准备授权的 HiPHI、SMPL-X 文件、HOI-Retarget 和本体标定数据。在仓库根目录按实际路径运行，使用新的输出目录。')
  shell(`python -m pip install -e .
python -m pip install -r scripts/requirements-contact.txt
python -m scripts.retarget_evaluation.prepare_sources --hiphi ../HiPHI --model ../SMPLX_NEUTRAL.npz --solver ../HOI-Retarget --output results/run01/sources
python -m scripts.retarget_evaluation.generate --sources results/run01/sources --output results/run01/poses --model ../SMPLX_NEUTRAL.npz --solver ../HOI-Retarget --bindings ../MoveAnyX-Asset-Folders/retarget
python -m scripts.retarget_evaluation.evaluate --sources results/run01/sources --poses results/run01/poses --model ../SMPLX_NEUTRAL.npz --bindings ../MoveAnyX-Asset-Folders/retarget --output results/run01/metrics --main-only`)
  p('The adapter fits the 80 clips from raw files. For each of 1,146 tasks the default backend produces both the baseline and the refined motion. The evaluator checks the timeline and object transforms, then writes <code>scores.csv</code> and <code>lineage.json</code> under <code>results/run01/metrics</code>.',
    '适配器从原片拟合 80 段动作。对 1,146 个任务中的每一个，默认重定向流程一次生成基线与修正后的姿态。评测程序核对时间轴和物体变换，并将 <code>scores.csv</code> 与 <code>lineage.json</code> 写入 <code>results/run01/metrics</code>。')

  h('How to read the metrics','指标说明')
  p('<b>Contact F1.</b> Measure each hand’s nearest distance to the object surface in each frame. The source threshold was calibrated on these 80 clips against reviewed labels and is fixed across clips. Pool both hands per task and compute 2TP / (2TP + FP + FN).',
    '<b>接触 F1。</b>逐帧测量左右手各自到物面的最近距离。源手阈值在这 80 段动作上对照人工复核标注选定，所有片段统一使用。每个任务合并双手，计算 2TP / (2TP + FP + FN)。')
  p('<b>Reference distance.</b> For each hand, use the source contact frame nearest transport onset, or nearest the clip midpoint if that phase is missing. Project the closest finger joint onto the object. Track that point and take the 95th percentile of its distance to the robot hand surface over source contact frames.',
    '<b>参考距离。</b>每只手取最靠近运输开始的源接触帧，缺少运输阶段时以片段中帧为时间基准。将最近的指关节投影到物面，固定参考点。只统计源手接触帧，取参考点到对应机器人手部表面距离的第 95 百分位数。')
  p('<b>Depth.</b> For closed convex objects, take the maximum intrusion of hand vertices per hand and frame, then the 95th percentile over both hands and all frames.',
    '<b>穿深。</b>仅统计闭合凸物体。逐帧取每只手所有顶点中的最大穿入深度，再对双手的全部帧取第 95 百分位数。')
  p('<b>Weighting.</b> Average clips within a recording, then weight recordings equally. Scale averages 1.25× and 0.80× equally. Shift weights planar, upward and downward displacements equally.',
    '<b>汇总。</b>同一原片内先对各段取平均，再对原片等权。尺寸条件对 1.25× 和 0.80× 等权，位移条件对平移、抬高和降低等权。')
}
