(() => {
  'use strict'
  const metrics = [...document.querySelectorAll('table[aria-label="Wrist annotation error in pixels"] tbody tr')]
  const rows = metrics.map(row => {
    const group = document.createElement('div')
    group.className = 'wrist-chart-row'
    const title = document.createElement('span')
    title.textContent = row.cells[0].textContent
    const bars = document.createElement('div')
    for (let i = 0; i < 2; i++) {
      const value = Number(row.cells[1 + i].textContent)
      const bar = document.createElement('div')
      bar.className = 'error-bar ' + (i ? 'ours-bar' : 'real-bar')
      bar.setAttribute('aria-label', `${i ? 'MoveAnyX' : 'Real'} ${value.toFixed(2)} px`)
      const fill = document.createElement('i')
      fill.style.width = `${value / 60 * 100}%`
      const label = document.createElement('span')
      label.textContent = value.toFixed(2)
      bar.append(fill, label)
      bars.append(bar)
    }
    group.append(title, bars)
    return group
  })
  document.getElementById('wristChart').replaceChildren(...rows)

})()
