const $ = selector => document.querySelector(selector)
const $$ = selector => [...document.querySelectorAll(selector)]
const params = new URLSearchParams(location.search)
const viewer = $('#viewer')
const media = $('#media')

function showStill(title, source) {
  const image = new Image()
  image.src = source.src
  image.alt = source.alt
  image.onclick = () => image.classList.toggle('full')
  $('#headline').textContent = title
  media.replaceChildren(image)
  if (!viewer.open) viewer.showModal()
  viewer.scrollTop = 0
}

$('#close').onclick = () => viewer.close()
viewer.onclose = () => media.replaceChildren()
viewer.onclick = event => {
  if (event.target === viewer) viewer.close()
}
$('#zoom').onclick = () => showStill('Paper Teaser', $('#zoom img'))

const demo = $('#demoStill')
const chapters = $$('#chapters button')
for (const button of chapters) {
  button.onclick = () => {
    demo.src = button.dataset.image
    demo.alt = button.dataset.alt
    for (const chapter of chapters) {
      chapter.classList.toggle('active', chapter === button)
      chapter.setAttribute('aria-pressed', chapter === button)
    }
  }
}
$('#demoZoom').onclick = () => showStill($('#chapters .active').textContent, demo)
for (const button of $$('.sensor-zoom')) {
  button.onclick = () => showStill(button.closest('figure').querySelector('figcaption').textContent, button.querySelector('img'))
}

const studio = $('#studio')
const displayScripts = [
  'assets/three.js', 'assets/featured-retarget.js', 'featured.js',
  'featured-motion-data.js', 'assets/locomotion-display.js',
  'assets/locomotion-bindings.js', 'stage.js?v=3d-only'
]
async function loadDisplay() {
  try {
    await Promise.all(displayScripts.map(source => new Promise((resolve, reject) => {
      const script = document.createElement('script')
      script.src = source
      script.async = false
      script.onload = resolve
      script.onerror = () => reject(new Error(source))
      document.head.append(script)
    })))
    $('#studio .desk').inert = false
  } catch (error) {
    $('.phase').textContent = '3D display could not load'
    console.error(error)
  }
}
if (params.has('clip') || location.hash === '#studio' || !('IntersectionObserver' in window)) {
  loadDisplay()
} else {
  const observer = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) {
      observer.disconnect()
      loadDisplay()
    }
  }, {rootMargin: '160px'})
  observer.observe(studio)
}
if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView()
