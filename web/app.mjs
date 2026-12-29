import {classify} from './forest.mjs'
const $ = selector => document.querySelector(selector)
const local = document.documentElement.dataset.mode === 'local'
const pct = x => (100*x).toFixed(1)+'%'
let model, slug, generation = 0
$('#mode').textContent = (local ? 'Runs in this browser. Inputs stay on this device.' :
  'Flask API · Inputs are sent to this server.')+' Use fictional values only. This is an educational demo.'
function result(title, detail='', score=null) {
  $('#distribution').hidden = true
  $('#output').textContent = title
  $('#detail').textContent = detail
  $('#bar i').style.width = pct(score ?? 0)
  $('#score').textContent = score === null ? '' : pct(score)+' class 1 score · not personal risk'
}
function clear() {
  generation++
  result('Ready to run', 'Use the original inputs or edit any value.')
}
function reset() {
  clear()
  const row = model.samples[$('#sample').selectedIndex]
  $('#fields').replaceChildren()
  for (const [key, field] of Object.entries(model.fields)) {
    const label = document.createElement('label')
    label.textContent = field.label
    const input = document.createElement(field.options ? 'select' : 'input')
    if (field.options) {
      for (const value of field.options) input.add(new Option(value,value))
    } else {
      Object.assign(input,{type:'number',min:field.min,max:field.max,step:field.integer?1:'any'})
      input.title = field.min+' – '+field.max+' (dataset range)'
    }
    Object.assign(input,{name:key,required:true,value:row[key]})
    label.append(input)
    $('#fields').append(label)
  }
}
async function get(url, options) {
  const response = await fetch(url,options)
  if (!response.ok) throw Error('Request failed')
  return response.json()
}
async function load(button) {
  const token = ++generation
  slug = button.value
  model = null
  document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',b===button))
  $('#run').disabled = true
  for (const id of ['#fields','#sample','#metrics','#errors']) $(id).replaceChildren()
  result('Loading…')
  try {
    const data = await get(local ? slug+'.json' : 'api/v1/'+slug)
    if (token !== generation) return
    model = data
    model.samples.forEach((_,i)=>$('#sample').add(new Option('Sample '+String(i+1).padStart(2,'0'),i)))
    const [[tn,fp],[fn,tp]] = model.matrix
    const n = tn+fp+fn+tp
    for (const [label,value] of [['Accuracy',pct((tn+tp)/n)],['Recall',pct(tp/(tp+fn))],['Precision',pct(tp/(tp+fp))]]) {
      const stat = document.createElement('div')
      stat.textContent = label
      stat.appendChild(document.createElement('b')).textContent = value
      $('#metrics').append(stat)
    }
    $('#errors').textContent = n+' test records · '+fp+' false positives and '+fn+' false negatives on one 20% test split. Recall measures the share of class 1 records identified.'
    reset()
    $('#run').disabled = false
  } catch { result('Unable to load','Select the dataset again to retry.') }
}
$('form').onreset = e => { e.preventDefault(); if (model) reset() }
$('#sample').onchange = reset
$('#fields').oninput = clear
$('form').onsubmit = async e => {
  e.preventDefault()
  if (!model) return
  const token = ++generation
  const i = $('#sample').selectedIndex
  const row = model.samples[i]
  const values = {}
  for (const input of document.querySelectorAll('#fields [name]'))
    values[input.name] = typeof row[input.name] === 'number' ? Number(input.value) : input.value
  try {
    const out = local ? classify(model,values) : await get('api/v1/'+slug+'/predict',{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(values)})
    if (token !== generation) return
    const edited = Object.keys(row).some(k=>row[k]!==values[k])
    result('Class '+out.prediction,edited ? 'Edited scenario · original label was '+model.actual[i] :
      'Recorded class '+model.actual[i]+' · '+(out.prediction===model.actual[i]?'Match':'Mismatch'),out.score)
    $('#bins').replaceChildren()
    for (const [i,count] of out.bins.entries()) {
      const bar = document.createElement('div')
      bar.dataset.count = count
      bar.title = i*10+'–'+(i+1)*10+'% · '+count+' trees'
      bar.style.height = (count / Math.max(...out.bins) * 60 + 1)+'px'
      $('#bins').append(bar)
    }
    $('#distribution').hidden = false
    $('#result').scrollIntoView({block:'nearest'})
  } catch { if (token===generation) result('Request failed','Check the inputs and retry.') }
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>load(b))
load($('nav button'))

let survey
function compare() {
  const data = survey[$('#target').value]
  const mode = $('#cut').value
  $('#baseline').textContent = '2023 training cohort → '+data.test.toLocaleString('en-US')+
    ' test responses in 2024 · Always predicting negative scores '+pct(data.always_negative)+' accuracy.'
  $('#cards').replaceChildren()
  for (const [name,source] of [['Random Forest', data.forest],['Gradient boosting', data]]) {
    const m = source[mode]
    const [[tn,fp],[fn,tp]] = m.matrix
    const card = document.createElement('section')
    function add(tag, text) {
      const el = document.createElement(tag)
      el.textContent = text
      card.append(el)
      return el
    }
    add('small','THRESHOLD '+m.threshold.toFixed(3))
    add('h2',name)
    for (const [label,value] of [['Accuracy',m.accuracy],['Precision',m.precision],
        ['Recall',m.recall],['Specificity',m.specificity],['Balanced accuracy',m.balanced_accuracy]]) {
      const line = add('div',label)
      line.className = 'line'
      const number = document.createElement('strong')
      number.textContent = pct(value)
      line.append(number)
      const bar = add('progress','')
      bar.value = value
      bar.setAttribute('aria-label',label)
    }
    const table = add('table','')
    for (const [i,row] of [['Actual','Predicted 0','Predicted 1'],['Class 0',tn,fp],['Class 1',fn,tp]].entries()) {
      const tr = table.insertRow()
      row.forEach((v,j)=>{
        const cell = document.createElement(i && j ? 'td' : 'th')
        cell.textContent = v.toLocaleString('en-US')
        tr.append(cell)
      })
    }
    add('p','Found '+tp.toLocaleString('en-US')+' of '+(tp+fn).toLocaleString('en-US')+' positive responses.')
    $('#cards').append(card)
  }
}
async function switchView() {
  const comparing = location.hash === '#compare'
  $('#lab').hidden = comparing
  $('#comparison').hidden = !comparing
  $('#labTab').setAttribute('aria-pressed', !comparing)
  $('#compareTab').setAttribute('aria-pressed', comparing)
  if (!comparing) return
  try {
    survey ??= await get('web/survey.json')
    compare()
  } catch { $('#cards').textContent = 'Unable to load results. Refresh to retry.' }
}
$('#target').onchange = $('#cut').onchange = () => { if (survey) compare() }
$('#labTab').onclick = () => { location.hash = 'predict' }
$('#compareTab').onclick = () => { location.hash = 'compare' }
window.addEventListener('hashchange',switchView)
switchView()
