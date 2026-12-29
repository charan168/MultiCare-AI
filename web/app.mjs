import {classify} from './forest.mjs'
const $ = selector => document.querySelector(selector)
const local = document.documentElement.dataset.mode === 'local'
const pct = x => (100*x).toFixed(1)+'%'
let model, slug, generation = 0
$('#mode').textContent = (local ? 'Runs in this browser. Inputs stay on this device.' :
  'Flask API · Inputs are sent to this server.')+' Use fictional values only. This is an educational demo.'
function result(title, detail='', score=null) {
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
    for (const [label,value] of [['Accuracy',pct((tn+tp)/n)],['Recall',pct(tp/(tp+fn))],['Records',n]]) {
      const stat = document.createElement('div')
      stat.textContent = label
      stat.appendChild(document.createElement('b')).textContent = value
      $('#metrics').append(stat)
    }
    $('#errors').textContent = fp+' false positives and '+fn+' false negatives on one 20% test split. Recall measures the share of class 1 records identified.'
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
    $('#result').scrollIntoView({block:'nearest'})
  } catch { if (token===generation) result('Request failed','Check the inputs and retry.') }
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>load(b))
load($('nav button'))
