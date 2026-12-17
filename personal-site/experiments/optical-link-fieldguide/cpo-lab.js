'use strict';
const el = id => document.getElementById(id);
let modelPoints = null;
let measurements = [];
const numberToken = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

function readScan(text, kind) {
  const lines = text.replace(/^\uFEFF/, '').trim().split(/\r?\n/);
  const model = kind === 'model';
  const header = model ? 'x_um,loss_db' : 'x_um,signal_dbm,ref_dbm';
  const fieldsInFile = lines.shift().split(',').map(s => s.trim());
  const required = header.split(',');
  if (!required.every(k => fieldsInFile.filter(s=>s===k).length===1) || (!model && fieldsInFile.length!==3)) throw Error('请核对表头：'+header);
  const columns = required.map(k=>fieldsInFile.indexOf(k));
  if (lines.length > 10000) throw Error('每个文件最多 10000 行，请按独立扫描导入。');
  const groups = new Map();
  for (const [index, line] of lines.entries()) {
    if (!line.trim()) continue;
    const raw = line.split(',');
    const fields = columns.map(j=>(raw[j]??'').trim());
    if (raw.length !== fieldsInFile.length || fields.some(s => !numberToken.test(s))) throw Error('第 '+(index+2)+' 行含空值或非数值。');
    const [x, y, ref] = fields.map(Number);
    if (Math.abs(x)>10000 || Math.abs(y)>300 || (!model && Math.abs(ref)>300)) throw Error('第 '+(index+2)+' 行超出输入范围，请检查 µm、dB 和 dBm 单位。');
    if (model && groups.has(x)) throw Error('预测 CSV 中同一位移只能出现一次。');
    const samples = groups.get(x) || [];
    samples.push(model ? y : 10**((y-ref)/10));
    groups.set(x,samples);
  }
  if (!groups.has(0) || groups.size<2) throw Error('至少需要零点和一个非零位移。');
  if (model && Math.abs(groups.get(0)[0]) > 1e-6) throw Error('预测曲线在零点的相对损耗应为 0 dB。');
  const mean = a => a.reduce((sum,v) => sum+v,0)/a.length;
  const baseline = mean(groups.get(0));
  const points = Array.from(groups, ([x,a]) => ({x,y:model ? a[0] : -10*Math.log10(mean(a)/baseline)})).sort((a,b) => a.x-b.x);
  if (model && (points[0].x >= 0 || points[points.length-1].x <= 0)) throw Error('预测曲线应覆盖零点两侧。');
  return points;
}

function interpolated(points,x) {
  if (x<points[0].x || x>points[points.length-1].x) return null;
  let left=0,right=points.length-1;
  while (left<right) {
    const mid = Math.floor((left+right)/2);
    if (points[mid].x<x) left=mid+1;
    else right=mid;
  }
  const b=points[left];
  if (b.x===x) return b.y;
  const a=points[left-1];
  return a.y+(b.y-a.y)*(x-a.x)/(b.x-a.x);
}

function crossing(points,side) {
  const out=points.filter(p => p.x*side>=0).sort((a,b) => Math.abs(a.x)-Math.abs(b.x));
  for (let i=1;i<out.length;i++){
    const a=out[i-1],b=out[i];
    if (a.y<1 && b.y>=1) return a.x+(1-a.y)*(b.x-a.x)/(b.y-a.y);
  }
  return null;
}

function draw(){
  const w1=Number(el('w1').value),w2=Number(el('w2').value);
  el('v1').textContent=w1.toFixed(1)+' µm';el('v2').textContent=w2.toFixed(1)+' µm';
  el('w1').disabled=el('w2').disabled=!!modelPoints;
  const alpha=20/Math.LN10/(w1*w1+w2*w2);
  const modelValue=x=>modelPoints?interpolated(modelPoints,x):alpha*x*x;
  const bound=modelPoints?Math.max(Math.abs(modelPoints[0].x),modelPoints[modelPoints.length-1].x):2.1/Math.sqrt(alpha);
  const range=Math.max(bound,...measurements.map(p=>Math.abs(p.x)));
  const curve=modelPoints||Array.from({length:151},(_,i)=>{
    const x=-range+2*range*i/150;return {x,y:modelValue(x)};
  });
  const samples=curve.concat(measurements);
  const ymin=Math.min(-.15,...samples.map(p=>p.y))-.05;
  const ymax=1.12*Math.max(1.5,...samples.map(p=>p.y));
  const xx=x=>66+(x+range)*300/range, yy=y=>245-218*(y-ymin)/(ymax-ymin);
  const fmt=n=>n===null?'未覆盖':Number(n.toFixed(2))+' µm';
  const tick=n=>Math.abs(n)>=1e4?n.toExponential(1):String(Number(n.toFixed(2)));
  let svg='<title>预测曲线与相对损耗实测点</title>';
  for(let i=0;i<5;i++){
    const x=-range+i*range/2,px=xx(x),y=ymin+(ymax-ymin)*i/4,py=yy(y);
    svg+='<path d="M'+px+' 27V245 M66 '+py+'H666" stroke="#dbe5df"/><text x="'+px+'" y="265" text-anchor="middle">'+tick(x)+'</text><text x="60" y="'+(py+5)+'" text-anchor="end">'+tick(y)+'</text>';
  }
  const d=curve.map((p,i)=>(i?'L':'M')+xx(p.x).toFixed(2)+' '+yy(p.y).toFixed(2)).join(' ');
  svg+='<path d="'+d+'" fill="none" stroke="#006c58" stroke-width="3"/><path d="M66 '+yy(1)+'H666" stroke="#986527" stroke-dasharray="5 5"/><text x="663" y="'+(yy(1)-5)+'" text-anchor="end">1 dB</text>';
  for(const p of measurements) svg+='<circle cx="'+xx(p.x)+'" cy="'+yy(p.y)+'" r="4" fill="#b35022"><title>'+p.x+' µm，'+p.y.toFixed(3)+' dB</title></circle>';
  svg+='<text x="10" y="17">ΔL (dB)</text><text x="366" y="293" text-anchor="middle">横向位移 x (µm)</text>';
  el('plot').innerHTML=svg;
  const left=modelPoints?crossing(modelPoints,-1):-1/Math.sqrt(alpha);
  const right=modelPoints?crossing(modelPoints,1):1/Math.sqrt(alpha);
  el('modelInfo').textContent='绿色曲线 · '+(modelPoints?'求解器导入':'解析高斯基线')+'。预测 1 dB 交点：左 '+fmt(left)+'，右 '+fmt(right)+'。橙色圆点仅来自导入的测量。';
  if (!measurements.length){el('result').textContent='当前尚未导入实测。';return;}
  const errs=measurements.filter(p=>p.x!==0 && modelValue(p.x)!==null).map(p=>(p.y-modelValue(p.x))**2);
  const rms=errs.length?Math.sqrt(errs.reduce((a,b)=>a+b,0)/errs.length).toFixed(3)+' dB':'无重叠非零点';
  const ml=crossing(measurements,-1),mr=crossing(measurements,1);
  const delta=(p,m)=>p===null||m===null?'无法计算':fmt(m-p);
  el('result').textContent='实测 1 dB 交点：左 '+fmt(ml)+'，右 '+fmt(mr)+'。实测减预测：左 '+delta(left,ml)+'，右 '+delta(right,mr)+'。重叠范围的 RMSE = '+rms+'（'+errs.length+' 个非零位移）。';
}

const inputRevisions={model:0,measure:0};
async function importFile(kind){
  const revision=++inputRevisions[kind];
  const f=el(kind).files[0];if(!f)return;
  try{
    if(f.size>1700000)throw Error('文件过大，请按单次扫描拆分。');
    const data=readScan(await f.text(),kind);
    if(revision!==inputRevisions[kind])return;
    if(kind==='model')modelPoints=data;else measurements=data;
    draw();el('message').textContent='已载入 '+f.name+'，共 '+data.length+' 个不同位移。';
  }catch(e){if(revision===inputRevisions[kind])el('message').textContent='导入失败，保留上一次成功载入的数据。'+e.message;}
}
function clear(kind){
  inputRevisions[kind]++;
  if(kind==='model')modelPoints=null;else measurements=[];
  el(kind).value='';el('message').textContent='';draw();
}
el('model').onchange=()=>importFile('model');el('measure').onchange=()=>importFile('measure');
el('resetModel').onclick=()=>clear('model');el('clearMeasure').onclick=()=>clear('measure');
el('builtIn').onclick=()=>{
  inputRevisions.model++;
  el('model').value='';
  modelPoints=readScan(el('solverData').textContent,'model');
  el('message').textContent='已载入本课 1310 nm 双光纤数值预测，共 '+modelPoints.length+' 个位移点。';
  draw();
};
el('w1').oninput=el('w2').oninput=draw;
el('template').onclick=()=>{
  const url=URL.createObjectURL(new Blob(['x_um,signal_dbm,ref_dbm\r\n'],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download='alignment_scan.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
draw();
