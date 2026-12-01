import {wellPsi,wellDensity,wellProbability,electronEnergy,coherentDensity,coherentProbability,finiteWell,barrierTransmission,oscillatorPsi,oscillatorDensity} from './physics.js';
import {conceptCards,derivations,exercises,sources} from './lessons.js';

const $=id=>document.getElementById(id);
const escapeHTML=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const PURPLE='#77628c',ROSE='#ab6e85',SLATE='#647c91';
const TAU=Math.PI*2;
const initial={well:{n:1,Lnm:1,a:.25,b:.75},coherent:{phase:0,global:0,a:0,b:.5},finite:{z0:3},barrier:{r:.5,d:2},oscillator:{n:0}};
const values=structuredClone(initial);
const limits={n:[0,5],Lnm:[.5,3],a:[0,1],b:[0,1],phase:[0,360],global:[0,360],z0:[.4,5],r:[.1,.95],d:[.1,5]};
const params=new URLSearchParams(location.search);
let model=Object.hasOwn(initial,params.get('model'))?params.get('model'):'well';
for(const key of Object.keys(values[model])){
  const raw=params.get(key);if(raw===null)continue;
  const n=Number(raw),[lo,hi]=limits[key];
  if(Number.isFinite(n))values[model][key]=Math.max(lo,Math.min(hi,n));
}
if('n' in values[model])values[model].n=Math.round(Math.max(model==='well'?1:0,Math.min(model==='oscillator'?4:5,values[model].n)));
let playing=false,animationId=0,lastTime=0,toastTimer;
let derivationIndex=0,visibleSteps=1,questionIndex=0;
const storageKey='wavefunction-lab-completed-v1';
let completed=new Set();
try{const stored=JSON.parse(localStorage.getItem(storageKey)||'[]');if(Array.isArray(stored))completed=new Set(stored.filter(id=>exercises.some(q=>q.id===id)));}catch{}
const percent=v=>(v*100).toFixed(2)+'%';
const format=(v,d=2)=>Number(v).toFixed(d).replace(/\.0+$/,'').replace(/(\.\d*?)0+$/,'$1');
const mml=(body,label='公式')=>`<math xmlns="http://www.w3.org/1998/Math/MathML" display="block" aria-label="${escapeHTML(label)}">${body}</math>`;
const math={
  well:mml('<msub><mi>ψ</mi><mi>n</mi></msub><mo>=</mo><msqrt><mfrac><mn>2</mn><mi>L</mi></mfrac></msqrt><mi mathvariant="normal">sin</mi><mrow><mo>(</mo><mfrac><mrow><mi>n</mi><mi>π</mi><mi>x</mi></mrow><mi>L</mi></mfrac><mo>)</mo></mrow>','势阱波函数等于根号二除以 L，乘 sin(n pi x/L)'),
  coherent:mml('<mi>Ψ</mi><mo>=</mo><mfrac><mn>1</mn><msqrt><mn>2</mn></msqrt></mfrac><msup><mi>e</mi><mrow><mi>i</mi><mi>θ</mi></mrow></msup><mrow><mo>(</mo><msub><mi>ψ</mi><mn>1</mn></msub><mo>+</mo><msup><mi>e</mi><mrow><mo>−</mo><mi>i</mi><mi>Δ</mi></mrow></msup><msub><mi>ψ</mi><mn>2</mn></msub><mo>)</mo></mrow>','等权叠加两个定态，相对相位为负 Delta，整体相位 theta'),
  finite:mml('<mi>k</mi><mi mathvariant="normal">tan</mi><mo>(</mo><mi>k</mi><mi>a</mi><mo>)</mo><mo>=</mo><mi>κ</mi><mspace width="1em"/><mtext>偶态</mtext>','有限势阱偶态匹配条件 k tan(ka) 等于 kappa'),
  barrier:mml('<mi>T</mi><mo>=</mo><mfrac><mn>1</mn><mrow><mn>1</mn><mo>+</mo><mfrac><mrow><msup><mi mathvariant="normal">sinh</mi><mn>2</mn></msup><mo>(</mo><mi>κ</mi><mi>a</mi><mo>)</mo></mrow><mrow><mn>4</mn><mi>r</mi><mo>(</mo><mn>1</mn><mo>−</mo><mi>r</mi><mo>)</mo></mrow></mfrac></mrow></mfrac>','透射率 T 等于一除以一加 sinh 平方(kappa a)除以四 r(1-r)'),
  oscillator:mml('<msub><mi>E</mi><mi>n</mi></msub><mo>=</mo><mrow><mo>(</mo><mi>n</mi><mo>+</mo><mfrac><mn>1</mn><mn>2</mn></mfrac><mo>)</mo></mrow><mi>ℏ</mi><mi>ω</mi>','谐振子能量等于 n 加二分之一，乘 hbar omega')
};
const descriptions={
  well:{title:'一段有限空间，装下怎样的波？',intro:'两端是无限高的墙，波函数在墙上必须为零。',observation:'先把 n 从 1 调到 2：中点从峰顶变成了什么？再把阱宽加倍，比较能量。',note:'n 决定允许的波形，L 决定实际长度尺度和能量。这里横轴是 x/L，所以改变 L 时归一化曲线保持形状，实际区间与能量会随之改变。',foot:'上图为 √L ψ，下图为 L|ψ|²；横轴 u=x/L。阴影面积等于选中区间的概率。'},
  coherent:{title:'相位变化，为什么概率会重新分布？',intro:'把前两个定态等权叠加。先加振幅，再取模平方。',observation:'先调相对相位，看左半边的概率变化；再只调整体相位，密度曲线会变吗？',note:'整体相位只转动复振幅，不改变密度；相对相位改变干涉项。上图展示复振幅的实部与虚部，下图才是用于计算位置概率的密度。',foot:'横轴 u=x/L。动画演示相对相位周期，已大幅放慢；屏幕播放时间不代表真实演化时间。'},
  finite:{title:'墙没有无限高，波形会长出尾巴。',intro:'阱内 V=0，阱外 V=V₀，阱宽为 2a。这里只看最低的偶态。',observation:'把束缚强度调低，观察尾部和阱外概率。尾巴变长，不代表概率在持续漏走。',note:'曲线在两侧界面上保持函数值与导数连续。尾部按整个空间归一化；这是束缚定态，概率分布不会持续向外流失。',foot:'横轴 u=x/a，界面在 ±1。浅阱的尾巴很长，视窗会自动展开；总概率始终按整个空间计算。'},
  barrier:{title:'能量不够“翻墙”，也可能透射。',intro:'左侧入射，左右势能均为零。这里始终保持 0<E<V₀。',observation:'保持能量不变，把势垒加宽；再固定宽度，提高入射能量。分别看看透射率怎样变。',note:'透射率按概率流之比计算，R+T=1。隧穿不需要“借能量”，静态势垒中的弹性散射仍然守恒总能量。下图是精确透射率，不是简单的指数示意。',foot:'长度坐标 ξ=x√(2mV₀)/ℏ。宽度 d=a√(2mV₀)/ℏ；κa=d√(1−E/V₀)，会随能量一起更新。'},
  oscillator:{title:'一个平滑的势阱，一组等间隔能级。',intro:'势能 V=½mω²x²。和无限深势阱不同，这里的 n 从 0 开始。',observation:'比较 n=0 和 n=1，中点的密度怎样变化？数一数波函数的内部节点，再看能级间隔。',note:'基态是高斯函数，能量仍为 ½ℏω。每升高一级，能量增加 ℏω。虚线标出经典转折点，量子波函数在外侧仍有尾部。',foot:'横轴 q=x/ℓ，ℓ=√[ℏ/(mω)]。上图为 √ℓ ψ，下图为 ℓ|ψ|²；曲线按整个空间归一化。'}
};

function slider(key,label,min,max,step,help=''){
  const val=values[model][key];
  return `<div class="control-group"><label class="control-label" for="control-${key}"><span>${label}</span><output class="control-value" id="value-${key}" for="control-${key}"></output></label><div class="range-row"><input type="range" id="control-${key}" data-key="${key}" min="${min}" max="${max}" step="${step}" value="${val}"></div><div class="range-endpoints"><span>${min}</span><span>${max}</span></div>${help?`<p class="control-help">${help}</p>`:''}</div>`;
}
function nChips(start,end){return `<div class="control-group"><div class="control-label"><span>量子数 n</span><output id="value-n" class="control-value"></output></div><div class="number-chips" role="group" aria-label="量子数">${Array.from({length:end-start+1},(_,i)=>i+start).map(n=>`<button class="number-chip" type="button" data-n="${n}" aria-label="量子数 ${n}" aria-pressed="${values[model].n===n}">${n}</button>`).join('')}</div></div>`;}
function intervalControls(){return slider('a','区间端点 a/L',0,1,.01)+slider('b','区间端点 b/L',0,1,.01)+`<div class="preset-buttons" role="group" aria-label="快速选择概率区间"><button type="button" data-region="left">左半边</button><button type="button" data-region="middle">中央一半</button><button type="button" data-region="all">整个势阱</button></div>`;}
function setUpModel(){
  stopAnimation();
  for(const tab of document.querySelectorAll('[data-model]')){const active=tab.dataset.model===model;tab.setAttribute('aria-selected',String(active));tab.tabIndex=active?0:-1;}
  $('experiment').setAttribute('aria-labelledby','tab-'+model);
  const desc=descriptions[model];$('model-title').textContent=desc.title;$('model-intro').textContent=desc.intro;$('observation').textContent=desc.observation;$('model-note').textContent=desc.note;$('plot-footnote').textContent=desc.foot;$('model-math').innerHTML=math[model];
  let controls='';
  if(model==='well')controls=nChips(1,5)+slider('Lnm','势阱宽度 L',.5,3,.1,'粒子取电子；宽度用 nm 表示。')+intervalControls();
  if(model==='coherent')controls=slider('phase','相对相位 Δ',0,360,1)+`<div class="play-row"><button class="quiet-button" type="button" id="play-phase">播放相位</button><span>演示已放慢</span></div>`+slider('global','整体相位 θ',0,360,1,'只转动复振幅；试着观察密度是否变化。')+intervalControls();
  if(model==='finite')controls=slider('z0','束缚强度 z₀',.4,5,.1,'z₀=a√(2mV₀)/ℏ。固定 a、m 时，调大它代表势阱更深。')+`<div class="control-group"><p class="control-label">当前查看</p><p class="control-help">基态 · 关于原点对称的偶态<br>阱宽为 2a，边界在 x/a=±1。</p></div>`;
  if(model==='barrier')controls=slider('r','入射能量比 E/V₀',.1,.95,.01,'势垒高度与粒子质量固定；该值始终小于 1。')+slider('d','无量纲宽度 d',.1,5,.1,'d=a√(2mV₀)/ℏ。固定其他条件时，d 与实际宽度 a 成正比。');
  if(model==='oscillator')controls=nChips(0,4)+`<div class="control-group"><p class="control-label">能级示意</p><div class="energy-bars" id="energy-bars" aria-label="谐振子能级从零点五到四点五 hbar omega"></div><p class="control-help">能量依次为 0.5、1.5、2.5、3.5、4.5 ℏω，间隔相同。</p></div>`;
  $('controls').innerHTML=controls;
  updateReadouts();renderData();
}
function updateReadouts(){
  const v=values[model];
  for(const [key,value] of Object.entries(v)){
    const out=$('value-'+key);if(!out)continue;
    out.textContent=key==='Lnm'?value.toFixed(1)+' nm':key==='phase'||key==='global'?Math.round(value)+'°':key==='n'?String(value):format(value,2);
    const input=$('control-'+key);if(input&&Number(input.value)!==value)input.value=value;
  }
  for(const b of $('controls').querySelectorAll('[data-n]'))b.setAttribute('aria-pressed',String(Number(b.dataset.n)===v.n));
  if(model==='oscillator')$('energy-bars').innerHTML=Array.from({length:5},(_,i)=>`<span class="${i===v.n?'current':''}" style="height:${(i+.5)/4.5*100}%" title="${i+.5} ℏω"></span>`).join('');
}

function linePath(fn,xMin,xMax,X,Y,count=300){
  let path='';for(let i=0;i<=count;i++){const x=xMin+(xMax-xMin)*i/count;const y=fn(x);if(!Number.isFinite(y))continue;path+=(path?'L':'M')+X(x).toFixed(2)+' '+Y(y).toFixed(2)+' ';}return path;
}
function plot({series=[],xMin=0,xMax=1,yMin=0,yMax=2.2,xTicks,yTicks,shadeRanges=[],shadeFn,backgroundRanges=[],markers=[],dots=[],xLabel='位置 x/L',height=190,label='曲线',width,zeroLine=true}){
  const w=width||Math.max(280,Math.floor($('charts').clientWidth));
  const h=height,pad={l:43,r:18,t:16,b:42};
  const X=x=>pad.l+(x-xMin)/(xMax-xMin)*(w-pad.l-pad.r),Y=y=>h-pad.b-(y-yMin)/(yMax-yMin)*(h-pad.t-pad.b);
  xTicks??=Array.from({length:5},(_,i)=>xMin+(xMax-xMin)*i/4);
  yTicks??=yMin<0?[yMin/1.15,0,yMax/1.15]:[0,yMax/2,yMax];
  const tick=v=>Math.abs(v)<1e-7?'0':format(v,Math.abs(v)>=10?1:2);
  let s=`<svg class="plot" viewBox="0 0 ${w} ${h}" role="img" aria-label="${escapeHTML(label)}"><title>${escapeHTML(label)}</title>`;
  for(const [a,b]of backgroundRanges){const lo=Math.max(xMin,a),hi=Math.min(xMax,b);if(hi>lo)s+=`<rect x="${X(lo)}" y="${pad.t}" width="${X(hi)-X(lo)}" height="${h-pad.b-pad.t}" fill="#647c91" opacity=".055"/>`;}
  for(const y of yTicks){s+=`<line x1="${pad.l}" x2="${w-pad.r}" y1="${Y(y)}" y2="${Y(y)}" stroke="#eae5ed" stroke-width="1"/><text class="axis-text" x="${pad.l-9}" y="${Y(y)+5}" text-anchor="end">${tick(y)}</text>`;}
  if(zeroLine&&yMin<0)s+=`<line x1="${pad.l}" x2="${w-pad.r}" y1="${Y(0)}" y2="${Y(0)}" stroke="#cfc5d8"/>`;
  if(shadeFn)for(const [a,b]of shadeRanges){const lo=Math.max(xMin,a),hi=Math.min(xMax,b);if(hi<=lo)continue;const path=linePath(shadeFn,lo,hi,X,Y,180);s+=`<path d="${path} L${X(hi)} ${Y(0)} L${X(lo)} ${Y(0)} Z" fill="${ROSE}" opacity=".17"/>`;}
  for(const x of markers)if(x>=xMin&&x<=xMax)s+=`<line x1="${X(x)}" x2="${X(x)}" y1="${pad.t}" y2="${h-pad.b}" stroke="${SLATE}" stroke-dasharray="4 5" opacity=".65"/>`;
  for(const entry of series){const d=entry.points?entry.points.map(([x,y],i)=>(i?'L':'M')+X(x)+' '+Y(y)).join(' '):linePath(entry.fn,xMin,xMax,X,Y);s+=`<path d="${d}" fill="none" stroke="${entry.color||PURPLE}" stroke-width="${entry.strokeWidth||2.6}" stroke-linecap="round" stroke-linejoin="round" ${entry.dashed?'stroke-dasharray="6 5"':''}/>`;}
  for(const [x,y]of dots)s+=`<circle cx="${X(x)}" cy="${Y(y)}" r="4.5" fill="${PURPLE}" stroke="white" stroke-width="2"/>`;
  s+=`<line x1="${pad.l}" x2="${w-pad.r}" y1="${h-pad.b}" y2="${h-pad.b}" stroke="#d4cbdc"/>`;
  for(const x of xTicks)s+=`<line x1="${X(x)}" x2="${X(x)}" y1="${h-pad.b}" y2="${h-pad.b+4}" stroke="#c0b4cc"/><text class="axis-text" x="${X(x)}" y="${h-pad.b+22}" text-anchor="middle">${tick(x)}</text>`;
  s+=`<text class="axis-text" x="${(pad.l+w-pad.r)/2}" y="${h-2}" text-anchor="middle">${escapeHTML(xLabel)}</text></svg>`;
  return s;
}
const chart=(title,unit,svg)=>`<div class="chart-block"><div class="chart-heading"><h4>${title}</h4><span>${unit}</span></div>${svg}</div>`;
const metric=(label,value,detail,unit='')=>`<div class="metric"><div class="metric-label">${label}</div><div class="metric-value">${value}${unit?`<small>${unit}</small>`:''}</div><div class="metric-detail">${detail}</div></div>`;
function renderData(){
  const v=values[model];let charts='',metrics='';
  if(model==='well'){
    const a=Math.min(v.a,v.b),b=Math.max(v.a,v.b);
    charts=chart('波函数','√L ψ',plot({series:[{fn:u=>wellPsi(v.n,u)}],yMin:-1.65,yMax:1.65,yTicks:[-1,0,1],label:`n=${v.n} 的波函数`}))+chart('概率密度','L |ψ|²',plot({series:[{fn:u=>wellDensity(v.n,u),color:ROSE}],yMax:2.25,yTicks:[0,1,2],shadeFn:u=>wellDensity(v.n,u),shadeRanges:[[a,b]],markers:[a,b],label:`n=${v.n} 的概率密度，所选区间概率 ${percent(wellProbability(v.n,a,b))}`}));
    metrics=metric('选中区间的概率',percent(wellProbability(v.n,a,b)),`x/L ∈ [${format(a)}, ${format(b)}]`)+metric('电子的能量',electronEnergy(v.n,v.Lnm).toFixed(3),`L = ${v.Lnm.toFixed(1)} nm，n = ${v.n}`,'eV')+metric('对应实际区间',`${format(a*v.Lnm)}–${format(b*v.Lnm)}`,`内部节点 ${v.n-1} 个；总概率为 1`,'nm');
  }
  if(model==='coherent'){
    const phase=v.phase*Math.PI/180,global=v.global*Math.PI/180,a=Math.min(v.a,v.b),b=Math.max(v.a,v.b);
    const re=u=>{const r=(wellPsi(1,u)+Math.cos(phase)*wellPsi(2,u))/Math.SQRT2;const i=-Math.sin(phase)*wellPsi(2,u)/Math.SQRT2;return r*Math.cos(global)-i*Math.sin(global);};
    const im=u=>{const r=(wellPsi(1,u)+Math.cos(phase)*wellPsi(2,u))/Math.SQRT2;const i=-Math.sin(phase)*wellPsi(2,u)/Math.SQRT2;return r*Math.sin(global)+i*Math.cos(global);};
    charts=chart('√L Ψ','实部：紫色 · 虚部：蓝色虚线',plot({series:[{fn:re},{fn:im,color:SLATE,dashed:true}],yMin:-2.1,yMax:2.1,yTicks:[-2,0,2],label:'无量纲叠加波函数 √LΨ 的实部与虚部'}))+chart('概率密度','L |Ψ|²',plot({series:[{fn:u=>coherentDensity(u,phase),color:ROSE}],yMax:3.6,yTicks:[0,1.5,3],shadeFn:u=>coherentDensity(u,phase),shadeRanges:[[a,b]],markers:[a,b],label:'叠加态概率密度'}));
    metrics=metric('选中区间的概率',percent(coherentProbability(a,b,phase)),`x/L ∈ [${format(a)}, ${format(b)}]`)+metric('相对相位 Δ',Math.round(v.phase)+'°','改变它，干涉项随之变化')+metric('整体相位 θ',Math.round(v.global)+'°','改变它，概率密度保持不变');
  }
  if(model==='finite'){
    const f=finiteWell(v.z0),ext=f.extent,maxPhi=f.normalization*1.15,maxRho=f.normalization**2*1.15;
    const config={xMin:-ext,xMax:ext,xTicks:[-ext,0,ext],markers:[-1,1],backgroundRanges:[[-ext,-1],[1,ext]],xLabel:'位置 x/a'};
    charts=chart('基态波函数','√a ψ',plot({...config,series:[{fn:f.psi}],yMax:maxPhi,yTicks:[0,f.normalization/2,f.normalization],label:'有限深势阱基态，界面在正负 a'}))+chart('概率密度','a |ψ|² · 阴影为阱外部分',plot({...config,series:[{fn:f.density,color:ROSE}],yMax:maxRho,yTicks:[0,f.normalization**2/2,f.normalization**2],shadeFn:f.density,shadeRanges:[[-ext,-1],[1,ext]],label:`有限势阱概率密度，阱外概率 ${percent(f.outsideProbability)}`}));
    metrics=metric('阱外的总概率',percent(f.outsideProbability),'两侧尾部的概率之和')+metric('能量占阱深比例',format(f.energyRatio,4),'这是 E/V₀，不是绝对能量')+metric('无量纲衰减常数 κa',format(f.kappa,3),'κa 越小，尾部延伸越远');
  }
  if(model==='barrier'){
    const T=barrierTransmission(v.r,v.d),right=Math.max(5.6,v.d+1),s=v.d*Math.sqrt(1-v.r);
    charts=chart('势能与入射能量','V/V₀ · 虚线为 E/V₀',plot({series:[{points:[[-1,0],[0,0],[0,1],[v.d,1],[v.d,0],[right,0]]},{fn:()=>v.r,color:SLATE,dashed:true}],xMin:-1,xMax:right,yMax:1.2,yTicks:[0,.5,1],xTicks:[0,2,4],xLabel:'位置 ξ',backgroundRanges:[[0,v.d]],label:`矩形势垒，能量比 ${v.r}，宽度 ${v.d}`}))+chart('精确透射率随宽度变化','圆点为当前设置',plot({series:[{fn:d=>barrierTransmission(v.r,d)}],xMin:0,xMax:5,xTicks:[0,1,2,3,4,5],yMax:1.1,yTicks:[0,.5,1],markers:[v.d],dots:[[v.d,T]],xLabel:'无量纲宽度 d',label:'透射率随势垒宽度变化曲线'}));
    metrics=metric('透射率 T',percent(T),'穿过势垒的概率流比例')+metric('反射率 R',percent(1-T),'无吸收：R + T = 1')+metric('实际衰减尺度 κa',format(s,3),'κa = d√(1−E/V₀)');
  }
  if(model==='oscillator'){
    const turning=Math.sqrt(2*v.n+1),fn=q=>oscillatorPsi(v.n,q),rho=q=>oscillatorDensity(v.n,q);
    charts=chart('波函数','√ℓ ψ',plot({series:[{fn}],xMin:-5.5,xMax:5.5,xTicks:[-5,-2.5,0,2.5,5],yMin:-.9,yMax:.9,yTicks:[-.75,0,.75],markers:[-turning,turning],xLabel:'位置 x/ℓ',label:`谐振子 n=${v.n} 的波函数`}))+chart('概率密度','ℓ |ψ|²',plot({series:[{fn:rho,color:ROSE}],xMin:-5.5,xMax:5.5,xTicks:[-5,-2.5,0,2.5,5],yMax:.65,yTicks:[0,.3,.6],markers:[-turning,turning],shadeFn:rho,shadeRanges:[[-5.5,-turning],[turning,5.5]],xLabel:'位置 x/ℓ',label:`谐振子 n=${v.n} 的概率密度`}));
    metrics=metric('能量 Eₙ',(v.n+.5).toFixed(1),'从 n=0 开始，每级相差 ℏω','ℏω')+metric('内部节点',String(v.n),v.n%2?'波函数为奇函数':'波函数为偶函数','个')+metric('平均位置 ⟨x⟩','0','密度关于原点对称');
  }
  $('charts').innerHTML=charts;$('metrics').innerHTML=metrics;
}

function renderHero(){
  const width=Math.max(270,$('hero-wave').clientWidth);
  $('hero-wave').innerHTML=chart('波函数','√L ψ',plot({series:[{fn:u=>wellPsi(1,u)}],yMin:0,yMax:1.65,yTicks:[0,1],xTicks:[0,.5,1],height:145,width,label:'势阱基态波函数'}))+chart('概率密度','L |ψ|²',plot({series:[{fn:u=>wellDensity(1,u),color:ROSE}],yMin:0,yMax:2.25,yTicks:[0,2],xTicks:[0,.5,1],height:145,width,shadeFn:u=>wellDensity(1,u),shadeRanges:[[.25,.75]],label:'基态密度，中央一半概率为81.83%'}));
}
function stopAnimation(){playing=false;cancelAnimationFrame(animationId);lastTime=0;const b=$('play-phase');if(b){b.textContent='播放相位';b.setAttribute('aria-pressed','false');}}
function animate(now){
  if(!playing||model!=='coherent')return;
  if(lastTime){values.coherent.phase=(values.coherent.phase+Math.min(now-lastTime,80)*.045)%360;updateReadouts();renderData();}
  lastTime=now;animationId=requestAnimationFrame(animate);
}
function toggleAnimation(){
  if(playing){stopAnimation();return;}playing=true;lastTime=0;$('play-phase').textContent='暂停相位';$('play-phase').setAttribute('aria-pressed','true');animationId=requestAnimationFrame(animate);
}

$('controls').addEventListener('input',event=>{
  const key=event.target.dataset.key;if(!key)return;stopAnimation();values[model][key]=Number(event.target.value);
  if(key==='a'&&values[model].a>values[model].b)values[model].b=values[model].a;
  if(key==='b'&&values[model].b<values[model].a)values[model].a=values[model].b;
  updateReadouts();renderData();
});
$('controls').addEventListener('click',event=>{
  const chip=event.target.closest('[data-n]');if(chip){values[model].n=Number(chip.dataset.n);updateReadouts();renderData();return;}
  const region=event.target.closest('[data-region]');if(region){const ranges={left:[0,.5],middle:[.25,.75],all:[0,1]};[values[model].a,values[model].b]=ranges[region.dataset.region];updateReadouts();renderData();return;}
  if(event.target.closest('#play-phase'))toggleAnimation();
});
document.querySelector('.model-tabs').addEventListener('click',event=>{
  const tab=event.target.closest('[data-model]');if(!tab)return;model=tab.dataset.model;setUpModel();
  const u=new URL(location.href);u.search='';u.searchParams.set('model',model);history.replaceState(null,'',u);tab.scrollIntoView({block:'nearest',inline:'nearest'});
});
document.querySelector('.model-tabs').addEventListener('keydown',event=>{
  if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
  event.preventDefault();const tabs=[...document.querySelectorAll('[data-model]')],i=tabs.indexOf(document.activeElement);let next=event.key==='Home'?0:event.key==='End'?tabs.length-1:(i+(event.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;tabs[next].focus();tabs[next].click();
});
$('reset-model').addEventListener('click',()=>{values[model]=structuredClone(initial[model]);setUpModel();announce('已恢复这个实验的初始设置');});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stopAnimation();});

function renderConcepts(){
  const symbols=['ψ','|ψ|²','∫ ρ dx'];
  $('concept-cards').innerHTML=conceptCards.slice(0,3).map((c,i)=>`<article class="concept-card"><div class="concept-symbol" aria-hidden="true">${symbols[i]}</div><h3>${escapeHTML(c.title)}</h3><p>${escapeHTML(c.body)}</p></article>`).join('');
  $('sources').innerHTML=sources.map(s=>`<div class="source-item"><a href="${escapeHTML(s.url)}" target="_blank" rel="noopener noreferrer">${escapeHTML(s.title)}</a><p>${escapeHTML(s.description)}</p></div>`).join('');
}
function renderDerivation(animateLast=false){
  const d=derivations[derivationIndex];
  const short=['归一化','无限深势阱','区间概率','谐振子基态'];
  $('derivation-tabs').innerHTML=derivations.map((x,i)=>`<button type="button" data-derivation="${i}" aria-pressed="${i===derivationIndex}">${short[i]}</button>`).join('');
  $('derivation-title').textContent=d.title;$('derivation-subtitle').textContent=d.subtitle;$('derivation-progress').textContent=`${visibleSteps} / ${d.steps.length} 步`;
  $('derivation-steps').innerHTML=d.steps.slice(0,visibleSteps).map((s,i)=>`<section class="derivation-step ${animateLast&&i===visibleSteps-1?'new-step':''}"><span class="step-number" aria-hidden="true">${i+1}</span><div><h4>${escapeHTML(s.title)}</h4><p>${escapeHTML(s.why)}</p><div class="math-scroll">${s.math}</div></div></section>`).join('');
  const finished=visibleSteps>=d.steps.length;$('next-step').disabled=finished;$('next-step').textContent=finished?'已全部展开':'下一步';$('all-steps').hidden=finished;
}
$('derivation-tabs').addEventListener('click',event=>{const b=event.target.closest('[data-derivation]');if(!b)return;derivationIndex=Number(b.dataset.derivation);visibleSteps=1;renderDerivation();});
$('next-step').addEventListener('click',()=>{if(visibleSteps<derivations[derivationIndex].steps.length){visibleSteps++;renderDerivation(true);$('derivation-steps').lastElementChild.scrollIntoView({block:'nearest',behavior:'smooth'});}});
$('all-steps').addEventListener('click',()=>{visibleSteps=derivations[derivationIndex].steps.length;renderDerivation();});
$('restart-steps').addEventListener('click',()=>{visibleSteps=1;renderDerivation();$('derivation-title').scrollIntoView({block:'start',behavior:'smooth'});});

function updatePracticeNav(){
  $('question-nav').innerHTML=exercises.map((q,i)=>`<button type="button" data-question="${i}" aria-current="${questionIndex===i}" aria-label="第 ${i+1} 题${completed.has(q.id)?'，已答对':''}" class="${completed.has(q.id)?'complete':''}">${i+1}</button>`).join('');
  $('practice-count').textContent=completed.size?`已答对 ${completed.size} / ${exercises.length} 题。可以随时回来复习。`:'8 道小题，找到具体卡点。';
  $('practice-progress-bar').style.width=(completed.size/exercises.length*100)+'%';
}
function renderQuestion(focusPrompt=false){
  const q=exercises[questionIndex];updatePracticeNav();
  const input=q.type==='choice'?`<div class="quiz-options">${q.options.map(o=>`<label class="quiz-option"><input type="radio" name="quiz-answer" value="${escapeHTML(o.value)}"><span>${escapeHTML(o.label)}</span></label>`).join('')}</div>`:`<div class="quiz-number-row"><input id="quiz-number" type="text" inputmode="decimal" autocomplete="off" placeholder="写下你的答案" aria-label="数值答案${q.unit?'，单位'+q.unit:''}"><span>${escapeHTML(q.unit||'')}</span></div>`;
  $('question-card').innerHTML=`<p class="question-kicker">第 ${questionIndex+1} 题 / 共 ${exercises.length} 题${completed.has(q.id)?' · 已答对':''}</p><h3 class="question-prompt" tabindex="-1">${escapeHTML(q.prompt)}</h3>${input}<div class="quiz-actions"><button type="button" class="button primary" data-quiz="check">核对答案</button><button type="button" class="quiet-button" data-quiz="hint">给我一点提示</button><button type="button" class="quiet-button" data-quiz="reveal">看解析</button><button type="button" class="quiet-button" data-quiz="next">换下一题</button></div><div id="quiz-response" aria-live="polite"></div>`;
  if(focusPrompt)$('question-card').querySelector('.question-prompt').focus({preventScroll:true});
}
function parseAnswer(raw){
  const s=String(raw).trim().replace(/[%％]/g,'');if(!s)return NaN;
  if(/^[+-]?\d*\.?\d+\s*\/\s*[+-]?\d*\.?\d+$/.test(s)){const [a,b]=s.split('/').map(Number);return b?a/b:NaN;}return Number(s);
}
function explainQuestion(q,heading,correct=false){
  $('quiz-response').innerHTML=`<div class="quiz-feedback"><strong>${heading}</strong><p>${escapeHTML(q.explanation)}</p>${q.math?`<div class="math-scroll">${q.math}</div>`:''}</div>`;
  if(correct){completed.add(q.id);try{localStorage.setItem(storageKey,JSON.stringify([...completed]));}catch{}updatePracticeNav();}
}
function checkQuestion(){
  const q=exercises[questionIndex];let answer;
  if(q.type==='choice'){const selected=$('question-card').querySelector('input[name="quiz-answer"]:checked');if(!selected){announce('先选择一个答案，再来核对。');return;}answer=selected.value;}
  else {answer=parseAnswer($('quiz-number').value);if(!Number.isFinite(answer)){announce('先填一个数值。也可以输入 1/4 这样的分数。');return;}}
  const correct=q.type==='choice'?answer===q.answer:Math.abs(answer-q.answer)<=(q.tolerance??.001);
  if(correct)explainQuestion(q,'这一步算对了。再看看为什么。',true);
  else $('quiz-response').innerHTML=`<div class="quiz-feedback wrong"><strong>再检查一下这一步。</strong><p>${escapeHTML(q.hint)}</p>${q.unit==='%'?'<p>这里填写百分数，例如 9.08 表示 9.08%。</p>':''}</div>`;
}
$('question-card').addEventListener('click',event=>{const b=event.target.closest('[data-quiz]');if(!b)return;const q=exercises[questionIndex];if(b.dataset.quiz==='check')checkQuestion();if(b.dataset.quiz==='hint')$('quiz-response').innerHTML=`<p class="quiz-hint">${escapeHTML(q.hint)}</p>`;if(b.dataset.quiz==='reveal')explainQuestion(q,'把思路对照一下。');if(b.dataset.quiz==='next'){questionIndex=(questionIndex+1)%exercises.length;renderQuestion(true);}});
$('question-card').addEventListener('keydown',event=>{if(event.key==='Enter'&&event.target.id==='quiz-number')checkQuestion();});
$('question-nav').addEventListener('click',event=>{const b=event.target.closest('[data-question]');if(b){questionIndex=Number(b.dataset.question);renderQuestion(true);}});

function announce(message){clearTimeout(toastTimer);$('toast').textContent=message;$('toast').classList.add('visible');toastTimer=setTimeout(()=>$('toast').classList.remove('visible'),2800);}
$('share-button').addEventListener('click',async()=>{
  const url=new URL(location.href);url.search='';url.searchParams.set('model',model);for(const [k,v]of Object.entries(values[model]))url.searchParams.set(k,format(v,3));url.hash='lab';
  try{await navigator.clipboard.writeText(url.href);announce('链接已复制，当前实验设置也一起保留了。');}catch{$('share-url').value=url.href;$('share-dialog').showModal();$('share-url').select();}
});
renderConcepts();setUpModel();renderDerivation();renderQuestion();renderHero();
let lastPlotWidth=0,lastHeroWidth=0,resizeFrame=0;
const resizeObserver=new ResizeObserver(()=>{
  const pw=$('charts').clientWidth,hw=$('hero-wave').clientWidth;if(pw===lastPlotWidth&&hw===lastHeroWidth)return;lastPlotWidth=pw;lastHeroWidth=hw;cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(()=>{renderData();renderHero();});
});
resizeObserver.observe($('charts'));resizeObserver.observe($('hero-wave'));
