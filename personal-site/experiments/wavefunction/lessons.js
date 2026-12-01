// Educational copy and equations for the wavefunction learning site.
// All expressions use native MathML; no remote renderer or font is required.
const esc = (value) => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const row = (...items) => `<mrow>${items.join('')}</mrow>`;
const mi = (value) => `<mi>${esc(value)}</mi>`;
const mn = (value) => `<mn>${esc(value)}</mn>`;
const mo = (value) => `<mo>${esc(value)}</mo>`;
const text = (value) => `<mtext>${esc(value)}</mtext>`;
const sup = (base, exponent) => `<msup>${base}${exponent}</msup>`;
const sub = (base, index) => `<msub>${base}${index}</msub>`;
const frac = (a, b) => `<mfrac>${a}${b}</mfrac>`;
const sqrt = (value) => `<msqrt>${value}</msqrt>`;
const paren = (value) => row(mo('('), value, mo(')'));
const sin = (value) => row(`<mi mathvariant="normal">sin</mi>`, paren(value));
const cos = (value) => row(`<mi mathvariant="normal">cos</mi>`, paren(value));
const eq = mo('=');
const plus = mo('+');
const minus = mo('−');
const times = mo('⁢');
const comma = row(mo(','), '<mspace width="0.6em"/>');
const x = mi('x'), L = mi('L'), psi = mi('ψ'), hbar = mi('ℏ'), pi = mi('π');
const alpha = mi('α'), omega = mi('ω'), mass = mi('m'), k = mi('k');
const A = mi('A'), E = mi('E'), n = mi('n');
const square = (value) => sup(value, mn(2));
const absSquare = (value) => square(row(mo('|'), value, mo('|')));
const integral = (lower, upper, integrand) => row(`<msubsup><mo>∫</mo>${lower}${upper}</msubsup>`, integrand, '<mspace width="0.15em"/>', mi('d'), x);
const evaluate = (body, lower, upper) => `<msubsup>${row(mo('['), body, mo(']'))}${lower}${upper}</msubsup>`;
const M = (body, label) => `<math xmlns="http://www.w3.org/1998/Math/MathML" display="block" aria-label="${esc(label)}">${body}</math>`;
const pixL = frac(row(pi, x), L);
const twoPixL = frac(row(mn(2), pi, x), L);
const F = row(frac(x, L), minus, frac(sin(twoPixL), row(mn(2), pi)));

export const scopeNote = '这里选择四类常见的一维模型作为示例，具体范围以课程讲义为准。讨论限于非相对论、单粒子、常质量情形，暂不涉及自旋。';

export const conceptCards = [
  {
    title: '波函数，是概率振幅',
    kicker: '先保留大小与相位',
    body: 'ψ 可以是复数；当它是实数时，也可以有正负。它描述量子态，不能直接当作“粒子出现在这里的概率”。图上的波形也不是粒子的运动轨迹。',
  },
  {
    title: '模平方，给出概率密度',
    kicker: 'ρ = |ψ|² = ψ*ψ',
    body: '把波函数与它的复共轭相乘，得到非负的概率密度。实波函数为负的地方，密度依然为正。一维密度带有“每单位长度”的单位，数值可以大于 1。',
  },
  {
    title: '一段面积，才是区间概率',
    kicker: '圈一段，看看有多大机会',
    body: '从 a 到 b 的概率，是密度曲线在这段区间下的面积。对普通归一化态，全空间的总面积为 1。区间占总长度的一半，概率却不一定是一半。',
  },
  {
    title: '换模型，先看条件变在哪',
    kicker: '势能 → 方程 → 边界 → 归一化',
    body: '无限深墙要求墙上 ψ=0；常质量下的普通有限势能界面要求 ψ 和 ψ′ 连续。定态的密度不随时间变；不同能量定态的相干叠加却可能变化。',
  },
];

export const derivations = [
  {
    id: 'normalization',
    title: '归一化系数为什么是 √(2/L)？',
    subtitle: '只调振幅大小，使总概率恰好等于 1。这里取 A>0，波函数在 0<x<L 以外为零。',
    steps: [
      {
        title: '先把未知量写出来',
        why: '波形已经给定，未知的是前面的系数 A。选择 A 为正实数，相当于固定一个方便的整体相位。',
        math: M(row(psi, paren(x), eq, A, sin(pixL)), 'psi(x) 等于 A 乘 sin(pi x/L)'),
      },
      {
        title: '把“总概率为 1”翻译成积分',
        why: '先取模平方，再对允许的整个区间积分。A 是常数，A² 可以移到积分号外面。',
        math: M(row(mn(1), eq, integral(mn(0), L, absSquare(psi)), eq, square(A), integral(mn(0), L, square(sin(pixL)))), '1 等于 psi 模平方从 0 到 L 的积分，等于 A 平方乘 sin 平方的积分'),
      },
      {
        title: '用恒等式，把正弦平方展开',
        why: '常数和余弦都容易积分。这一步只是三角恒等式，没有引入新的物理假设。',
        math: M(row(square(sin(mi('u'))), eq, frac(row(mn(1), minus, cos(row(mn(2), mi('u')))), mn(2))), 'sin 平方 u 等于一减 cos(2u)，再除以二'),
      },
      {
        title: '求原函数，保留上下限',
        why: '积分 cos(2πx/L) 时，要再乘 L/(2π)。它和恒等式中的 1/2 合起来，给出 L/(4π)。',
        math: M(row(integral(mn(0), L, square(sin(pixL))), eq, evaluate(row(frac(x, mn(2)), minus, frac(L, row(mn(4), pi)), sin(twoPixL)), mn(0), L)), '积分等于括号内 x/2 减 L/(4pi) 乘 sin(2pi x/L)，在 0 和 L 之间求值'),
      },
      {
        title: '上限值减去下限值',
        why: 'sin(2π) 和 sin(0) 都为零，正弦项消失，只剩 L/2。',
        math: M(row(integral(mn(0), L, square(sin(pixL))), eq, frac(L, mn(2))), 'sin 平方(pi x/L) 从 0 到 L 的积分等于 L/2'),
      },
      {
        title: '最后解一个代数方程',
        why: '先两边乘 2/L，再取正平方根。归一化能确定振幅大小，但不能替一个不满足边界条件的波形修正边界。',
        math: M(row(square(A), frac(L, mn(2)), eq, mn(1), mo('⇒'), A, eq, sqrt(frac(mn(2), L))), 'A 平方乘 L/2 等于 1，所以 A 等于根号 2/L'),
      },
    ],
  },
  {
    id: 'infinite-well',
    title: '能级为什么只能一格一格取？',
    subtitle: '在 0<x<L 内势能为零，两侧是无限高硬墙。沿着两端边界，一步步筛出允许解。',
    steps: [
      {
        title: '先把阱内方程整理好',
        why: '将 V=0 代入定态薛定谔方程，再两边乘 −2m/ℏ²。把正的系数记作 k²，使方程更容易识别。',
        math: M(row(sup(psi, mo('″')), eq, minus, square(k), psi, comma, square(k), eq, frac(row(mn(2), mass, E), square(hbar))), 'psi 的二阶导数等于负 k 平方乘 psi，k 平方等于 2mE/ℏ 平方'),
      },
      {
        title: '写出正弦与余弦的通解',
        why: '它们求两次导数，都等于原函数乘 −k²。边界条件还没用，先把两项都保留下来。',
        math: M(row(psi, eq, A, sin(row(k, x)), plus, mi('B'), cos(row(k, x))), 'psi 等于 A sin(kx) 加 B cos(kx)'),
      },
      {
        title: '左墙筛掉余弦项',
        why: '在 x=0 的硬墙上，ψ 必须为零。sin(0)=0、cos(0)=1，所以只能 B=0。',
        math: M(row(psi, paren(mn(0)), eq, A, sin(mn(0)), plus, mi('B'), cos(mn(0)), eq, mi('B'), eq, mn(0)), 'psi(0) 等于 A sin0 加 B cos0，等于 B，必须为零'),
      },
      {
        title: '右墙筛选允许的 k',
        why: '在 x=L 也要求 ψ=0。A 不能为零，否则整个波函数为零，无法归一化。因此必须让 sin(kL)=0。',
        math: M(row(A, sin(row(k, L)), eq, mn(0), mo('⇒'), sin(row(k, L)), eq, mn(0)), 'A sin(kL) 等于零；A 非零，因此 sin(kL) 必须为零'),
      },
      {
        title: '允许的波数是离散的',
        why: '正弦在整数倍 π 处为零。n=0 只给出零函数，负 n 与正 n 只差整体符号，所以取 n=1、2、3……。',
        math: M(row(k, L, eq, n, pi, comma, sub(k, n), eq, frac(row(n, pi), L), comma, n, eq, mn(1), mo(','), mn(2), mo(','), mn(3), mo(','), mo('…')), 'kL 等于 n pi，所以第 n 个波数等于 n pi/L，n 为 1、2、3 等正整数'),
      },
      {
        title: '把波数代回能量关系',
        why: '离散的 k 对应离散的 E。这就是本模型中量子化的来源：方程与两端边界共同限制了允许状态。',
        math: M(row(sub(E, n), eq, frac(row(square(hbar), square(sub(k, n))), row(mn(2), mass)), eq, frac(row(square(n), square(pi), square(hbar)), row(mn(2), mass, square(L)))), 'E n 等于 ℏ 平方 k n 平方除以 2m，等于 n 平方 pi 平方 ℏ 平方除以 2mL 平方'),
      },
      {
        title: '用归一化确定最后的大小',
        why: '每个正整数 n 都满足积分 sin²(nπx/L)=L/2，因此系数仍是 √(2/L)。这条式子只适用于阱内，阱外波函数为零。',
        math: M(row(sub(psi, n), paren(x), eq, sqrt(frac(mn(2), L)), sin(frac(row(n, pi, x), L))), '阱内 psi n(x) 等于根号 2/L 乘 sin(n pi x/L)'),
      },
    ],
  },
  {
    id: 'interval-probability',
    title: '中央一半的概率为什么有 81.8%？',
    subtitle: '无限深势阱基态。求 L/4<x<3L/4 的区间概率，关键是面积而不是长度比例。',
    steps: [
      {
        title: '把正确的密度放进积分',
        why: '基态已经归一化。先把 ψ 模平方，得到 2/L 乘正弦平方，然后只积目标区间。',
        math: M(row(mi('P'), eq, frac(mn(2), L), integral(frac(L, mn(4)), frac(row(mn(3), L), mn(4)), square(sin(pixL)))), '概率等于 2/L 乘 sin 平方(pi x/L) 从 L/4 到 3L/4 的积分'),
      },
      {
        title: '使用倍角公式',
        why: '外面的 2 与恒等式里的 1/2 抵消，剩下常数与余弦的积分。',
        math: M(row(mi('P'), eq, frac(mn(1), L), integral(frac(L, mn(4)), frac(row(mn(3), L), mn(4)), row(mo('['), mn(1), minus, cos(twoPixL), mo(']')))), '概率等于 1/L 乘一减 cos(2pi x/L) 的区间积分'),
      },
      {
        title: '把积分写成原函数求值',
        why: 'cos(2πx/L) 的原函数是 L sin(2πx/L)/(2π)。再与外面的 1/L 相乘，L 就抵消了。',
        math: M(row(mi('P'), eq, evaluate(F, frac(L, mn(4)), frac(row(mn(3), L), mn(4)))), '概率等于 x/L 减 sin(2pi x/L)/(2pi)，在 L/4 和 3L/4 之间求值'),
      },
      {
        title: '注意上限的正弦是负的',
        why: '上限对应 sin(3π/2)=−1，下限对应 sin(π/2)=1。原函数里的减号，会把上限这一项变成加号。',
        math: M(row(mi('P'), eq, paren(row(frac(mn(3), mn(4)), plus, frac(mn(1), row(mn(2), pi)))), minus, paren(row(frac(mn(1), mn(4)), minus, frac(mn(1), row(mn(2), pi))))), '概率等于四分之三加二 pi 分之一，减去四分之一减二 pi 分之一'),
      },
      {
        title: '合并同类项，并检查直觉',
        why: '中央的密度更高，所以中央一半包含的概率超过一半。回到实验室，把 n 改成 2，会发现同一个区间的概率变成 50%。',
        math: M(row(mi('P'), eq, frac(mn(1), mn(2)), plus, frac(mn(1), pi), mo('≈'), mn('0.8183'), eq, mn('81.83'), mo('%')), '概率等于二分之一加 pi 分之一，约等于 0.8183，即百分之 81.83'),
      },
    ],
  },
  {
    id: 'oscillator-ground',
    title: '高斯函数如何成为谐振子基态？',
    subtitle: '选读：通过代入验证来理解基态，不要求先掌握完整的谐振子求解法。',
    steps: [
      {
        title: '先写一个可以归一化的候选形状',
        why: '取 A>0、α>0，高斯函数会在两端衰减。下面求出怎样的 α 能让它满足 V(x)=mω²x²/2 对应的定态方程。',
        math: M(row(psi, eq, A, sup(mi('e'), row(minus, frac(row(alpha, square(x)), mn(2))))), 'psi 等于 A 乘以指数负 alpha x 平方除以二'),
      },
      {
        title: '用链式法则求一次导数',
        why: '指数 −αx²/2 对 x 求导得到 −αx，原来的指数函数仍保留；A 是常数。',
        math: M(row(sup(psi, mo('′')), eq, minus, alpha, x, psi), 'psi 的一阶导数等于负 alpha x 乘 psi'),
      },
      {
        title: '用乘积法则再求一次',
        why: '−αx 与 ψ 都依赖 x，所以两项都要求导。再把上一行 ψ′ 的表达式代回来。',
        math: M(row(sup(psi, mo('″')), eq, minus, alpha, psi, minus, alpha, x, sup(psi, mo('′')), eq, paren(row(square(alpha), square(x), minus, alpha)), psi), 'psi 二阶导数等于负 alpha psi 减 alpha x psi 一阶导数，等于 alpha 平方 x 平方减 alpha，再乘 psi'),
      },
      {
        title: '代入薛定谔方程',
        why: '把二阶导数和抛物线势能都代进去。这里的 E 是一个常数，不能随着位置 x 改变。',
        math: M(row(minus, frac(square(hbar), row(mn(2), mass)), sup(psi, mo('″')), plus, frac(row(mass, square(omega), square(x)), mn(2)), psi, eq, E, psi), '负 ℏ 平方除以 2m 乘 psi 二阶导数，加二分之一 m omega 平方 x 平方乘 psi，等于 E psi'),
      },
      {
        title: '合并常数项与 x² 项',
        why: '高斯函数处处不为零，可以约去 ψ。为了让左边对所有 x 都等于同一个 E，x² 的系数必须为零。',
        math: M(row(frac(row(square(hbar), alpha), row(mn(2), mass)), plus, paren(row(frac(row(mass, square(omega)), mn(2)), minus, frac(row(square(hbar), square(alpha)), row(mn(2), mass)))), square(x), eq, E), 'ℏ 平方 alpha 除以 2m，加括号 m omega 平方除以二减 ℏ 平方 alpha 平方除以 2m，乘 x 平方，等于 E'),
      },
      {
        title: '比较系数，得到宽度和能量',
        why: '由 x² 系数为零，并选取 α>0，得到 α=mω/ℏ。剩下的常数项就是能量 ℏω/2。',
        math: M(row(alpha, eq, frac(row(mass, omega), hbar), comma, sub(E, mn(0)), eq, frac(row(hbar, omega), mn(2))), 'alpha 等于 m omega 除以 ℏ，基态能量等于 ℏ omega 的一半'),
      },
      {
        title: '归一化仍然只是求 A',
        why: '使用全实轴高斯积分 ∫exp(−αx²)dx=√(π/α)，得到 A=(α/π)^(1/4)。这个积分可以先作为工具公式使用。',
        math: M(row(square(A), sqrt(frac(pi, alpha)), eq, mn(1), mo('⇒'), A, eq, sup(paren(frac(alpha, pi)), frac(mn(1), mn(4)))), 'A 平方乘根号 pi/alpha 等于 1，因此 A 等于 alpha/pi 的四分之一次方'),
      },
    ],
  },
];

export const exercises = [
  {
    id: 'complex-modulus',
    prompt: '某处复振幅的数值为 3+4i。它的模平方是多少？',
    type: 'number', answer: 25, tolerance: 0.001,
    hint: '复共轭把 i 的符号反过来。计算 (3−4i)(3+4i)，或者直接用 3²+4²。',
    explanation: '答案是 25。模平方等于实部平方加虚部平方；直接计算 (3+4i)² 得到的是另一个复数，不能用来当概率密度。',
    math: M(row(absSquare(row(mn(3), plus, mn(4), mi('i'))), eq, square(mn(3)), plus, square(mn(4)), eq, mn(25)), '|3+4i| 平方等于 3 平方加 4 平方，等于 25'),
  },
  {
    id: 'complex-normalization',
    prompt: '0<x<L 内 ψ=C(1+i)sin(πx/L)，区间外为零。取 C>0，归一化后 C√L 等于多少？',
    type: 'number', answer: 1, tolerance: 0.001,
    hint: '先算 |1+i|²，再使用 ∫₀ᴸsin²(πx/L)dx=L/2。题目让你填的是无量纲的 C√L。',
    explanation: '|1+i|²=2，所以 1=2C²·L/2=C²L。选正根得到 C=1/√L，因此 C√L=1。',
    math: M(row(mn(1), eq, mn(2), square(mi('C')), frac(L, mn(2)), eq, square(mi('C')), L, mo('⇒'), mi('C'), sqrt(L), eq, mn(1)), '1 等于 2C 平方乘 L/2，等于 C 平方 L，因此 C 根号 L 等于 1'),
  },
  {
    id: 'quarter-probability',
    prompt: '无限深势阱基态中，粒子落在最左边四分之一区间 0<x<L/4 的概率是多少？请输入百分数。',
    type: 'number', answer: 9.08450569081, tolerance: 0.06, unit: '%',
    hint: '用原函数 F(x)=x/L−sin(2πx/L)/(2π)，算 F(L/4)−F(0)。',
    explanation: '概率约为 9.08%。靠近硬墙的密度较低，所以占四分之一长度的区间，只包含约 9.08% 的概率。',
    math: M(row(mi('P'), eq, frac(mn(1), mn(4)), minus, frac(mn(1), row(mn(2), pi)), mo('≈'), mn('0.090845')), '概率等于四分之一减二 pi 分之一，约等于 0.090845'),
  },
  {
    id: 'width-scaling',
    prompt: '无限深势阱宽度由 L 增加到 2L，质量与量子数不变。能量变成原来的多少倍？',
    type: 'number', answer: 0.25, tolerance: 0.001, unit: '倍',
    hint: '只看能量公式里的 L：它在分母，而且是平方。',
    explanation: '变为原来的 1/4，也就是 0.25 倍。长度加倍时，分母里的 L² 变为四倍。',
    math: M(row(frac(sub(E, text('新')), sub(E, text('原'))), eq, frac(square(L), square(paren(row(mn(2), L)))), eq, frac(mn(1), mn(4))), '新能量除以原能量等于 L 平方除以 2L 的平方，等于四分之一'),
  },
  {
    id: 'mean-and-node',
    prompt: 'n=2 的无限深势阱中，平均位置为 L/2，中点的概率密度却为零。怎样理解？',
    type: 'choice',
    options: [
      { value: 'average', label: '不矛盾：平均值不一定是密度最大的、甚至密度非零的位置。' },
      { value: 'same', label: '矛盾：平均位置必须是最容易测到的位置。' },
      { value: 'negative', label: '因为右半边出现了负概率，平均值才落在中间。' },
    ],
    answer: 'average',
    hint: '想想两个分开的山峰：它们的加权平均，可以正好落在中间的低谷。',
    explanation: '密度关于中点对称，因此平均值在 L/2。平均值描述重复测量结果的加权平均，不是每次测量都会得到的位置；概率密度始终非负。',
  },
  {
    id: 'finite-tail',
    prompt: '有限深势阱的束缚定态在阱外有衰减尾部。这说明什么？',
    type: 'choice',
    options: [
      { value: 'leaking', label: '概率正在持续漏出，阱内的粒子最终都会消失。' },
      { value: 'stationary', label: '在阱外也有找到粒子的概率，但整个定态的密度不随时间变。' },
      { value: 'wrong', label: '任何阱外非零的波函数都不满足边界条件。' },
    ],
    answer: 'stationary',
    hint: '定态只随时间乘上整体相位，模平方后这个因子会消掉。',
    explanation: '有限墙允许波函数伸入阱外。束缚定态的尾部和阱内部分一起构成固定的密度分布，不代表持续泄漏。无穷远处选择衰减项，才能归一化。',
  },
  {
    id: 'oscillator-energy',
    prompt: '谐振子的 n=2 态，能量是多少个 ℏω？',
    type: 'number', answer: 2.5, tolerance: 0.001, unit: 'ℏω',
    hint: '谐振子从 n=0 开始编号，能量是 (n+1/2)ℏω。',
    explanation: 'E₂=(2+1/2)ℏω=2.5ℏω。它是第三个能级，与 n=1 的能量相差 ℏω。',
    math: M(row(sub(E, mn(2)), eq, paren(row(mn(2), plus, frac(mn(1), mn(2)))), hbar, omega, eq, mn('2.5'), hbar, omega), 'E2 等于二加二分之一乘 ℏ omega，等于 2.5 ℏ omega'),
  },
  {
    id: 'barrier-thickness',
    prompt: '选读：厚势垒近似适用时，保持 E、V₀、m 不变，只把宽度从 a 增到 a+1/κ。透射率大约变为原来的多少倍？',
    type: 'number', answer: Math.exp(-2), tolerance: 0.001, unit: '倍',
    hint: '此时透射率的主要宽度依赖是 exp(−2κa)。比较新旧两式，前面的系数会抵消。',
    explanation: '比值约为 exp(−2)=0.1353。它适用于原来和变化后都足够厚的势垒；不能把这个近似直接用于任意很薄的势垒。',
    math: M(row(frac(row(mi('T'), paren(row(mi('a'), plus, frac(mn(1), mi('κ'))))), row(mi('T'), paren(mi('a')))), mo('≈'), sup(mi('e'), row(minus, mn(2))), mo('≈'), mn('0.1353')), 'T(a+1/κ) 除以 T(a) 约等于 e 的负二次方，约 0.1353'),
  },
];

export const sources = [
  {
    title: 'MIT 8.04 · Lecture 6',
    description: '概率振幅、归一化、平面波与概率流。',
    url: 'https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/resources/mit8_04s16_lecnotes6/',
  },
  {
    title: 'OpenStax · University Physics Vol. 3, §7.1',
    description: '波函数的概率解释、区间概率与期望值。',
    url: 'https://openstax.org/books/university-physics-volume-3/pages/7-1-wave-functions',
  },
  {
    title: 'MIT 8.04 · Lecture 10',
    description: '定态、能量本征方程与时间相位。',
    url: 'https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/resources/mit8_04s16_lecnotes10/',
  },
  {
    title: 'MIT 8.04 · Lecture 11',
    description: '无限深与有限深方势阱、边界匹配。',
    url: 'https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/resources/mit8_04s16_lecnotes11/',
  },
  {
    title: 'OpenStax · University Physics Vol. 3, §7.6',
    description: '矩形势垒的精确透射率与厚势垒近似。',
    url: 'https://openstax.org/books/university-physics-volume-3/pages/7-6-the-quantum-tunneling-of-particles-through-potential-barriers',
  },
  {
    title: 'OpenStax · University Physics Vol. 3, §7.5',
    description: '谐振子能级与波函数。高斯代入验证在本站逐步展开。',
    url: 'https://openstax.org/books/university-physics-volume-3/pages/7-5-the-quantum-harmonic-oscillator',
  },
  {
    title: 'MIT 8.04 · Lecture 16',
    description: '散射、势阶、反射率和透射率的概率流解释。',
    url: 'https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/resources/mit8_04s16_lecnotes16/',
  },
];
