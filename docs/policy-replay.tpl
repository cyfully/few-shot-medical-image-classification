<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>学习型智能体 · 逐轮选图回放</title>
<style>
:root{color-scheme:light dark;--paper:#f6f8f9;--ink:#162f45;--sub:#476176;--accent:#006d63;--panel:white;--line:#d4dfe4;--soft:#def2ed}
@media(prefers-color-scheme:dark){:root{--paper:#0f1922;--ink:#e1edf7;--sub:#acc3d1;--accent:#73decd;--panel:#172633;--line:#39505e;--soft:#193f41}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 "Microsoft YaHei",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1020px;margin:auto;padding:clamp(14px,3vw,36px)}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,34px)}h2{font-size:19px}
small,.sub,footer{font-size:14px;color:var(--sub)}
header,.controls,.row{display:flex;gap:14px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.controls{gap:10px}label{display:grid;gap:5px;color:var(--sub);font-size:14px}
button,select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:7px;min-height:44px;padding:7px 12px;cursor:pointer}
button[aria-pressed=true]{color:var(--accent);border-color:var(--accent);background:var(--soft);font-weight:bold}
nav{display:grid;grid-template-columns:repeat(6,1fr);gap:7px;margin:24px 0 16px}
nav button{padding:8px 2px;font-size:15px}nav b{display:block;font-size:13px;font-weight:400}
article{padding:clamp(15px,3vw,28px);border:1px solid var(--line);background:var(--panel);border-radius:10px}
.row{padding-bottom:18px;border-bottom:1px solid var(--line)}
strong{color:var(--accent)}.cols{display:grid;grid-template-columns:1fr 1fr;gap:clamp(17px,4vw,50px);margin:20px 0 8px}
ul{list-style:none;margin:8px 0;padding:0}li{display:grid;grid-template-columns:7em 1fr 4em;gap:8px;align-items:center;min-height:40px}
i{position:relative;height:8px;background:var(--line);border-radius:3px}i span{position:absolute;top:0;display:block;height:100%;border-radius:3px;background:var(--sub)}
i u{position:absolute;top:-3px;height:14px;width:1px;background:var(--ink)}li.chosen{color:var(--accent);font-weight:bold}li.chosen span{background:var(--accent)}li em{font-style:normal;text-align:right}
table{width:100%;border-collapse:collapse;margin-top:9px;font-size:15px}th,td{text-align:right;border-bottom:1px solid var(--line);padding:4px 0}th:first-child,td:first-child{text-align:left}th{font-size:13px;font-weight:400;color:var(--sub)}
aside{background:var(--soft);padding:14px;border-radius:6px;margin-top:18px}details{margin-top:19px}summary{cursor:pointer}footer{margin-top:17px}.kicker{color:var(--accent);font-weight:bold;font-size:14px}
#result{margin-top:12px;font-size:15px}#result span{display:inline-block;margin:4px 15px 0 0}
@media(max-width:700px){.cols{grid-template-columns:1fr}nav{grid-template-columns:repeat(3,1fr)}li{grid-template-columns:6.5em 1fr 3.8em;gap:6px;font-size:14px}.row{gap:6px}select{font-size:16px;padding:5px}}
</style>
<main>
<header><div><p class="kicker">医学图像分类　/　80 个配对起点</p><h1>智能体的六轮选图决策</h1></div>
<div class="controls"><label>目标任务<select id="data"><option value="bloodmnist">血细胞 · 8 类</option><option value="pathmnist">组织 · 9 类</option></select></label>
<label>抽样起点<select id="seed"></select></label></div></header>
<nav id="steps" aria-label="选择决策轮次"></nav>
<article><div aria-live="polite" class="row"><h2 id="decision"></h2><div id="coverage" class="sub"></div></div>
<div class="cols"><section><h2>网络预估的累计收益</h2><ul id="values"></ul><p class="sub">竖线表示零点。每轮选取 Q 值最大的策略。数值包括未来几轮的预计收益，不能直接读成准确率增幅。</p><aside id="why"></aside>
<details><summary>查看网络的 9 个输入</summary><table><tbody id="inputs"></tbody></table></details>
</section>
<section><h2>本轮标注前后的类别分布</h2><table><thead><tr><th>类别</th><th>已有</th><th>本轮增加</th><th>累计</th></tr></thead><tbody id="counts"></tbody></table>
<p class="sub" style="margin-top:10px">先确定整批图片，再统一揭示新增标签。</p></section></div>
<div id="result"></div></article>
<footer id="foot"></footer>
</main>
<script>
"use strict";
const db=/*RECORDS*/;
const el=id=>document.getElementById(id);
const actions=['综合规则','外观覆盖','分类难例','梯度多样性'];
const why=['同时考虑外观代表性、与已标注图像的距离、预计类别稀缺度和分类把握。','在未标注池中优先补充与已有样本差别较大的典型图片。','优先选出临时分类器对前两种类别给出相近概率的图片。','用模型梯度表示候选图，再从中选出变化方向有差异的一批。'];
const features=['剩余轮数占比','已覆盖类别占比','各类数量变异系数','至多一张的类别占比','最小类数量与均值之比','前两类概率差均值','概率差第 15 百分位','最近已标图的平均距离','距离第 85 百分位'];
const methods=['随机抽图','固定规则','随机切换','学习策略'];
function predict(s,w){
  const x=s.map((v,i)=>Math.min(2.5,Math.max(-2.5,(v-w.mean[i])/w.scale[i])));
  const affine=(v,m,b)=>b.map((c,j)=>v.reduce((a,p,i)=>a+p*m[i][j],c));
  const h=affine(x,w.w1,w.b1).map(Math.tanh);
  return affine(h,w.w2,w.b2).map(v=>v*10);
}
let step=1;
function render(){
  const d=db[el('data').value],r=d.runs[el('seed').value],before=r[step-1],after=r[step];
  const y=predict(after.s,d.w),max=Math.max(...y),best=y.indexOf(max);
  if(best!==after.a)throw Error('网络输出与实验记录不一致');
  Array.from(el('steps').children).forEach((b,j)=>{
    b.setAttribute('aria-pressed',String(j+1===step));
    b.innerHTML='<b>第 '+(j+1)+' 轮</b>'+r[j].k+' → '+r[j+1].k+' 张';
  });
  el('decision').textContent='第 '+step+' 轮选用「'+actions[best]+'」，新增 '+(after.k-before.k)+' 张';
  const cov=o=>o.counts.filter(n=>n>0).length;
  el('coverage').textContent='类别覆盖　'+cov(before)+' → '+cov(after)+' / '+d.names.length;
  const lo=Math.min(...y,0),span=Math.max(max,0)-lo||1,zero=-100*lo/span;
  el('values').innerHTML=y.map((v,i)=>'<li class="'+(i===best?'chosen':'')+'">'+(i===best?'✓ ':'')+actions[i]+'<i><span style="left:'+(zero+Math.min(0,100*v/span))+'%;width:'+Math.abs(100*v/span)+'%"></span><u style="left:'+zero+'%"></u></i><em>'+v.toFixed(4)+'</em></li>').join('');
  el('why').textContent=why[best];
  el('inputs').innerHTML=features.map((n,i)=>'<tr><td>'+n+'</td><td>'+after.s[i].toFixed(4)+'</td></tr>').join('');
  el('counts').innerHTML=d.names.map((n,i)=>{const added=after.counts[i]-before.counts[i];return '<tr><td>'+n+'</td><td>'+before.counts[i]+'</td><td>'+(added?'<strong>+'+added+'</strong>':'—')+'</td><td>'+after.counts[i]+'</td></tr>'}).join('');
  el('result').innerHTML=after.acc.length?'<b>该起点的测试准确率 · '+after.k+' 张</b><br>'+after.acc.map((a,i)=>'<span>'+methods[i]+'　'+a.toFixed(2)+'%</span>').join(''):'<small>本轮只记录选图。第 2、4、6 轮结束后可查看该起点四组测试准确率。</small>';
  el('foot').textContent='网络用另一任务的 200 张历史标注训练。浏览器用已存的 9 项状态和 228 个参数重新计算四个 Q 值。选图、标签和测试成绩来自历史实验。第 2 轮为预定主比较，第 4、6 轮属于追加分析。';
}
for(const seed of Object.keys(db.bloodmnist.runs)){const o=document.createElement('option');o.value=seed;o.textContent=seed;el('seed').append(o)}
for(let j=1;j<=6;j++){const b=document.createElement('button');b.onclick=()=>{step=j;render()};el('steps').append(b)}
el('data').onchange=el('seed').onchange=render;
render();
</script>
</html>
