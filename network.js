export default function({parentElement,data}) {
 const root=parentElement.querySelector('.net');
 root.classList.toggle('dark',data.dark);
 const find=q=>root.querySelector(q),svg=find('svg'),menu=find('select'),slider=find('input'),list=find('.list'),out=find('output');
 const labels={age:'Возраст',sex:'Пол',cp:'Тип боли в груди',trestbps:'Давление в покое',chol:'Холестерин',fbs:'Сахар натощак',restecg:'ЭКГ в покое',thalach:'Максимальный пульс',exang:'Стенокардия при нагрузке',oldpeak:'Депрессия ST',slope:'Наклон ST',ca:'Число окрашенных сосудов',thal:'Результат исследования thal'};
 const fmt=n=>n.toFixed(2).replace('.',',');
 const positions=[[306,195],[402,262],[235,300],[354,368],[176,154],[454,115],[302,55],[82,245],[545,188],[128,364],[490,385],[213,65],[563,308]];
 const palette=data.dark?['#78f0fa','#60d8b8','#c0aaff','#ffac85','#f28db1']:['#12749a','#16826e','#7156bc','#b06518','#bd476a'];
 const color=r=>palette[Math.min(4,Math.floor((r-1)/2.6))];
 const add=(parent,tag,attrs)=>{
   const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
   Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,String(v)));
   parent.append(el);return el
 };
 const before=menu.value;
 menu.replaceChildren(...Object.keys(data.methods).map(s=>new Option(s,s)));
 if(data.methods[before])menu.value=before;
 let picked=null;
 let timer;
 const animate=()=>{
   if(matchMedia('(prefers-reduced-motion: reduce)').matches)return;
   cancelAnimationFrame(timer);
   const canvas=find('canvas'),ctx=canvas.getContext('2d');
   const start=performance.now();
   const dots=Array.from({length:650},(_,i)=>{
     const [x,y]=positions[i%13],t=i*2.39996,r=10+23*Math.sin(i*107)**2;
     const depth=Math.sin(i*121.7);
     return {x:x+Math.cos(t)*r,y:y+Math.sin(t)*r,ox:320+Math.cos(t)*310,oy:230+depth*56+Math.cos(t*3)*52,
             delay:(i%43)/170,size:1.2+depth*.75,color:palette[i%5]};
   });
   const step=now=>{
     const f=(now-start)/1050;
     ctx.clearRect(0,0,640,474);
     for(const d of dots){
       const q=Math.min(1,Math.max(0,f-d.delay)),k=1-(1-q)**3;
       ctx.fillStyle=d.color;ctx.globalAlpha=.78*Math.sin(q*Math.PI);
       ctx.beginPath();ctx.arc(d.ox+(d.x-d.ox)*k,d.oy+(d.y-d.oy)*k,d.size,0,Math.PI*2);ctx.fill();
     }
     if(f<1.26)timer=requestAnimationFrame(step);
     else ctx.clearRect(0,0,640,474);
   };
   timer=requestAnimationFrame(step);
 };
 const draw=()=>{
   const {names,ranks,edges}=data.methods[menu.value];
   const threshold=Number(slider.value), focus=names.indexOf(picked);
   find('header b').textContent=fmt(threshold);
   const visible=edges.filter(([i,j,r])=>Math.abs(r)>=threshold && r!==0);
   const direct=visible.filter(([i,j])=>i===focus||j===focus).sort((a,b)=>Math.abs(b[2])-Math.abs(a[2]));
   const nearby=new Set(direct.flatMap(([i,j])=>[i,j]));
   svg.replaceChildren();list.replaceChildren();
   const select=i=>{picked=names[i]===picked?null:names[i];draw()};
   for(const [i,j,r] of visible){
     const [a,b]=positions[i],[x,y]=positions[j],active=focus===i||focus===j;
     const c=(i+j)%2?0.065:-0.065;
     const path=add(svg,'path',{d:'M'+a+' '+b+' Q'+((a+x)/2+(b-y)*c)+' '+((b+y)/2+(x-a)*c)+' '+x+' '+y,
       fill:'none',stroke:r>0?'var(--line)':'var(--neg)','stroke-width':.55+Math.abs(r)*(active?4:2.2),
       'stroke-dasharray':r<0?'5 5':'none',opacity:focus<0?.23+Math.abs(r)*.58:active?.94:.055});
     add(path,'title',{}).textContent=names[i]+' ↔ '+names[j]+' · ρ '+fmt(r);
   }
   names.forEach((name,i)=>{
     const [x,y]=positions[i],r=7+22*Math.pow((14-ranks[i])/13,1.7),tint=color(ranks[i]);
     const g=add(svg,'g',{transform:'translate('+x+' '+y+')',tabindex:0,role:'button','aria-label':labels[name]+', среднее место '+fmt(ranks[i]),'aria-pressed':focus===i,opacity:focus<0||focus===i||nearby.has(i)?1:.37});
     add(g,'title',{}).textContent=labels[name]+' · '+fmt(ranks[i]);
     add(g,'circle',{r:r+10,fill:tint,opacity:.08});
     add(g,'circle',{r:r+5,fill:tint,opacity:.16,stroke:tint});
     add(g,'circle',{r,fill:tint,stroke:focus===i?'var(--fg)':tint,'stroke-width':focus===i?3:1});
     add(g,'circle',{cx:-r*.25,cy:-r*.3,r:Math.max(1.7,r*.24),fill:'white',opacity:.38});
     add(g,'text',{'text-anchor':'middle',y:r+23}).textContent=name;
     g.onclick=()=>select(i);
     g.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();select(i);svg.querySelectorAll('g')[i].focus()}};
     const btn=document.createElement('button');btn.className='item'+(focus===i?' active':'');btn.setAttribute('aria-pressed',String(focus===i));
     const mark=document.createElement('i');mark.style.background=tint;
     const val=document.createElement('b');val.textContent=fmt(ranks[i]);
     btn.append(mark,document.createTextNode(name),val);
     btn.onclick=()=>{select(i);list.children[i].focus({preventScroll:true})};list.append(btn);
   });
   out.textContent=focus<0?'13 признаков · связей выше порога '+visible.length+'. Выберите узел или строку рейтинга.':
     labels[picked]+' ('+picked+') · место '+fmt(ranks[focus])+' · '+(direct.map(([i,j,r])=>names[i===focus?j:i]+' '+(r>0?'+':'')+fmt(r)).join('  ·  ')||'Нет связей при этом пороге');
 };
 menu.onchange=()=>{draw();animate();if(!matchMedia('(prefers-reduced-motion: reduce)').matches)svg.animate([{opacity:.25,transform:'scale(.96)'},{opacity:1,transform:'none'}],{duration:380,easing:'ease-out'})};
 slider.oninput=draw;find('.reset').onclick=()=>{picked=null;slider.value='0.25';draw()};draw();animate();
 return ()=>cancelAnimationFrame(timer);
}
