const featureLabels = {
  age: 'Возраст',
  sex: 'Пол',
  cp: 'Тип боли в груди',
  trestbps: 'Артериальное давление в покое',
  chol: 'Уровень холестерина',
  fbs: 'Повышенный сахар крови натощак',
  restecg: 'Результат ЭКГ в покое',
  thalach: 'Максимальный пульс при нагрузке',
  exang: 'Стенокардия при нагрузке',
  oldpeak: 'Снижение сегмента ST при нагрузке',
  slope: 'Наклон сегмента ST при нагрузке',
  ca: 'Число крупных сосудов, видимых при обследовании',
  thal: 'Результат исследования кровоснабжения сердца',
};

const methodLabels = {
  MDI: 'По разбиениям в деревьях модели',
  Permutation: 'По падению качества при перемешивании признака',
  'MDI-OOB': 'По прогнозам деревьев на данных вне их обучения',
  Boruta: 'По доле побед над теневыми признаками',
  SHAP: 'По вкладу признака в прогнозы',
};

export default function ({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector('.scene');
  const svg = root.querySelector('svg');
  root.style.background = data.dark ? '#101f35' : '';
  root.style.borderColor = data.dark ? '#314862' : '';
  root.style.color = data.dark ? '#ecf4ff' : '';
  const colors = data.dark ? ['#78aaff','#49dacc','#ffb360','#cf98ff','#ff719c'] : ['#315ce0','#00857c','#ce721d','#9251be','#c24970'];
  const n = data.features.length, m = data.methods.length;
  if(data.manual) root.dataset.selected=data.manual;
  const output = root.querySelector('output');
  const featureLabel = i => featureLabels[data.features[i]] ?? data.features[i];
  const rankLabel = (j, i) =>
    `${methodLabels[data.methods[j]] ?? data.methods[j]} — место ${data.ranks[j][i]} из ${n}`;

  function select(i) {
    root.dataset.selected = data.features[i];
    const title = document.createElement('strong');
    title.textContent = featureLabel(i);
    const ranks = document.createElement('ul');
    data.methods.forEach((_, j) => {
      const row = document.createElement('li');
      row.textContent = rankLabel(j, i);
      ranks.append(row);
    });
    output.replaceChildren(title, ranks);
    svg.querySelectorAll('circle').forEach(el=>{
      const active = Number(el.dataset.index) === i;
      el.setAttribute('r',active ? 7 : 5);
      el.setAttribute('stroke',active ? (data.dark?'white':'#172e56') : (data.dark?'#101f35':'white'));
      el.setAttribute('aria-pressed',String(active));
    });
  }
  const draw = () => {
    svg.replaceChildren();
    const w = Math.max(280, root.clientWidth), h = 500;
    svg.setAttribute('viewBox', '0 0 '+w+' '+h);
    function add(tag,attrs,label) {
      const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
      for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
      if(label) el.textContent=label;
      svg.append(el);
      return el;
    }
    function line(a,b,color,width=1) {
      add('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:color,'stroke-width':width});
    }
    function text([x,y],s,color='#536684',angle=0) {
      add('text',{x,y,fill:data.dark?'#dceaff':color,'font-size':11,'text-anchor':angle?'end':'middle',transform:'rotate('+angle+' '+x+' '+y+')'},s);
    }
    const x = i => 42 + i * (w - 62) / (n - 1);
    const y = rank => 32 + (rank - 1) * (h - 110) / (n - 1);
    text([24,14],'Ранг');
    for(let i=0;i<n;i++){
      line([42,y(i+1)],[w-20,y(i+1)],data.dark?'#304761':'#dce6f3');
      text([20,y(i+1)+4],String(i+1));
      text([x(i)+3,h-60],data.features[i],'#344665',-60);
    }
    const series = data.ranks.map((ranks,j)=>ranks.map((rank,i)=>{
      const tied = data.ranks.map(row=>row[i]).filter(r=>r===rank).length;
      const before = data.ranks.slice(0,j).filter(row=>row[i]===rank).length;
      const offset = (before-(tied-1)/2)*Math.min(11,(x(1)-x(0))/m);
      return [x(i)+offset,y(rank)];
    }));
    series.forEach((points,j)=>{
      // Limit tangents so curves never overshoot the measured ranks.
      const slopes = points.slice(1).map(([x,y],i) =>
        (y-points[i][1])/(x-points[i][0]));
      const tangent = i => {
        const a = slopes[i-1], b = slopes[i];
        if (i === 0) return b;
        if (i === slopes.length) return a;
        return a*b <= 0 ? 0 : 2*a*b/(a+b);
      };
      let d = 'M' + points[0].join(' ');
      points.slice(1).forEach(([x,y],i)=>{
        const [px,py] = points[i], dx = (x-px)/3;
        d += ' C' + [px+dx,py+dx*tangent(i),x-dx,y-dx*tangent(i+1),x,y].join(' ');
      });
      add('path',{d,fill:'none',stroke:colors[j],'stroke-width':2.5,'pointer-events':'none'});
    });
    data.methods.forEach((_,j)=>{
      const points=series[j];
      points.forEach(([cx,cy],i)=>{
        const label = `${featureLabel(i)}. ${rankLabel(j, i)}.`;
        const dot=add('circle',{cx,cy,r:5,fill:colors[j],stroke:'white','stroke-width':1.4,tabindex:0,role:'button','aria-label':label});
        dot.dataset.index=i;
        const show=()=>{dot.setAttribute('r',8);output.textContent=label};
        dot.onfocus=dot.onmouseenter=show;
        dot.onblur=dot.onmouseleave=()=>select(data.features.indexOf(root.dataset.selected));
        dot.onclick=()=>{select(i);setTriggerValue('feature',data.features[i])};
        dot.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();dot.onclick()}};
      });
    });
    select(Math.max(0,data.features.indexOf(root.dataset.selected)));
  };
  const legend=root.querySelector('.legend');
  legend.replaceChildren();
  data.methods.forEach((name,j)=>{
    const item=document.createElement('span');
    item.style.color=colors[j];item.textContent='● '+name;legend.append(item);
  });
  let width=root.clientWidth;
  const observer=new ResizeObserver(()=>{if(root.clientWidth!==width){width=root.clientWidth;draw()}});observer.observe(root);draw();
  return ()=>observer.disconnect();
}
