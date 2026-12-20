// Local, dependency-free SVG time series. Does not fetch any external data.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  document.querySelectorAll("[data-history-chart]").forEach(el => {
    const labels = JSON.parse(el.dataset.labels), values = [JSON.parse(el.dataset.pm25), JSON.parse(el.dataset.pm10)];
    if (!labels.length) return;
    const W=850,H=290,left=62,right=26,top=20,bottom=55;
    const finite=values.flat().filter(v=>v!==null && Number.isFinite(v));
    const max=Math.max(5,Math.ceil(Math.max(0,...finite)/5)*5);
    const t=labels.map(d=>Date.parse(d+"T00:00:00Z")/86400000);
    const minT=t[0],maxT=t[t.length-1];
    const x=i=>left+(W-left-right)*(maxT===minT?.5:(t[i]-minT)/(maxT-minT)), y=v=>top+(H-top-bottom)*(1-v/max);
    const svg=document.createElementNS(NS,"svg"); svg.setAttribute("viewBox",`0 0 ${W} ${H}`); svg.setAttribute("aria-hidden","true");
    function node(tag,attrs,txt){const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(txt!==undefined)n.textContent=txt;svg.appendChild(n);return n;}
    for(let i=0;i<=5;i++){const v=max*i/5,yy=y(v);node("line",{x1:left,y1:yy,x2:W-right,y2:yy,stroke:"#304b57","stroke-width":1});node("text",{x:left-10,y:yy+4,fill:"#9fb9c6","font-size":11,"text-anchor":"end"},v.toFixed(0));}
    node("text",{x:10,y:11,fill:"#9fb9c6","font-size":11},"µg/m³");
    const ticks=[...new Set(Array.from({length:Math.min(8,labels.length)},(_,i)=>Math.round(i*(labels.length-1)/Math.max(1,Math.min(8,labels.length)-1))))];
    ticks.forEach(i=>node("text",{x:x(i),y:H-bottom+24,fill:"#9fb9c6","font-size":11,"text-anchor":"middle"},labels[i].slice(5)));
    values.forEach((series,j)=>{
      let d="",prev=null;const color=j===0?"#2fe7c4":"#5ea1ff";
      series.forEach((v,i)=>{if(v===null||!Number.isFinite(v)){prev=null;return;}d+=(prev===null||t[i]-t[prev]>1?"M":"L")+x(i)+","+y(v)+" ";prev=i;});
      node("path",{d,fill:"none",stroke:color,"stroke-width":2.5,"stroke-linecap":"round","stroke-linejoin":"round"});
      series.forEach((v,i)=>{if(v===null||!Number.isFinite(v))return;const point=node("circle",{cx:x(i),cy:y(v),r:3.5,fill:color});const title=document.createElementNS(NS,"title");title.textContent=`${labels[i]} · ${j===0?"PM2.5":"PM10"}: ${v.toFixed(2)} µg/m³`;point.appendChild(title);});
    });
    el.appendChild(svg);
  });
})();
