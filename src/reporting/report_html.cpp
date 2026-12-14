#include "report_internal.h"

#include "baysor/reporting/svg_charts.h"
#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <unordered_map>

namespace baysor::report {

namespace {

const char* kCss = R"CSS(
:root{--fg:#1d2329;--muted:#5b6670;--line:#dfe3e8;--card:#f7f8fa;--accent:#2f6db5}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--fg);margin:0;background:#fff;font-size:14px;line-height:1.45}
header.top{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid var(--line);padding:8px 20px;display:flex;gap:6px 18px;align-items:baseline;flex-wrap:wrap}
header.top b{font-size:16px}
header.top a{color:var(--accent);text-decoration:none;font-size:13px}
header.top{display:block}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
header.top .tab{display:flex;align-items:center;justify-content:center;min-height:44px;padding:7px 14px;border:2px solid var(--accent);border-radius:6px;font-size:15px;font-weight:650;text-align:center}
header.top .tab[aria-selected="true"]{color:#fff;background:var(--accent)}
[hidden]{display:none!important}
.tabpanel{min-width:0}
.section-links{display:flex;flex-wrap:wrap;gap:6px 16px;margin-top:6px}
.section-links a{min-height:30px;align-content:center}
.summary-wrap{padding:0 20px;max-width:1500px}
main{padding:10px 20px 40px;max-width:1500px}
h2{border-bottom:2px solid var(--fg);padding-bottom:3px;margin-top:34px}
h3{margin:18px 0 6px}
/* A figure block: one figure, or a set of figures drawn together, with its
   "How to read" paragraph, its grey note and its controls line, in that order.
   The sticky control rows below are bounded by this block, so they scroll away
   with their section instead of covering the next. */
.fig{position:relative;margin:6px 0 18px;min-width:0}
p.howto{background:#f1f5fa;border-left:3px solid #9db8d6;border-radius:0 4px 4px 0;padding:6px 10px;margin:6px 0 4px;color:var(--fg);font-size:13px}
p.howto b{color:var(--accent)}
p.controls{color:var(--muted);font-size:12.5px;margin:2px 0 8px}
p.controls b{font-weight:600}
p.note,.cap{color:var(--muted);font-size:12.5px;margin:4px 0}
code{overflow-wrap:anywhere;white-space:pre-wrap}
img,svg{max-width:100%}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px;min-width:0;overflow-x:auto}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fill,minmax(min(100%,var(--min,420px)),1fr));align-items:start}
.grid>*{min-width:0}
table.kv{border-collapse:collapse;font-size:13px;width:100%}
table.kv td{padding:2px 14px 2px 0;vertical-align:top;overflow-wrap:anywhere}
table.kv td:first-child{color:var(--muted);width:14em}
.warn{border-radius:6px;padding:8px 12px;margin:6px 0}
.warn.l1{background:#fff6dd;border:1px solid #f0d58a}
.warn.l2{background:#fde8e6;border:1px solid #f1a9a0}
.warn.ok{background:#e9f6ec;border:1px solid #a8d8b3}
details.fold>summary{cursor:pointer;list-style:none;display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;border-bottom:2px solid var(--fg);padding-bottom:3px;margin-top:34px}
details.fold>summary::-webkit-details-marker{display:none}
details.fold>summary h2,details.fold>summary h3{display:inline;border:0;margin:0;padding:0}
details.fold>summary :is(h2,h3)::before{content:"\25B8\00A0";font-size:.8em}
details.fold[open]>summary :is(h2,h3)::before{content:"\25BE\00A0"}
details.fold.sub>summary{border-bottom:1px solid var(--line);margin-top:18px}
details.fold>summary .cap{font-size:13px}
details.fold[open]>summary{margin-bottom:8px}
.ctl{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 8px;margin:8px 0;font-size:13px;position:sticky;top:var(--header-height,120px);z-index:10}
.ctl .grp{display:flex;flex-wrap:wrap;gap:2px 6px;align-items:center}
.ctl .grp>span{color:var(--muted)}
.ctl label{white-space:nowrap;cursor:pointer;display:inline-flex;align-items:center;gap:4px;min-height:30px;padding:0 4px;border-radius:15px}
.ctl label:has(input:checked){background:#e3ecf7}
.ctl input[type=range]{width:90px}
.viewer{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:grab;touch-action:none;user-select:none;-webkit-user-select:none}
.viewer.drag{cursor:grabbing}
.viewer.dark,.layers.dark{background:#000}
.stage{position:absolute;left:0;top:0;transform-origin:0 0}
.stage>img,.stage>svg,.stage>.layers{position:absolute;max-width:none}
.viewer.px img{image-rendering:pixelated}
.mapview .stage>img.map{image-rendering:auto}
.mapview.px .stage>img.map{image-rendering:pixelated}
.vctl{position:absolute;right:8px;top:8px;display:flex;gap:4px;z-index:5}
.vctl button{font-size:15px;min-width:32px;min-height:32px;padding:2px 6px;border:1px solid #bbb;background:#fff;border-radius:4px;cursor:pointer}
.coord{position:absolute;left:8px;bottom:6px;right:8px;font-size:12px;background:rgba(255,255,255,.88);padding:2px 6px;border-radius:3px;z-index:5;pointer-events:none;width:max-content;max-width:calc(100% - 16px)}
.readout{font-size:13px;min-height:2.6em;padding:4px 2px;color:var(--fg)}
svg.boxes rect{fill:none;stroke:#ff2d55;stroke-width:2}
svg.boxes a{cursor:pointer}
svg.boxes text{fill:#ff2d55;font-weight:700;paint-order:stroke;stroke:#fff;font-family:sans-serif}
.layers{position:relative;width:100%;aspect-ratio:1/1;background:#fff;isolation:isolate;cursor:zoom-in;overflow:hidden}
.layers>img,.layers>svg{position:absolute;left:0;top:0;width:100%;height:100%;max-width:none}
.layers.composite>img.stain,.stage.composite>img.stain{mix-blend-mode:screen}
.composite>img.s0{filter:url(#tint0)}.composite>img.s1{filter:url(#tint1)}
.composite>img.s2{filter:url(#tint2)}.composite>img.s3{filter:url(#tint3)}
svg.poly path{fill:none;stroke:#111;stroke-width:1;vector-effect:non-scaling-stroke;stroke-opacity:.85}
.dark svg.poly path,.layers.dark svg.poly path{stroke:#fff}
img.poly{opacity:.85}
.dark img.poly,.layers.dark img.poly{filter:invert(1)}
[id]{scroll-margin-top:calc(var(--header-height,120px) + 12px)}
figure.inset{margin:0}
figure.inset figcaption{font-size:12.5px;margin-top:4px;overflow-wrap:anywhere}
figure.inset figcaption b{color:var(--accent)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 3px 0 1px;vertical-align:-1px}
.mapcard h4,.thumb .t{margin:0 0 4px;font-size:13.5px;font-weight:600}
.mapcard img{display:block;width:100%;height:auto;background:#fff;border:1px solid var(--line)}
.maplegend{display:flex;flex-wrap:wrap;gap:4px 12px;align-items:center;margin:4px 0}
.maplegend>div{max-width:100%}
.thumbs{--min:150px;margin-top:10px}
.thumb{all:unset;box-sizing:border-box;cursor:pointer;display:block;border:2px solid var(--line);border-radius:6px;padding:6px;background:var(--card);min-height:44px}
.thumb.on{border-color:var(--accent)}
.thumb img{display:block;width:100%;height:auto;background:repeating-conic-gradient(#eee 0% 25%,#fff 0% 50%) 50%/10px 10px}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12.5px;margin:4px 0;align-items:center}
#lightbox{position:fixed;inset:0;background:rgba(0,0,0,.75);z-index:100;display:none;align-items:center;justify-content:center}
#lightbox .viewer{width:94vw;height:88vh;background:#fff}
#lightbox .close{position:absolute;right:10px;top:4px;color:#fff;font-size:34px;line-height:1;cursor:pointer;z-index:101;min-width:44px;min-height:44px;text-align:center}
#tip{position:fixed;z-index:200;background:rgba(20,24,28,.92);color:#fff;font-size:12.5px;padding:4px 8px;border-radius:4px;pointer-events:none;display:none;max-width:80vw}
.cbox{position:relative}
.cbox .cctl{display:none;gap:4px;align-items:center;justify-content:flex-end;font-size:12px;color:var(--muted);margin:0 0 2px}
.cbox.ready .cctl{display:flex}
.cbox .cctl .cx{margin-right:auto;font-variant-numeric:tabular-nums}
.cbox .cctl button{font-size:13px;min-width:28px;min-height:26px;padding:1px 7px;border:1px solid #bbb;background:#fff;border-radius:4px;cursor:pointer;line-height:1.1}
.cbox .cctl button:hover{background:#eef3f9}
.cbox .cctl button:active{background:#e3ecf7}
.cbox svg.chart.ready{cursor:crosshair;touch-action:pan-y;user-select:none;-webkit-user-select:none}
#ctip{position:fixed;z-index:201;background:rgba(20,24,28,.92);color:#fff;font-size:12.5px;padding:5px 8px;border-radius:4px;pointer-events:none;display:none;max-width:80vw}
#ctip .h{color:#c9d4de;margin-bottom:2px}
#ctip .rows{display:grid;grid-template-columns:auto auto;column-gap:10px}
#ctip .n{white-space:nowrap}
#ctip .v{text-align:right;font-variant-numeric:tabular-nums}
img.plain{max-width:100%;border:1px solid var(--line)}
.gene-manifold .mf-bar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;justify-content:space-between;margin:2px 0 8px}
.gene-manifold .mf-tabs{display:flex;flex-wrap:wrap;gap:2px 12px;align-items:center;font-size:13px}
.gene-manifold .mf-tabs label{display:inline-flex;align-items:center;gap:4px;min-height:30px;cursor:pointer}
.gene-manifold .mf-reset{font-size:13px;min-width:64px;min-height:30px;padding:2px 10px;border:1px solid #bbb;background:#fff;border-radius:4px;cursor:pointer}
.gene-manifold .mf-reset:hover{background:#eef3f9}
.gene-manifold .mf-wrap{position:relative;width:100%;height:clamp(340px,55vh,560px);border:1px solid var(--line);border-radius:6px;background:#fff;overflow:hidden}
.gene-manifold .mf-canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab;user-select:none;-webkit-user-select:none}
.gene-manifold .mf-canvas:active{cursor:grabbing}
.gene-manifold .mf-tip{position:absolute;z-index:6;display:none;max-width:80%;background:rgba(20,24,28,.94);color:#fff;font-size:12.5px;line-height:1.35;padding:5px 8px;border-radius:4px;pointer-events:none;white-space:pre-line}
.gene-manifold .mf-tip.on{display:block}
.gene-manifold .mf-legend{display:none;flex-wrap:wrap;gap:4px 12px;font-size:12.5px;margin-top:6px;align-items:center}
.gene-manifold.cluster .mf-legend{display:flex}
@media (max-width:700px){
 header.top{padding:6px 10px}
 header.top .tab{font-size:13px;padding:6px 8px;flex:1 1 100px}
 .summary-wrap{padding:0 10px}
 main{padding:6px 10px 30px}
 h2{font-size:1.25em;margin-top:26px}
 .ctl{position:static}
 table.kv td:first-child{width:auto;min-width:6.5em}
 table.kv td{padding-right:8px}
 .viewer{height:min(62vh,520px) !important}
 #lightbox .viewer{height:80vh !important}
 .gene-manifold .mf-wrap{height:min(62vh,520px)}
}
@media (pointer:coarse){
 .ctl label{min-height:40px;padding:0 8px}
 .ctl input[type=radio],.ctl input[type=checkbox]{width:20px;height:20px}
 .vctl button{min-width:40px;min-height:40px;font-size:18px}
 .cbox .cctl button{min-width:40px;min-height:40px;font-size:16px}
 header.top a{display:inline-flex;align-items:center;min-height:44px;padding:0 6px}
}
)CSS";

const char* kScript = R"JS(
(function(){
'use strict';
// ---- deep links. Chromium scrolls the document to the fragment before the
// first paint, and a big report has not painted that region yet: the page
// stays blank until something forces a repaint. So the hash is taken out of
// the URL before any section id exists (the parser never scrolls), the page
// paints from the top, and the target is scrolled into view afterwards. The
// hash is put back, so the link, the back button and a copy of the address
// still name the section.
var deepLink=window.__baysorDeepLink||'';
var userMoved=false;
function openFolds(el){ for(var d=el.closest&&el.closest('details');d;d=d.parentElement&&d.parentElement.closest('details')) d.open=true; }
function goTo(id,updateUrl){ if(!id) return; var el=document.getElementById(id); if(!el) return;
  var panel=el.closest('.tabpanel'); if(panel) selectTab(panel.id,false);
  openFolds(el); relayout(); el.scrollIntoView({block:'start'});
  if(updateUrl) history.replaceState(null,'',location.pathname+location.search+'#'+encodeURIComponent(id)); }
// Fonts and lazy images can move the target after the first scroll: correct
// the position once, unless the reader has already panned or scrolled.
function settle(id){ if(!id||userMoved) return; var el=document.getElementById(id); if(!el) return;
  var want=parseFloat(getComputedStyle(el).scrollMarginTop)||0;
  if(Math.abs(el.getBoundingClientRect().top-want)>8) el.scrollIntoView({block:'start'}); }
// 600 ms: Chromium snapshots a file:// page about 0.1 s after load (headless
// --screenshot, a phone that restores a tab), and a scroll applied just
// before that snapshot leaves the new region unpainted (a blank image). By
// 600 ms the page has painted and the jump repaints in time.
if(deepLink) addEventListener('load',function(){
  setTimeout(function(){ goTo(deepLink,true); setTimeout(function(){ settle(deepLink); },500); },600); });
['wheel','pointerdown','keydown','touchstart'].forEach(function(t){
  addEventListener(t,function(){ userMoved=true; },{passive:true,once:true}); });
// ---- lazy images: <img data-src> gets its src when shown; big hidden layers drop it again
function load(el){ if(el.tagName!=='IMG'||el.getAttribute('src')) return;
  var source=el.dataset.imageRef?document.querySelector('[data-image-id="'+el.dataset.imageRef+'"]'):el;
  var uri=source&&(source.dataset.src||source.getAttribute('src')); if(uri) el.setAttribute('src',uri); }
function visible(el){ return !!el.getClientRects().length; }
function show(el,on){ el.style.display=on?'':'none'; if(on&&visible(el)) load(el);
  else if(!on&&el.classList.contains('big')&&(el.dataset.src||el.dataset.imageRef)) el.removeAttribute('src'); }
// Size-dependent work runs after a tab/section is shown, never against a zero
// rectangle. SVG charts use viewBox coordinates and measure on each gesture.
function relayout(){
  var top=document.querySelector('header.top');
  document.documentElement.style.setProperty('--header-height',(top?top.offsetHeight:0)+'px');
  document.querySelectorAll('main .viewer').forEach(function(v){ if(visible(v)) initViewer(v); });
  document.querySelectorAll('img[data-src],img[data-image-ref]').forEach(function(img){ if(visible(img)) load(img); });
  stickies();
}
function selectTab(id,updateUrl){
  var panel=document.getElementById(id); if(!panel||!panel.classList.contains('tabpanel')) return;
  document.querySelectorAll('.tabpanel').forEach(function(p){ p.hidden=p!==panel; });
  document.querySelectorAll('header [data-tab]').forEach(function(n){ n.hidden=n.dataset.tab!==id; });
  document.querySelectorAll('.tab').forEach(function(t){ t.setAttribute('aria-selected',String(t.getAttribute('aria-controls')===id)); });
  hideTip(); var ct=document.getElementById('ctip'); if(ct) ct.style.display='none';
  relayout();
  if(updateUrl) history.replaceState(null,'',location.pathname+location.search+'#'+id);
}
// ---- tooltips for SVG <title> elements and read-outs (tap on phones, hover on desktop)
var tip;
function showTip(text,x,y){ if(!tip){tip=document.createElement('div'); tip.id='tip'; document.body.appendChild(tip);} tip.textContent=text; tip.style.display='block';
  var w=tip.offsetWidth, h=tip.offsetHeight; tip.style.left=Math.max(4,Math.min(innerWidth-w-4,x+10))+'px'; tip.style.top=Math.max(4,Math.min(innerHeight-h-4,y-h-10))+'px'; }
function hideTip(){ if(tip) tip.style.display='none'; }
// ---- palettes for reading map values back from the images
var PAL=null, INV={};
function inv(kind){ if(!PAL){ var el=document.querySelector('script.palettes'); PAL=el?JSON.parse(el.textContent):{}; }
  if(!INV[kind]){ var m=new Map(); (PAL[kind]||[]).forEach(function(c,i){ m.set(c[0]+','+c[1]+','+c[2], i); }); INV[kind]=m; } return INV[kind]; }
var pixCache=new Map();
function pixel(img,x,y){ if(!img.getAttribute('src')){ load(img); return null; } if(!img.complete||!img.naturalWidth) return null;
  var d=pixCache.get(img); if(!d){ var c=document.createElement('canvas'); c.width=img.naturalWidth; c.height=img.naturalHeight;
    var g=c.getContext('2d',{willReadFrequently:true}); g.drawImage(img,0,0); d=g.getImageData(0,0,c.width,c.height); pixCache.set(img,d);
    if(pixCache.size>6) pixCache.delete(pixCache.keys().next().value); }
  x=Math.min(d.width-1,Math.max(0,x)); y=Math.min(d.height-1,Math.max(0,y)); var i=(y*d.width+x)*4; return [d.data[i],d.data[i+1],d.data[i+2],d.data[i+3]]; }
function hit(imgs,sx,sy){ for(var i=0;i<imgs.length;i++){ var m=imgs[i], x=+m.dataset.x, y=+m.dataset.y, w=+m.dataset.w, h=+m.dataset.h;
  if(sx>=x&&sy>=y&&sx<x+w&&sy<y+h){ load(m); return {img:m, px:Math.floor((sx-x)/w*(m.naturalWidth||1)), py:Math.floor((sy-y)/h*(m.naturalHeight||1))}; } } return null; }
function fmtv(v){ if(!isFinite(v)) return 'NA'; var a=Math.abs(v); return a>=1000?Math.round(v).toLocaleString():(a>=100?v.toFixed(0):v.toPrecision(3)); }
function readout(v,sx,sy,retry){
  var st=v.querySelector('.stage'), out=document.getElementById(v.id+'-ro')||v.querySelector('.coord'); if(!out) return '';
  var um='x '+(+st.dataset.x0+sx*st.dataset.p).toFixed(1)+', y '+(+st.dataset.y0+sy*st.dataset.p).toFixed(1)+' µm';
  var text=um, pending=false;
  var vis=[].filter.call(st.querySelectorAll('img.map'),function(m){return m.style.display!=='none';});
  var keys=[]; vis.forEach(function(m){ if(keys.indexOf(m.dataset.k)<0) keys.push(m.dataset.k); });
  keys.forEach(function(k){
    var meta=v.querySelector('.mapmeta[data-k="'+k+'"]'); if(!meta) return;
    var h=hit(vis.filter(function(m){return m.dataset.k===k;}),sx,sy); if(!h) return;
    var p=pixel(h.img,h.px,h.py); if(!p){ pending=true; return; }
    var t=meta.dataset.title+': ';
    if(p[3]===0) t+='outside tissue';
    else { var idx=inv(meta.dataset.pal).get(p[0]+','+p[1]+','+p[2]);
      if(idx===undefined) t+='?'; else if(idx===254) t+='too little support';
      else if(meta.dataset.pal==='c') t+='cluster '+(idx+1);
      else t+=fmtv(+meta.dataset.lo+(meta.dataset.hi-meta.dataset.lo)*idx/253)+(meta.dataset.unit||'');
      var sk=meta.dataset.sup, sm=sk&&v.querySelector('.supmeta[data-sup="'+sk+'"]');
      if(sm){ var hs=hit(st.querySelectorAll('img.sup[data-sup="'+sk+'"]'),sx,sy); var q=hs&&pixel(hs.img,hs.px,hs.py);
        if(q){ var n=Math.pow(10,q[0]/253*Math.log10(1+(+sm.dataset.nmax)))-1; t+=' · '+(sk==='cell'?'n_eff '+n.toFixed(1):'≈ '+fmtv(Math.round(n)))+' '+sm.dataset.label; }
        else pending=true; } }
    text=t+' · '+um;
  });
  out.textContent=text;
  retry=retry||0; if(pending && retry<4) setTimeout(function(){ readout(v,sx,sy,retry+1); },300*(retry+1));
  return text;
}
// ---- pan / pinch / wheel / double-tap viewer (Pointer Events)
function initViewer(v){
  if(v._init){ v._fit(); return; } v._init=true;
  var st=v.querySelector('.stage'), s=1, tx=0, ty=0, ptrs=new Map(), g=null, moved=false, lastTap=0, downLink=null;
  var labels=st.querySelectorAll('svg.boxes text'), rects=st.querySelectorAll('svg.boxes rect');
  function W(){return +st.dataset.w;} function H(){return +st.dataset.h;}
  function apply(){ st.style.transform='translate('+tx+'px,'+ty+'px) scale('+s+')'; v.classList.toggle('px',s>=2);
    labels.forEach(function(t){ t.setAttribute('font-size',(15/s).toFixed(2)); t.setAttribute('stroke-width',(3/s).toFixed(2)); });
    rects.forEach(function(r){ r.style.strokeWidth=(2/s).toFixed(3); }); }
  function fit(){ var r=v.getBoundingClientRect(); if(!r.width||!r.height) return; s=Math.min(r.width/W(),r.height/H()); tx=(r.width-W()*s)/2; ty=(r.height-H()*s)/2; apply(); }
  function zoomAt(f,cx,cy){ var ns=Math.min(Math.max(s*f,0.02),64); tx=cx-(cx-tx)*ns/s; ty=cy-(cy-ty)*ns/s; s=ns; apply(); }
  function rel(e){ var r=v.getBoundingClientRect(); return {x:e.clientX-r.left,y:e.clientY-r.top}; }
  function start(){ var p=Array.from(ptrs.values());
    if(p.length===1) g={t:'pan',p0:p[0],tx:tx,ty:ty};
    else if(p.length>=2){ var a=p[0],b=p[1]; g={t:'pinch',d0:Math.hypot(a.x-b.x,a.y-b.y)||1,m0:{x:(a.x+b.x)/2,y:(a.y+b.y)/2},s:s,tx:tx,ty:ty}; } }
  v._fit=fit;
  v.addEventListener('wheel',function(e){ e.preventDefault(); var p=rel(e); zoomAt(Math.exp(-e.deltaY*0.0015),p.x,p.y); },{passive:false});
  v.addEventListener('pointerdown',function(e){ if(e.target.closest('.vctl')) return; if(e.pointerType==='mouse'&&e.target.closest('a')) return;
    // The captured pointer is delivered to the viewer, so the click never
    // reaches an inset box link on touch: remember the box under the finger.
    downLink=e.target.closest&&e.target.closest('svg.boxes a');
    try{ v.setPointerCapture(e.pointerId); }catch(_){}
    if(ptrs.size===0) moved=false; ptrs.set(e.pointerId,rel(e)); start(); v.classList.add('drag'); });
  v.addEventListener('pointermove',function(e){
    if(!ptrs.has(e.pointerId)){ if(e.pointerType==='mouse'){ var q=rel(e); readout(v,(q.x-tx)/s,(q.y-ty)/s); } return; }
    ptrs.set(e.pointerId,rel(e)); var p=Array.from(ptrs.values());
    if(g&&g.t==='pan'&&p.length===1){ var dx=p[0].x-g.p0.x, dy=p[0].y-g.p0.y; if(Math.abs(dx)+Math.abs(dy)>8) moved=true; if(moved){ tx=g.tx+dx; ty=g.ty+dy; apply(); } }
    else if(g&&g.t==='pinch'&&p.length>=2){ moved=true; var a=p[0],b=p[1], m={x:(a.x+b.x)/2,y:(a.y+b.y)/2};
      var ns=Math.min(Math.max(g.s*Math.hypot(a.x-b.x,a.y-b.y)/g.d0,0.02),64), sx=(g.m0.x-g.tx)/g.s, sy=(g.m0.y-g.ty)/g.s;
      s=ns; tx=m.x-sx*s; ty=m.y-sy*s; apply(); } });
  function up(e){ if(!ptrs.has(e.pointerId)) return; var pan=g&&g.t==='pan'; ptrs.delete(e.pointerId);
    if(ptrs.size>0){ start(); return; } v.classList.remove('drag'); g=null;
    var link=downLink; downLink=null;
    if(!pan||moved||e.type==='pointercancel') return;
    var now=Date.now(), q=rel(e);
    if(e.pointerType!=='mouse'&&now-lastTap<350){ lastTap=0; fit(); return; }
    lastTap=now;
    var a=link||(e.target.closest&&e.target.closest('svg.boxes a'));
    if(a){ location.hash=a.getAttribute('href'); return; }
    var t=readout(v,(q.x-tx)/s,(q.y-ty)/s); if(e.pointerType!=='mouse'&&t) showTip(t,e.clientX,e.clientY); }
  v.addEventListener('pointerup',up); v.addEventListener('pointercancel',up);
  v.addEventListener('dblclick',function(e){ if(e.target.closest('.vctl')) return; var p=rel(e); zoomAt(2,p.x,p.y); });
  v.querySelectorAll('[data-zoom]').forEach(function(b){ b.addEventListener('click',function(e){ e.stopPropagation(); var r=v.getBoundingClientRect(); var z=b.dataset.zoom; if(z==='fit') fit(); else zoomAt(+z,r.width/2,r.height/2); }); });
  fit();
}
// ---- layer controls: radio = one layer of a group, checkbox = toggle, range = opacity
function applyCtl(ctl){
  var scopes=document.querySelectorAll(ctl.dataset.scope);
  ctl.querySelectorAll('input').forEach(function(inp){
    scopes.forEach(function(sc){
      if(inp.type==='radio'&&inp.checked){
        sc.querySelectorAll('[data-g="'+inp.dataset.g+'"]').forEach(function(el){ show(el, el.dataset.k===inp.value || (inp.value==='all' && 'all' in el.dataset)); });
        if(inp.dataset.g==='bg'){ var dark=inp.value!=='none', comp=inp.value==='all';
          (sc.matches('.viewer,.layers')?[sc]:[]).concat([].slice.call(sc.querySelectorAll('.viewer,.layers'))).forEach(function(el){ el.classList.toggle('dark',dark); el.classList.toggle('composite',comp); });
          sc.querySelectorAll('.stage').forEach(function(el){ el.classList.toggle('composite',comp); }); }
        if(inp.dataset.g==='map') document.querySelectorAll('.thumb[data-view]').forEach(function(t){ if(sc.id===t.dataset.view) t.classList.toggle('on',t.dataset.k===inp.value); });
      } else if(inp.type==='checkbox'){
        sc.querySelectorAll('[data-g="'+inp.dataset.g+'"]').forEach(function(el){ show(el,inp.checked); });
      } else if(inp.type==='range'){
        sc.querySelectorAll('[data-g="'+inp.dataset.op+'"]').forEach(function(el){ el.style.opacity=inp.value/100; });
      }
    });
  });
}
function openBox(layers){
  var m=document.getElementById('lightbox'); var v=m.querySelector('.viewer'); var st=v.querySelector('.stage');
  var w=+layers.dataset.w, h=+layers.dataset.h; st.innerHTML=''; var c=layers.cloneNode(true);
  c.style.width=w+'px'; c.style.height=h+'px'; c.style.cursor='inherit'; c.style.left='0'; c.style.top='0'; st.appendChild(c);
  st.dataset.w=w; st.dataset.h=h; st.dataset.x0=layers.dataset.x0; st.dataset.y0=layers.dataset.y0; st.dataset.p=layers.dataset.p;
  m.style.display='flex'; initViewer(v);
}
// Sticky control rows stick while their own figure is on screen. The sticky
// box ends with the figure, but the last part of the row would still peek out
// from under the sticky header; hide it as soon as the figure has scrolled
// past, and show it again on the way back.
function stickies(){
  document.querySelectorAll('main .ctl').forEach(function(c){
    if(getComputedStyle(c).position!=='sticky'){ c.style.visibility=''; return; }
    var p=c.parentElement.getBoundingClientRect(), top=parseFloat(getComputedStyle(c).top)||0;
    c.style.visibility=(p.bottom<top+c.offsetHeight+2)?'hidden':'';
  });
}
function openFold(){ var id=decodeURIComponent(location.hash.slice(1));
  var el=id&&document.getElementById(id); if(el) openFolds(el); }
addEventListener('hashchange',function(){ openFold(); goTo(decodeURIComponent(location.hash.slice(1)),false); });
document.addEventListener('DOMContentLoaded',function(){
  document.querySelectorAll('header.top a[href^="#"]').forEach(function(a){ a.addEventListener('click',function(e){
    e.preventDefault(); var id=a.getAttribute('href').slice(1);
    if(a.classList.contains('tab')){ selectTab(id,true); scrollTo(0,0); }
    else goTo(id,true); }); });
  document.querySelectorAll('details.fold').forEach(function(d){ d.addEventListener('toggle',function(){ if(d.open) relayout(); }); });
  document.querySelectorAll('.ctl').forEach(function(ctl){ applyCtl(ctl); ctl.addEventListener('change',function(){ applyCtl(ctl); }); ctl.addEventListener('input',function(e){ if(e.target.type==='range') applyCtl(ctl); }); });
  relayout();
  document.querySelectorAll('figure.inset .layers').forEach(function(l){ l.addEventListener('click',function(){ openBox(l); }); });
  document.querySelectorAll('.thumb[data-view]').forEach(function(t){ t.addEventListener('click',function(){
    var r=document.querySelector('input[name="'+t.dataset.view+'-map"][value="'+t.dataset.k+'"]'); if(!r) return;
    r.checked=true; r.dispatchEvent(new Event('change',{bubbles:true}));
    var v=document.getElementById(t.dataset.view); var b=v.getBoundingClientRect(); if(b.top<0||b.bottom>innerHeight) v.scrollIntoView({block:'center'}); }); });
  var m=document.getElementById('lightbox');
  if(m){ m.querySelector('.close').addEventListener('click',function(){ m.style.display='none'; });
    document.addEventListener('keydown',function(e){ if(e.key==='Escape') m.style.display='none'; }); }
  document.addEventListener('click',function(e){ var t=e.target.closest&&e.target.closest('svg.chart rect,svg.chart circle,svg.chart polyline');
    var ti=t&&t.querySelector('title'); if(ti) showTip(ti.textContent,e.clientX,e.clientY); else if(!e.target.closest('.viewer')) hideTip(); });
  document.addEventListener('scroll',hideTip,{passive:true});
  addEventListener('resize',function(){ relayout(); var v=document.querySelector('#lightbox .viewer'); if(v&&visible(v)&&v._fit) v._fit(); });
  document.addEventListener('scroll',stickies,{passive:true});
  stickies();
});
})();
)JS";

const char* kChartScript = R"JS(
(function(){
'use strict';
// Interactive line charts. The C++ renderer writes the plotted series into the
// chart wrapper as JSON; this adds a crosshair tooltip and an x-axis zoom that
// rescales the y axis, in place, on the static SVG. Without JavaScript the
// static SVG stays as drawn by the renderer.
var NS='http://www.w3.org/2000/svg', UID=0, TIP=null;
function hideTip(){ if(TIP) TIP.style.display='none'; }
function sig3(v){ return String(+v.toPrecision(3)); }
// Same rules as format_number() in svg_charts.cpp, so tooltips read like the axes.
function fnum(v){ if(!isFinite(v)) return 'NA'; var a=Math.abs(v);
  if(a>=1e6) return sig3(v/1e6)+'M';
  if(a>=1e4) return sig3(v/1e3)+'k';
  if(a>=100||v===Math.floor(v)) return v.toFixed(0);
  return sig3(v); }
// Port of nice_ticks() from svg_charts.cpp.
function nice(lo,hi,target){ var t=[]; if(!isFinite(lo)||!isFinite(hi)) return t;
  if(hi<=lo){ t.push(lo); return t; }
  var raw=(hi-lo)/Math.max(1,target||5), mag=Math.pow(10,Math.floor(Math.log10(raw))), r=raw/mag;
  var step=(r<1.5?1:r<3?2:r<7?5:10)*mag;
  for(var v=Math.ceil(lo/step-1e-9)*step; v<=hi+step*1e-9; v+=step) t.push(Math.abs(v)<step*1e-9?0:v);
  return t; }
function tipBox(){ if(!TIP){ TIP=document.createElement('div'); TIP.id='ctip'; document.body.appendChild(TIP); } return TIP; }
function showTip(cx,cy,head,rows){
  var t=tipBox(); t.textContent='';
  var h=document.createElement('div'); h.className='h'; h.textContent=head; t.appendChild(h);
  var g=document.createElement('div'); g.className='rows';
  for(var i=0;i<rows.length;i++){
    var a=document.createElement('div'); a.className='n';
    var sw=document.createElement('span'); sw.className='sw'; sw.style.background=rows[i].c; a.appendChild(sw);
    a.appendChild(document.createTextNode(rows[i].n));
    var v=document.createElement('div'); v.className='v'; v.textContent=rows[i].v;
    g.appendChild(a); g.appendChild(v);
  }
  t.appendChild(g); t.style.display='block';
  var w=t.offsetWidth, hh=t.offsetHeight;
  var left=Math.max(4,Math.min(innerWidth-w-4,cx+12)), top=cy-hh-12;
  if(top<4) top=Math.min(innerHeight-hh-4,cy+16);
  t.style.left=left+'px'; t.style.top=top+'px';
}
function initChart(box){
  var svg=box.querySelector('svg.chart'); if(!svg) return;
  var D; try{ D=JSON.parse(box.getAttribute('data-chart')||'null'); }catch(e){ return; }
  if(!D||!D.s||!D.s.length||!D.px||!D.px.length) return;
  var ml=+D.px[0], mt=+D.px[1], pw=+D.px[2], ph=+D.px[3];
  var vb=(svg.getAttribute('viewBox')||'').split(/[ ,]+/).map(Number);
  var VW=vb[2]>0?vb[2]:(ml+pw), VH=vb[3]>0?vb[3]:(mt+ph);
  var LOG=!!D.lg, L10=!!D.lg10, LF=+D.fl||1e-12, X0=+D.x0, X1=+D.x1, XS=(X1>X0?X1-X0:1);
  var full=[X0,X1], dom=[X0,X1], yt0=0, yt1=1;
  function ty(v){ if(L10) return Math.log10(Math.max(+v,LF)); return LOG?Math.log10(1+Math.max(0,v)):v; }
  function unty(t){ if(L10) return Math.pow(10,t); return LOG?Math.pow(10,t)-1:t; }
  function resetY(){ yt0=ty(+D.y0); yt1=ty(+D.y1); if(!(yt1>yt0)){ yt0=Math.min(0,yt0); yt1=yt0+1; } }
  resetY();
  var ser=D.s.map(function(s){ return {x:(s.x||D.x||[]), y:s.y||[], c:s.c||'#2f6db5', n:s.n||D.yl||'value'}; });
  var ref=ser[0]; for(var q=1;q<ser.length;q++) if(ser[q].x.length>ref.x.length) ref=ser[q];
  var grid=svg.querySelector('g.cg'), labs=svg.querySelector('g.cl'), polys=svg.querySelectorAll('polyline.ser');
  if(!grid||!labs||!polys.length) return;
  // Clip the series to the plot so a zoomed or reset chart never draws over
  // the axes; keep the legend outside the clipped group.
  var uid='cz'+(++UID), defs=document.createElementNS(NS,'defs');
  defs.innerHTML='<clipPath id="'+uid+'"><rect x="'+ml+'" y="'+mt+'" width="'+pw+'" height="'+ph+'"/></clipPath>';
  svg.insertBefore(defs,svg.firstChild);
  var clip=document.createElementNS(NS,'g');
  clip.setAttribute('clip-path','url(#'+uid+')');
  svg.insertBefore(clip,polys[0]);
  var band=null, bandLabel=null;
  if(D.b&&D.b.length>=2){
    band=document.createElementNS(NS,'rect');
    band.setAttribute('fill','#f28e2b'); band.setAttribute('fill-opacity','0.10');
    band.setAttribute('stroke','#f28e2b'); band.setAttribute('stroke-opacity','0.35');
    band.setAttribute('y',mt); band.setAttribute('height',ph); band.setAttribute('pointer-events','none');
    clip.appendChild(band);
    if(D.b[2]){ bandLabel=document.createElementNS(NS,'text'); bandLabel.setAttribute('text-anchor','middle');
      bandLabel.setAttribute('font-size','10'); bandLabel.setAttribute('fill','#9a5b13');
      bandLabel.setAttribute('pointer-events','none'); bandLabel.textContent=D.b[2]; clip.appendChild(bandLabel); }
  }
  for(var i=0;i<polys.length;i++){ var ti=polys[i].querySelector('title'); if(ti) polys[i].removeChild(ti); clip.appendChild(polys[i]); }
  var sel=document.createElementNS(NS,'rect');
  sel.setAttribute('fill','#2f6db5'); sel.setAttribute('fill-opacity','0.12'); sel.setAttribute('stroke','#2f6db5');
  sel.setAttribute('pointer-events','none'); sel.setAttribute('y',mt); sel.setAttribute('height',ph);
  sel.style.display='none'; clip.appendChild(sel);
  var cross=document.createElementNS(NS,'g'); cross.setAttribute('pointer-events','none'); cross.style.display='none';
  var cxl=document.createElementNS(NS,'line');
  cxl.setAttribute('stroke','#555'); cxl.setAttribute('stroke-width','1'); cxl.setAttribute('stroke-dasharray','3 3');
  cxl.setAttribute('y1',mt); cxl.setAttribute('y2',mt+ph); cross.appendChild(cxl);
  var dots=document.createElementNS(NS,'g'); cross.appendChild(dots);
  svg.appendChild(cross);
  function fx(v){ return v.toFixed(1); }
  function sx(v){ return ml+(dom[1]>dom[0]?(v-dom[0])/(dom[1]-dom[0]):0.5)*pw; }
  function sy(t){ return mt+ph-(yt1>yt0?(t-yt0)/(yt1-yt0):0.5)*ph; }
  function syv(v){ return sy(Math.min(ty(v),yt1)); }
  function valAt(u){ return dom[0]+(u-ml)/pw*(dom[1]-dom[0]); }
  function ux(clientX){ var r=svg.getBoundingClientRect(); return (clientX-r.left)*(VW/(r.width||VW)); }
  function uy(clientY){ var r=svg.getBoundingClientRect(); return (clientY-r.top)*(VH/(r.height||VH)); }
  function yTicks(){ if(L10){ var t=[], e0=Math.ceil(yt0-1e-9), e1=Math.floor(yt1+1e-9);
      for(var e=e0;e<=e1;e++) t.push(e); return t; }
    if(!LOG) return nice(yt0,yt1,5);
    var t=[],p=1; for(;Math.log10(1+p)<=yt1+1e-9;p*=10) t.push(Math.log10(1+p));
    if(yt0<=1e-9) t.unshift(0); return t; }
  function points(s){
    var lo=-1, hi=-1, i;
    for(i=0;i<s.x.length;i++) if(s.x[i]>=dom[0]){ lo=i; break; }
    for(i=s.x.length-1;i>=0;i--) if(s.x[i]<=dom[1]){ hi=i; break; }
    if(lo<0||hi<0||hi<lo) return '';
    var a=Math.max(0,lo-1), b=Math.min(s.x.length-1,hi+1), out=[];
    for(i=a;i<=b;i++) if(isFinite(s.y[i])) out.push(fx(sx(s.x[i]))+','+fx(syv(s.y[i])));
    return out.join(' ');
  }
  function draw(){
    var xt=nice(dom[0],dom[1],5), yt=yTicks(), g='', l='', i, y;
    for(i=0;i<yt.length;i++){ y=sy(yt[i]);
      g+='<line x1="'+fx(ml)+'" x2="'+fx(ml+pw)+'" y1="'+fx(y)+'" y2="'+fx(y)+'"/>'; }
    for(i=0;i<xt.length;i++) l+='<text x="'+fx(sx(xt[i]))+'" y="'+fx(mt+ph+14)+'" text-anchor="middle">'+fnum(xt[i])+'</text>';
    for(i=0;i<yt.length;i++) l+='<text x="'+fx(ml-4)+'" y="'+fx(sy(yt[i])+4)+'" text-anchor="end">'+fnum(unty(yt[i]))+'</text>';
    grid.innerHTML=g; labs.innerHTML=l;
    if(band){
      var ba=Math.max(X0,D.b[0]), bb=Math.min(X1,D.b[1]);
      if(bb>ba&&bb>=dom[0]&&ba<=dom[1]){
        var bx0=sx(Math.max(ba,dom[0])), bx1=sx(Math.min(bb,dom[1]));
        band.setAttribute('x',fx(bx0)); band.setAttribute('width',fx(Math.max(0,bx1-bx0))); band.style.display='';
        if(bandLabel){ bandLabel.setAttribute('x',fx((bx0+bx1)/2)); bandLabel.setAttribute('y',fx(mt+11)); bandLabel.style.display=''; }
      } else { band.style.display='none'; if(bandLabel) bandLabel.style.display='none'; }
    }
    for(i=0;i<polys.length&&i<ser.length;i++) polys[i].setAttribute('points',points(ser[i]));
  }
  function label(){ var c=box.querySelector('.cx'); if(c) c.textContent=fnum(dom[0])+'–'+fnum(dom[1]); }
  // Fit the y axis to the points inside the x range (dropping the y_max cut of
  // the full view, which only exists to keep the early iterations readable).
  function rescaleY(){
    if(dom[1]-dom[0]>=XS*(1-1e-9)){ resetY(); return; }
    var lo=Infinity, hi=-Infinity;
    for(var k=0;k<ser.length;k++){ var s=ser[k];
      for(var i=0;i<s.x.length;i++) if(s.x[i]>=dom[0]&&s.x[i]<=dom[1]&&isFinite(s.y[i])){
        var t=ty(s.y[i]); if(t<lo) lo=t; if(t>hi) hi=t; } }
    if(!isFinite(lo)) return;
    var a=Math.min(0,lo), b=hi>a?hi+0.05*(hi-a):a+1;
    yt0=a; yt1=b;
  }
  var MIN=Math.max(XS/200,1e-9);
  function setDom(a,b){
    if(!(b>a)) return;
    if(b-a<MIN){ var c=(a+b)/2; a=c-MIN/2; b=c+MIN/2; }
    if(a<X0){ b+=X0-a; a=X0; }
    if(b>X1){ a-=b-X1; b=X1; }
    a=Math.max(a,X0); b=Math.min(b,X1);
    if(!(b>a)) return;
    dom=[a,b]; rescaleY(); draw(); label(); hideCross(); hideTip();
  }
  function reset(){ dom=[X0,X1]; resetY(); draw(); label(); hideCross(); hideTip(); }
  function hideCross(){ cross.style.display='none'; }
  function nearest(s,v){ var best=-1, bd=Infinity; for(var i=0;i<s.x.length;i++){ var d=Math.abs(s.x[i]-v); if(d<bd){ bd=d; best=i; } } return best; }
  function hover(cx,cy){
    var u=ux(cx), w=uy(cy);
    if(u<ml-1||u>ml+pw+1||w<mt-1||w>mt+ph+1){ hideCross(); hideTip(); return; }
    var v=valAt(Math.max(ml,Math.min(ml+pw,u)));
    var i=nearest(ref,v); if(i<0||ref.x[i]<dom[0]||ref.x[i]>dom[1]){ hideCross(); hideTip(); return; }
    var xv=ref.x[i], rows=[];
    dots.textContent='';
    for(var k=0;k<ser.length;k++){ var s=ser[k], j=nearest(s,xv); if(j<0) continue;
      if(s.x[j]<dom[0]||s.x[j]>dom[1]) continue;
      rows.push({c:s.c,n:s.n,v:fnum(s.y[j])});
      var cy2=syv(s.y[j]);
      if(cy2>=mt&&cy2<=mt+ph){
        var c=document.createElementNS(NS,'circle');
        c.setAttribute('cx',fx(sx(s.x[j]))); c.setAttribute('cy',fx(cy2)); c.setAttribute('r','2.6');
        c.setAttribute('fill',s.c); dots.appendChild(c);
      }
    }
    if(!rows.length){ hideCross(); hideTip(); return; }
    cxl.setAttribute('x1',fx(sx(xv))); cxl.setAttribute('x2',fx(sx(xv)));
    cross.style.display='';
    showTip(cx,cy,(D.xl?D.xl+' ':'')+fnum(xv),rows);
  }
  var ptrs=new Map(), drag=null, pinch=null, lastTap=0;
  function showSel(a,b){ sel.setAttribute('x',fx(Math.min(a,b))); sel.setAttribute('width',fx(Math.abs(b-a))); sel.style.display=''; }
  function hideSel(){ sel.style.display='none'; }
  svg.addEventListener('pointerdown',function(e){
    if(e.pointerType==='mouse'&&e.button!==0) return;
    var u=ux(e.clientX), w=uy(e.clientY);
    if(u<ml||u>ml+pw||w<mt||w>mt+ph) return;
    try{ svg.setPointerCapture(e.pointerId); }catch(_){}
    ptrs.set(e.pointerId,{x:u,cx:e.clientX,cy:e.clientY});
    hideCross(); hideTip();
    if(ptrs.size===1){ drag={x0:u,moved:false}; }
    else if(ptrs.size===2){ var p=Array.from(ptrs.values()), a=p[0], b=p[1];
      pinch={d0:Math.max(1,Math.abs(a.x-b.x)), dom0:dom.slice(), mid:valAt((a.x+b.x)/2)};
      drag=null; hideSel(); }
  });
  svg.addEventListener('pointermove',function(e){
    if(!ptrs.has(e.pointerId)){
      if(e.pointerType==='mouse'&&!drag) hover(e.clientX,e.clientY);
      return;
    }
    var u=ux(e.clientX);
    ptrs.set(e.pointerId,{x:u,cx:e.clientX,cy:e.clientY});
    if(pinch){ var p=Array.from(ptrs.values()); if(p.length<2) return;
      var d=Math.max(1,Math.abs(p[0].x-p[1].x)), f=pinch.d0/d;
      if(!isFinite(f)||f<=0) return;
      var o0=pinch.dom0, mid=pinch.mid;
      setDom(mid-(mid-o0[0])*f, mid+(o0[1]-mid)*f);
      return; }
    if(drag){ var dx=u-drag.x0; if(Math.abs(dx)>6) drag.moved=true;
      if(drag.moved){ showSel(drag.x0,u); hideCross(); hideTip(); } }
  });
  function up(e){
    if(!ptrs.has(e.pointerId)) return;
    ptrs.delete(e.pointerId);
    try{ svg.releasePointerCapture(e.pointerId); }catch(_){}
    if(pinch){ if(!ptrs.size) pinch=null; return; }
    if(!drag) return;
    var d=drag; drag=null; hideSel();
    if(d.moved){ var a=d.x0, b=ux(e.clientX);
      if(Math.abs(b-a)>8){ setDom(valAt(Math.min(a,b)),valAt(Math.max(a,b))); return; } }
    if(e.type==='pointercancel') return;
    if(e.pointerType==='mouse'){ hover(e.clientX,e.clientY); return; }
    var now=Date.now();
    if(now-lastTap<350){ lastTap=0; reset(); return; }
    lastTap=now;
    hover(e.clientX,e.clientY);
    clearTimeout(box._ct); box._ct=setTimeout(hideTip,4000);
  }
  svg.addEventListener('pointerup',up);
  svg.addEventListener('pointercancel',up);
  svg.addEventListener('pointerleave',function(e){ if(e.pointerType==='mouse'&&!drag&&!pinch){ hideCross(); hideTip(); } });
  svg.addEventListener('dblclick',function(e){ if(e.target.closest&&e.target.closest('button')) return; reset(); });
  svg.addEventListener('wheel',function(e){
    if(!e.deltaY) return;
    e.preventDefault();
    var v=valAt(Math.max(ml,Math.min(ml+pw,ux(e.clientX))));
    var dy=e.deltaMode===1?e.deltaY*16:e.deltaY;
    var f=Math.min(Math.max(Math.exp(dy*0.0015),0.25),4);
    setDom(v-(v-dom[0])*f, v+(dom[1]-v)*f);
  },{passive:false});
  var btns=box.querySelectorAll('[data-cz]');
  for(var b=0;b<btns.length;b++) btns[b].addEventListener('click',function(e){
    e.preventDefault(); e.stopPropagation();
    var cz=this.getAttribute('data-cz');
    if(cz==='reset'){ reset(); return; }
    var c=(dom[0]+dom[1])/2, f=(cz==='in'?0.55:1/0.55);
    setDom(c-(c-dom[0])*f, c+(dom[1]-c)*f);
  });
  box.classList.add('ready'); svg.classList.add('ready'); label();
}
function initAll(){
  var boxes=document.querySelectorAll('.cbox[data-chart]');
  for(var i=0;i<boxes.length;i++) initChart(boxes[i]);
  document.addEventListener('pointerdown',function(e){
    if(!e.target.closest||!(e.target.closest('svg.chart')||e.target.closest('.cctl'))) hideTip(); },{passive:true});
  addEventListener('scroll',hideTip,{passive:true});
}
if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',initAll); else initAll();
})();
)JS";

std::string px(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f", v);
    return buf;
}

} // namespace

std::string how_to_read(const std::string& text) {
    return "<p class=\"howto\"><b>How to read:</b> " + text + "</p>";
}

std::string figure_block(const std::string& id, const std::string& howto, const std::string& body,
                         const std::string& note, const std::string& controls) {
    std::string h = "<div class=\"fig\" data-fig=\"" + esc(id) + "\">" + how_to_read(howto);
    if (!note.empty()) h += "<p class=\"note\">" + note + "</p>";
    if (!controls.empty()) h += "<p class=\"controls\"><b>Controls:</b> " + controls + "</p>";
    return h + body + "</div>";
}

std::string cluster_legend(int n) {
    std::string s;
    for (int k = 1; k <= n; ++k) {
        s += "<span><span class=\"sw\" style=\"background:" + to_hex(categorical_color(k - 1)) + "\"></span>" +
             std::to_string(k) + "</span>";
    }
    return s;
}

std::string count_text(long long v) {
    std::string digits = std::to_string(v < 0 ? -v : v);
    for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(digits.size()) - 3; i > 0; i -= 3) digits.insert(i, 1, ',');
    return v < 0 ? "-" + digits : digits;
}

std::string page_head(const std::string& title) {
    std::string h;
    // The fragment is removed before any content exists, so that the browser
    // never scrolls to it before the first paint (see the viewer script).
    static const char* kDeepLink = R"JS(<script>(function(){var h=location.hash;if(h.length<2)return;
window.__baysorDeepLink=decodeURIComponent(h.slice(1));
history.replaceState(null,'',location.pathname+location.search);})();</script>
)JS";
    h += "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n";
    h += "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n";
    h += "<title>" + esc(title) + "</title>\n<style>" + std::string(kCss) + "</style>\n</head>\n<body>\n";
    h += kDeepLink;
    // Tints for the composite stain view (gray -> colour), used by CSS filters.
    h += "<svg width=\"0\" height=\"0\" style=\"position:absolute\" aria-hidden=\"true\">"
         "<filter id=\"tint0\" color-interpolation-filters=\"sRGB\"><feColorMatrix type=\"matrix\" values=\"0.15 0 0 0 0 0.45 0 0 0 0 1 0 0 0 0 0 0 0 1 0\"/></filter>"
         "<filter id=\"tint1\" color-interpolation-filters=\"sRGB\"><feColorMatrix type=\"matrix\" values=\"0.35 0 0 0 0 1 0 0 0 0 0.25 0 0 0 0 0 0 0 1 0\"/></filter>"
         "<filter id=\"tint2\" color-interpolation-filters=\"sRGB\"><feColorMatrix type=\"matrix\" values=\"1 0 0 0 0 0.2 0 0 0 0 0.85 0 0 0 0 0 0 0 1 0\"/></filter>"
         "<filter id=\"tint3\" color-interpolation-filters=\"sRGB\"><feColorMatrix type=\"matrix\" values=\"1 0 0 0 0 0.8 0 0 0 0 0.2 0 0 0 0 0 0 0 1 0\"/></filter>"
         "</svg>\n";
    return h;
}

std::string page_tail() {
    std::string t;
    t += "<div id=\"lightbox\"><span class=\"close\" title=\"Close (Esc)\">&times;</span>"
         "<div class=\"viewer\"><div class=\"stage\"></div>"
         "<div class=\"vctl\"><button data-zoom=\"1.5\">+</button><button data-zoom=\"0.667\">&minus;</button>"
         "<button data-zoom=\"fit\">fit</button></div><div class=\"coord\"></div></div></div>\n";
    t += map_palettes_script() + "\n";
    t += "<script>" + std::string(kScript) + std::string(kChartScript) + "</script>\n</body>\n</html>\n";
    return t;
}

std::string section_start(const std::string& id, const std::string& title, bool subsection) {
    const std::string tag = subsection ? "h3" : "h2";
    return "<details class=\"fold" + std::string(subsection ? " sub" : "") + "\" id=\"" + esc(id) +
           "\" open><summary><" + tag + ">" + esc(title) + "</" + tag + "></summary>";
}

std::string share_images(const std::string& html) {
    // Identical rasters (notably outlines of gene/cluster maps, and molecule
    // support in the overview/QC maps) keep one payload. References resolve to
    // the first image's immutable data-src, even when that layer is hidden.
    std::unordered_map<std::string_view, size_t> images;
    std::string out;
    out.reserve(html.size());
    size_t from = 0, pos = 0;
    while ((pos = html.find("<img ", pos)) != std::string::npos) {
        const size_t end = html.find('>', pos);
        size_t attr = html.find("data-src=\"data:image/", pos);
        if (attr > end) attr = html.find("src=\"data:image/", pos);
        if (attr > end) { pos = end + 1; continue; }
        const size_t start = html.find('"', attr) + 1, stop = html.find('"', start);
        const std::string_view uri(html.data() + start, stop - start);
        const auto [it, first] = images.emplace(uri, images.size() + 1);
        out.append(html, from, attr - from);
        if (first) {
            out += "data-image-id=\"" + std::to_string(it->second) + "\" ";
            out.append(html, attr, stop + 1 - attr);
        } else {
            out += "data-image-ref=\"" + std::to_string(it->second) + "\"";
        }
        from = stop + 1;
        pos = end + 1;
    }
    out.append(html, from, html.size() - from);
    return out;
}

std::string kv_table(const std::vector<std::pair<std::string, std::string>>& rows) {
    std::string s = "<table class=\"kv\">";
    for (const auto& [k, v] : rows) s += "<tr><td>" + esc(k) + "</td><td>" + v + "</td></tr>";
    return s + "</table>";
}

std::string warnings_box(const std::vector<Warning>& warnings) {
    if (warnings.empty()) {
        return "<div class=\"warn ok\">No automatic warnings. The checks are heuristics: still look at the maps and insets.</div>";
    }
    std::string s;
    for (const auto& w : warnings) {
        s += std::string("<div class=\"warn l") + (w.level >= 2 ? "2" : "1") + "\">" +
             (w.level >= 2 ? "<b>Problem:</b> " : "<b>Warning:</b> ") + w.text + "</div>";
    }
    return s;
}

std::string folded_summary(const std::string& id, const std::string& table_html,
                           const std::vector<Warning>& warnings) {
    int n_problems = 0, n_warnings = 0;
    for (const auto& w : warnings) (w.level >= 2 ? n_problems : n_warnings)++;
    std::string teaser;
    if (n_problems > 0) teaser += std::to_string(n_problems) + (n_problems == 1 ? " problem" : " problems");
    if (n_warnings > 0) teaser += (teaser.empty() ? "" : ", ") + std::to_string(n_warnings) + (n_warnings == 1 ? " warning" : " warnings");
    if (teaser.empty()) teaser = "no automatic warnings";
    const char* tone = n_problems > 0 ? " style=\"color:#b3261e\"" : (n_warnings > 0 ? " style=\"color:#8a6100\"" : "");
    return "<details class=\"fold\" id=\"" + id + "\"><summary><h2>Summary</h2><span class=\"cap\"" + tone + ">" + teaser +
           " &middot; tap to expand</span></summary><div class=\"card\">" + table_html + "</div>" + warnings_box(warnings) +
           "</details>";
}

namespace {

// Palette PNG of an outline raster: a transparent index and a black index, so
// one byte per pixel instead of four RGBA bytes. On a whole slide the layer is
// then a few hundred kB instead of over a megabyte.
std::string outline_uri(const Image8& img) {
    Image8 index(img.width, img.height, 1, 0);
    for (size_t i = 0; i < index.pixels.size(); ++i) {
        index.pixels[i] = img.pixels[i * 4 + 3] != 0 ? 1 : 0;
    }
    // Level 3: ~0.2 s for the whole-slide layer against 6.5 s at level 9, and
    // only a third larger; the report stays well inside its size budget.
    return png_indexed_data_uri(index, {{0, 0, 0}, {0, 0, 0}}, {0, 255}, /*level=*/3);
}

/// The viewer div and its stage div: the window as the stage's pixel size and
/// data attributes (the script pans and zooms it).
std::string stage_open(const std::string& id, const std::string& css_class,
                       const RasterWindow& win, const char* vh, int height_px) {
    return "<div class=\"" + css_class + "\" id=\"" + id + "\" style=\"height:min(" + vh + "," +
           std::to_string(height_px) + "px)\"><div class=\"stage\" data-w=\"" + std::to_string(win.width) +
           "\" data-h=\"" + std::to_string(win.height) + "\" data-x0=\"" + px(win.x0) + "\" data-y0=\"" +
           px(win.y0) + "\" data-p=\"" + px(win.um_per_px) + "\" style=\"width:" + std::to_string(win.width) +
           "px;height:" + std::to_string(win.height) + "px\">";
}

/// The zoom and fit buttons of a viewer (the lightbox of page_tail has its
/// own, without titles).
std::string zoom_buttons() {
    return "<div class=\"vctl\"><button data-zoom=\"1.5\" title=\"zoom in\">+</button><button data-zoom=\"0.667\" "
           "title=\"zoom out\">&minus;</button><button data-zoom=\"fit\" title=\"fit\">fit</button></div>";
}

} // namespace

std::string outline_toggle(bool on) {
    return "<div class=\"grp\"><label><input type=\"checkbox\" data-g=\"poly\"" + std::string(on ? " checked" : "") +
           "> cell outlines</label></div>";
}

OutlineLayer build_outline_layer(const PolygonSet* polygons, const RasterWindow& win) {
    OutlineLayer out;
    if (!polygons || polygons->empty()) return out;
    if ((out.show = outline_layer_state(*polygons, win, out.on)))
        out.uri = outline_uri(outline_raster(*polygons, win, /*line_px=*/1, /*min_cell_px=*/2.0));
    return out;
}

std::string layer_controls(const Context& c, const std::string& scope, const std::string& prefix,
                           const std::string& caption,
                           const std::vector<std::pair<std::string, std::string>>& mol_modes,
                           bool composite_swatches, const std::string& extra) {
    std::string s = "<div class=\"ctl\" data-scope=\"" + esc(scope) + "\">";
    s += "<div class=\"grp\"><span>" + caption + "</span>";
    for (size_t i = 0; i < mol_modes.size(); ++i) {
        s += "<label><input type=\"radio\" name=\"" + prefix + "-mol\" data-g=\"mol\" value=\"" + mol_modes[i].first +
             "\"" + (i == 0 ? " checked" : "") + "> " + esc(mol_modes[i].second) + "</label>";
    }
    s += "<label>opacity <input type=\"range\" data-op=\"mol\" min=\"0\" max=\"100\" value=\"100\" style=\"width:80px\"></label></div>";
    if (!c.stains.empty()) {
        s += "<div class=\"grp\"><span>Stain:</span><label><input type=\"radio\" name=\"" + prefix +
             "-bg\" data-g=\"bg\" value=\"none\" checked> none</label>";
        for (size_t i = 0; i < c.stains.size(); ++i) {
            s += "<label><input type=\"radio\" name=\"" + prefix + "-bg\" data-g=\"bg\" value=\"" + stain_key(i) +
                 "\"> " + esc(c.stains[i].spec.name) + "</label>";
        }
        if (c.stains.size() > 1) {
            s += composite_swatches ? "<label title=\"additive colour composite\">" : "<label>";
            s += "<input type=\"radio\" name=\"" + prefix + "-bg\" data-g=\"bg\" value=\"all\"> all";
            for (size_t i = 0; composite_swatches && i < c.stains.size() && i < 4; ++i) {
                static const char* tint[4] = {"#2673ff", "#59ff40", "#ff33d9", "#ffcc33"};
                s += std::string(" <span class=\"sw\" style=\"background:") + tint[i] + "\"></span>" + esc(c.stains[i].spec.name);
            }
            s += "</label>";
        }
        s += "</div>";
    }
    return s + extra + "</div>";
}

std::string inset_layers(const Context& c, const Inset& inset, const std::vector<std::string>& mol_uris,
                         const std::vector<std::string>& mol_keys, const std::string& poly_d,
                         const std::vector<std::string>& stain_uris) {
    const RasterWindow& w = inset.win;
    std::string s = "<div class=\"layers\" data-w=\"" + std::to_string(w.width) + "\" data-h=\"" +
                    std::to_string(w.height) + "\" data-x0=\"" + px(w.x0) + "\" data-y0=\"" + px(w.y0) +
                    "\" data-p=\"" + px(w.um_per_px) + "\" style=\"aspect-ratio:" + std::to_string(w.width) + "/" +
                    std::to_string(w.height) + "\">";
    for (size_t i = 0; i < stain_uris.size() && i < c.stains.size(); ++i) {
        if (stain_uris[i].empty()) continue;
        s += "<img class=\"stain s" + std::to_string(i % 4) + "\" data-g=\"bg\" data-k=\"" + stain_key(i) +
             "\" data-all=\"1\" style=\"display:none\" alt=\"\" loading=\"lazy\" decoding=\"async\" data-src=\"" +
             stain_uris[i] + "\">";
    }
    for (size_t i = 0; i < mol_uris.size(); ++i) {
        if (mol_uris[i].empty()) continue;
        // The visible layer loads lazily; hidden layers get their src when switched on.
        s += "<img class=\"mol\" data-g=\"mol\" data-k=\"" + mol_keys[i] + "\" alt=\"\" loading=\"lazy\" decoding=\"async\"" +
             (i == 0 ? " src=\"" : " style=\"display:none\" data-src=\"") + mol_uris[i] + "\">";
    }
    if (!poly_d.empty()) {
        s += "<svg class=\"poly\" data-g=\"poly\" viewBox=\"0 0 " + std::to_string(w.width) + " " +
             std::to_string(w.height) + "\" preserveAspectRatio=\"none\"><path d=\"" + poly_d + "\"/></svg>";
    }
    return s + "</div>";
}

std::string inset_gallery(const Context& c, const std::vector<Inset>& insets, const std::string& id_prefix) {
    const size_t n = insets.size();
    // Molecule layers: NCV and/or clusters, else one grey layer. A layer whose
    // colour vector is missing draws the grey fallback (null).
    struct InsetLayer { std::string key; const std::vector<uint32_t>* rgb; };
    std::vector<InsetLayer> layers;
    // The insets draw the complete window rows of a sampled chunked report;
    // every other view keeps the report's own (sampled) molecules.
    const std::vector<double>& xs = c.inset_molecules ? c.inset_molecules->x : c.d.x;
    const std::vector<double>& ys = c.inset_molecules ? c.inset_molecules->y : c.d.y;
    const SpatialIndex& index = c.inset_molecules ? c.inset_index : c.index;
    const std::vector<uint32_t>* ncv_rgb = c.inset_molecules ? &c.inset_molecules->ncv_rgb
                                                            : &c.ncv_rgb;
    const std::vector<uint32_t>* cluster_rgb = c.inset_molecules
        ? &c.inset_molecules->cluster_rgb : &c.cluster_rgb;
    if (ncv_rgb->size() != xs.size()) ncv_rgb = nullptr;
    if (cluster_rgb->size() != xs.size()) cluster_rgb = nullptr;
    if (c.has_ncv) layers.push_back({"ncv", ncv_rgb});
    if (c.has_clusters) layers.push_back({"cluster", cluster_rgb});
    if (layers.empty()) layers.push_back({"plain", nullptr});

    std::vector<Image8> images(n * layers.size());
    std::vector<std::string> poly(n);
    parallel_for(0, static_cast<std::int64_t>(n), 1, [&](std::int64_t qi) {
        const size_t q = static_cast<size_t>(qi);
        const RasterWindow& w = insets[q].win;
        const double pad = (c.inset_radius + 1) * w.um_per_px;
        const auto ids = index.query(w.x0 - pad, w.y0 - pad, w.x1() + pad, w.y1() + pad);
        for (size_t k = 0; k < layers.size(); ++k) {
            images[q * layers.size() + k] = render_molecules(w, xs, ys, layers[k].rgb, ids, c.inset_radius);
        }
        if (!c.polys.empty()) poly[q] = polygons_svg_path(c.polys, w);
    });
    std::vector<const Image8*> ptrs, stain_ptrs;
    for (const auto& im : images) ptrs.push_back(&im);
    for (const auto& s : c.stains) {
        for (const auto& in : insets) stain_ptrs.push_back(in.stain_window >= 0 ? &s.gray[in.stain_window] : nullptr);
    }
    const auto uris = png_data_uris(ptrs);
    const auto stain_uris_all = jpeg_data_uris(stain_ptrs);

    std::string h = "<div class=\"grid\" style=\"--min:380px\">";
    for (size_t q = 0; q < n; ++q) {
        std::vector<std::string> mol(layers.size());
        std::vector<std::string> keys(layers.size());
        for (size_t k = 0; k < layers.size(); ++k) {
            mol[k] = uris[q * layers.size() + k];
            keys[k] = layers[k].key;
        }
        std::vector<std::string> stain_uris;
        for (size_t si = 0; si < c.stains.size(); ++si) stain_uris.push_back(stain_uris_all[si * n + q]);
        const RasterWindow& w = insets[q].win;
        char loc[160];
        std::snprintf(loc, sizeof loc, "x %.0f–%.0f, y %.0f–%.0f µm", w.x0, w.x1(), w.y0, w.y1());
        h += "<figure class=\"inset\" id=\"" + id_prefix + std::to_string(q + 1) + "\">";
        h += inset_layers(c, insets[q], mol, keys, poly[q], stain_uris);
        h += "<figcaption><b>#" + std::to_string(q + 1) + "</b> " + esc(insets[q].title) + "<br><span class=\"cap\">" +
             std::string(loc) + " · " + insets[q].detail + "</span></figcaption></figure>";
    }
    return h + "</div>";
}

std::vector<TileRect> tile_rects(int width, int height, int T) {
    std::vector<TileRect> tiles;
    for (int y = 0; y < height; y += T)
        for (int x = 0; x < width; x += T)
            tiles.push_back({x, y, std::min(T, width - x), std::min(T, height - y)});
    return tiles;
}

std::vector<std::pair<RasterWindow, std::string>> image_tiles(const Image8& img, const RasterWindow& win, int T,
                                                              const std::function<std::string(const Image8&)>& enc) {
    const std::vector<TileRect> rects = tile_rects(img.width, img.height, T);
    std::vector<std::pair<RasterWindow, std::string>> out(rects.size());
    parallel_for(0, static_cast<std::int64_t>(rects.size()), 1, [&](std::int64_t k) {
        const TileRect& r = rects[static_cast<size_t>(k)];
        const RasterWindow tw{win.x0 + r.x * win.um_per_px, win.y0 + r.y * win.um_per_px, win.um_per_px, r.w, r.h};
        const bool whole = r.w == img.width && r.h == img.height;
        out[static_cast<size_t>(k)] = {tw, enc(whole ? img : crop_image(img, r.x, r.y, r.w, r.h))};
    });
    return out;
}

std::vector<std::pair<RasterWindow, std::string>> render_overview_tiles(const Context& c,
                                                                         const std::vector<uint32_t>& rgb,
                                                                         const std::vector<uint8_t>* include,
                                                                         const RasterWindow& win, int radius) {
    const int T = std::max(64, c.st.overview_tile);
    std::vector<RasterWindow> tiles;
    for (const TileRect& r : tile_rects(win.width, win.height, T)) {
        tiles.push_back({win.x0 + r.x * win.um_per_px, win.y0 + r.y * win.um_per_px,
                         win.um_per_px, r.w, r.h});
    }
    std::vector<Image8> imgs(tiles.size());
    parallel_for(0, static_cast<std::int64_t>(tiles.size()), 1, [&](std::int64_t k) {
        const RasterWindow& t = tiles[static_cast<size_t>(k)];
        const double pad = (radius + 1) * t.um_per_px;
        // Stream the tile's molecules from the index: the tile would otherwise
        // hold the ids of every molecule it covers (all tiles at once).
        imgs[static_cast<size_t>(k)] = render_molecules_scan(t, c.d.x, c.d.y, &rgb, radius, [&](auto&& paint) {
            c.index.for_each_in(t.x0 - pad, t.y0 - pad, t.x1() + pad, t.y1() + pad, [&](std::int64_t i) {
                if (!include || (*include)[static_cast<std::size_t>(i)]) paint(i);
            });
        });
    });
    std::vector<const Image8*> ptrs;
    for (const auto& im : imgs) ptrs.push_back(&im);
    const auto uris = png_data_uris(ptrs);
    std::vector<std::pair<RasterWindow, std::string>> out;
    for (size_t k = 0; k < tiles.size(); ++k) out.push_back({tiles[k], uris[k]});
    return out;
}

std::string overview_viewer(const Context& c, const std::string& id, const RasterWindow& stage,
                            const std::vector<OverviewLayer>& layers, const std::vector<Inset>& insets,
                            const std::string& inset_id_prefix, int height_px) {
    std::string s = stage_open(id, "viewer", stage, "85vh", height_px);
    auto geom = [&](const RasterWindow& w) {
        return std::array<double, 4>{(w.x0 - stage.x0) / stage.um_per_px, (w.y0 - stage.y0) / stage.um_per_px,
                                     w.width * w.um_per_px / stage.um_per_px,
                                     w.height * w.um_per_px / stage.um_per_px};
    };
    auto place = [&](const RasterWindow& w) {
        const auto g = geom(w);
        return "left:" + px(g[0]) + "px;top:" + px(g[1]) + "px;width:" + px(g[2]) + "px;height:" + px(g[3]) + "px";
    };
    auto boxattrs = [&](const RasterWindow& w) {
        const auto g = geom(w);
        return " data-x=\"" + px(g[0]) + "\" data-y=\"" + px(g[1]) + "\" data-w=\"" + px(g[2]) +
               "\" data-h=\"" + px(g[3]) + "\"";
    };
    std::string metas;
    for (const auto& L : layers) {
        // Images start without src; the script sets it for the visible layers.
        std::string attrs = " class=\"" + L.css_class + " big\" alt=\"\" decoding=\"async\"";
        if (!L.group.empty()) attrs += " data-g=\"" + L.group + "\" data-k=\"" + esc(L.key) + "\"";
        if (!L.extra_attrs.empty()) attrs += " " + L.extra_attrs;
        const std::string hidden = L.group.empty() ? "display:none;" : "";
        if (!L.tiles.empty()) {
            for (const auto& [w, uri] : L.tiles) {
                if (uri.empty()) continue;
                s += "<img" + attrs + boxattrs(w) + " style=\"" + hidden + place(w) + "\" data-src=\"" + uri + "\">";
            }
        } else if (!L.uri.empty()) {
            s += "<img" + attrs + boxattrs(L.placement) + " style=\"" + hidden + place(L.placement) + "\" data-src=\"" + L.uri + "\">";
        }
        metas += L.meta;
    }
    // Cell outlines of the whole view: one raster at this resolution, not one
    // SVG path per cell (a slide has up to millions of cells). Hidden layers
    // keep no src until they are switched on.
    const OutlineLayer outline = build_outline_layer(&c.polys, stage);
    if (outline.show) {
        s += "<img class=\"poly big\" alt=\"\" decoding=\"async\" data-g=\"poly\" data-k=\"on\"" + boxattrs(stage) +
             " style=\"" + (outline.on ? "" : "display:none;") + place(stage) + "\" data-src=\"" + outline.uri + "\">";
    }
    if (!insets.empty()) {
        const double fs = std::max(14.0, std::max(stage.width, stage.height) / 45.0);
        const std::string clip = "boxclip-" + id;
        s += "<svg class=\"boxes\" data-g=\"boxes\" data-k=\"on\" width=\"" + std::to_string(stage.width) + "\" height=\"" +
             std::to_string(stage.height) + "\" viewBox=\"0 0 " + std::to_string(stage.width) + " " +
             std::to_string(stage.height) + "\" style=\"left:0;top:0\"><defs><clipPath id=\"" + clip +
             "\"><rect width=\"" + std::to_string(stage.width) + "\" height=\"" +
             std::to_string(stage.height) + "\"/></clipPath></defs><g clip-path=\"url(#" + clip + ")\">";
        for (size_t q = 0; q < insets.size(); ++q) {
            const RasterWindow& w = insets[q].win;
            const auto g = geom(w);
            s += "<a class=\"spot\" href=\"#" + inset_id_prefix + std::to_string(q + 1) +
                 "\" pointer-events=\"all\"><title>#" + std::to_string(q + 1) + " " +
                 esc(insets[q].title) + "</title><rect x=\"" + px(g[0]) + "\" y=\"" + px(g[1]) + "\" width=\"" + px(g[2]) +
                 "\" height=\"" + px(g[2]) + "\"/><text x=\"" + px(g[0]) + "\" y=\"" + px(g[1]) + "\" dx=\"0.25em\" dy=\"1em\" font-size=\"" +
                 px(fs) + "\">" + std::to_string(q + 1) + "</text></a>";
        }
        s += "</g></svg>";
    }
    s += "</div>" + zoom_buttons() +
         "<div class=\"coord\">drag to pan, pinch or scroll to zoom, double-tap to reset</div>" + metas + "</div>";
    return s;
}

namespace {

std::string palette_json(const MapPalette& p) {
    std::string j = "[";
    for (size_t i = 0; i < p.rgb.size(); ++i) {
        if (i) j += ',';
        j += "[" + std::to_string(p.rgb[i].r) + "," + std::to_string(p.rgb[i].g) + "," + std::to_string(p.rgb[i].b) + "]";
    }
    return j + "]";
}

const MapPalette& palette_of(char kind) {
    static const MapPalette v = value_palette(false), r = value_palette(true), c = categorical_palette(kMapLevels);
    return kind == 'r' ? r : kind == 'c' ? c : v;
}

} // namespace

std::string map_palettes_script() {
    return "<script type=\"application/json\" class=\"palettes\">{\"v\":" + palette_json(palette_of('v')) +
           ",\"r\":" + palette_json(palette_of('r')) + ",\"c\":" + palette_json(palette_of('c')) + "}</script>";
}

std::string map_meta_html(const MapLayer& L) {
    return "<div class=\"mapmeta\" hidden data-k=\"" + esc(L.key) + "\" data-title=\"" + esc(L.title) + "\" data-pal=\"" +
           std::string(1, L.palette) + "\" data-lo=\"" + std::to_string(L.lo) + "\" data-hi=\"" + std::to_string(L.hi) +
           "\" data-sup=\"" + esc(L.support) + "\" data-unit=\"" + esc(L.unit) + "\"></div>";
}

std::string support_meta_html(const SupportLayer& S) {
    return "<div class=\"supmeta\" hidden data-sup=\"" + esc(S.key) + "\" data-nmax=\"" + std::to_string(S.nmax) +
           "\" data-label=\"" + esc(S.label) + "\"></div>";
}

std::string map_uri(const MapLayer& L, const Image8& img) {
    const MapPalette& p = palette_of(L.palette);
    return png_indexed_data_uri(img, p.rgb, p.alpha);
}

std::string map_viewer(const std::string& id, const RasterWindow& win, const std::vector<MapLayer>& layers,
                       const std::vector<const SupportLayer*>& supports, int tile_px, const OutlineLayer* outline) {
    if (layers.empty()) return "";
    const int T = std::max(64, tile_px);
    const std::vector<TileRect> tiles = tile_rects(win.width, win.height, T);
    const size_t nt = tiles.size(), nl = layers.size(), ns = supports.size();
    // Tiles of every layer and support image, plus one thumbnail per layer, encoded in parallel.
    const int thumb_factor = std::max(1, static_cast<int>(std::ceil(std::max(win.width, win.height) / 360.0)));
    std::vector<std::string> uris(nt * (nl + ns) + nl);
    parallel_for(0, static_cast<std::int64_t>(uris.size()), 1, [&](std::int64_t job) {
        const size_t j = static_cast<size_t>(job);
        if (j < nt * nl) {
            const MapLayer& L = layers[j / nt];
            const TileRect& t = tiles[j % nt];
            uris[j] = map_uri(L, nt == 1 ? L.index : crop_image(L.index, t.x, t.y, t.w, t.h));
        } else if (j < nt * (nl + ns)) {
            const SupportLayer& S = *supports[(j - nt * nl) / nt];
            const size_t k = (j - nt * nl) % nt;
            const TileRect& t = tiles[k];
            uris[j] = S.tiles.size() == nt ? S.tiles[k].second
                : png_data_uri(nt == 1 ? S.index : crop_image(S.index, t.x, t.y, t.w, t.h), 9);
        } else {
            const MapLayer& L = layers[j - nt * (nl + ns)];
            uris[j] = map_uri(L, downscale_index_image(L.index, thumb_factor, L.palette == 'c'));
        }
    });

    auto tile_attrs = [&](const TileRect& t) {
        return " data-x=\"" + std::to_string(t.x) + "\" data-y=\"" + std::to_string(t.y) + "\" data-w=\"" +
               std::to_string(t.w) + "\" data-h=\"" + std::to_string(t.h) + "\" style=\"left:" + std::to_string(t.x) +
               "px;top:" + std::to_string(t.y) + "px;width:" + std::to_string(t.w) + "px;height:" + std::to_string(t.h) + "px";
    };
    std::string s;
    s += "<div class=\"ctl\" data-scope=\"#" + id + ", #" + id + "-leg\"><div class=\"grp\"><span>Map:</span>";
    for (size_t i = 0; i < nl; ++i) {
        s += "<label><input type=\"radio\" name=\"" + id + "-map\" data-g=\"map\" value=\"" + esc(layers[i].key) + "\"" +
             (i == 0 ? " checked" : "") + "> " + esc(layers[i].title) + "</label>";
    }
    s += "</div>";
    const bool show_outlines = outline && outline->show;
    if (show_outlines) s += outline_toggle(outline->on);
    s += "</div>";
    const int vh = std::clamp(static_cast<int>(1000.0 * win.height / std::max(1, win.width)), 360, 760);
    s += stage_open(id, "viewer mapview", win, "80vh", vh);
    for (size_t i = 0; i < nl; ++i) {
        for (size_t k = 0; k < nt; ++k) {
            s += "<img class=\"map big\" alt=\"\" decoding=\"async\" data-g=\"map\" data-k=\"" + esc(layers[i].key) + "\"" +
                 tile_attrs(tiles[k]) + "\" data-src=\"" + uris[i * nt + k] + "\">";
        }
    }
    for (size_t i = 0; i < ns; ++i) {
        for (size_t k = 0; k < nt; ++k) {
            s += "<img class=\"sup big\" alt=\"\" decoding=\"async\" data-sup=\"" + esc(supports[i]->key) + "\"" +
                 tile_attrs(tiles[k]) + ";display:none\" data-src=\"" + uris[nt * nl + i * nt + k] + "\">";
        }
    }
    if (show_outlines) {
        s += "<img class=\"poly big\" alt=\"\" decoding=\"async\" data-g=\"poly\" data-k=\"on\" data-x=\"0\" data-y=\"0\" data-w=\"" +
             std::to_string(win.width) + "\" data-h=\"" + std::to_string(win.height) + "\" style=\"left:0;top:0;width:" +
             std::to_string(win.width) + "px;height:" + std::to_string(win.height) + "px" +
             (outline->on ? "" : ";display:none") + "\" data-src=\"" + outline->uri + "\">";
    }
    s += "</div>" + zoom_buttons();
    for (const auto& L : layers) s += map_meta_html(L);
    for (const SupportLayer* S : supports) s += support_meta_html(*S);
    s += "</div><div class=\"readout\" id=\"" + id + "-ro\">Tap or hover the map for the value and its support.</div>";
    s += "<div class=\"maplegend\" id=\"" + id + "-leg\">";
    for (size_t i = 0; i < nl; ++i) {
        s += "<div data-g=\"map\" data-k=\"" + esc(layers[i].key) + "\"" + (i == 0 ? "" : " style=\"display:none\"") +
             "><b>" + esc(layers[i].title) + "</b> " + layers[i].legend + "<p class=\"cap\">" + layers[i].caption + "</p></div>";
    }
    s += "</div><div class=\"grid thumbs\">";
    for (size_t i = 0; i < nl; ++i) {
        s += "<button type=\"button\" class=\"thumb" + std::string(i == 0 ? " on" : "") + "\" data-view=\"" + id +
             "\" data-k=\"" + esc(layers[i].key) + "\"><span class=\"t\">" + esc(layers[i].title) +
             "</span><img alt=\"\" loading=\"lazy\" decoding=\"async\" src=\"" + uris[nt * (nl + ns) + i] + "\"></button>";
    }
    return s + "</div>";
}

} // namespace baysor::report
