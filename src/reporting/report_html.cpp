#include "report_internal.h"

#include "baysor/reporting/svg_charts.h"
#include "baysor/utils/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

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
main{padding:10px 20px 40px;max-width:1500px}
h2{border-bottom:2px solid var(--fg);padding-bottom:3px;margin-top:34px}
h3{margin:18px 0 6px}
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
details.fold>summary h2{display:inline;border:0;margin:0;padding:0}
details.fold>summary h2::before{content:"\25B8\00A0";font-size:.8em}
details.fold[open]>summary h2::before{content:"\25BE\00A0"}
details.fold>summary .cap{font-size:13px}
details.fold[open]>summary{margin-bottom:8px}
.ctl{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 8px;margin:8px 0;font-size:13px;position:sticky;top:42px;z-index:10}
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
h2[id],details.fold[id],figure.inset[id]{scroll-margin-top:92px}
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
img.plain{max-width:100%;border:1px solid var(--line)}
@media (max-width:700px){
 header.top{position:static;padding:6px 10px}
 main{padding:6px 10px 30px}
 h2{font-size:1.25em;margin-top:26px}
 .ctl{position:static}
 table.kv td:first-child{width:auto;min-width:6.5em}
 table.kv td{padding-right:8px}
 .viewer{height:min(62vh,520px) !important}
 #lightbox .viewer{height:80vh !important}
}
@media (pointer:coarse){
 .ctl label{min-height:40px;padding:0 8px}
 .ctl input[type=radio],.ctl input[type=checkbox]{width:20px;height:20px}
 .vctl button{min-width:40px;min-height:40px;font-size:18px}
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
  openFolds(el); el.scrollIntoView({block:'start'});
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
function load(el){ if(el.tagName==='IMG' && el.dataset.src && !el.getAttribute('src')) el.setAttribute('src', el.dataset.src); }
function show(el,on){ el.style.display=on?'':'none'; if(on) load(el); else if(el.classList.contains('big') && el.dataset.src) el.removeAttribute('src'); }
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
  var st=v.querySelector('.stage'), s=1, tx=0, ty=0, ptrs=new Map(), g=null, moved=false, lastTap=0;
  var labels=st.querySelectorAll('svg.boxes text'), rects=st.querySelectorAll('svg.boxes rect');
  function W(){return +st.dataset.w;} function H(){return +st.dataset.h;}
  function apply(){ st.style.transform='translate('+tx+'px,'+ty+'px) scale('+s+')'; v.classList.toggle('px',s>=2);
    labels.forEach(function(t){ t.setAttribute('font-size',(15/s).toFixed(2)); t.setAttribute('stroke-width',(3/s).toFixed(2)); });
    rects.forEach(function(r){ r.style.strokeWidth=(2/s).toFixed(3); }); }
  function fit(){ var r=v.getBoundingClientRect(); if(!r.width) return; s=Math.min(r.width/W(),r.height/H()); tx=(r.width-W()*s)/2; ty=(r.height-H()*s)/2; apply(); }
  function zoomAt(f,cx,cy){ var ns=Math.min(Math.max(s*f,0.02),64); tx=cx-(cx-tx)*ns/s; ty=cy-(cy-ty)*ns/s; s=ns; apply(); }
  function rel(e){ var r=v.getBoundingClientRect(); return {x:e.clientX-r.left,y:e.clientY-r.top}; }
  function start(){ var p=Array.from(ptrs.values());
    if(p.length===1) g={t:'pan',p0:p[0],tx:tx,ty:ty};
    else if(p.length>=2){ var a=p[0],b=p[1]; g={t:'pinch',d0:Math.hypot(a.x-b.x,a.y-b.y)||1,m0:{x:(a.x+b.x)/2,y:(a.y+b.y)/2},s:s,tx:tx,ty:ty}; } }
  v._fit=fit;
  v.addEventListener('wheel',function(e){ e.preventDefault(); var p=rel(e); zoomAt(Math.exp(-e.deltaY*0.0015),p.x,p.y); },{passive:false});
  v.addEventListener('pointerdown',function(e){ if(e.target.closest('.vctl')) return; if(e.pointerType==='mouse'&&e.target.closest('a')) return;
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
    if(!pan||moved||e.type==='pointercancel') return;
    var now=Date.now(), q=rel(e);
    if(e.pointerType!=='mouse'&&now-lastTap<350){ lastTap=0; fit(); return; }
    lastTap=now;
    var a=e.target.closest&&e.target.closest('a');
    if(a&&e.pointerType!=='mouse'){ location.hash=a.getAttribute('href'); return; }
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
        sc.querySelectorAll('[data-g="'+inp.dataset.g+'"]').forEach(function(el){ show(el, el.dataset.k.split(' ').indexOf(inp.value)>=0); });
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
function openFold(){ var id=decodeURIComponent(location.hash.slice(1)); var d=id&&document.getElementById(id); if(d) openFolds(d); }
addEventListener('hashchange',function(){ openFold(); goTo(decodeURIComponent(location.hash.slice(1)),false); });
document.addEventListener('DOMContentLoaded',function(){
  document.querySelectorAll('header.top a[href^="#"]').forEach(function(a){ a.addEventListener('click',function(e){
    e.preventDefault(); goTo(a.getAttribute('href').slice(1),true); }); });
  document.querySelectorAll('.ctl').forEach(function(ctl){ applyCtl(ctl); ctl.addEventListener('change',function(){ applyCtl(ctl); }); ctl.addEventListener('input',function(e){ if(e.target.type==='range') applyCtl(ctl); }); });
  document.querySelectorAll('main .viewer').forEach(initViewer);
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
  addEventListener('resize',function(){ document.querySelectorAll('.viewer').forEach(function(v){ if(v._fit) v._fit(); }); });
});
})();
)JS";

std::string px(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f", v);
    return buf;
}

} // namespace

std::string esc(const std::string& s) { return xml_escape(s); }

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
    t += "<script>" + std::string(kScript) + "</script>\n</body>\n</html>\n";
    return t;
}

std::string nav(const std::vector<std::pair<std::string, std::string>>& items) {
    std::string s;
    for (const auto& [id, label] : items) s += "<a href=\"#" + id + "\">" + esc(label) + "</a>";
    return s;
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

} // namespace

std::string outline_toggle(bool on) {
    return "<div class=\"grp\"><label><input type=\"checkbox\" data-g=\"poly\"" + std::string(on ? " checked" : "") +
           "> cell outlines</label></div>";
}

std::string layer_controls(const Context& c, const std::string& scope, const std::string& prefix,
                           const std::vector<std::pair<std::string, std::string>>& mol_modes, bool polygons) {
    std::string s = "<div class=\"ctl\" data-scope=\"" + esc(scope) + "\">";
    s += "<div class=\"grp\"><span>Molecules:</span>";
    for (size_t i = 0; i < mol_modes.size(); ++i) {
        s += "<label><input type=\"radio\" name=\"" + prefix + "-mol\" data-g=\"mol\" value=\"" + mol_modes[i].first +
             "\"" + (i == 0 ? " checked" : "") + "> " + esc(mol_modes[i].second) + "</label>";
    }
    s += "<label>opacity <input type=\"range\" data-op=\"mol\" min=\"0\" max=\"100\" value=\"100\" style=\"width:80px\"></label></div>";
    if (!c.stains.empty()) {
        s += "<div class=\"grp\"><span>Stain:</span><label><input type=\"radio\" name=\"" + prefix +
             "-bg\" data-g=\"bg\" value=\"none\" checked> none</label>";
        for (const auto& st : c.stains) {
            s += "<label><input type=\"radio\" name=\"" + prefix + "-bg\" data-g=\"bg\" value=\"" + esc(st.spec.name) +
                 "\"> " + esc(st.spec.name) + "</label>";
        }
        if (c.stains.size() > 1) {
            s += "<label title=\"additive colour composite\"><input type=\"radio\" name=\"" + prefix +
                 "-bg\" data-g=\"bg\" value=\"all\"> all";
            for (size_t i = 0; i < c.stains.size() && i < 4; ++i) {
                static const char* tint[4] = {"#2673ff", "#59ff40", "#ff33d9", "#ffcc33"};
                s += std::string(" <span class=\"sw\" style=\"background:") + tint[i] + "\"></span>" + esc(c.stains[i].spec.name);
            }
            s += "</label>";
        }
        s += "</div>";
    }
    if (polygons) {
        s += "<div class=\"grp\"><label><input type=\"checkbox\" data-g=\"poly\" checked> cell outlines</label></div>";
    }
    return s + "</div>";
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
        s += "<img class=\"stain s" + std::to_string(i % 4) + "\" data-g=\"bg\" data-k=\"" + esc(c.stains[i].spec.name) +
             " all\" style=\"display:none\" alt=\"\" loading=\"lazy\" decoding=\"async\" data-src=\"" + stain_uris[i] + "\">";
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
    // Molecule layers: NCV and/or clusters.
    std::vector<std::string> keys;
    if (c.has_ncv) keys.push_back("ncv");
    if (c.has_clusters) keys.push_back("cluster");
    keys.push_back("gene");  // fallback: gray molecules when no colouring is available
    if (c.has_ncv || c.has_clusters) keys.pop_back();

    std::vector<Image8> images(n * keys.size());
    std::vector<std::string> poly(n);
    parallel_for(0, static_cast<std::int64_t>(n), 1, [&](std::int64_t qi) {
        const size_t q = static_cast<size_t>(qi);
        const RasterWindow& w = insets[q].win;
        const double pad = (c.inset_radius + 1) * w.um_per_px;
        const auto ids = c.index.query(w.x0 - pad, w.y0 - pad, w.x1() + pad, w.y1() + pad);
        for (size_t k = 0; k < keys.size(); ++k) {
            if (keys[k] == "ncv") images[q * keys.size() + k] = render_molecules(w, c.d.x, c.d.y, c.ncv_rgb, ids, c.inset_radius);
            else if (keys[k] == "cluster") images[q * keys.size() + k] = render_molecules(w, c.d.x, c.d.y, c.cluster_rgb, ids, c.inset_radius);
            else {
                std::vector<uint32_t> grey(c.d.n_molecules(), 0x303030);
                images[q * keys.size() + k] = render_molecules(w, c.d.x, c.d.y, grey, ids, c.inset_radius);
            }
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
        std::vector<std::string> mol(keys.size());
        for (size_t k = 0; k < keys.size(); ++k) mol[k] = uris[q * keys.size() + k];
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

std::vector<std::pair<RasterWindow, std::string>> render_overview_tiles(const Context& c,
                                                                         const std::vector<uint32_t>& rgb,
                                                                         const std::vector<uint8_t>* include,
                                                                         const RasterWindow& win, int radius) {
    const int T = std::max(64, c.st.overview_tile);
    std::vector<RasterWindow> tiles;
    for (int ty = 0; ty < win.height; ty += T) {
        for (int tx = 0; tx < win.width; tx += T) {
            RasterWindow t;
            t.um_per_px = win.um_per_px;
            t.x0 = win.x0 + tx * win.um_per_px;
            t.y0 = win.y0 + ty * win.um_per_px;
            t.width = std::min(T, win.width - tx);
            t.height = std::min(T, win.height - ty);
            tiles.push_back(t);
        }
    }
    std::vector<Image8> imgs(tiles.size());
    parallel_for(0, static_cast<std::int64_t>(tiles.size()), 1, [&](std::int64_t k) {
        const RasterWindow& t = tiles[static_cast<size_t>(k)];
        const double pad = (radius + 1) * t.um_per_px;
        auto ids = c.index.query(t.x0 - pad, t.y0 - pad, t.x1() + pad, t.y1() + pad);
        if (include) {
            ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int i) { return !(*include)[i]; }), ids.end());
        }
        imgs[static_cast<size_t>(k)] = render_molecules(t, c.d.x, c.d.y, rgb, ids, radius);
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
    std::string s = "<div class=\"viewer\" id=\"" + id + "\" style=\"height:min(85vh," + std::to_string(height_px) +
                    "px)\"><div class=\"stage\" data-w=\"" + std::to_string(stage.width) + "\" data-h=\"" +
                    std::to_string(stage.height) + "\" data-x0=\"" + px(stage.x0) + "\" data-y0=\"" + px(stage.y0) +
                    "\" data-p=\"" + px(stage.um_per_px) + "\" style=\"width:" + std::to_string(stage.width) +
                    "px;height:" + std::to_string(stage.height) + "px\">";
    auto place = [&](const RasterWindow& w) {
        const double l = (w.x0 - stage.x0) / stage.um_per_px, t = (w.y0 - stage.y0) / stage.um_per_px;
        const double ww = w.width * w.um_per_px / stage.um_per_px, hh = w.height * w.um_per_px / stage.um_per_px;
        return "left:" + px(l) + "px;top:" + px(t) + "px;width:" + px(ww) + "px;height:" + px(hh) + "px";
    };
    auto boxattrs = [&](const RasterWindow& w) {
        const double l = (w.x0 - stage.x0) / stage.um_per_px, t = (w.y0 - stage.y0) / stage.um_per_px;
        const double ww = w.width * w.um_per_px / stage.um_per_px, hh = w.height * w.um_per_px / stage.um_per_px;
        return " data-x=\"" + px(l) + "\" data-y=\"" + px(t) + "\" data-w=\"" + px(ww) + "\" data-h=\"" + px(hh) + "\"";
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
    bool outlines_on = false;
    if (outline_layer_state(c.polys, stage, outlines_on)) {
        const Image8 ol = outline_raster(c.polys, stage, /*line_px=*/1, /*min_cell_px=*/2.0);
        s += "<img class=\"poly big\" alt=\"\" decoding=\"async\" data-g=\"poly\" data-k=\"on\"" + boxattrs(stage) +
             " style=\"" + (outlines_on ? "" : "display:none;") + place(stage) + "\" data-src=\"" + outline_uri(ol) + "\">";
    }
    if (!insets.empty()) {
        const double fs = std::max(14.0, std::max(stage.width, stage.height) / 45.0);
        s += "<svg class=\"boxes\" data-g=\"boxes\" data-k=\"on\" width=\"" + std::to_string(stage.width) + "\" height=\"" +
             std::to_string(stage.height) + "\" viewBox=\"0 0 " + std::to_string(stage.width) + " " +
             std::to_string(stage.height) + "\" style=\"left:0;top:0\">";
        for (size_t q = 0; q < insets.size(); ++q) {
            const RasterWindow& w = insets[q].win;
            const double l = (w.x0 - stage.x0) / stage.um_per_px, t = (w.y0 - stage.y0) / stage.um_per_px;
            const double ww = w.width * w.um_per_px / stage.um_per_px;
            s += "<a href=\"#" + inset_id_prefix + std::to_string(q + 1) + "\"><title>#" + std::to_string(q + 1) + " " +
                 esc(insets[q].title) + "</title><rect x=\"" + px(l) + "\" y=\"" + px(t) + "\" width=\"" + px(ww) +
                 "\" height=\"" + px(ww) + "\"/><text x=\"" + px(l) + "\" y=\"" + px(t) + "\" dx=\"0.25em\" dy=\"1em\" font-size=\"" +
                 px(fs) + "\">" + std::to_string(q + 1) + "</text></a>";
        }
        s += "</svg>";
    }
    s += "</div><div class=\"vctl\"><button data-zoom=\"1.5\" title=\"zoom in\">+</button><button data-zoom=\"0.667\" "
         "title=\"zoom out\">&minus;</button><button data-zoom=\"fit\" title=\"fit\">fit</button></div>"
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
                       const std::vector<SupportLayer>& supports, const std::vector<Inset>& insets,
                       const std::string& inset_id_prefix, int tile_px, const PolygonSet* polys) {
    if (layers.empty()) return "";
    const int T = std::max(64, tile_px);
    struct Tile { int x, y, w, h; };
    std::vector<Tile> tiles;
    for (int y = 0; y < win.height; y += T)
        for (int x = 0; x < win.width; x += T) tiles.push_back({x, y, std::min(T, win.width - x), std::min(T, win.height - y)});
    const size_t nt = tiles.size(), nl = layers.size(), ns = supports.size();
    // Tiles of every layer and support image, plus one thumbnail per layer, encoded in parallel.
    const int thumb_factor = std::max(1, static_cast<int>(std::ceil(std::max(win.width, win.height) / 360.0)));
    std::vector<std::string> uris(nt * (nl + ns) + nl);
    parallel_for(0, static_cast<std::int64_t>(uris.size()), 1, [&](std::int64_t job) {
        const size_t j = static_cast<size_t>(job);
        if (j < nt * nl) {
            const MapLayer& L = layers[j / nt];
            const Tile& t = tiles[j % nt];
            uris[j] = map_uri(L, nt == 1 ? L.index : crop_image(L.index, t.x, t.y, t.w, t.h));
        } else if (j < nt * (nl + ns)) {
            const SupportLayer& S = supports[(j - nt * nl) / nt];
            const Tile& t = tiles[(j - nt * nl) % nt];
            uris[j] = png_data_uri(nt == 1 ? S.index : crop_image(S.index, t.x, t.y, t.w, t.h), 9);
        } else {
            const MapLayer& L = layers[j - nt * (nl + ns)];
            uris[j] = map_uri(L, downscale_index_image(L.index, thumb_factor, L.palette == 'c'));
        }
    });

    auto tile_attrs = [&](const Tile& t) {
        return " data-x=\"" + std::to_string(t.x) + "\" data-y=\"" + std::to_string(t.y) + "\" data-w=\"" +
               std::to_string(t.w) + "\" data-h=\"" + std::to_string(t.h) + "\" style=\"left:" + std::to_string(t.x) +
               "px;top:" + std::to_string(t.y) + "px;width:" + std::to_string(t.w) + "px;height:" + std::to_string(t.h) + "px";
    };
    std::string s = map_palettes_script();
    s += "<div class=\"ctl\" data-scope=\"#" + id + ", #" + id + "-leg\"><div class=\"grp\"><span>Map:</span>";
    for (size_t i = 0; i < nl; ++i) {
        s += "<label><input type=\"radio\" name=\"" + id + "-map\" data-g=\"map\" value=\"" + esc(layers[i].key) + "\"" +
             (i == 0 ? " checked" : "") + "> " + esc(layers[i].title) + "</label>";
    }
    s += "</div>";
    bool outlines_on = false;
    const bool show_outlines = polys && outline_layer_state(*polys, win, outlines_on);
    if (show_outlines) s += outline_toggle(outlines_on);
    if (!insets.empty()) s += "<div class=\"grp\"><label><input type=\"checkbox\" data-g=\"boxes\" checked> gallery boxes</label></div>";
    s += "</div>";
    const int vh = std::clamp(static_cast<int>(1000.0 * win.height / std::max(1, win.width)), 360, 760);
    s += "<div class=\"viewer mapview\" id=\"" + id + "\" style=\"height:min(80vh," + std::to_string(vh) +
         "px)\"><div class=\"stage\" data-w=\"" + std::to_string(win.width) + "\" data-h=\"" + std::to_string(win.height) +
         "\" data-x0=\"" + px(win.x0) + "\" data-y0=\"" + px(win.y0) + "\" data-p=\"" + px(win.um_per_px) +
         "\" style=\"width:" + std::to_string(win.width) + "px;height:" + std::to_string(win.height) + "px\">";
    for (size_t i = 0; i < nl; ++i) {
        for (size_t k = 0; k < nt; ++k) {
            s += "<img class=\"map big\" alt=\"\" decoding=\"async\" data-g=\"map\" data-k=\"" + esc(layers[i].key) + "\"" +
                 tile_attrs(tiles[k]) + "\" data-src=\"" + uris[i * nt + k] + "\">";
        }
    }
    for (size_t i = 0; i < ns; ++i) {
        for (size_t k = 0; k < nt; ++k) {
            s += "<img class=\"sup big\" alt=\"\" decoding=\"async\" data-sup=\"" + esc(supports[i].key) + "\"" +
                 tile_attrs(tiles[k]) + ";display:none\" data-src=\"" + uris[nt * nl + i * nt + k] + "\">";
        }
    }
    if (show_outlines) {
        const Image8 ol = outline_raster(*polys, win, /*line_px=*/1, /*min_cell_px=*/2.0);
        s += "<img class=\"poly big\" alt=\"\" decoding=\"async\" data-g=\"poly\" data-k=\"on\" data-x=\"0\" data-y=\"0\" data-w=\"" +
             std::to_string(win.width) + "\" data-h=\"" + std::to_string(win.height) + "\" style=\"left:0;top:0;width:" +
             std::to_string(win.width) + "px;height:" + std::to_string(win.height) + "px" +
             (outlines_on ? "" : ";display:none") + "\" data-src=\"" + outline_uri(ol) + "\">";
    }
    if (!insets.empty()) {
        s += "<svg class=\"boxes\" data-g=\"boxes\" data-k=\"on\" width=\"" + std::to_string(win.width) + "\" height=\"" +
             std::to_string(win.height) + "\" viewBox=\"0 0 " + std::to_string(win.width) + " " +
             std::to_string(win.height) + "\" style=\"left:0;top:0\">";
        for (size_t q = 0; q < insets.size(); ++q) {
            const RasterWindow& w = insets[q].win;
            const double l = (w.x0 - win.x0) / win.um_per_px, t = (w.y0 - win.y0) / win.um_per_px;
            const double ww = w.width * w.um_per_px / win.um_per_px;
            s += "<a href=\"#" + inset_id_prefix + std::to_string(q + 1) + "\"><title>#" + std::to_string(q + 1) + " " +
                 esc(insets[q].title) + "</title><rect x=\"" + px(l) + "\" y=\"" + px(t) + "\" width=\"" + px(ww) +
                 "\" height=\"" + px(ww) + "\"/><text x=\"" + px(l) + "\" y=\"" + px(t) +
                 "\" dx=\"0.25em\" dy=\"1em\" font-size=\"15\">" + std::to_string(q + 1) + "</text></a>";
        }
        s += "</svg>";
    }
    s += "</div><div class=\"vctl\"><button data-zoom=\"1.5\" title=\"zoom in\">+</button><button data-zoom=\"0.667\" "
         "title=\"zoom out\">&minus;</button><button data-zoom=\"fit\" title=\"fit\">fit</button></div>";
    for (const auto& L : layers) s += map_meta_html(L);
    for (const auto& S : supports) s += support_meta_html(S);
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
