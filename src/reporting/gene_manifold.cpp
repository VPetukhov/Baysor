// One point per gene in the NCV/UMAP space of the colour embedding.
//
// The NCV model already projects every molecule during the colour pass. The
// report embedding keeps the mean of those projected vectors per gene, then
// uses the same kNN interpolation and LAB normalization to place and colour
// one dot per gene. The HTML keeps the points in a small JSON payload and
// draws them on one canvas; there are no external scripts or fonts.

#include "report_internal.h"

#include "baysor/reporting/report_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace baysor::report {

namespace {

std::string json_string(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '<': o += "\\u003c"; break;
            case '>': o += "\\u003e"; break;
            case '&': o += "\\u0026"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o + "\"";
}

std::string json_number(double v) {
    if (!std::isfinite(v)) return "0";
    char b[40];
    std::snprintf(b, sizeof b, "%.6g", v);
    return b;
}

uint32_t packed_hex(const std::string& hex, uint32_t fallback) {
    Rgb c;
    if (!parse_hex_color(hex, c)) return fallback;
    return pack_rgb(c);
}

} // namespace

std::string gene_manifold_figure(const Context& c) {
    const NcvReportEmbedding* nr = c.in.ncv_report;
    if (!nr || nr->gene_ids.empty() || nr->gene_ids.size() != nr->gene_molecules.size() ||
        nr->gene_ids.size() != nr->gene_umap_x.size() ||
        nr->gene_ids.size() != nr->gene_umap_y.size() ||
        nr->gene_ids.size() != nr->gene_colors.size()) {
        return {};
    }

    const int n_total = c.d.n_genes();
    const int n_points = static_cast<int>(nr->gene_ids.size());
    const int n_clusters = std::max(0, c.n_clusters);

    // Dominant cluster per gene. The MRF profiles are P(gene | cluster), so
    // their argmax is the cluster in which the gene is most enriched. Graph
    // clustering has no profiles; fall back to the gene's molecule labels.
    std::vector<int> gene_cluster(static_cast<size_t>(n_points), 0);
    bool need_assignment_fallback = false;
    const Eigen::MatrixXd* exprs = nullptr;
    if (c.in.clustering && c.in.clustering->exprs.rows() > 0 && c.in.clustering->exprs.cols() > 0) {
        exprs = &c.in.clustering->exprs;
    }
    const int n_genes = std::max(n_total, exprs ? static_cast<int>(exprs->cols()) : 0);
    for (int j = 0; j < n_points; ++j) {
        const int g = nr->gene_ids[static_cast<size_t>(j)];
        if (exprs && g >= 0 && g < exprs->cols()) {
            Eigen::Index best = 0;
            double best_v = (*exprs)(0, g);
            for (Eigen::Index k = 1; k < exprs->rows(); ++k) {
                const double v = (*exprs)(k, g);
                if (v > best_v) { best_v = v; best = k; }
            }
            if (best_v > 0) {
                gene_cluster[static_cast<size_t>(j)] = static_cast<int>(best) + 1;
                continue;
            }
        }
        need_assignment_fallback = true;
    }

    if (need_assignment_fallback && c.has_clusters && c.in.molecule_clusters &&
        static_cast<std::int64_t>(c.in.molecule_clusters->size()) == c.d.n_molecules()) {
        const int K = std::max(1, n_clusters);
        const int G = std::max(1, n_genes);
        std::vector<int> counts(static_cast<size_t>(G) * static_cast<size_t>(K + 1), 0);
        std::vector<int> cluster_total(static_cast<size_t>(K + 1), 0);
        for (std::int64_t i = 0; i < c.d.n_molecules(); ++i) {
            const int g = c.d.gene[static_cast<size_t>(i)] - 1;
            const int k = (*c.in.molecule_clusters)[static_cast<size_t>(i)];
            if (g < 0 || g >= G || k <= 0 || k > K) continue;
            ++counts[static_cast<size_t>(g) * static_cast<size_t>(K + 1) + static_cast<size_t>(k)];
            ++cluster_total[static_cast<size_t>(k)];
        }
        for (int j = 0; j < n_points; ++j) {
            if (gene_cluster[static_cast<size_t>(j)] > 0) continue;
            const int g = nr->gene_ids[static_cast<size_t>(j)];
            if (g < 0 || g >= G) continue;
            int best_k = 0;
            double best_share = 0.0;
            for (int k = 1; k <= K; ++k) {
                if (cluster_total[static_cast<size_t>(k)] == 0) continue;
                const double share =
                    static_cast<double>(counts[static_cast<size_t>(g) * static_cast<size_t>(K + 1) + static_cast<size_t>(k)]) /
                    static_cast<double>(cluster_total[static_cast<size_t>(k)]);
                if (share > best_share) { best_share = share; best_k = k; }
            }
            gene_cluster[static_cast<size_t>(j)] = best_k;
        }
    }

    int max_cluster = 0;
    bool has_cluster_view = false;
    for (int k : gene_cluster) {
        max_cluster = std::max(max_cluster, k);
        has_cluster_view = has_cluster_view || k > 0;
    }
    max_cluster = std::max(max_cluster, has_cluster_view ? n_clusters : 0);

    std::ostringstream j;
    j << "{\"n\":" << std::max(n_total, n_points) << ",\"m\":" << n_points << ",\"g\":[";
    for (int i = 0; i < n_points; ++i) {
        const int g = nr->gene_ids[static_cast<size_t>(i)];
        const std::string name = (g >= 0 && g < static_cast<int>(c.d.gene_names.size()))
                                     ? c.d.gene_names[static_cast<size_t>(g)]
                                     : ("gene " + std::to_string(g + 1));
        if (i) j << ',';
        j << json_string(name);
    }
    j << "],\"x\":[";
    for (int i = 0; i < n_points; ++i) {
        if (i) j << ',';
        j << json_number(nr->gene_umap_x[static_cast<size_t>(i)]);
    }
    j << "],\"y\":[";
    for (int i = 0; i < n_points; ++i) {
        if (i) j << ',';
        j << json_number(nr->gene_umap_y[static_cast<size_t>(i)]);
    }
    j << "],\"c\":[";
    for (int i = 0; i < n_points; ++i) {
        if (i) j << ',';
        j << packed_hex(nr->gene_colors[static_cast<size_t>(i)], 0x4e79a7u);
    }
    j << "],\"q\":[";
    for (int i = 0; i < n_points; ++i) {
        if (i) j << ',';
        j << nr->gene_molecules[static_cast<size_t>(i)];
    }
    j << "],\"k\":[";
    for (int i = 0; i < n_points; ++i) {
        if (i) j << ',';
        j << gene_cluster[static_cast<size_t>(i)];
    }
    j << "],\"kn\":" << (has_cluster_view ? max_cluster : 0) << ",\"kc\":[";
    for (int k = 1; k <= max_cluster && has_cluster_view; ++k) {
        if (k > 1) j << ',';
        j << pack_rgb(categorical_color(k - 1));
    }
    j << "]}";

    const int missing = std::max(0, n_total - n_points);
    const std::string missing_text = missing == 0
        ? "Every gene of the run has at least one molecule."
        : std::to_string(missing) + " gene" + (missing == 1 ? "" : "s") +
              " without molecules after the input filters are not drawn.";

    std::string body = "<div class=\"gene-manifold\" id=\"gene-manifold\">";
    body += "<div class=\"mf-bar\"><div class=\"mf-tabs\" role=\"group\" aria-label=\"Colour genes by\">";
    body += "<label><input type=\"radio\" name=\"mf-view\" value=\"ncv\" checked> NCV colour</label>";
    if (has_cluster_view) {
        body += "<label><input type=\"radio\" name=\"mf-view\" value=\"cluster\"> Molecule cluster</label>";
    }
    body += "</div><button type=\"button\" class=\"mf-reset\">reset view</button></div>";
    body += "<div class=\"mf-wrap\"><canvas class=\"mf-canvas\" role=\"img\" aria-label=\"Gene manifold: one dot per gene in the NCV UMAP\"></canvas><div class=\"mf-tip\" role=\"status\" aria-live=\"polite\"></div></div>";
    if (has_cluster_view) body += "<div class=\"mf-legend\" hidden></div>";
    body += "<script type=\"application/json\" class=\"mf-data\">" + j.str() + "</script>";
    body += R"JS(<script>(function(){
'use strict';
function init(root){
  if(root._mf){ root._mf.resize(); return; }
  var canvas=root.querySelector('.mf-canvas'), dataEl=root.querySelector('.mf-data');
  if(!canvas||!dataEl) return;
  var D; try{ D=JSON.parse(dataEl.textContent||'{}'); }catch(e){ return; }
  var xs=D.x||[], ys=D.y||[], names=D.g||[], cols=D.c||[], counts=D.q||[], clusters=D.k||[];
  var n=xs.length; if(!n) return;
  var ctx=canvas.getContext('2d');
  var dpr=1,W=0,H=0,pad=18,scale=1,tx=0,ty=0,fitS=1,fitX=0,fitY=0;
  var mode='ncv', hasCluster=(+D.kn>0);
  var baseRadius=Math.max(0.75,Math.min(6.5,60/Math.sqrt(Math.max(1,+D.n||n))));
  function dotRadius(){
    var zoom=scale/fitS;
    return Math.min(12,baseRadius*Math.sqrt(Math.max(0.01,zoom)));
  }
  var ncvFill=cols.map(function(c){ var s=(c>>>0).toString(16); return '#'+('000000'+s).slice(-6); });
  var clusterFill={};
  for(var k=1;k<=+D.kn;k++){ var q=(D.kc&&D.kc[k-1])||0x4e79a7, s=(q>>>0).toString(16); clusterFill[k]='#'+('000000'+s).slice(-6); }
  var legend=root.querySelector('.mf-legend');
  if(legend&&hasCluster){
    var html='';
    for(var k=1;k<=+D.kn;k++) html+='<span><span class="sw" style="background:'+clusterFill[k]+'"></span>cluster '+k+'</span>';
    legend.innerHTML=html;
  }
  function hex(c){ var s=(c>>>0).toString(16); return '#'+('000000'+s).slice(-6); }
  var xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
  for(var i=0;i<n;i++){ if(!isFinite(xs[i])||!isFinite(ys[i])) continue;
    if(xs[i]<xmin)xmin=xs[i]; if(xs[i]>xmax)xmax=xs[i]; if(ys[i]<ymin)ymin=ys[i]; if(ys[i]>ymax)ymax=ys[i]; }
  if(!isFinite(xmin)){ xmin=0;xmax=1;ymin=0;ymax=1; }
  var dx=xmax-xmin, dy=ymax-ymin;
  function fit(){
    if(W<=0||H<=0) return;
    fitS=Math.min((W-2*pad)/(dx>0?dx:1),(H-2*pad)/(dy>0?dy:1));
    if(!isFinite(fitS)||fitS<=0) fitS=1;
    fitX=(W-dx*fitS)/2-xmin*fitS; fitY=(H-dy*fitS)/2-ymin*fitS;
    scale=fitS; tx=fitX; ty=fitY; draw(); hideTip();
  }
  function draw(){
    if(W<=0||H<=0) return;
    ctx.clearRect(0,0,W,H); ctx.fillStyle='#fff'; ctx.fillRect(0,0,W,H);
    var useCluster=(mode==='cluster'&&hasCluster);
    var radius=dotRadius();
    for(var i=0;i<n;i++){
      var sx=xs[i]*scale+tx, sy=ys[i]*scale+ty;
      if(sx<-8||sy<-8||sx>W+8||sy>H+8) continue;
      var col=useCluster?(clusterFill[clusters[i]]||'#b0b0b0'):ncvFill[i];
      ctx.beginPath(); ctx.arc(sx,sy,radius,0,6.283185307179586); ctx.fillStyle=col; ctx.fill();
    }
  }
  function resize(){
    var r=canvas.getBoundingClientRect();
    var nw=Math.max(0,Math.round(r.width)), nh=Math.max(0,Math.round(r.height));
    var nd=window.devicePixelRatio||1;
    if(nw===W&&nh===H&&nd===dpr){ draw(); return; }
    W=nw;H=nh;dpr=nd;
    if(W>0&&H>0){ canvas.width=Math.round(W*dpr); canvas.height=Math.round(H*dpr); }
    ctx.setTransform(dpr,0,0,dpr,0,0);
    fit();
  }
  function zoomAt(f,mx,my){
    var ns=Math.min(Math.max(scale*f,fitS*0.01),fitS*1000);
    tx=mx-(mx-tx)*ns/scale; ty=my-(my-ty)*ns/scale; scale=ns; draw(); hideTip();
  }
  var grid=null,gx0=0,gy0=0,gcw=1,gch=1,gnx=1,gny=1;
  function buildIndex(){
    gnx=gny=Math.max(1,Math.min(256,Math.ceil(Math.sqrt(n))));
    gx0=xmin; gy0=ymin; gcw=(dx>0?dx:1)/gnx; gch=(dy>0?dy:1)/gny;
    grid=new Array(gnx*gny);
    for(var i=0;i<n;i++){
      if(!isFinite(xs[i])||!isFinite(ys[i])) continue;
      var ix=Math.max(0,Math.min(gnx-1,Math.floor((xs[i]-gx0)/gcw)));
      var iy=Math.max(0,Math.min(gny-1,Math.floor((ys[i]-gy0)/gch)));
      var key=iy*gnx+ix; (grid[key]||(grid[key]=[])).push(i);
    }
  }
  buildIndex();
  function pick(mx,my){
    if(!grid) return -1;
    var wx=(mx-tx)/scale, wy=(my-ty)/scale;
    var hit=Math.max(2,dotRadius()+1), rw=hit/scale;
    var ix0=Math.max(0,Math.floor((wx-rw-gx0)/gcw)), ix1=Math.min(gnx-1,Math.floor((wx+rw-gx0)/gcw));
    var iy0=Math.max(0,Math.floor((wy-rw-gy0)/gch)), iy1=Math.min(gny-1,Math.floor((wy+rw-gy0)/gch));
    var best=-1, bd=hit*hit;
    for(var iy=iy0;iy<=iy1;iy++) for(var ix=ix0;ix<=ix1;ix++){
      var a=grid[iy*gnx+ix]; if(!a) continue;
      for(var j=0;j<a.length;j++){
        var i=a[j], ax=(xs[i]-wx)*scale, ay=(ys[i]-wy)*scale, d=ax*ax+ay*ay;
        if(d<bd){ bd=d; best=i; }
      }
    }
    return best;
  }
  var tip=root.querySelector('.mf-tip');
  function hideTip(){ if(tip) tip.classList.remove('on'); }
  function showTip(i,mx,my){
    if(!tip||i<0){ hideTip(); return; }
    var lines=[names[i],(+counts[i]).toLocaleString()+' molecule'+((+counts[i])===1?'':'s')];
    if(hasCluster) lines.push((+clusters[i])>0?'cluster '+clusters[i]:'cluster unknown');
    tip.textContent=lines.join('\n'); tip.classList.add('on');
    var l=Math.max(4,Math.min(W-tip.offsetWidth-4,mx+12));
    var t=my+12; if(t+tip.offsetHeight>H-4) t=my-tip.offsetHeight-12;
    tip.style.left=l+'px'; tip.style.top=Math.max(4,t)+'px';
  }
  var ptrs=new Map(), drag=null, pinch=null;
  canvas.addEventListener('pointerdown',function(e){
    if(e.pointerType==='mouse'&&e.button!==0) return;
    try{ canvas.setPointerCapture(e.pointerId); }catch(_){}
    ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(ptrs.size===1){ drag={x:e.clientX,y:e.clientY,tx:tx,ty:ty,moved:false}; }
    else if(ptrs.size===2){
      var p=Array.from(ptrs.values()), r=canvas.getBoundingClientRect();
      var a=p[0],b=p[1], mid={x:(a.x+b.x)/2-r.left,y:(a.y+b.y)/2-r.top};
      pinch={d:Math.max(1,Math.hypot(a.x-b.x,a.y-b.y)),s:scale,tx:tx,ty:ty,mid:mid,wx:(mid.x-tx)/scale,wy:(mid.y-ty)/scale};
      drag=null;
    }
    hideTip();
  });
  canvas.addEventListener('pointermove',function(e){
    var r=canvas.getBoundingClientRect();
    if(!ptrs.has(e.pointerId)){
      if(e.pointerType==='mouse') showTip(pick(e.clientX-r.left,e.clientY-r.top),e.clientX-r.left,e.clientY-r.top);
      return;
    }
    ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if(pinch&&ptrs.size>=2){
      var p=Array.from(ptrs.values()), a=p[0],b=p[1];
      var mid={x:(a.x+b.x)/2-r.left,y:(a.y+b.y)/2-r.top};
      var ns=Math.min(Math.max(pinch.s*Math.hypot(a.x-b.x,a.y-b.y)/pinch.d,fitS*0.01),fitS*1000);
      scale=ns; tx=mid.x-pinch.wx*scale; ty=mid.y-pinch.wy*scale; draw(); hideTip();
    } else if(drag&&ptrs.size===1){
      var ddx=e.clientX-drag.x, ddy=e.clientY-drag.y;
      if(Math.abs(ddx)+Math.abs(ddy)>4) drag.moved=true;
      if(drag.moved){ tx=drag.tx+ddx; ty=drag.ty+ddy; draw(); hideTip(); }
    }
  });
  function up(e){
    if(!ptrs.has(e.pointerId)) return;
    ptrs.delete(e.pointerId);
    try{ canvas.releasePointerCapture(e.pointerId); }catch(_){}
    if(pinch){ if(ptrs.size<2) pinch=null; if(ptrs.size===1){ var p=Array.from(ptrs.values())[0]; drag={x:p.x,y:p.y,tx:tx,ty:ty,moved:true}; } return; }
    if(!drag) return;
    var wasDrag=drag.moved; drag=null;
    if(!wasDrag&&e.type!=='pointercancel'){
      var r=canvas.getBoundingClientRect(), mx=e.clientX-r.left, my=e.clientY-r.top;
      showTip(pick(mx,my),mx,my);
    }
  }
  canvas.addEventListener('pointerup',up);
  canvas.addEventListener('pointercancel',up);
  canvas.addEventListener('pointerleave',function(e){ if(e.pointerType==='mouse'&&!drag&&!pinch) hideTip(); });
  canvas.addEventListener('wheel',function(e){
    if(!e.deltaY) return; e.preventDefault();
    var r=canvas.getBoundingClientRect(), dy=e.deltaMode===1?e.deltaY*16:e.deltaY;
    zoomAt(Math.exp(-dy*0.0015),e.clientX-r.left,e.clientY-r.top);
  },{passive:false});
  canvas.addEventListener('dblclick',function(e){ e.preventDefault(); fit(); });
  var reset=root.querySelector('.mf-reset');
  if(reset) reset.addEventListener('click',function(){ fit(); });
  root.querySelectorAll('input[name="mf-view"]').forEach(function(inp){
    inp.addEventListener('change',function(){ if(inp.checked){ mode=inp.value; root.classList.toggle('cluster',mode==='cluster'); draw(); hideTip(); } });
  });
  if(window.ResizeObserver){ root._mfObs=new ResizeObserver(function(){ resize(); }); root._mfObs.observe(canvas); }
  else addEventListener('resize',resize);
  if(document.readyState==='loading') document.addEventListener('DOMContentLoaded',resize); else resize();
  root._mf={resize:resize};
}
var root=document.currentScript&&document.currentScript.closest('.gene-manifold');
if(root) init(root);
})();</script>)JS";
    body += "</div>";

    std::string h = section_start("qc-manifold", "NCV manifold");
    h += figure_block(
        "qc-manifold",
        "Each dot is one gene, not a molecule: its position is the mean NCV composition of the gene's molecules "
        "projected into the same UMAP, and its colour is the NCV colour of that mean. The two views colour the "
        "same dots by NCV and by the cluster where the gene is most enriched. Colours that stay together mean the "
        "gene embedding and clustering agree; one cluster scattered everywhere means its boundary is arbitrary.",
        body,
        "One point per gene: " + std::to_string(n_points) + " of " + std::to_string(n_total) +
            " genes have molecules. " + missing_text + " A gene's vector is the unweighted mean of its molecules' "
            "projected NCV vectors; its position is the kNN-weighted average of the anchor UMAP coordinates (the "
            "same interpolation that colours non-sample molecules). The cluster view uses the largest MRF profile "
            "entry for the gene, or the gene's most frequent molecule cluster for graph clustering. Dot radius is "
            "r0 × √zoom, capped at 12 screen pixels, where r0 = clamp(60 / √" +
            std::to_string(std::max(1, n_total)) + ", 0.75, 6.5) = " +
            [&] {
                const double r = std::clamp(60.0 / std::sqrt(static_cast<double>(std::max(1, n_total))), 0.75, 6.5);
                char b[32];
                std::snprintf(b, sizeof b, "%.2f", r);
                return std::string(b);
            }() +
            " and zoom is relative to the fitted view; dots grow on zoom while neighbouring genes stay separate. "
            "Colours: " + std::to_string(max_cluster) + " clusters in the cluster view.",
        "hover or tap a dot for the gene, its molecule count and its cluster; drag to pan, wheel or pinch to zoom; "
        "reset restores the full view.");
    h += "</details>";
    return h;
}

} // namespace baysor::report
