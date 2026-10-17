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
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--fg);margin:0;background:#fff;font-size:14px;line-height:1.45}
header.top{position:sticky;top:0;z-index:20;background:#fff;border-bottom:1px solid var(--line);padding:8px 20px;display:flex;gap:18px;align-items:baseline;flex-wrap:wrap}
header.top b{font-size:16px}
header.top a{color:var(--accent);text-decoration:none;font-size:13px}
main{padding:10px 20px 40px;max-width:1500px}
h2{border-bottom:2px solid var(--fg);padding-bottom:3px;margin-top:34px}
h3{margin:18px 0 6px}
p.note,.cap{color:var(--muted);font-size:12.5px;margin:4px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fill,minmax(var(--min,420px),1fr));align-items:start}
table.kv{border-collapse:collapse;font-size:13px}
table.kv td{padding:2px 14px 2px 0;vertical-align:top}
table.kv td:first-child{color:var(--muted);white-space:nowrap}
.warn{border-radius:6px;padding:8px 12px;margin:6px 0}
.warn.l1{background:#fff6dd;border:1px solid #f0d58a}
.warn.l2{background:#fde8e6;border:1px solid #f1a9a0}
.warn.ok{background:#e9f6ec;border:1px solid #a8d8b3}
.ctl{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 10px;margin:8px 0;font-size:13px;position:sticky;top:42px;z-index:10}
.ctl .grp{display:flex;gap:8px;align-items:center}
.ctl .grp>span{color:var(--muted)}
.ctl label{white-space:nowrap;cursor:pointer}
.viewer{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:6px;background:#fff;cursor:grab;touch-action:none;user-select:none}
.viewer.drag{cursor:grabbing}
.viewer.dark,.layers.dark{background:#000}
.stage{position:absolute;left:0;top:0;transform-origin:0 0}
.stage>img,.stage>svg,.stage>.layers{position:absolute;max-width:none}
.viewer.px img{image-rendering:pixelated}
.vctl{position:absolute;right:8px;top:8px;display:flex;gap:4px;z-index:5}
.vctl button{font-size:14px;min-width:30px;padding:2px 6px;border:1px solid #bbb;background:#fff;border-radius:4px;cursor:pointer}
.coord{position:absolute;left:8px;bottom:6px;font-size:11.5px;background:rgba(255,255,255,.85);padding:1px 6px;border-radius:3px;z-index:5}
svg.boxes rect{fill:none;stroke:#ff2d55;vector-effect:non-scaling-stroke;stroke-width:2}
svg.boxes text{fill:#ff2d55;font-weight:700;paint-order:stroke;stroke:#fff;font-family:sans-serif}
.layers{position:relative;width:100%;aspect-ratio:1/1;background:#fff;isolation:isolate;cursor:zoom-in;overflow:hidden}
.layers>img,.layers>svg{position:absolute;left:0;top:0;width:100%;height:100%}
.layers.composite>img.stain{mix-blend-mode:screen}
.layers.composite>img.s0{filter:url(#tint0)}.layers.composite>img.s1{filter:url(#tint1)}
.layers.composite>img.s2{filter:url(#tint2)}.layers.composite>img.s3{filter:url(#tint3)}
svg.poly path{fill:none;stroke:#111;stroke-width:1;vector-effect:non-scaling-stroke;stroke-opacity:.85}
.dark svg.poly path,.layers.dark svg.poly path{stroke:#fff}
figure.inset{margin:0}
figure.inset figcaption{font-size:12.5px;margin-top:4px}
figure.inset figcaption b{color:var(--accent)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 3px 0 1px;vertical-align:-1px}
.hm .hmimg{position:relative;display:inline-block;max-width:100%;cursor:crosshair;background:repeating-conic-gradient(#eee 0% 25%,#fff 0% 50%) 50%/12px 12px}
.hm .hmimg img{display:block;image-rendering:pixelated;max-width:100%;height:auto}
svg.chart{max-width:100%;height:auto}
.hm .hv{font-size:12px;color:var(--muted);height:16px}
.hm h4,.mapcard h4{margin:0 0 4px;font-size:13.5px}
.mapcard img{display:block;width:100%;image-rendering:auto;background:#fff;border:1px solid var(--line)}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12.5px;margin:4px 0}
#lightbox{position:fixed;inset:0;background:rgba(0,0,0,.75);z-index:100;display:none;align-items:center;justify-content:center}
#lightbox .viewer{width:92vw;height:90vh;background:#fff}
#lightbox .close{position:absolute;right:14px;top:8px;color:#fff;font-size:28px;cursor:pointer;z-index:101}
img.plain{max-width:100%;border:1px solid var(--line)}
)CSS";

const char* kScript = R"JS(
(function(){
function initViewer(v){
  if(v._init){v._fit();return;} v._init=true;
  var st=v.querySelector('.stage'), s=1, tx=0, ty=0, drag=null;
  function W(){return +st.dataset.w;} function H(){return +st.dataset.h;}
  var labels=st.querySelectorAll('svg.boxes text');
  function apply(){st.style.transform='translate('+tx+'px,'+ty+'px) scale('+s+')'; v.classList.toggle('px', s>=2);
    labels.forEach(function(t){t.setAttribute('font-size',(15/s).toFixed(2)); t.setAttribute('stroke-width',(3/s).toFixed(2));});}
  function fit(){var r=v.getBoundingClientRect(); s=Math.min(r.width/W(), r.height/H()); tx=(r.width-W()*s)/2; ty=(r.height-H()*s)/2; apply();}
  function zoomAt(f,cx,cy){var ns=Math.min(Math.max(s*f,0.02),64); tx=cx-(cx-tx)*ns/s; ty=cy-(cy-ty)*ns/s; s=ns; apply();}
  v._fit=fit;
  v.addEventListener('wheel',function(e){e.preventDefault(); var r=v.getBoundingClientRect(); zoomAt(Math.exp(-e.deltaY*0.0015), e.clientX-r.left, e.clientY-r.top);},{passive:false});
  v.addEventListener('pointerdown',function(e){ if(e.target.closest('.vctl,a')) return; drag={x:e.clientX,y:e.clientY,tx:tx,ty:ty}; v.setPointerCapture(e.pointerId); v.classList.add('drag');});
  v.addEventListener('pointermove',function(e){ if(drag){tx=drag.tx+e.clientX-drag.x; ty=drag.ty+e.clientY-drag.y; apply();}
    var c=v.querySelector('.coord'); if(c&&st.dataset.p){var r=v.getBoundingClientRect(); var px=(e.clientX-r.left-tx)/s, py=(e.clientY-r.top-ty)/s;
      c.textContent='x '+(+st.dataset.x0+px*st.dataset.p).toFixed(1)+', y '+(+st.dataset.y0+py*st.dataset.p).toFixed(1)+' µm';}});
  v.addEventListener('pointerup',function(){drag=null; v.classList.remove('drag');});
  v.addEventListener('dblclick',function(e){if(e.target.closest('.vctl'))return; var r=v.getBoundingClientRect(); zoomAt(2,e.clientX-r.left,e.clientY-r.top);});
  v.querySelectorAll('[data-zoom]').forEach(function(b){b.addEventListener('click',function(e){e.stopPropagation(); var r=v.getBoundingClientRect(); var z=b.dataset.zoom; if(z==='fit') fit(); else zoomAt(+z,r.width/2,r.height/2);});});
  fit();
}
function applyCtl(ctl){
  var scopes=document.querySelectorAll(ctl.dataset.scope);
  ctl.querySelectorAll('input').forEach(function(inp){
    scopes.forEach(function(sc){
      if(inp.type==='radio'&&inp.checked){
        sc.querySelectorAll('[data-g="'+inp.dataset.g+'"]').forEach(function(el){el.style.display=(el.dataset.k.split(' ').indexOf(inp.value)>=0)?'':'none';});
        if(inp.dataset.g==='bg'){var dark=inp.value!=='none'; var comp=inp.value==='all';
          (sc.matches('.viewer,.layers')?[sc]:[]).concat([].slice.call(sc.querySelectorAll('.viewer,.layers'))).forEach(function(el){el.classList.toggle('dark',dark); el.classList.toggle('composite',comp);});
          sc.querySelectorAll('.stage').forEach(function(el){el.classList.toggle('composite',comp);});}
      } else if(inp.type==='checkbox'){
        sc.querySelectorAll('[data-g="'+inp.dataset.g+'"]').forEach(function(el){el.style.display=inp.checked?'':'none';});
      } else if(inp.type==='range'){
        sc.querySelectorAll('[data-g="'+inp.dataset.op+'"]').forEach(function(el){el.style.opacity=inp.value/100;});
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
document.addEventListener('DOMContentLoaded',function(){
  document.querySelectorAll('.ctl').forEach(function(ctl){applyCtl(ctl); ctl.addEventListener('input',function(){applyCtl(ctl);}); ctl.addEventListener('change',function(){applyCtl(ctl);});});
  document.querySelectorAll('main .viewer').forEach(initViewer);
  document.querySelectorAll('figure.inset .layers').forEach(function(l){l.addEventListener('click',function(){openBox(l);});});
  var m=document.getElementById('lightbox');
  if(m){m.querySelector('.close').addEventListener('click',function(){m.style.display='none';});
    document.addEventListener('keydown',function(e){if(e.key==='Escape')m.style.display='none';});}
  document.querySelectorAll('.hm .hmimg').forEach(function(h){
    var vals=JSON.parse(document.getElementById(h.dataset.ref).textContent); var nx=+h.dataset.nx, ny=+h.dataset.ny;
    var out=h.parentNode.querySelector('.hv');
    h.addEventListener('mousemove',function(e){var r=h.getBoundingClientRect(); var i=Math.floor((e.clientX-r.left)/r.width*nx), j=Math.floor((e.clientY-r.top)/r.height*ny);
      if(i<0||j<0||i>=nx||j>=ny)return; var v=vals[j*nx+i]; var x=+h.dataset.x0+(i+0.5)*h.dataset.bin, y=+h.dataset.y0+(j+0.5)*h.dataset.bin;
      out.textContent=(v===null?'no data':v)+'  at x '+x.toFixed(0)+', y '+y.toFixed(0)+' µm';});
  });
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

std::string page_head(const std::string& title) {
    std::string h;
    h += "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n";
    h += "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n";
    h += "<title>" + esc(title) + "</title>\n<style>" + std::string(kCss) + "</style>\n</head>\n<body>\n";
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
             " all\" style=\"display:none\" alt=\"\" src=\"" + stain_uris[i] + "\">";
    }
    for (size_t i = 0; i < mol_uris.size(); ++i) {
        if (mol_uris[i].empty()) continue;
        s += "<img class=\"mol\" data-g=\"mol\" data-k=\"" + mol_keys[i] + "\" alt=\"\"" +
             (i == 0 ? "" : " style=\"display:none\"") + " src=\"" + mol_uris[i] + "\">";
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
    (void)c;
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
    for (const auto& L : layers) {
        const std::string attrs = " data-g=\"" + L.group + "\" data-k=\"" + esc(L.key) + "\" class=\"" + L.css_class + "\" alt=\"\"";
        if (!L.tiles.empty()) {
            for (const auto& [w, uri] : L.tiles) {
                if (uri.empty()) continue;
                s += "<img" + attrs + " style=\"" + place(w) + "\" src=\"" + uri + "\">";
            }
        } else if (!L.uri.empty()) {
            s += "<img" + attrs + " style=\"" + place(L.placement) + "\" src=\"" + L.uri + "\">";
        }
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
         "<div class=\"coord\">scroll to zoom, drag to pan</div></div>";
    return s;
}

std::string heatmap_card(const std::string& id, const std::string& title, const std::string& caption,
                         const Grid& grid, const std::vector<double>& values, double vmin, double vmax,
                         bool reverse, int display_width) {
    const Image8 img = grid_to_image(grid, values, vmin, vmax, reverse);
    const std::string uri = png_data_uri(img);
    std::string json = "[";
    char buf[32];
    for (int i = 0; i < grid.size(); ++i) {
        if (i) json += ',';
        const double v = i < static_cast<int>(values.size()) ? values[i] : NAN;
        if (std::isfinite(v)) {
            std::snprintf(buf, sizeof buf, "%.3g", v);
            json += buf;
        } else {
            json += "null";
        }
    }
    json += "]";
    const int dh = std::max(1, static_cast<int>(std::lround(static_cast<double>(display_width) * grid.ny / grid.nx)));
    std::string s = "<div class=\"hm card\"><h4>" + esc(title) + "</h4>";
    s += "<div class=\"hmimg\" data-nx=\"" + std::to_string(grid.nx) + "\" data-ny=\"" + std::to_string(grid.ny) +
         "\" data-x0=\"" + px(grid.x0) + "\" data-y0=\"" + px(grid.y0) + "\" data-bin=\"" + px(grid.bin) +
         "\" data-ref=\"hmv-" + id + "\"><img alt=\"\" width=\"" + std::to_string(display_width) + "\" height=\"" +
         std::to_string(dh) + "\" src=\"" + uri + "\"></div>";
    s += "<div class=\"hv\">hover for values</div>" + svg_colorbar(vmin, vmax, reverse, std::min(display_width, 260));
    s += "<p class=\"cap\">" + caption + "</p>";
    s += "<script type=\"application/json\" id=\"hmv-" + id + "\">" + json + "</script></div>";
    return s;
}

} // namespace baysor::report
