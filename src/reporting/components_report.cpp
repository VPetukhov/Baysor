// Top-level report of a split run (`run --plot` on a dataset with several
// tissue pieces): the schematic of the components with their ids, a summary
// table and links to the reports of each component. It reads no molecule
// data: the per-component reports hold the maps.

#include "report_internal.h"

#include <cstdio>

namespace baysor {

namespace {

std::string thousands(std::int64_t n) {
    std::string digits = std::to_string(n < 0 ? -n : n);
    std::string out;
    for (std::size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return (n < 0 ? "-" : "") + out;
}

std::string fixed(double v, const char* format) {
    char buf[64];
    std::snprintf(buf, sizeof buf, format, v);
    return buf;
}

std::string link(const std::string& href, const std::string& label) {
    if (href.empty()) return "";
    return "<a href=\"" + report::esc(href) + "\">" + report::esc(label) + "</a>";
}

} // namespace

std::string components_report_html(const ComponentsReportInputs& in) {
    using namespace report;
    std::string h = page_head("Baysor segmentation report: tissue pieces");
    h += "<header class=\"top\"><b>Baysor segmentation report: tissue pieces</b>" +
         nav({{"pieces-map", "Map"}, {"pieces-table", "Components"}}) + "</header><main>";

    std::int64_t n_molecules = 0, n_cells = 0;
    for (const auto& r : in.rows) {
        n_molecules += r.n_molecules;
        n_cells += r.n_cells;
    }
    std::vector<std::pair<std::string, std::string>> rows;
    if (!in.input_path.empty()) rows.push_back({"Input", esc(in.input_path)});
    if (!in.command.empty()) rows.push_back({"Command", "<code>" + esc(in.command) + "</code>"});
    rows.push_back({"Components", std::to_string(in.rows.size())});
    rows.push_back({"Molecules / cells", thousands(n_molecules) + " / " + thousands(n_cells)});
    h += "<h2 id=\"pieces-summary\">Summary</h2>";
    h += "<p class=\"note\">The dataset holds several disconnected tissue pieces (components). Each was "
         "segmented on its own, with its own parameters (gene filter, scale, number of initial cells, noise "
         "model, molecule clusters, NCV colours), exactly as a separate run on its molecules; its complete "
         "outputs and reports are in <code>components/&lt;id&gt;/</code>. The top-level files merge them: "
         "every molecule and cell has a <code>component</code> column, and the cells of component "
         "<i>c</i> are numbered after those of components 1 to <i>c</i> - 1. Molecule clusters and NCV "
         "colours are computed per component and cannot be compared across components.</p>";
    h += "<div class=\"card\">" + kv_table(rows) + "</div>";
    for (const auto& note : in.notes) h += "<div class=\"warn l1\">" + esc(note) + "</div>";

    h += "<h2 id=\"pieces-map\">Map of the components</h2>";
    h += "<p class=\"note\">Each colour is one component, labelled with its id; molecules on the glass and "
         "small debris pieces belong to the nearest component and are drawn in its colour (grey: below the "
         "tissue density). Also written as <code>components.png</code>.</p>";
    if (!in.schematic_png_uri.empty()) {
        h += "<img class=\"plain\" alt=\"Map of the components\" src=\"" + in.schematic_png_uri + "\">";
    }

    h += "<h2 id=\"pieces-table\">Components</h2>";
    h += "<div class=\"card\"><table class=\"kv\"><tr><td>id</td><td>molecules</td><td>genes</td>"
         "<td>cells</td><td>cell names</td><td>scale</td><td>iterations</td><td>time</td><td>status</td>"
         "<td>reports</td></tr>";
    for (const auto& r : in.rows) {
        std::string reports = link(r.segmentation_report, "segmentation");
        const std::string dataset = link(r.dataset_report, "dataset");
        if (!dataset.empty()) reports += (reports.empty() ? "" : " &middot; ") + dataset;
        const std::string names = r.n_cells > 0
            ? "cell_" + std::to_string(r.first_cell) + " &ndash; cell_" + std::to_string(r.last_cell)
            : "&ndash;";
        h += "<tr><td><b>" + std::to_string(r.id) + "</b></td><td>" + thousands(r.n_molecules) +
             "</td><td>" + std::to_string(r.n_genes) + "</td><td>" + thousands(r.n_cells) + "</td><td>" +
             names + "</td><td>" + (r.scale > 0 ? fixed(r.scale, "%.2f") : "&ndash;") + "</td><td>" +
             (r.n_iters > 0 ? std::to_string(r.n_iters) : "&ndash;") + "</td><td>" +
             (r.seconds > 0 ? fixed(r.seconds, "%.0f s") : "&ndash;") + "</td><td>" + esc(r.status) +
             "</td><td>" + reports + "</td></tr>";
    }
    h += "</table></div>";
    h += "</main>" + page_tail();
    return h;
}

} // namespace baysor
