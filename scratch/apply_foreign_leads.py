import json
import re

# Read admin.html
with open('admin/admin.html', 'r', encoding='utf-8') as f:
    html = f.read()

# 1. Add CSS for .btn-foreign-leads
css_target = "/* Day/Night Toggle Switch */\n.day-night-toggle {"
css_replacement = """/* 10 Foreign Leads Quick-Load Button */
.btn-foreign-leads {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: linear-gradient(135deg, rgba(42, 157, 174, 0.12), rgba(16, 185, 129, 0.12));
  border: 1px solid rgba(42, 157, 174, 0.35);
  color: #2A9DAE;
  font-weight: 600;
  font-size: 0.82rem;
  padding: 6px 14px;
  border-radius: 999px;
  cursor: pointer;
  transition: all 0.2s ease;
  white-space: nowrap;
  font-family: inherit;
}
.btn-foreign-leads:hover {
  background: linear-gradient(135deg, #2A9DAE, #10b981);
  color: #ffffff;
  border-color: transparent;
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(42, 157, 174, 0.28);
}
.btn-foreign-leads:active {
  transform: translateY(0);
}
.btn-foreign-leads.active {
  background: #2A9DAE;
  color: #ffffff;
  border-color: #2A9DAE;
  box-shadow: 0 2px 8px rgba(42, 157, 174, 0.3);
}
[data-theme="dark"] .btn-foreign-leads,
.dark-theme .btn-foreign-leads {
  background: linear-gradient(135deg, rgba(42, 157, 174, 0.22), rgba(16, 185, 129, 0.18));
  border-color: rgba(42, 157, 174, 0.45);
  color: #38bdf8;
}
[data-theme="dark"] .btn-foreign-leads:hover,
.dark-theme .btn-foreign-leads:hover {
  background: linear-gradient(135deg, #0ea5e9, #10b981);
  color: #ffffff;
}
[data-theme="dark"] .btn-foreign-leads.active,
.dark-theme .btn-foreign-leads.active {
  background: #0ea5e9;
  color: #ffffff;
  border-color: #0ea5e9;
}

/* Day/Night Toggle Switch */
.day-night-toggle {"""

if css_target in html:
    html = html.replace(css_target, css_replacement, 1)
    print("1. Added .btn-foreign-leads CSS successfully!")
else:
    print("Warning: css_target not found!")

# 2. Add button in .header-actions
btn_target = '<div class="header-actions">\n      <!-- Day (Light) / Night (Dark) Toggle -->'
btn_replacement = """<div class="header-actions">
      <!-- 10 Foreign Test Leads (USD $) -->
      <button type="button" class="btn-foreign-leads" id="loadForeignTestLeadsBtn" title="Load 10 International Foreigner Dummy Test Leads with USD ($) budgets">
        <i class="bi bi-globe-americas"></i> 10 Foreign Leads ($)
      </button>

      <!-- Day (Light) / Night (Dark) Toggle -->"""

if btn_target in html:
    html = html.replace(btn_target, btn_replacement, 1)
    print("2. Added #loadForeignTestLeadsBtn in header-actions successfully!")
else:
    print("Warning: btn_target not found!")

# 3. Update OPTIONS.budget_range
budget_target = 'budget_range: ["Up to 25 lakh","25 lakh - 50 lakh","50 lakh - 1 crore","1 crore - 2 crore","Above 2 crore"],'
budget_replacement = """budget_range: [
    "Up to 25 lakh", "25 lakh - 50 lakh", "50 lakh - 1 crore", "1 crore - 2 crore", "Above 2 crore",
    "$300,000 - $500,000", "$500,000 - $750,000", "$600,000 - $900,000", "$750,000 - $1,100,000",
    "$800,000 - $1,200,000", "$1,200,000 - $1,800,000", "$1,500,000 - $2,500,000", "$2,000,000 - $3,500,000", "$3,000,000 - $5,000,000"
  ],"""

if budget_target in html:
    html = html.replace(budget_target, budget_replacement, 1)
    print("3. Updated OPTIONS.budget_range with USD options successfully!")
else:
    print("Warning: budget_target not found!")

# Read json dataset
with open('scratch/foreign_leads.json', 'r', encoding='utf-8') as f:
    foreign_data = json.load(f)

json_str = json.dumps(foreign_data, indent=2)

# 4. Insert DUMMY_FOREIGN_LEADS and loadForeignTestLeads function right after CACHE declaration
cache_target = "let CACHE = { contact: [], enquiry: [], upsert: [], conversations: [], calendly: [], questions: [] };"
cache_replacement = f"""let CACHE = {{ contact: [], enquiry: [], upsert: [], conversations: [], calendly: [], questions: [] }};

// 10 International Foreign Dummy Test Leads Dataset (USD Currency)
const DUMMY_FOREIGN_LEADS = {json_str};

// Load 10 International Foreigner Dummy Leads across all CRM tables
function loadForeignTestLeads(notify = true) {{
  window.__foreignLeadsActive = true;
  const btn = document.getElementById("loadForeignTestLeadsBtn");
  if (btn) btn.classList.add("active");

  CACHE.contact = JSON.parse(JSON.stringify(DUMMY_FOREIGN_LEADS.contacts));
  CACHE.enquiry = JSON.parse(JSON.stringify(DUMMY_FOREIGN_LEADS.enquiries));
  CACHE.upsert = JSON.parse(JSON.stringify(DUMMY_FOREIGN_LEADS.upsert));
  CACHE.calendly = JSON.parse(JSON.stringify(DUMMY_FOREIGN_LEADS.calendly));
  CACHE.conversations = JSON.parse(JSON.stringify(DUMMY_FOREIGN_LEADS.conversations));
  CACHE.summary_bhk = JSON.parse(JSON.stringify(DUMMY_FOREIGN_LEADS.summary.bhk));

  table("#contactTable", "contact", CACHE.contact);
  table("#enqTable", "enquiry", CACHE.enquiry);
  allLeadsTable(CACHE.contact, CACHE.enquiry, CACHE.conversations);
  upsertLeadsTable(CACHE.upsert);
  calendlyTable(CACHE.calendly);
  convTable(CACHE.conversations);

  const total = DUMMY_FOREIGN_LEADS.summary.total;
  if ($("#total")) $("#total").innerHTML = `<i class="bi bi-layers-fill"></i> Total: ${{total}} Leads (All USD $)`;
  
  const calBadge = $("#sideNavCalBadge");
  if (calBadge) calBadge.textContent = CACHE.calendly.length;
  const convBadge = $("#sideNavConvBadge");
  if (convBadge) convBadge.textContent = CACHE.conversations.length;

  const revEl = $("#analyticsRevVal");
  if (revEl) revEl.textContent = total;
  const expEl = $("#analyticsExpVal");
  if (expEl) expEl.textContent = DUMMY_FOREIGN_LEADS.summary.cards.hot;
  const profitEl = $("#analyticsProfitVal");
  if (profitEl) profitEl.textContent = "+90%";

  const immEl = $("#leadImmediateVal");
  if (immEl) immEl.textContent = DUMMY_FOREIGN_LEADS.summary.cards.immediate;
  const cashEl = $("#leadCashVal");
  if (cashEl) cashEl.textContent = DUMMY_FOREIGN_LEADS.summary.cards.cash;
  const hbEl = $("#leadHighBudgetVal");
  if (hbEl) hbEl.textContent = DUMMY_FOREIGN_LEADS.summary.cards.high_budget;
  const newTodayEl = $("#pipelineNewTodayVal");
  if (newTodayEl) newTodayEl.textContent = 4;
  const hotRateEl = $("#pipelineHotRateVal");
  if (hotRateEl) hotRateEl.textContent = "90%";

  if ($("#cards")) {{
    const sCards = {{
      new_today: 4,
      contacts_total: CACHE.contact.length,
      enquiries_total: CACHE.enquiry.length,
      conversations_total: CACHE.conversations.length,
      hot_leads_total: DUMMY_FOREIGN_LEADS.summary.cards.hot,
      immediate: DUMMY_FOREIGN_LEADS.summary.cards.immediate,
      cash: DUMMY_FOREIGN_LEADS.summary.cards.cash,
      high_budget: DUMMY_FOREIGN_LEADS.summary.cards.high_budget,
    }};
    $("#cards").innerHTML = CARDS.map(([k, label, ic, bg, fg, pill]) => `
      <div class="card" style="--bg:${{bg}};--ic:${{fg}};">
        <div class="card-head">
          <span class="ic"><i class="bi ${{ic}}"></i></span>
          <span class="card-pill">${{pill}}</span>
        </div>
        <div class="card-val">${{sCards[k] ?? 0}}</div>
        <div class="card-title">${{label}}</div>
      </div>`).join("");
  }}

  if (typeof donut === "function") donut(CACHE.summary_bhk);
  if (typeof renderBarChart === "function") renderBarChart();
  if (typeof renderHeatmap === "function") renderHeatmap();
  if (typeof renderLatestContact === "function") renderLatestContact(CACHE.contact);
  if (typeof renderLatestEnquiries === "function") renderLatestEnquiries(CACHE.enquiry);

  if ($("#err")) $("#err").hidden = true;

  if (notify) {{
    showAlert({{
      title: "10 FOREIGN LEADS LOADED",
      message: "10 international test cases from USA 🇺🇸, UK 🇬🇧, Germany 🇩🇪, UAE 🇦🇪, Singapore 🇸🇬, Canada 🇨🇦, France 🇫🇷, Australia 🇦🇺, Switzerland 🇨🇭, and Italy 🇮🇹 with USD ($) budgets have been successfully populated across All Leads, Enquiries, Contacts, Upsert, Calendly, and WhatsApp AI Conversations.",
      type: "success"
    }});
  }}
}}"""

if cache_target in html:
    html = html.replace(cache_target, cache_replacement, 1)
    print("4. Added DUMMY_FOREIGN_LEADS & loadForeignTestLeads successfully!")
else:
    print("Warning: cache_target not found!")

# 5. Connect button click handler and auto-load if empty in initDashboard
init_target = """// Initial load - optimized parallel execution
(async function initDashboard() {
  await Promise.allSettled([
    refreshDashboard(),
    loadTable("contact", "#contactTable"),
    loadTable("enquiry", "#enqTable"),
    loadAllLeads(),
    loadUpsertLeads(),
    loadCalendlyLeads(),
    loadConversations(),
    loadQuestions(),
  ]);
  setTimeout(bindTableScrollListeners, 200);
})();"""

init_replacement = """// Connect 10 Foreign Leads Quick-Load Button
document.getElementById("loadForeignTestLeadsBtn")?.addEventListener("click", () => {
  loadForeignTestLeads(true);
});

// Initial load - optimized parallel execution
(async function initDashboard() {
  await Promise.allSettled([
    refreshDashboard(),
    loadTable("contact", "#contactTable"),
    loadTable("enquiry", "#enqTable"),
    loadAllLeads(),
    loadUpsertLeads(),
    loadCalendlyLeads(),
    loadConversations(),
    loadQuestions(),
  ]);
  // Automatically activate the 10 foreign test leads if the database is initially empty
  const hasLeads = (CACHE.contact && CACHE.contact.length > 0) || (CACHE.enquiry && CACHE.enquiry.length > 0);
  if (!hasLeads) {
    loadForeignTestLeads(false);
  }
  setTimeout(bindTableScrollListeners, 200);
})();"""

if init_target in html:
    html = html.replace(init_target, init_replacement, 1)
    print("5. Connected loadForeignTestLeadsBtn & initial fallback successfully!")
else:
    print("Warning: init_target not found!")

# 6. Update autoRefreshLiveData to honor window.__foreignLeadsActive
refresh_target = "async function autoRefreshLiveData() {\n  if (isAutoRefreshing || document.hidden) return; // Skip background polling when tab is inactive"
refresh_replacement = "async function autoRefreshLiveData() {\n  if (isAutoRefreshing || document.hidden || window.__foreignLeadsActive) return; // Skip polling when tab inactive or foreign test leads active"

if refresh_target in html:
    html = html.replace(refresh_target, refresh_replacement, 1)
    print("6. Updated autoRefreshLiveData successfully!")
else:
    print("Warning: refresh_target not found!")

# 7. Update delete handler for offline/dummy lead deletion
delete_target = """        if (entityKey === "conversations" || entityKey === "conversation") {
          await api(`/api/admin/conversations/${id}`, { method: "DELETE" });
        } else if (entityKey === "calendly" || entityKey === "upsert") {
          await api(`/api/admin/calendly-leads/${id}`, { method: "DELETE" });
        } else if (ENTITIES[entityKey]) {
          await api(`${ENTITIES[entityKey].api}/${id}`, { method: "DELETE" });
        }"""

delete_replacement = """        const isDummy = String(id).startsWith("c-") || String(id).startsWith("e-") || String(id).startsWith("up-") || String(id).startsWith("cal-") || String(id).startsWith("conv-");
        if (isDummy) {
          // Remove dummy lead from active cache
          if (entityKey === "contact") CACHE.contact = (CACHE.contact || []).filter(r => r.id !== id);
          else if (entityKey === "enquiry") CACHE.enquiry = (CACHE.enquiry || []).filter(r => r.id !== id);
          else if (entityKey === "upsert") CACHE.upsert = (CACHE.upsert || []).filter(r => r.id !== id);
          else if (entityKey === "calendly") CACHE.calendly = (CACHE.calendly || []).filter(r => r.id !== id);
          else if (entityKey === "conversations" || entityKey === "conversation") CACHE.conversations = (CACHE.conversations || []).filter(r => r.id !== id);
        } else {
          if (entityKey === "conversations" || entityKey === "conversation") {
            await api(`/api/admin/conversations/${id}`, { method: "DELETE" });
          } else if (entityKey === "calendly" || entityKey === "upsert") {
            await api(`/api/admin/calendly-leads/${id}`, { method: "DELETE" });
          } else if (ENTITIES[entityKey]) {
            await api(`${ENTITIES[entityKey].api}/${id}`, { method: "DELETE" });
          }
        }"""

if delete_target in html:
    html = html.replace(delete_target, delete_replacement, 1)
    print("7. Updated delete handler for dummy leads successfully!")
else:
    print("Warning: delete_target not found!")

# Save admin.html
with open('admin/admin.html', 'w', encoding='utf-8') as f:
    f.write(html)

print("admin.html updated successfully!")
