"""Static contract + accessibility assertions for the Flicker Chat UI.

These tests pin the EXISTING client contract (Delphi ruling 6): routes,
request envelope, settings payload, element IDs and explicit archive-search
semantics must survive the visual redesign unchanged.  They also assert the
new accessibility hooks the redesign adds (skip link, dialog focus trap /
restoration, visible focus, touch targets).  No browser or network is used;
everything is read from the three owned static files.
"""

import json
import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "flicker_chat" / "static"
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
CSS = (STATIC / "style.css").read_text(encoding="utf-8")
JS = (STATIC / "app.js").read_text(encoding="utf-8")

# Element IDs present at baseline 89a2a86.  The redesign must not drop any:
# app.js, templates and handlers rely on them.  New IDs may be added.
BASELINE_IDS = {
    "apply", "applyEmbedding", "archive", "archiveTemplate", "attached",
    "available", "calibrateEmbedding", "calibrationExamples",
    "calibrationStatus", "cancel", "chat", "chatSettings", "chosen",
    "closeNav", "closePanel", "config", "configError", "configTemplate",
    "configure", "context", "conversations", "credential", "destination",
    "details", "dialogTitle", "discover", "dismiss", "embeddingConfig",
    "embeddingDestination", "embeddingEnabled", "embeddingHelp",
    "embeddingModel", "embeddingPort", "embeddingProfile",
    "embeddingRevision", "embeddingSettings", "embeddingStatus",
    "embeddingThreshold", "error", "estimate", "filterStatus", "filters",
    "finder", "from", "hint", "input", "inspect", "inspector", "keyField",
    "keyLabel", "keyNote", "latest", "limits", "localFields", "match",
    "memory", "menu", "mode", "modeHint", "modeText", "model", "modelField",
    "new", "output", "port", "preserved", "provider", "query", "remove",
    "results", "sample", "scope", "scopeHelp", "scroll", "searchStatus",
    "send", "shade", "sort", "studies", "target", "threadFilter", "threads",
    "thresholdHelp", "through", "title", "undated", "useCalibration",
    "zone",
}

# Routes referenced through api()/load() at baseline.  The api() helper posts
# to '/api/' + route, so these names are the wire contract.
BASELINE_ROUTES = {
    "around", "calibrate-embedding", "correct", "delete", "embedding",
    "followup", "history", "knowledge-add", "knowledge-link",
    "knowledge-remove", "knowledge-unlink", "models", "new",
    "retain-passage", "revoke-passage", "search", "send", "settings",
    "source", "state", "rehearsal",
}

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "source", "track", "wbr"}


class _Collector(HTMLParser):
    """Collect tags, ids and label/button text with a simple stack."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []          # (tag, attrs-dict, text-buffer-or-None)
        self.ids = []
        self.controls = []       # (tag, attrs, wrapped_in_label, text)
        self.buttons = []        # (attrs, text)
        self.labels_for = set()
        self.mismatched = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "label" and a.get("for"):
            self.labels_for.add(a["for"])
        wrapped = any(t == "label" for t, _, _ in self.stack)
        rec = (tag, a, wrapped, "")
        if tag in ("input", "select", "textarea"):
            self.controls.append(rec)
        if tag not in VOID:
            self.stack.append([tag, a, ""])

    def handle_startendtag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])

    def handle_data(self, data):
        for item in self.stack:
            item[2] += data

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                popped = self.stack[i:]
                del self.stack[i:]
                for t, a, text in popped:
                    if t == "button":
                        self.buttons.append((a, text.strip()))
                return
        self.mismatched.append(tag)


def _parse():
    p = _Collector()
    p.feed(HTML)
    p.close()
    return p


class TestDocumentBasics(unittest.TestCase):
    def test_lang_title_viewport_and_flicker_branding(self):
        self.assertIn('<html lang="en">', HTML)
        self.assertIn("<title>Flicker Chat</title>", HTML)
        self.assertIn('name="viewport"', HTML)
        self.assertIn("Flicker Chat", HTML)
        # flicker_chat module references stay technical-only (no branding loss);
        # the served assets are the three owned files.
        self.assertIn('href="/style.css"', HTML)
        self.assertIn('src="/app.js"', HTML)

    def test_no_external_resources(self):
        # Offline redesign: no CDN fonts/scripts/styles fetched over network.
        self.assertNotIn("http://", HTML)
        self.assertNotIn("https://", HTML)
        self.assertNotIn("url(http", CSS)

    def test_markup_is_balanced_and_ids_unique(self):
        p = _parse()
        self.assertEqual([], p.mismatched)
        dupes = {i for i in p.ids if p.ids.count(i) > 1}
        self.assertEqual(set(), dupes)

    def test_skip_link_to_conversation(self):
        self.assertIn('class="skip-link"', HTML)
        self.assertIn('href="#chat"', HTML)
        self.assertIn('tabindex="-1"', HTML)


class TestIdsAndLabels(unittest.TestCase):
    def test_all_baseline_ids_present(self):
        p = _parse()
        missing = BASELINE_IDS - set(p.ids)
        self.assertEqual(set(), missing, f"missing IDs: {sorted(missing)}")

    def test_every_control_has_accessible_name(self):
        p = _parse()
        unnamed = []
        for _tag, a, wrapped, _text in p.controls:
            cid = a.get("id", "?")
            named = bool(a.get("aria-label") or a.get("aria-labelledby")
                         or wrapped or (cid in p.labels_for))
            if not named:
                unnamed.append(cid)
        self.assertEqual([], unnamed)

    def test_icon_only_buttons_have_aria_label(self):
        p = _parse()
        bad = []
        for a, text in p.buttons:
            if not text and not a.get("aria-label"):
                bad.append(a.get("id", "(no id)"))
        self.assertEqual([], bad)

    def test_dialog_is_labelled(self):
        self.assertRegex(HTML, r"<dialog[^>]*aria-labelledby=\"dialogTitle\"")
        self.assertIn('id="dialogTitle"', HTML)

    def test_error_and_status_regions(self):
        self.assertRegex(HTML, r'id="configError" role="alert"')
        self.assertRegex(HTML, r'id="embeddingStatus"[^>]*role="status"')
        self.assertRegex(HTML, r'id="error" role="alert"')
        self.assertRegex(HTML, r'id="searchStatus" role="status"')


class TestClientContract(unittest.TestCase):
    def test_routes_include_provider_sign_in(self):
        found = set(re.findall(r"\bapi\('([^']+)'", JS))
        found |= set(re.findall(r"\bload\('([^']+)'", JS))
        self.assertEqual(BASELINE_ROUTES | {"oauth/start", "oauth/status", "oauth/cancel", "oauth/disconnect",
            "oauth/models", "oauth/check",
            "import-ticket", "import-cancel", "import-save", "imports", "import-read",
            "import-delete", "import-continue", "chat-export", "traces", "traces-clear",
            "privacy", "privacy-update", "privacy-export", "chat-selection", "pin-turn", "unpin-turn", "routing-preview"}, found)

    def test_api_helper_envelope_and_error_shape(self):
        self.assertIn("fetch('/api/' + route", JS)
        self.assertIn("session, revision:state.connection?.revision", JS)
        self.assertIn("embedding_revision:state.embedding_revision", JS)
        self.assertIn("thread:state.current", JS)
        self.assertIn("payload.error ||", JS)  # {error:...} responses
        self.assertIn("fetch('/studies.json')", JS)

    def test_settings_and_models_payload_keys(self):
        # Model discovery payload (api('models', payload())).
        self.assertIn("provider:provider.value", JS)
        self.assertIn("api_key:secret.value.trim()", JS)
        self.assertIn("reuse:reuse()", JS)
        self.assertIn("c.has_key", JS)
        # Settings payload adds model/context/max_output/target.
        self.assertIn("model:plan() ? planModel.value : model.value.trim()", JS)
        self.assertIn("context:+context.value", JS)
        self.assertIn("max_output:+output.value", JS)
        self.assertIn("target:+target.value", JS)
        # Public response fields consumed by the UI.
        for token in ("state.connection = connection",
                      "state.budget = connection.limit",
                      "connection.unit", "embedding_revision"):
            self.assertIn(token, JS)

    def test_only_profile_controls_and_rehearsal_added(self):
        self.assertIn("state.control_support", JS)
        self.assertIn("controls:selectedControls(),revision:c.revision", JS)
        self.assertIn("c.controls?.[name] ?? ''", JS)
        self.assertIn("support === 'unsupported'", JS)
        self.assertIn("hidden = !state.agent_mode", JS)
        combined = (JS + HTML + CSS).lower()
        for invented in ("temperature", "max_tokens", "top_p",
                         "system_prompt", "chat_revision", "base_url"):
            self.assertNotIn(invented, combined)
        # The binary import endpoint uses fetch directly instead of the JSON helper.
        literals = re.findall(r"'/api/([a-z-]+)'", JS)
        self.assertEqual(["import-preview"], literals)

    def test_zero_values_survive(self):
        # Threshold 0 must not collapse to the 0.5 default; numeric fields
        # are coerced with +value so 0 is sent rather than dropped.
        self.assertIn("embedding?.threshold ?? 0.5", JS)
        self.assertIn("threshold:+$('embeddingThreshold').value", JS)
        self.assertIn("context:+context.value", JS)
        self.assertIn("target:+target.value", JS)

    def test_session_only_credential_and_clearing(self):
        self.assertIn("sessionStorage.flickerChatSession", JS)
        # Clearing on dialog close (covers Escape, dismiss and Cancel).
        self.assertRegex(JS, r"addEventListener\('close',\s*\(\) => \{[^}]*credential[^}]*value = ''")
        # Cancel clears explicitly before closing as a second guarantee.
        self.assertIn("$('cancel').onclick = () => { secret.value = ''; dialog.close(); };", JS)

    def test_stale_revision_blocks_apply_visibly(self):
        # While applying, both forms go inert and Escape/cancel is blocked;
        # failures surface in the role=alert configError region.
        self.assertIn("chatForm.inert = embeddingForm.inert = value", JS)
        self.assertIn("dialog.oncancel", JS)
        self.assertIn("event.preventDefault()", JS)
        self.assertIn("status.textContent = err.message", JS)

    def test_archive_search_is_explicit_and_scoped(self):
        self.assertIn("does not add results to your next message", HTML)
        self.assertIn(
            "Archive reads never select a conversation or alter the next "
            "model request.", JS)
        self.assertIn('<option value="thread">This conversation</option>', HTML)
        self.assertIn('<option value="all">Personal chats except samples</option>', HTML)
        for fid in ("scope", "match", "sort", "from", "through", "undated"):
            self.assertIn(f'id="{fid}"', HTML)


class TestKeyboardFocusAndResponsive(unittest.TestCase):
    def test_visible_focus_for_all_controls(self):
        self.assertIn(":focus-visible", CSS)
        self.assertIn("input:focus-visible", CSS)
        self.assertIn("select:focus-visible", CSS)

    def test_dialog_focus_trap_hook(self):
        self.assertIn("dialog.addEventListener('keydown'", JS)
        self.assertIn("trapDialogTab", JS)
        self.assertIn("event.key === 'Tab'", JS)
        # Closed <details> contents must stay hidden/unfocusable even though
        # author button display would otherwise override the UA rule.
        self.assertIn("details:not([open])", CSS)
        self.assertIn("details:not([open])", JS)

    def _focusable_in_source(self):
        m = re.search(r"function focusableIn\(root\) \{.*?\n\}", JS, re.S)
        if m is None:
            self.fail("focusableIn(root) definition not found")
        return m.group(0)

    def test_focusable_includes_summary_with_own_closed_details_exemption(self):
        # Stage-2 I1 (WCAG 2.1.1): the calibration <summary> inside a closed
        # <details> is natively focusable (tabIndex 0) and must stay in the
        # dialog Tab cycle.  Pin the exemption STRUCTURE, not just the word
        # "summary": only a SUMMARY whose parentElement is its nearest closed
        # <details>, with no further closed ancestor above that <details>,
        # survives the closed-details filter; every other closed descendant
        # (and a summary hidden behind an outer closed <details>) is out.
        src = self._focusable_in_source()
        sel = re.search(r"querySelectorAll\('([^']+)'\)", src)
        if sel is None:
            self.fail("focusableIn must query controls by selector")
        tokens = [t.strip() for t in sel.group(1).split(",")]
        self.assertIn("summary", tokens,
                      "selector must include summary so a closed details' own "
                      "summary is a focus-trap candidate")
        # The old blanket exclusion would drop even an own-summary.
        self.assertNotIn("!node.closest('details:not([open])')", src)
        # Own-summary exemption: tag check + direct-parent equality against
        # the nearest closed details returned by closest().
        self.assertRegex(src, r"node\.tagName\s*===\s*'SUMMARY'")
        self.assertRegex(src, r"node\.parentElement\s*===\s*closed\b")
        # Nested guard: the own closed details itself must not sit inside
        # another closed details' (hidden) content.
        self.assertRegex(
            src,
            r"!closed\.parentElement\?\.\s*closest\('details:not\(\[open\]\)'\)")

    @unittest.skipUnless(shutil.which("node"), "node not available")
    def test_focusable_in_exemption_logic_executes_correctly(self):
        # Execute the REAL extracted focusableIn() under node against a
        # minimal DOM stub (parentElement/closest/tagName/getClientRects).
        # Every candidate reports a client rect, so inclusion is decided by
        # the selector-independent closed-details logic alone (the CSS
        # display:none rule is pinned separately above).
        src = self._focusable_in_source()
        harness = r"""
function N(id, tag, parent, opts) {
  opts = opts || {};
  return {
    id: id, tagName: String(tag).toUpperCase(),
    parentElement: parent || null, disabled: !!opts.disabled,
    open: !!opts.open, _inert: !!opts.inert,
    getClientRects: function () { return [{}]; },
    closest: function (sel) {
      var n = this;
      while (n) {
        if (sel === '[inert]' && n._inert) return n;
        if (sel === 'details:not([open])' && n.tagName === 'DETAILS' && !n.open) return n;
        n = n.parentElement;
      }
      return null;
    }
  };
}
var rootEl = N('root', 'div', null);
var dismiss = N('dismiss', 'button', rootEl);
var firstField = N('firstField', 'input', rootEl);
var applyEmbedding = N('applyEmbedding', 'button', rootEl);
var closed = N('closed', 'details', rootEl, {open: false});
var calibSummary = N('calibSummary', 'summary', closed);
var calibArea = N('calibrationExamples', 'textarea', closed);
var calibBtn = N('calibrateEmbedding', 'button', closed);
var wrap = N('wrap', 'div', closed);
var wrappedSummary = N('wrappedSummary', 'summary', wrap);
var openD = N('openD', 'details', rootEl, {open: true});
var openSummary = N('openSummary', 'summary', openD);
var openBtn = N('openBtn', 'button', openD);
var outerClosed = N('outerClosed', 'details', rootEl, {open: false});
var innerClosed = N('innerClosed', 'details', outerClosed, {open: false});
var innerSummaryInOuter = N('innerSummaryInOuter', 'summary', innerClosed);
var innerBtnInOuter = N('innerBtnInOuter', 'button', innerClosed);
var innerOpen = N('innerOpen', 'details', outerClosed, {open: true});
var summaryInOuterOpenInner = N('summaryInOuterOpenInner', 'summary', innerOpen);
var btnInOuterOpenInner = N('btnInOuterOpenInner', 'button', innerOpen);
var outerOpen = N('outerOpen', 'details', rootEl, {open: true});
var innerClosed2 = N('innerClosed2', 'details', outerOpen, {open: false});
var innerSummaryOwn = N('innerSummaryOwn', 'summary', innerClosed2);
var innerBtnClosed2 = N('innerBtnClosed2', 'button', innerClosed2);
var inertBox = N('inertBox', 'div', rootEl, {inert: true});
var inertBtn = N('inertBtn', 'button', inertBox);
var all = [dismiss, firstField, calibSummary, calibArea, calibBtn,
  wrappedSummary, openSummary, openBtn, innerSummaryInOuter, innerBtnInOuter,
  summaryInOuterOpenInner, btnInOuterOpenInner, innerSummaryOwn,
  innerBtnClosed2, applyEmbedding, inertBtn];
var root = { querySelectorAll: function (sel) { return all; } };
console.log(JSON.stringify(focusableIn(root).map(function (n) { return n.id; })));
"""
        proc = subprocess.run(["node", "-e", src + harness],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(0, proc.returncode, proc.stderr)
        got = json.loads(proc.stdout.strip().splitlines()[-1])
        # Reachable: plain controls; own summary of a closed details; summary
        # and controls of an OPEN details; own summary of a closed details
        # nested inside an OPEN outer details.  Unreachable: controls and
        # non-direct summaries inside a closed details; anything inside a
        # closed outer details (incl. a nested own-summary); inert content.
        self.assertEqual(
            ["dismiss", "firstField", "calibSummary", "openSummary",
             "openBtn", "innerSummaryOwn", "applyEmbedding"],
            got)

    def test_touch_target_minors_44px(self):
        # Enumerated CSS minors: the more specific .byline .turnLink rule
        # (36px) must not defeat the 44px touch target, and #configure /
        # #latest must reach 44px as well.
        self.assertRegex(CSS, r"\.byline \.turnLink\{[^}]*min-height:44px")
        self.assertRegex(CSS, r"#configure\{[^}]*min-height:44px")
        self.assertRegex(CSS, r"#latest\{[^}]*min-height:44px")
        self.assertNotRegex(CSS, r"\.byline \.turnLink\{[^}]*min-height:36px")
        self.assertNotRegex(CSS, r"#configure\{[^}]*min-height:40px")

    def test_dialog_focus_restoration_hook(self):
        self.assertIn("dialogReturnFocus", JS)
        self.assertIn("Escape", JS)

    def test_reduced_motion_respected(self):
        self.assertIn("@media(prefers-reduced-motion:reduce)", CSS)

    def test_responsive_reflow_and_touch_targets(self):
        self.assertIn("@media(max-width:1080px)", CSS)
        self.assertIn("@media(max-width:760px)", CSS)
        self.assertIn("min-height:44px", CSS)
        self.assertIn("100dvh", CSS)

    def test_modern_palette_tokens(self):
        # Redesign must be visibly new, not a recolour-by-renaming of the old
        # teal/mint tokens alone.
        self.assertIn("--accent:", CSS)
        self.assertIn("--paper:", CSS)
        self.assertIn("--radius-panel:", CSS)

    def test_empty_and_error_states_present(self):
        self.assertIn(".empty", CSS)
        self.assertIn("No matching titles", JS)
        self.assertIn("No matches. Try other words", JS)
        self.assertIn("Start a conversation", JS)


class TestPrivacyControls(unittest.TestCase):
    def test_privacy_controls_and_safe_defaults(self):
        self.assertIn('id="privacy" aria-haspopup="dialog"', HTML)
        self.assertIn('Model replies are AI-generated and can be wrong', HTML)
        self.assertIn("offline:'Local recall · no AI reply'", JS)
        self.assertIn("model:'AI-generated reply'", JS)
        self.assertIn("for (const days of [0,1,7,30])", JS)
        self.assertIn('policy_revision:policy.revision', JS)
        self.assertIn('inventory.previews > 0', JS)
        self.assertIn("scopes.filter(item => item.check.checked)", JS)
        self.assertIn("if (!selected.length) { status.textContent = 'Select at least one category to export.'", JS)
        self.assertIn("if (!authority.checked)", JS)
        self.assertIn('selected,authorized:true', JS)
        self.assertIn('Request preview settings', JS)
        self.assertIn('View or clear diagnostics', JS)
        self.assertIn('View or remove imports', JS)
        self.assertIn('Delete current conversation', JS)


if __name__ == "__main__":
    unittest.main()
