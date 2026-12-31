"""ChatGPT plan controls and an offline exercise of the real settings handlers."""

import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from flicker_chat.settings import Connection


class PlanSettingsTests(unittest.TestCase):
    def setUp(self):
        self.draft = dict(provider="openai", auth_method="oauth", model="", port=1234,
                          context=4608, max_output=4096, target=0)
        self.credential = SimpleNamespace(visible_models=frozenset())
        self.signed_in = Connection().configure(self.draft, oauth=self.credential)

    def test_sign_in_before_selection_and_reserve(self):
        self.assertEqual(self.signed_in.public()["model"], "")
        self.assertEqual(self.signed_in.public()["auth_method"], "oauth")
        with self.assertRaisesRegex(ValueError, "Choose a model"):
            self.signed_in.configure(self.draft)
        selected = self.signed_in.configure(dict(self.draft, model="example"))
        self.assertIs(selected.oauth, self.credential)
        self.assertEqual(selected.budget.max_output, 4096)
        self.assertEqual(selected.budget.limit, 512)
        with self.assertRaisesRegex(ValueError, "output reserve"):
            selected.configure(dict(self.draft, model="example", max_output=4097))
        self.assertEqual(selected.generation_options()["resolved_controls"].payload_fragment(), {})
        for bad in [None, " ", "https://example.org"]:
            with self.subTest(model=bad), self.assertRaises(ValueError):
                Connection().configure(dict(self.draft, model=bad), oauth=self.credential)
        with self.assertRaises(ValueError):
            Connection("openai", "", key="synthetic")
        with self.assertRaises(ValueError):
            Connection("google", "", oauth=self.credential)

    def test_public_connection_reflects_model_removal_and_return(self):
        selected = self.signed_in.configure(dict(self.draft, model="example"))
        self.assertNotIn("model_available", self.signed_in.public())
        self.credential.visible_models = frozenset({"other"})
        self.assertIs(selected.public()["model_available"], False)
        self.assertEqual(selected.public()["model"], "example")
        self.assertNotIn("visible_models", selected.public())
        self.credential.visible_models = frozenset({"other", "example"})
        self.assertNotIn("model_available", selected.public())
        self.assertNotIn("model_available", Connection("openai", "example", key="synthetic").public())

    def test_overrides_are_rejected_for_plan_only(self):
        for name, value in dict(temperature=0, top_p=0, top_k=0, reasoning_effort="low").items():
            draft = dict(self.draft, controls={name: value})
            with self.subTest(control=name):
                with self.assertRaisesRegex(ValueError, "overrides"):
                    Connection().configure(draft, oauth=self.credential)
                with self.assertRaisesRegex(ValueError, "unsupported"):
                    self.signed_in.configure(dict(draft, model="example"))
                byok = Connection().configure(dict(draft, model="example", auth_method="api_key",
                                                   api_key="synthetic"))
                self.assertEqual(byok.public()["controls"], {name: value})

    @unittest.skipUnless(shutil.which("node"), "node not available")
    def test_account_picker_and_explicit_check(self):
        script = (Path(__file__).resolve().parents[1] / "flicker_chat/static/app.js").read_text()
        handlers = (script[script.index("function renderChat()"):script.index("function tier(")]
                    + script[script.index("function resize()"):script.index("input.oninput = resize;")]
                    + script[script.index("const providers = "):script.index("$('mode').onclick =")])
        # Run app.js's settings handlers with a small, synthetic DOM and provider.
        harness = r"""
const assert = require('node:assert/strict');
const nodes = new Map();
function el(tag, cls, textContent) {
  return {value:'', textContent, children:[], isConnected:true, content:{cloneNode(){}},
    replaceChildren(...items) {this.children = items; this.value = items[0]?.value || '';},
    append(...items) {this.children.push(...items);}, focus(){}, reportValidity(){return true;}};
}
const $ = id => { if (!nodes.has(id)) nodes.set(id, el()); return nodes.get(id); };
function Option(label, value) {this.label = label; this.value = value;}
const busy = false, document = {activeElement:el()};
const dialog = {open:true, addEventListener(){}, removeEventListener(){}, close(){this.open = false;}};
const window = {open:()=>({location:{replace(){}}, close(){}})};
const setTimeout = callback => callback();
function popup() {}
const input = {style:{}, value:'Draft message'};
function icon() {}
function button() {}
function exchange() {}
function renderMemory() {}
const connection = {provider:'openai', revision:'first', model:'prior', has_key:true,
  port:1234, max_output:4096, controls:{top_p:0.7}};
const state = {connection, oauth_providers:['openai'], turns:[],
  control_support:{openai:{top_p:'unknown'}}};
const calls = [];
let passed = true;
let catalog = {models:['example-b','example-a'], labels:{'example-b':'Example B'}};
async function api(route, data) {
  calls.push([route,data]);
  if (route === 'oauth/start') return {state:'s'};
  if (route === 'oauth/status') return {status:'connected', connection:{
    ...connection, has_key:false, auth_method:'oauth', revision:'second', model:'', controls:{}}};
  if (route === 'oauth/models') return catalog;
  if (route === 'settings') return {...state.connection, model:data.model, revision:'third'};
  if (route === 'oauth/check') return {passed};
  throw Error('Unexpected route');
}
(async () => {
  settings();
  const submit = () => $('config').onsubmit({preventDefault(){}});
  $('authMethod').value = 'oauth';
  $('authMethod').onchange();
  assert.equal($('outputLabel').textContent, 'Output reserve');
  assert.equal($('sampling').hidden, true);
  assert.equal($('model').required, false);
  await submit();
  assert.equal(calls[0][1].model, '');
  assert.equal(calls[0][1].reuse, false);
  assert.deepEqual(calls[0][1].controls, {});
  assert.deepEqual(calls[2], ['oauth/models',{revision:'second'}]);
  assert.equal($('send').disabled, true);
  assert.match($('chat').children[0].children[2].textContent, /Choose a ChatGPT model/);
  const picker = $('planModel');
  assert.deepEqual(picker.children.map(x=>x.value), ['', 'example-b', 'example-a']);
  assert.equal(picker.children[1].label, 'Example B · example-b');
  assert.equal($('apply').disabled, true);
  assert.equal($('checkModel').hidden, true);
  picker.value = 'example-b';
  picker.onchange();
  assert.equal($('checkModel').hidden, true);
  await submit();
  assert.equal(calls.length, 4);
  assert.equal(calls[3][1].model, 'example-b');
  assert.equal(calls[3][1].max_output, 4096);
  assert.equal(dialog.open, true);
  assert.equal($('checkModel').hidden, false);
  assert.equal($('send').disabled, false);
  await $('checkModel').onclick();
  assert.deepEqual(calls[4], ['oauth/check',{revision:'third'}]);
  assert.match($('checkStatus').textContent, /answered 5/);
  passed = false;
  await $('checkModel').onclick();
  assert.match($('checkStatus').textContent, /wasn’t exactly 5/);
  catalog = {models:['example-a']};
  await $('refreshModels').onclick();
  assert.equal(picker.value, '');
  assert.equal($('apply').disabled, true);
  assert.equal($('checkModel').hidden, true);
  assert.equal($('send').disabled, true);
  assert.match($('hint').textContent, /unavailable/);
  assert.equal($('chosen').textContent, 'Choose a model');
  assert.match($('chat').children[0].children[2].textContent, /unavailable/);
  catalog = {models:['example-b']};
  await $('refreshModels').onclick();
  assert.equal($('send').disabled, false);
  assert.equal(picker.value, 'example-b');
  assert.equal($('checkModel').hidden, false);
  assert.match($('chosen').textContent, /example-b/);
  catalog = {models:[]};
  const delayed = $('refreshModels').onclick();
  dialog.close();
  await delayed;
  assert.equal($('send').disabled, true);
  assert.match($('hint').textContent, /unavailable/);
  dialog.open = true;
  $('authMethod').value = 'api_key';
  $('authMethod').onchange();
  assert.equal($('outputLabel').textContent, 'Max output');
  assert.equal($('sampling').hidden, false);
  assert.equal($('model').required, true);
  assert.equal($('apply').disabled, false);
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
        proc = subprocess.run(["node", "-e", handlers + harness],
                              capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
