"""Synthetic checks for the session routing editor and secret handling."""
import pathlib
import shutil
import subprocess
import unittest

STATIC = pathlib.Path(__file__).resolve().parents[1] / 'flicker_chat' / 'static'


class RoutingUITest(unittest.TestCase):
    def test_browser_contract(self):
        source = (STATIC / 'routing.js').read_text(encoding='utf-8')
        for expected in ("function routingPopup(preferredMode)", "api('routing'", "api('routing-disable'", "await load('state')", "consent.required = true", "key.type"):
            if expected == 'key.type':
                self.assertIn("field('API key', 'password'", source)
            else:
                self.assertIn(expected, source)
        for forbidden in ('innerHTML', 'outerHTML', 'localStorage', 'sessionStorage'):
            self.assertNotIn(forbidden, source)

    @unittest.skipUnless(shutil.which('node'), 'Node is required for the synthetic DOM test')
    def test_enable_validation_and_payload(self):
        script = r'''
const fs = require('fs'), vm = require('vm'), assert = require('assert');
class Node {
  constructor(tag, cls='', text='') { this.tagName=tag; this.className=cls; this.textContent=text; this.children=[]; this.value=''; this.isConnected=true; this.disabled=false; }
  append(...nodes) { for (let n of nodes) { if (typeof n === 'string') n = new Node('#text','',n); this.children.push(n); n.parent=this; if (this.tagName==='select' && this.children.length===1) this.value=n.value; } }
  setAttribute(name, value) { this[name]=value; }
  querySelectorAll(selector) { return this.children.flatMap(n => [ ...(selector==='input[type=password]' && n.tagName==='input' && n.type==='password' ? [n] : []), ...n.querySelectorAll(selector)]); }
  remove() { this.parent.children = this.parent.children.filter(n => n !== this); this.isConnected=false; }
  focus() {} reportValidity() { return true; }
}
let calls=[], current, state={routing:null}, busy=false;
const adaptiveShapes=['general','long','code','math','correction'];
function adaptiveStore() { return {}; }
function saveAdaptiveStore() {}
function Option(text,value) { const n=new Node('option','',text); n.value=String(value); return n; }
const dialog={open:true, addEventListener() {}};
function el(tag, cls='', text='') { return new Node(tag,cls,text); }
function button(cls, action, ...children) { const b=el('button',cls); b.onclick=action; b.append(...children); return b; }
function popup(title, panel) { current=panel; }
async function api(route, data) { calls.push([route,data]); if (route==='routing') state.routing={mode:data.mode,routes:[],next_index:null}; }
async function load(route) { calls.push([route]); }
vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8'));
function descendants(node) { return [node,...node.children.flatMap(descendants)]; }
(async () => {
  routingPopup('adaptive');
  const all=descendants(current), form=all.find(n=>n.tagName==='form');
  assert.equal(all.find(n=>n.tagName==='select').value, 'adaptive');
  const keys=all.filter(n=>n.type==='password');
  const models=all.filter(n=>n.placeholder==='Provider model ID');
  assert.equal(keys.length,2); assert.equal(models.length,2);
  keys.forEach(n=>n.value='synthetic-key-1'); models.forEach(n=>n.value='test-model');
  await form.onsubmit({preventDefault(){}}); assert.equal(calls.length,0, 'duplicate keys rejected');
  keys[1].value='synthetic-key-2';
  await form.onsubmit({preventDefault(){}}); assert.equal(calls.length,0, 'consent required');
  all.find(n=>n.required && n.type==='checkbox').checked=true;
  keys[1].value='synthetic-key-1';
  await form.onsubmit({preventDefault(){}}); assert.equal(calls.length,0, 'duplicate keys rejected');
  keys[1].value='synthetic-key-2';
  const latency=all.find(n=>n.type==='checkbox' && n.parent.children.some(c=>String(c.textContent).startsWith('Use observed latency')));
  assert.equal(!!latency.checked,false); latency.checked=true;
  const members=all.filter(n=>n.type==='checkbox' && !n.required && n!==latency);
  members.forEach(n=>n.checked=false);
  await form.onsubmit({preventDefault(){}}); assert.equal(calls.length,0, 'at least one member required');
  members[0].checked=true;
  keys[1].value='synthetic-key-1'; models[1].value='other-model';
  const providers=all.filter(n=>n.tagName==='select').slice(1); providers[1].value='openai';
  for (const provider of ['groq', 'together', 'mistral', 'deepseek']) assert(providers[0].children.some(n=>n.value===provider));
  await form.onsubmit({preventDefault(){}});
  assert.equal(calls[0][1].routes[0].enabled,true); assert.equal(calls[0][1].routes[1].enabled,false);
  assert.equal(calls[0][0], 'routing'); assert.equal(calls[0][1].authorized,true); assert.equal(calls[0][1].latency_tiebreak,true);
  assert.equal(calls[0][1].routes.length,2); assert.equal(calls[0][1].routes[0].token_limit,100000);
  assert.equal(calls[1][0], 'state'); assert.equal(keys[0].value,''); assert.equal(keys[1].value,'');
  calls=[]; state.connection={revision:12}; state.routing={mode:'manual', next_index:null, routes:[
    {provider:'openai', model:'a', enabled:true, status:'ready', score:{numerator:1,denominator:1}, limiting:['session'], latency_samples:0},
    {provider:'groq', model:'b', enabled:false, status:'ready', score:{numerator:1,denominator:1}, limiting:['session'], latency_samples:0}
  ]};
  routingPopup();
  const live=descendants(current), liveMembers=live.filter(n=>n.type==='checkbox' && n.parent.children.some(c=>String(c.textContent).startsWith('Include ')));
  const save=live.find(n=>n.tagName==='button' && n.className==='correct');
  assert.deepEqual(liveMembers.map(n=>n.checked), [true,false]);
  liveMembers[0].checked=false; await save.onclick(); assert.equal(calls.length,0);
  liveMembers[1].checked=true; await save.onclick();
  assert.equal(calls[0][0], 'routing-members'); assert.equal(calls[0][1].revision,12);
  assert.deepEqual(calls[0][1].enabled,[false,true]); assert.equal(calls[1][0], 'state');
})().catch(e=>{ console.error(e); process.exitCode=1; });
'''
        subprocess.run(['node', '-e', script, str(STATIC / 'routing.js')], check=True, text=True)


if __name__ == '__main__':
    unittest.main()
