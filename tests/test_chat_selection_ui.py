"""Synthetic tests of the chat selector against its session API contract."""
import shutil
import subprocess
import unittest
from pathlib import Path


class ChatSelectionUITests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'node not available')
    def test_selection_and_effort(self):
        source = (Path(__file__).resolve().parents[1] / 'flicker_chat/static/app.js').read_text()
        handlers = source[source.index('const providers = '):source.index('function showConnection()')]
        harness = r'''
const assert = require('node:assert/strict');
const nodes = {};
const $ = id => nodes[id] ||= {parentElement:{}, replaceChildren(...v){this.children=v}, value:''};
function Option(label,value){this.label=label;this.value=value}
const document={}; let busy=false, calls=[], setup='';
let state={connection:{revision:'r1',provider:'local',model:'local-model'},routing_available:true,effort_choices:['low','high'],effort:'low'};
function resize(){} function error(e){throw e} function routingPopup(mode){setup=mode}
async function api(route,data){calls.push([route,data])} async function load(route){calls.push([route])}
(async()=>{
  showChatSelection();
  assert.deepEqual($('chatModel').children.map(o=>o.value),['single','adaptive','round_robin','settings']);
  await selectChat('adaptive','low'); assert.equal(setup,'adaptive'); assert.equal(calls.length,0);
  state.routing={mode:'adaptive',next_index:0,effort:'low',routes:[
    {provider:'groq',model:'one',enabled:true}, {provider:'mistral',model:'two',enabled:false}]};
  showChatSelection();
  assert.deepEqual($('chatModel').children.map(o=>o.value),['adaptive','round_robin','manual:0','manual:1','settings']);
  assert.match($('chatModel').children[3].label,/manual only/);
  await selectChat('manual:1','');
  assert.deepEqual(calls,[['chat-selection',{revision:'r1',mode:'manual',effort:'',index:1}],['state']]);
  calls=[]; await selectChat('round_robin','high');
  assert.deepEqual(calls[0],['chat-selection',{revision:'r1',mode:'round_robin',effort:'high'}]);
  assert.equal($('chatModel').disabled,false);
})().catch(e=>{console.error(e);process.exitCode=1});
'''
        proc = subprocess.run(['node', '-e', handlers + harness], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
