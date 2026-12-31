"""Focused offline regressions for keyboard and status behavior."""
import re
import shutil
import subprocess
import unittest
from pathlib import Path


STATIC = Path(__file__).resolve().parents[1] / 'flicker_chat' / 'static'
JS = (STATIC / 'app.js').read_text(encoding='utf-8')
HTML = (STATIC / 'index.html').read_text(encoding='utf-8')


class AccessibilityTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'node is unavailable')
    def test_tab_cycles_and_recovers_focus_outside_panel(self):
        source = re.search(r'function trapTab\(event, root\) \{.*?\n\}', JS, re.S).group()
        harness = r'''
const document = {activeElement:null};
const first = {focus(){document.activeElement=this}}, last = {focus(){document.activeElement=this}};
const root = {contains(node){return node === first || node === last}};
function focusableIn() { return [first,last]; }
function check(active, shift, expected) {
  document.activeElement=active;
  let prevented=false;
  trapTab({key:'Tab',shiftKey:shift,preventDefault(){prevented=true}},root);
  if (!prevented || document.activeElement !== expected) throw Error('focus did not wrap');
}
check(last,false,first); check(first,true,last);
check({},false,first); check({},true,last);
'''
        result = subprocess.run(['node', '-e', source + harness], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_links_and_drawer_use_focus_cycle(self):
        self.assertIn("querySelectorAll('a[href],button", JS)
        self.assertIn('if (active) trapTab(e, active.panel)', JS)
        self.assertIn('focusFirstDialogControl(true)', JS)

    def test_send_completion_and_note_errors_are_live(self):
        self.assertRegex(HTML, r'id="replyStatus"[^>]*role="status"')
        self.assertIn("$('replyStatus').textContent = 'Message processed.", JS)
        self.assertGreaterEqual(len(re.findall(
            r"const status = el\('div','warning'\); status.setAttribute\('role','status'\)", JS)), 2)


if __name__ == '__main__':
    unittest.main()
