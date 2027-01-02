// Optional, synthetic browser check. See docs/accessibility.md for setup.
const { chromium, webkit } = require('playwright');
const fs = require('node:fs');
const os = require('node:os');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const assert = require('node:assert/strict');
const path = require('node:path');
const script = `
from flicker_chat import __main__ as app, providers
import json

class Mock:
    status = 200

    def __init__(self, target, *args, **kwargs):
        self.target = target

    def request(self, method, path, body, headers):
        data = json.loads(body)
        self.effort = data.get("reasoning_effort", data.get("reasoning", {}).get("effort", "default"))
        self.proposal = False
        messages = data.get("messages", [])
        if len(messages) == 2 and '"proposal_contract":' in messages[1].get("content", ""):
            one_shot = json.loads(messages[1]["content"])
            expected = {"task", "source", "proposal_contract"}
            if one_shot["task"] != "Confirm wall height in the draft.":
                expected.add("skill")
            if not self.target.startswith("loopback:") or "tools" in data or set(one_shot) != expected:
                raise ValueError("Unexpected skill transport or request context")
            if one_shot["source"] != {"path": "drafts/next.md", "content": "Next task. Confirm the wall height."}:
                raise ValueError("Skill received the wrong working file")
            self.proposal = True

    def getresponse(self):
        return self

    def getheader(self, name):
        return None

    def read(self, n):
        if self.proposal:
            return json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": "Reviewed wall height.\\n"}}]}).encode()
        if self.target == "api.anthropic.com":
            return json.dumps({
                "content": [{"type": "text", "text": "Synthetic project response"}],
                "usage": {"input_tokens": 23, "output_tokens": 12},
                "stop_reason": "end_turn"
            }).encode()
        return json.dumps({
            "choices": [{"message": {"content": "Mock reply via " + self.target + " effort " + self.effort}}],
            "usage": {"prompt_tokens": 23, "completion_tokens": 12, "total_tokens": 35}
        }).encode()

    def close(self):
        pass

providers.model_connection = Mock
app.oauth.drivers = lambda: {}
app.main()
`;
(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'flicker-accessibility-'));
  const server = spawn(
    'python3',
    ['-u', '-c', script, '--port', '0', '--db', path.join(dir, 'archive.sqlite3')],
    {
      cwd: path.resolve(__dirname, '..'),
      stdio: ['ignore', 'pipe', 'inherit'],
      env: { PATH: process.env.PATH, HOME: dir },
    },
  );
  const closed = new Promise((resolve) => server.once('close', resolve));
  let browser;
  try {
    const line = await Promise.race([
      once(server.stdout, 'data'),
      closed.then(() => {
        throw new Error('Flicker exited before startup');
      }),
    ]);
    const url = String(line[0]).match(/http:\/\/127\.0\.0\.1:\d+/)[0];
    const useWebKit = process.env.FLICKER_CHECK_BROWSER === 'webkit';
    browser = await (useWebKit ? webkit : chromium).launch({
      executablePath: useWebKit ? undefined : process.env.CHROME_PATH,
      headless: true,
    });
    const page = await browser.newPage({
      viewport: { width: 1360, height: 840 },
      reducedMotion: 'reduce',
    });
    page.setDefaultTimeout(4000);
    const errors = [];
    page.on('pageerror', (e) => errors.push(String(e)));
    let confirmation;
    page.on('dialog', d => {
      if (d.message().startsWith('Send this message and selected context to ') && d.message().includes('mock0')) {
        confirmation = d.message();
        return d.accept();
      }
      return d.dismiss();
    });
    await page.route('**/*', (route) =>
      route
        .request()
        .url()
        .startsWith(url + '/')
        ? route.continue()
        : route.abort(),
    );
    await page.addInitScript({ path: require.resolve('axe-core/axe.min.js') });
    const click = async (text) => page.getByRole('button', { name: text, exact: true }).click();
    const active = () => page.evaluate(() => document.activeElement.id);
    async function audit(label) {
      const scan = await page.evaluate(async () => {
        const out = await axe.run(document, {
          runOnly: {
            type: 'tag',
            values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'],
          },
        });
        return out.violations.map((v) => [
          v.id,
          v.nodes.length,
          v.nodes.slice(0, 4).map((n) => n.target.join(';')),
          v.nodes[0].failureSummary?.slice(0, 186),
        ]);
      });
      const overflow = await page.evaluate(() =>
        ['main', 'nav', '#details', 'footer', 'dialog', '#chat', '#memory'].filter((q) => {
          const el = document.querySelector(q);
          return el.clientWidth && el.scrollWidth > el.clientWidth + 2;
        }),
      );
      const hiddenFocus = await page.evaluate(() => {
        const d = document.querySelector('dialog'),
          f = document.activeElement;
        if (!d.open) return false;
        const a = f.getBoundingClientRect(),
          b = d.getBoundingClientRect();
        return a.bottom < b.top || a.top > b.bottom;
      });
      console.log(label, JSON.stringify(scan), 'overflow', overflow, 'hiddenFocus', hiddenFocus);
      if (hiddenFocus || scan.length || overflow.length) errors.push('Check: ' + label);
    }
    await page.goto(url);
    await page.waitForSelector('#threads button');
    await audit('home');
    await page.locator('#memory .memoryOptions summary').click();
    const windowSize = page.getByLabel('Recent window');
    await windowSize.selectOption('4');
    assert.equal(await windowSize.inputValue(), '4');
    await windowSize.selectOption('2');
    await page.locator('#memory .requestPlan summary').click();
    assert.match(await page.locator('#memory .requestPlan').innerText(), /kept/);
    const extend = page.getByLabel('Extend short exchanges');
    assert.equal(await extend.isChecked(), false);
    await extend.check();
    await page.locator('#memory .recallRating select').first().selectOption('yes');
    await page.locator('#memory .memoryOptions summary').click();
    await click('Clear ratings (1)');
    await page.locator('#memory .card').first().click();
    await click('Pin exchange');
    await page.waitForSelector('#memory .tier button:text("Unpin turn")');
    await audit('memory-controls');
    await page.getByRole('button', {name:/^Unpin turn/}).click();
    await page.waitForSelector('#memory .tier button:text("Unpin turn")', {state:'detached'});
    await page.click('#diagnostics');
    await audit('diagnostics');
    await page.keyboard.press('Escape');
    await page.click('#configure');
    await audit('settings');
    await page.keyboard.press('Escape');
    await page.keyboard.press('Control+k');
    await page.waitForSelector('#query:visible');
    await audit('archive');
    await page.keyboard.press('Escape');
    assert.equal(await active(), 'archive');
    await page.click('#privacy');
    await page.waitForSelector('.privacySelect select');
    await audit('privacy');
    await page.keyboard.press('Escape');
    await page.click('#imports');
    await click('Import chats');
    await audit('import');
    await page.keyboard.press('Escape');
    await page.click('#new');
    await page.waitForSelector('#input:enabled');
    await audit('welcome');
    const importFromWelcome = page.locator('.welcomeActions').getByRole('button', { name: 'Import chats' });
    await importFromWelcome.click();
    await page.waitForSelector('.importsPanel:visible');
    await page.keyboard.press('Escape');
    await page.emulateMedia({ colorScheme: 'dark', reducedMotion: 'reduce' });
    await audit('dark-welcome');
    await page.click('#configure');
    assert.equal(await page.locator('#limits').isVisible(), false);
    assert.equal(await page.locator('#embeddingFields').isVisible(), false);
    await audit('dark-settings');
    await page.locator('#embeddingEnabled').check();
    assert.equal(await page.locator('#embeddingFields').isVisible(), true);
    await audit('dark-embedding-settings');
    await page.keyboard.press('Escape');
    await page.emulateMedia({ colorScheme: 'light', reducedMotion: 'reduce' });
    assert.equal(await page.locator('#chatEffort').isVisible(), false);
    const model = page.locator('#chatModel');
    const effort = page.locator('#chatEffort');
    const choose = async (field, value) => {
      await field.focus();
      await field.selectOption(value);
      await page.waitForFunction(
        ([id, value]) => {
          const node = document.getElementById(id);
          return !node.disabled && node.value === value;
        },
        [await field.getAttribute('id'), value],
      );
      assert.equal(await active(), await field.getAttribute('id'));
    };
    await model.selectOption('adaptive');
    assert.equal(await page.getByLabel('Routing mode').inputValue(), 'adaptive');
    const latency = page.getByLabel(/Use observed latency/);
    assert.equal(await latency.isChecked(), false);
    await latency.check();
    await audit('pool');
    await page.setViewportSize({ width: 320, height: 640 });
    await audit('narrow');
    await page.getByLabel('Routing mode').selectOption('round_robin');
    await page.locator('.routingRoute select').nth(1).selectOption('openrouter');
    for (let i = 0; i < 2; i++) {
      await page
        .locator('.routingRoute input[type=text]')
        .nth(i)
        .fill('mock' + i);
      await page
        .locator('.routingRoute input[type=password]')
        .nth(i)
        .fill('synthetic-key-' + i);
    }
    await page.locator('.routingConsent input').check();
    await click('Enable routing');
    await page.waitForSelector('.routingSummary');
    assert.match(await page.locator('.routingSummary').innerText(), /Adaptive score 1\/1/);
    assert.match(await page.locator('.routingPanel').innerText(), /Latency tie-break enabled/);
    await audit('enabled');
    const preferences = page.getByLabel('Use my content preferences in Adaptive mode');
    assert.equal(await preferences.isChecked(), false);
    await preferences.check();
    await page.getByLabel('code strength').first().selectOption('2');
    await click('Save content preferences');
    await page.getByText('Adaptive preferences saved in this browser.').waitFor();
    await page.keyboard.press('Escape');
    for (const [i, host] of ['api.openai.com', 'openrouter.ai', 'api.openai.com'].entries()) {
      await page.fill('#input', 'test ' + i);
      await page.keyboard.press('Enter');
      await page.waitForFunction((n) => document.querySelectorAll('.turnLink').length === n, i + 1);
      assert(
        (await page.locator('#chat .exchange').last().innerText()).includes(
          'Mock reply via ' + host,
        ),
      );
    }
    await audit('mobile-chat');
    await page.click('#menu');
    assert.equal(await active(), 'closeNav');
    await page.keyboard.press('Shift+Tab');
    assert.equal(await active(), 'mode');
    await page.keyboard.press('Tab');
    assert.equal(await active(), 'closeNav');
    await page.keyboard.press('Escape');
    assert.equal(await active(), 'menu');
    await page.click('#menu');
    await page.click('#routing');
    await page.waitForSelector('.routingSummary');
    for (const [i, tokens] of [70, 35].entries())
      assert(
        (await page.locator('.routingSummaryItem').nth(i).innerText()).includes(
          tokens + ' reported tokens',
        ),
      );
    await page.locator('.routingSummaryItem .routingMember input').nth(1).uncheck();
    await click('Save automatic routing models');
    await page.waitForFunction(() =>
      document.querySelector('#chatModel').innerText.includes('manual only'),
    );
    await page.keyboard.press('Escape');
    await page.fill('#input', 'draft selection');
    await choose(model, 'adaptive');
    await choose(effort, 'high');
    assert.equal(await page.inputValue('#input'), 'draft selection');
    await audit('adaptive');
    const sendCheck = async (number, host) => {
      await page.fill('#input', 'selection test ' + number);
      await page.keyboard.press('Enter');
      await page.waitForFunction(
        (n) => document.querySelectorAll('#chat .exchange').length === n,
        number,
      );
      assert(
        (await page.locator('#chat .exchange').last().innerText()).includes(
          'Mock reply via ' + host + ' effort high',
        ),
      );
    };
    await sendCheck(4, 'api.openai.com');
    assert.match(confirmation, /api\.openai\.com · mock0 · Key 1/);
    await page.getByLabel('Answer outcome for turn 4').selectOption('useful');
    const stored = await page.evaluate(() => Object.entries(localStorage)
      .filter(([key]) => key.startsWith('flicker-adaptive:')).map(([,value]) => value).join(''));
    assert.match(stored, /"rating":"useful"/);
    assert.doesNotMatch(stored, /selection test|synthetic-key|Mock reply/);
    await choose(model, 'manual:1');
    await sendCheck(5, 'openrouter.ai');
    await sendCheck(6, 'openrouter.ai');
    await page.setViewportSize({ width: 1360, height: 840 });
    await audit('manual');
    await page.emulateMedia({ colorScheme: 'dark', reducedMotion: 'reduce' });
    await audit('dark-chat');
    await page.emulateMedia({ colorScheme: 'light', reducedMotion: 'reduce' });
    await choose(model, 'round_robin');
    await sendCheck(7, 'api.openai.com');
    await page.setViewportSize({ width: 320, height: 640 });
    await model.selectOption('settings');
    await page.waitForSelector('.routingSummary');
    await click('Local embedding settings');
    assert.equal(await page.locator('#config').isVisible(), false);
    await audit('embedding');
    await page.keyboard.press('Escape');
    await model.selectOption('settings');
    await click('Disable routing');
    await page.waitForSelector('.routingForm');
    await page.keyboard.press('Escape');
    await page.click('#inspect');
    await audit('inspector');
    await page.keyboard.press('Escape');
    assert.equal(await active(), 'inspect');
    await page.click('#configure');
    await audit('mobile-settings');
    await page.keyboard.press('Escape');
    await page.setViewportSize({ width: 320, height: 256 });
    await audit('zoom');
    assert(await page.locator('.timeline').evaluate((n) => n.clientHeight > 100));
    if (!useWebKit) {
      await page.emulateMedia({ forcedColors: 'active', reducedMotion: 'reduce' });
      await page.setViewportSize({ width: 1024, height: 768 });
      await page.click('#menu');
      await audit('contrast');
      await page.keyboard.press('Escape');
      await page.emulateMedia({ forcedColors: 'none' });
    }
    await page.setViewportSize({ width: 1360, height: 840 });
    await page.click('#new');
    await page.waitForSelector('#input:enabled');
    await model.selectOption('settings');
    await page.selectOption('#provider', 'groq');
    await page.fill('#model', 'single-test');
    await page.fill('#credential', 'synthetic-groq');
    await page.click('#apply');
    await page.waitForSelector('dialog', { state: 'hidden' });
    await page.waitForSelector('#chatEffort:visible');
    await choose(effort, 'high');
    await sendCheck(1, 'api.groq.com');
    await audit('single-provider');
    await page.click('#configure');
    await page.selectOption('#provider', 'anthropic');
    await page.fill('#model', 'single-test');
    await page.fill('#credential', 'synthetic-anthropic');
    await page.click('#apply');
    await page.waitForSelector('#chatEffort', { state: 'hidden' });
    await page.click('#projects');
    await click('New project');
    await page.getByLabel('Project name').fill('Fixture studio');
    await page.getByLabel('Project instructions (optional)').fill('Use compact answers.');
    assert.equal(await page.getByLabel('Memory scope').inputValue(), 'private');
    fs.mkdirSync(path.join(dir, 'reference', 'specs'), { recursive: true });
    fs.writeFileSync(path.join(dir, 'reference', 'specs', 'layout.md'), 'The wall height is 9 feet.');
    await page.getByLabel('Choose a folder').setInputFiles(path.join(dir, 'reference'));
    await page.waitForSelector('.projectStaged li');
    await page.getByLabel('Save selected files in').selectOption('working');
    const drop = await page.evaluateHandle(() => {
      const transfer = new DataTransfer();
      transfer.items.add(new File(['Pending decisions'], 'decisions.md', { type: 'text/plain' }));
      return transfer;
    });
    await page.locator('.projectDrop').dispatchEvent('drop', { dataTransfer: drop });
    await page.waitForSelector('.projectStaged li:nth-child(2)');
    await audit('project-setup');
    await click('Create project');
    await page.waitForSelector('#projectDetail:visible');
    assert.match(await page.locator('#projectDetail').innerText(), /Fixture studio/);
    await page.click('#projectDetail');
    await click('Project settings');
    await page.getByLabel('Memory scope').selectOption('personal');
    await page.getByLabel(/I understand relevant personal chats/).check();
    await click('Save project settings');
    await click('Forget personal links');
    await audit('forget-personal-links');
    await click('Forget personal links');
    await click('Project settings');
    assert.equal(await page.getByLabel('Memory scope').inputValue(), 'private');
    await click('Back');
    await click('New working file');
    await page.getByLabel('Relative path in Working folder').fill('drafts/next.md');
    await page.getByLabel('File contents').fill('Next task. Confirm the wall height.');
    await click('Save file');
    await page.getByRole('button', { name: /drafts\/next.md/ }).click();
    await page.waitForSelector('.projectFileText:visible');
    assert.match(await page.locator('.projectFileText').innerText(), /Confirm the wall height/);
    await page.keyboard.press('Escape');
    await page.click('#projectDetail');
    await page.getByRole('button', { name: /reference\/specs\/layout.md/ }).click();
    await page.waitForSelector('.projectFileText:visible');
    await click('Use in next message');
    await page.waitForSelector('#projectAttachments button');
    await page.fill('#input', 'What is the wall height?');
    await page.keyboard.press('Enter');
    await page.waitForSelector('#chat .exchange');
    assert.match(await page.locator('#chat').innerText(), /reference\/specs\/layout.md/);
    await audit('project-chat');
    await page.click('#archive');
    const [markdown] = await Promise.all([
      page.waitForEvent('download'), click('Download current chat Markdown'),
    ]);
    assert.match(fs.readFileSync(await markdown.path(), 'utf8'), /## You\s+What is the wall height/);
    const [native] = await Promise.all([
      page.waitForEvent('download'), click('Export current chat JSON'),
    ]);
    const nativePath = path.join(dir, 'native.json');
    await native.saveAs(nativePath);
    await click('Import or browse chats');
    await click('Import chats');
    await page.locator('#importFile').setInputFiles(nativePath);
    await page.getByText('1 chats · 1 new', { exact: false }).waitFor();
    await audit('native-import-preview');
    await page.getByLabel('I have the authority to import and store the selected chats on this device.').check();
    await click('Import selected');
    await click('Browse imported chats');
    await page.getByRole('button',{name:/Flicker Chat.*Flicker native/}).click();
    await page.getByText('Native correction and evidence provenance').waitFor();
    await page.getByText('Native correction and evidence provenance').click();
    await audit('native-import-provenance');
    await page.keyboard.press('Escape');

    await page.click('#projectDetail');
    await click('Workflow documents');
    await click('Bind repository revision');
    await page.getByLabel('Repository label').fill('Fixture repository');
    await page.getByLabel('Repository revision or commit').fill('abc123');
    await click('Preview binding');
    await page.getByRole('button',{name:'Approve and apply changes'}).waitFor();
    await audit('project-workflow-preview');
    await click('Approve and apply changes');
    await click('Workflow documents');
    const execPlan = page.locator('.projectActions').filter({hasText:'ExecPlan'}).getByRole('button',{name:'Preview template'});
    const staging = page.waitForResponse(response => response.url().endsWith('/api/projects-workflow-preview'));
    await execPlan.click();
    const {project, preview, digest} = await (await staging).json();
    // Invalidate a staged approval before the click, then recover via a fresh review.
    await page.evaluate(data => api('projects-preview-cancel', data), {project, preview, digest});
    await click('Approve and apply changes');
    await page.getByText('This preview expired or changed.', {exact:false}).waitFor();
    assert.equal(await page.getByRole('button',{name:'Approve and apply changes'}).count(), 0);
    await click('Reload project');
    await click('Workflow documents');
    await execPlan.click();
    assert.match(await page.locator('.projectFileText').innerText(), /abc123/);
    await click('Approve and apply changes');
    await page.getByRole('button',{name:/EXECPLAN.md/}).waitFor();
    await page.keyboard.press('Escape');

    await page.click('#configure');
    await page.selectOption('#provider','local');
    await page.fill('#model','synthetic-local-skill');
    await page.click('#apply');
    await page.waitForSelector('dialog',{state:'hidden'});
    await page.fill('#input','Confirm wall height in the draft.');
    await click('Propose file edit');
    await page.getByLabel('Working file to edit').selectOption('drafts/next.md');
    await click('Generate proposal');
    await page.getByRole('button',{name:'Approve and apply'}).waitFor();
    assert.match(await page.locator('.projectFileText').innerText(), /[+]Reviewed wall height/);
    await audit('managed-edit');
    await click('Approve and apply');
    await click('Undo applied edit');
    await page.getByText('Edit undone.',{exact:true}).waitFor();
    await page.keyboard.press('Escape');
    const skillsPath = path.join(dir,'skills');
    fs.mkdirSync(path.join(skillsPath,'review'),{recursive:true});
    const skillPath = path.join(skillsPath,'review','SKILL.md');
    fs.writeFileSync(skillPath,'Review only the selected text.');
    // Exercise the directory-input path even on a browser with live handles.
    await page.evaluate(() => Object.defineProperty(window,'showDirectoryPicker',{value:undefined, configurable:true}));
    await page.click('#projectDetail');
    await click('Choose skill folder');
    await page.getByLabel('Select a skill folder').setInputFiles(skillsPath);
    await page.getByText('1 skills found.',{exact:false}).waitFor();
    await page.keyboard.press('Escape');

    async function stageSkill(folder = skillsPath) {
      await page.fill('#input','/review Review the working draft.');
      await page.keyboard.press('Enter');
      await page.getByLabel('Working file to edit').selectOption('drafts/next.md');
      await page.getByLabel('Reselect the skill folder').setInputFiles(folder);
      await click('Generate proposal');
      const approval = page.getByRole('button',{name:'Approve and apply',exact:true});
      await approval.waitFor().catch(async error => {
        throw new Error(await page.locator('.projectStatus').innerText(), {cause:error});
      });
      assert.match(await page.locator('.projectFileText').innerText(), /[+]Reviewed wall height/);
    }

    await stageSkill();
    await page.getByText('Browser-reported skill origin:',{exact:false}).waitFor();
    await audit('project-skill-preview');
    fs.writeFileSync(skillPath,'Changed after preview.');
    await page.getByLabel('Reselect the skill folder').setInputFiles(skillsPath);
    await click('Approve and apply');
    await page.getByText('Select the same unchanged skill folder.',{exact:true}).waitFor();
    await page.keyboard.press('Escape');
    const retrySkillsPath = path.join(dir,'retry','skills');
    fs.mkdirSync(path.join(retrySkillsPath,'review'),{recursive:true});
    fs.writeFileSync(path.join(retrySkillsPath,'review','SKILL.md'),'Review only the selected text.');
    await stageSkill(retrySkillsPath);
    await page.getByLabel('Reselect the skill folder').setInputFiles(retrySkillsPath);
    await click('Approve and apply');
    await page.getByText('Applied. Checks: Browser-reported skill origin, supplied text hash checked',{exact:false}).waitFor();
    await page.keyboard.press('Escape');
    await page.click('#projectDetail');
    await page.getByRole('button',{name:/drafts\/next[.]md/}).click();
    await page.locator('.projectFileText').waitFor();
    assert.match(await page.locator('.projectFileText').innerText(), /Reviewed wall height/);
    await page.keyboard.press('Escape');
    await page.setViewportSize({ width: 320, height: 640 });
    await page.click('#menu');
    await page.click('#projectDetail');
    await page.waitForSelector('.projectFileList');
    await audit('project-phone');
    await page.keyboard.press('Escape');
    await page.click('#menu');
    await page.click('#personalChats');
    await page.waitForSelector('#projectDetail', { state: 'hidden' });
    assert.equal(await page.locator('#threads button').filter({ hasText: 'What is the wall height?' }).count(), 0);
    assert.deepEqual(errors, []);
    console.log('PASS keyboard, routing, usage, and project workflows');
  } finally {
    server.kill('SIGINT');
    await closed;
    fs.rmSync(dir, { recursive: true, force: true });
    await browser?.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
