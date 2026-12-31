# Accessibility notes

The interface uses native controls and a modal dialog, visible keyboard focus,
focus cycling and return for dialogs and narrow-screen drawers, status regions,
responsive layouts, and a reduced-motion preference. Imports can be selected
with the file picker without drag and drop. The message completion status directs
screen reader users to the conversation without reading the full conversation
again after each update.

These measures are not a WCAG conformance claim. Automated source and keyboard
logic checks do not replace testing in browsers with keyboard, zoom, high contrast,
screen readers, touch, and users with disabilities. In particular, check dialog
transitions and focus restoration, narrow-screen drawers, import and privacy
flows, live announcements, and reflow at 320 CSS pixels and 400% zoom.

## Reproduce the browser check

Run from the repository root with Node.js, npm and Python 3 available. The
optional tools install outside the project. The check uses a temporary archive,
synthetic keys and replies, and a loopback server with mocked provider transport.
It blocks non-app requests from the page. No API account is needed.

```sh
tools_dir="$(mktemp -d)"
npm install --prefix "$tools_dir" --ignore-scripts --no-audit --no-fund playwright@1.62.1 axe-core@4.14.1
"$tools_dir/node_modules/.bin/playwright" install chromium
NODE_PATH="$tools_dir/node_modules" node scripts/accessibility_check.cjs
```

To run with installed Chrome, skip the Chromium install and set
`CHROME_PATH` to the browser executable for the last command.

On 2026-12-30, headless Chrome reported zero axe-core violations for the selected
[WCAG 2.2](https://www.w3.org/TR/WCAG22/) A and AA rules across 15 views.
No checked container overflowed horizontally and focused dialog controls
remained in view. The run covered reduced motion, forced colors, a 320 CSS pixel
wide layout, and a 320 × 256 viewport to approximate high zoom. It also verified
Tab and Shift+Tab wrapping in the drawer, Escape and focus return, three
alternating mock replies, usage totals and disabling routing. Real screen
readers, touch devices and browser zoom at 400% still need manual checks.

On 2026-12-31, the expanded check passed across 18 views in headless Chrome.
It opened Adaptive setup from the composer, excluded a model from automatic
selection, then manually selected that model for two turns. It verified the
draft, keyboard focus, and the high effort setting in mock request bodies
across mode changes. Applying a single Groq model showed the effort control
immediately. Switching to the direct Anthropic adapter hid it. The automated
checks reported zero violations, horizontal overflows or hidden dialog focus.

## Interface design pass

The redesigned shell was checked in headless Chrome and Playwright WebKit.
The browser check covers the welcome actions, light and dark appearance,
keyboard archive search, settings that adapt to the selected mode, the
narrow composer, and all previous routing and accessibility checks. Both
engines checked reflow at 320 CSS pixels. The forced-colors check uses Chromium.

To test in WebKit, install it with
`"$tools_dir/node_modules/.bin/playwright" install webkit` and pass
`FLICKER_CHECK_BROWSER=webkit` to the same check command.
