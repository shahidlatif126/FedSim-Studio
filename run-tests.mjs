// run-tests.mjs — run the core self-tests from a terminal: `node run-tests.mjs`
// (Optional. The same tests run in the browser at tests.html.)
import { tests } from './tests.js';

let failed = 0;
for (const [name, fn] of tests) {
  try {
    fn();
    console.log('PASS', name);
  } catch (e) {
    failed++;
    console.log('FAIL', name, '—', e.message);
  }
}
console.log(failed === 0 ? `\nAll ${tests.length} tests passed` : `\n${failed} of ${tests.length} tests failed`);
process.exit(failed === 0 ? 0 : 1);
