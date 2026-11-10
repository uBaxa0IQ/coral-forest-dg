// Optional offline visual QA; does not control any user's existing browser.
const fs = require('fs'), path = require('path'), {pathToFileURL, fileURLToPath} = require('url');
const {chromium} = require(process.env.VKR_PLAYWRIGHT_MODULE || 'playwright');
(async () => {
  const report = path.resolve(__dirname, '../../vkr/results/bdg2_survey');
  const review = path.join(report, 'visual_review'); fs.mkdirSync(review, {recursive: true});
  const browser = await chromium.launch({headless: true, channel: 'msedge'});
  const page = await browser.newPage({viewport: {width: 1440, height: 1050}}), errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  await page.route(/^https?:/, route => route.abort());
  await page.goto(pathToFileURL(path.join(report, 'index.html')).href);
  if (await page.locator('#meter option').count() !== 8) throw Error('Expected eight meter types');
  if (!(await page.locator('#eligible').innerText()).includes('1 052')) throw Error('Wrong initial coverage count');
  await page.selectOption('#threshold', '0.98');
  if (!(await page.locator('#eligible').innerText()).includes('801')) throw Error('Coverage filter did not update');
  await page.selectOption('#threshold', '0.9');
  await page.selectOption('#meter', 'gas');
  if (!(await page.locator('#meter-caption').innerText()).includes('177')) throw Error('Meter filter did not update');
  await page.selectOption('#meter', 'electricity');
  await page.screenshot({path: path.join(review, 'overview.png'), fullPage: false});
  await page.click('[data-tab="pilot"]');
  if (await page.locator('#pilot-table tbody tr').count() !== 7) throw Error('Missing methods');
  await page.selectOption('#pilot-site', 'Rat');
  if (!(await page.locator('#pilot-title').innerText()).includes('Rat')) throw Error('Site filter did not update');
  await page.selectOption('#pilot-site', 'all');
  await page.locator('#pilot-title').scrollIntoViewIfNeeded();
  await page.screenshot({path: path.join(review, 'pilot.png')});
  await page.click('[data-tab="features"]');
  if (await page.locator('#weather-table tbody tr').count() !== 8) throw Error('Missing weather inventory');
  const links = await page.locator('a').evaluateAll(anchors => anchors.map(a => a.href));
  for (const href of links) if (href.startsWith('file:') && !fs.existsSync(fileURLToPath(href))) throw Error('Broken local link: ' + href);
  await page.setViewportSize({width: 390, height: 844});
  for (const tab of ['data', 'features', 'pilot']) {
    await page.click(`[data-tab="${tab}"]`);
    if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1)) throw Error('Mobile overflow: ' + tab);
  }
  await page.click('[data-tab="data"]'); await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({path: path.join(review, 'mobile.png')});
  if (errors.length) throw Error(errors.join('\n'));
  fs.writeFileSync(path.join(report, 'html_validation.json'), JSON.stringify({verified: true, offline: true,
    page_errors: errors, meter_filter_options: 8, threshold_filter_checked: true, site_filter_checked: true,
    methods: 7, local_links_checked: links.filter(x => x.startsWith('file:')).length,
    mobile_no_overflow_all_tabs: true}, null, 2));
  await browser.close(); console.log('Offline report verified; all filters and local links work.');
})().catch(error => {console.error(error); process.exit(1)});
