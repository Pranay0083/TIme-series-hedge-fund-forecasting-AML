// Re-records docs/media/demo.gif (a short tour of the results site).
//
// Not part of the project's dependencies. Run from any scratch folder that has
// `npm i playwright ffmpeg-static` and `npx playwright install chromium`:
//
//   (cd client && npm run build && npx vite preview --port 4173)   # in another terminal
//   node record-demo.mjs http://localhost:4173/ ./video
//   FF=node_modules/ffmpeg-static/ffmpeg; V=$(ls video/*.webm)
//   VF="fps=6,scale=800:-1:flags=lanczos,mpdecimate=hi=1536:lo=640:frac=0.5"
//   $FF -ss 0.8 -i "$V" -vf "$VF,palettegen=max_colors=128:stats_mode=diff" pal.png
//   $FF -ss 0.8 -i "$V" -i pal.png -lavfi "$VF[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
//       -fps_mode vfr demo.gif
//
// palettegen picks the 128 colours that best fit the video; paletteuse maps each
// frame onto them. mpdecimate drops frames that did not change, so the GIF only
// stores the slide transitions (keeps it under 5 MB).
import { chromium } from 'playwright';
const [url, outDir] = process.argv.slice(2);
// 0-based slide indexes: title, target variance, feature funnel, IC heatmap,
// results, MLP architecture, GRU architecture, hybrid strategy
const tour = [0, 3, 12, 16, 17, 21, 28, 29];
const browser = await chromium.launch();
const context = await browser.newContext({
  viewport: { width: 1280, height: 800 },
  recordVideo: { dir: outDir, size: { width: 1280, height: 800 } },
});
const page = await context.newPage();
await page.goto(url, { waitUntil: 'networkidle' });
// Freeze the drifting background orbs: they change every frame and bloat the GIF.
await page.addStyleTag({ content: '.pointer-events-none > div { animation: none !important; }' });
await page.waitForTimeout(1800);
const dots = page.locator('header div.flex.gap-1 > button');
for (const i of tour.slice(1)) {
  await dots.nth(i).click();
  await page.waitForTimeout(2100);
}
await context.close();
await browser.close();
