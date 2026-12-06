// Run: NODE_PATH=<playwright node_modules> node tests/web_mission_browser.cjs
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM||'/usr/lib/chromium/chromium',headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader']});
 const errors=[];
 for(const [name,width,height] of [['desktop',1920,1080],['iphone',428,926]]){
  const context=await browser.newContext({viewport:{width,height},isMobile:name==='iphone',hasTouch:name==='iphone',deviceScaleFactor:1});
  const page=await context.newPage();page.setDefaultTimeout(120000);page.on('pageerror',e=>errors.push(e.message));
  await page.goto('http://127.0.0.1:8791/');await page.waitForSelector('#agents .agent');await page.waitForSelector('#crons .card');await page.waitForFunction(()=>parseInt(document.querySelector('#counts').textContent)>100);await page.waitForTimeout(1800);
  assert.equal(await page.locator('#fatal').innerText(),'');
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false,'no horizontal overflow');
  assert.ok(await page.locator('#usage .bar').count()===8);
  assert.ok(await page.locator('#columns .column').count()>=5);
  for(const title of ['QUEUED','WORKING','REVIEW','MERGE-READY','MERGED']) assert.ok((await page.locator('#columns').innerText()).includes(title));
  assert.ok((await page.locator('#machine').innerText()).includes('ADMISSION QUEUE'));
  assert.ok((await page.locator('#source').innerText()).includes('LIVE /api/brain'));
  assert.ok(await page.locator('#crons .card').count()>0);
  if(name==='iphone') await page.screenshot({path:'tests/screenshots/web-iphone-viewport.png'});
  await page.screenshot({path:`tests/screenshots/web-${name}.png`,fullPage:name==='iphone'});
  if(name==='iphone') await page.locator('#agents .agent').first().tap();
  else await page.locator('#agents .agent').first().click();await page.waitForSelector('#detail[open]');assert.ok((await page.locator('#detail-body').innerText()).includes('state'));
  await page.locator('#close-detail').click();assert.equal(await page.locator('#detail[open]').count(),0);
  await page.locator('#crons').evaluate(el=>el.scrollTop=120);
  await page.waitForTimeout(2300);
  assert.ok(await page.locator('#crons').evaluate(el=>el.scrollTop)>0,'cron scroll survives live polls');
  const canvas=page.locator('#scene');await canvas.scrollIntoViewIfNeeded();const r=await canvas.boundingBox();
  await page.mouse.move(r.x+r.width/2,r.y+r.height/2);await page.mouse.down();await page.mouse.move(r.x+r.width/2+40,r.y+r.height/2+30);await page.mouse.up();await page.mouse.wheel(0,-100);
  if(name==='iphone'){
   const client=await context.newCDPSession(page);
   await client.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x:150,y:180,id:0},{x:250,y:180,id:1}]});
   await client.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{x:120,y:180,id:0},{x:280,y:180,id:1}]});
   await client.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
   await page.waitForTimeout(300);
   assert.equal(await page.locator('#fatal').innerText(),'');
  }
  await page.route('**/api/brain',r=>r.abort());await page.waitForFunction(()=>document.querySelector('#errors').textContent.includes('Connection lost'));assert.ok(await page.locator('#agents .agent').count()>0,'retain last good snapshot');
  await context.close();
 }
 assert.deepEqual(errors,[]);
 const page=await browser.newPage();await page.goto('http://127.0.0.1:8791/2d');await page.waitForSelector('#agents .agent');
 await browser.close();console.log('Mission browser: desktop + iPhone layouts, details, touch, stale data, /2d passed');
})().catch(e=>{console.error(e);process.exit(1);});
