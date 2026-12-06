// Verify the live feed reaches the web renderer's particle draw call.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/lib/chromium/chromium',headless:true,args:['--no-sandbox','--enable-unsafe-swiftshader']});
 try {
  const page=await browser.newPage({viewport:{width:1920,height:1080}});
  await page.addInitScript(()=>{
   window.shuttleDraws=0;
   const p=WebGLRenderingContext.prototype, upload=p.bufferSubData, draw=p.drawArrays;
   const particleBuffers=new WeakSet();
   p.bufferSubData=function(target,offset,data,...rest){
    const buffer=this.getParameter(this.ARRAY_BUFFER_BINDING);
    if(target===this.ARRAY_BUFFER && data instanceof Float32Array && data.length>=8 &&
       Math.abs(data[6]-.9)<.001 && data[7]===7) particleBuffers.add(buffer);
    return upload.call(this,target,offset,data,...rest);
   };
   p.drawArrays=function(mode,first,count){
    if(count>0 && particleBuffers.has(this.getParameter(this.ARRAY_BUFFER_BINDING))) window.shuttleDraws++;
    return draw.call(this,mode,first,count);
   };
  });
  await page.goto('http://127.0.0.1:8791/');
  await page.waitForFunction(()=>window.shuttleDraws>0,{},{timeout:60000});
  assert.equal(await page.locator('#fatal').innerText(),'');
  await page.screenshot({path:'/tmp/brain-web-shuttles.png'});
  console.log('Live web shuttle draw calls:',await page.evaluate(()=>window.shuttleDraws));
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
