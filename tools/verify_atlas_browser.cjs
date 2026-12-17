/* Optional Playwright smoke test. Starts only this repository's synthetic fixture. */
const assert=require("node:assert/strict");
const {spawn}=require("node:child_process");
const path=require("node:path");
const fs=require("node:fs");
const {chromium}=require(process.env.R10_PLAYWRIGHT || "playwright");
const root=path.join(__dirname,"..");

async function ready(child){
  return new Promise((resolve,reject)=>{
    let output="";
    const timer=setTimeout(()=>reject(new Error("Synthetic atlas did not start: "+output)),25000);
    child.on("error",error=>{clearTimeout(timer);reject(error);});
    child.on("exit",code=>{clearTimeout(timer);reject(new Error("Synthetic atlas exited: "+code+" "+output));});
    child.stderr.on("data",block=>{output+=block;});
    child.stdout.on("data",block=>{
      output+=block;
      const match=output.match(/http:\/\/127\.0\.0\.1:\d+\/[\w-]+\//);
      if(match){clearTimeout(timer);resolve(match[0]);}
    });
  });
}

async function verify(){
  const child=spawn(process.env.PYTHON || "python",["tools/atlas_demo.py","--no-browser"],{cwd:root,stdio:["ignore","pipe","pipe"]});
  let browser;
  try{
    const url=await ready(child);
    browser=await chromium.launch(process.env.R10_CHROMIUM ? {executablePath:process.env.R10_CHROMIUM} : {});
    const page=await browser.newPage({viewport:{width:1400,height:980},reducedMotion:"reduce"});
    const origin=new URL(url).origin, errors=[], outgoing=[], projections=[];
    page.on("pageerror",error=>errors.push(String(error)));
    page.on("request",request=>{if(!request.url().startsWith(origin+"/"))outgoing.push(request.url());});
    page.on("response",response=>{
      if(response.url().endsWith("/api/projection") && response.ok()) projections.push(response.json());
    });
    await page.goto(url);
    await page.getByRole("heading",{name:/倉庫 A/}).waitFor();
    await page.locator("#detail img").evaluate(img=>img.decode());
    assert.equal(await page.locator("#detail img").getAttribute("alt"),"完了画面の保存画像");
    assert.match(await page.locator("#count").innerText(),/12件/);
    assert.equal(projections.length,1);
    await page.locator("#lens summary").click();
    const initial=await projections[0];
    const subject=(await page.locator("#axis-0-1").innerText()).includes("配送予定")?"請求明細":"配送予定";
    await page.locator("#axis-0-1").click();
    await page.getByRole("searchbox",{name:"基準にするカードを検索"}).fill(subject);
    const reference=page.locator("#anchor-results button").filter({hasText:subject}).first();
    await reference.waitFor();
    const changed=page.waitForResponse(r=>r.url().endsWith("/api/projection") && r.ok());
    await reference.click();
    const projected=await (await changed).json();
    assert.equal(initial.revision,projected.revision);
    assert.notDeepEqual(initial.points,projected.points);
    assert.ok((await page.locator("#axis-0-1").innerText()).includes(subject));
    await page.locator("#lens summary").click();

    // Explore the same artifact in both representations, then exercise the
    // source images, audio, filters, and two distinct neighborhood metrics.
    const mapArea=page.locator("#space");
    const beforeZoom=await mapArea.screenshot();
    await page.getByRole("button",{name:"拡大",exact:true}).click();
    await page.waitForTimeout(50);
    assert.notDeepEqual(await mapArea.screenshot(),beforeZoom);
    await page.getByRole("button",{name:"全体に戻す"}).click();
    await page.getByRole("button",{name:/カード$/}).click();
    await page.getByLabel("並び順").selectOption("x");
    assert.ok(await page.locator("#cards meter").count()>3);
    await page.getByRole("searchbox",{name:"記憶を検索"}).fill("倉庫 A");
    assert.equal(await page.locator("#cards .card").count(),1);
    await page.locator("#cards .card").first().click();
    await page.locator("#detail [data-step='0']").click();
    await page.locator("#detail img").evaluate(img=>img.decode());
    assert.equal(await page.locator("#detail img").getAttribute("alt"),"操作前の保存画像");
    const audioResponse=page.waitForResponse(r=>r.url().includes("/api/audio?"));
    await page.getByRole("button",{name:"保存した原音を再生"}).click();
    assert.equal((await audioResponse).headers()["content-type"],"audio/wav");
    const audio=page.locator("#detail audio");
    await audio.evaluate(player=>{if(player.readyState>=1)return;return new Promise(r=>player.addEventListener("loadedmetadata",r,{once:true}));});
    assert.ok(await audio.evaluate(player=>player.duration)>.5);
    await page.locator("#neighborhood summary").click();
    assert.ok(await page.locator("#global-neighbors .neighbor").count()>0);
    assert.equal(await page.locator("#map-neighbors .neighbor").count(),0);
    await page.getByRole("searchbox",{name:"記憶を検索"}).fill("");
    assert.ok(await page.locator("#map-neighbors .neighbor").count()>0);
    await page.getByRole("searchbox",{name:"記憶を検索"}).fill("予約表");
    await page.locator("#cards .card").first().click();
    await page.getByText("原音ファイルが保管先にありません。").waitFor();
    assert.equal(await page.locator("#detail audio").count(),0);

    const preview=process.env.R10_ATLAS_PREVIEW_DIR;
    if(preview)fs.mkdirSync(preview,{recursive:true});
    await page.getByRole("searchbox",{name:"記憶を検索"}).fill("");
    await page.locator("#cards .card").filter({hasText:"倉庫 A"}).first().click();
    await page.getByRole("button",{name:/スペース$/}).click();
    await page.locator("#detail img").evaluate(img=>img.decode());
    await page.locator("#neighborhood summary").click();
    if(preview)await page.screenshot({path:path.join(preview,"R10-knowledge-map.png"),fullPage:true});
    for(const viewport of [{width:872,height:517},{width:390,height:790}]){
      await page.setViewportSize(viewport);
      await page.locator("#lens summary").click();
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),JSON.stringify(viewport));
      await page.locator("#lens summary").click();
      await page.getByRole("button",{name:/カード$/}).click();
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),JSON.stringify(viewport));
      assert.ok(await page.locator("#cards .card").first().isVisible());
      await page.getByRole("button",{name:/スペース$/}).click();
    }
    if(preview)await page.screenshot({path:path.join(preview,"R10-knowledge-map-compact.png"),fullPage:true});
    await page.getByRole("button",{name:"閲覧を終了"}).click();
    await page.getByText(/ローカル閲覧を終了しました/).waitFor();
    assert.equal(await page.locator("#detail img").count(),0);
    assert.deepEqual(errors,[]);
    assert.deepEqual(outgoing,[]);
    console.log("Atlas: verified live fixed-space canvas, anchor reprojection, cards, distinct neighbors, image/audio provenance, missing audio, compact widths, session close, zero external requests.");
  } finally{
    if(browser)await browser.close();
    child.kill();
  }
}
verify().catch(error=>{console.error(error);process.exitCode=1;});
