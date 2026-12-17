"""Standalone frontend JavaScript for the calibration & live-debug dashboard."""
from __future__ import annotations

DASHBOARD_JS = r"""const DATA = __PAYLOAD_JSON__;
const LIVE_MODE = __LIVE_MODE__;
let POLL_MS = __POLL_MS__;
let livePaused = false;
let liveTimer = null;
let liveInFlight = false;
let livePendingForce = false;
let liveAbort = null;
let liveLastErr = "";
let liveLastOkAt = "";
const COLORS = ["#2563eb","#0d9488","#ea580c","#7c3aed","#d97706","#db2777","#0891b2","#4f46e5"];
const VALID_SUBVIEWS = ["calib","posterior","rigor","data","model","policy","debug"];
const tip = document.getElementById("tooltip");
let currentTab = DATA.runs.length ? DATA.runs[0].job_id : "";
let currentSubView = "calib";
let deepLinkNotice = "";
const dvUiByRun = {};
const fitUiByRun = {};
const postUiByRun = {};
const modelUiByRun = {};
const policyUiByRun = {};
const openDetailsState = {};
function fmt(v,d=3){ return (v===null||v===undefined||Number.isNaN(Number(v)))?"—":Number(v).toFixed(d); }
function fmtSig(v){ if(v===null||v===undefined||!Number.isFinite(Number(v))) return "—"; const x=Number(v); const ax=Math.abs(x); if(ax===0) return "0"; if(ax>=1000||ax<0.001) return x.toExponential(2); if(ax>=100) return x.toFixed(1); if(ax>=10) return x.toFixed(2); return x.toFixed(3); }
function fmtPct(v){ return (v===null||v===undefined||Number.isNaN(Number(v)))?"—":(Number(v)*100).toFixed(1)+"%"; }
function fmtAge(sec){ if(sec===null||sec===undefined||Number.isNaN(sec)) return "—"; const s=Math.max(0,Math.round(Number(sec))); if(s<60) return s+"s"; const m=Math.floor(s/60), r=s%60; if(m<60) return m+"m "+r+"s"; const h=Math.floor(m/60); return h+"h "+(m%60)+"m"; }
function esc(s){ return String(s??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;"); }
function arrMin(a, init){ let m=(init!==undefined?init:Infinity); for(let i=0;i<a.length;i++){ const v=a[i]; if(v!=null&&Number.isFinite(v)&&v<m) m=v; } return Number.isFinite(m)?m:0; }
function arrMax(a, init){ let m=(init!==undefined?init:-Infinity); for(let i=0;i<a.length;i++){ const v=a[i]; if(v!=null&&Number.isFinite(v)&&v>m) m=v; } return Number.isFinite(m)?m:0; }
function sampleIndexedPts(pts, maxN){
  const n = pts.length;
  if (n <= maxN) return pts.map((p, i) => ({ p, i }));
  const keep = new Set();
  const step = (n - 1) / (maxN - 1);
  for (let k = 0; k < maxN; k++) keep.add(Math.round(k * step));
  let oobAdded = 0, gapAdded = 0;
  for (let i = 0; i < n; i++) {
    const p = pts[i];
    if (!p || keep.has(i)) continue;
    if (p.out_of_band && oobAdded < 200) { keep.add(i); oobAdded++; }
    else if ((p.is_missing || p.obs == null) && gapAdded < 200) { keep.add(i); gapAdded++; }
  }
  return Array.from(keep).sort((a, b) => a - b).map(i => ({ p: pts[i], i }));
}
function downloadSvgFrom(containerId, filename){
  const host = document.getElementById(containerId);
  const svg = host ? host.querySelector("svg") : null;
  if (!svg) return;
  const clone = svg.cloneNode(true);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const blob = new Blob([new XMLSerializer().serializeToString(clone)], {type:"image/svg+xml;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename || "chart.svg";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function resolveInitialDeepLink(){
  try {
    const sp = new URLSearchParams(window.location.search || "");
    const t = (sp.get("tab") || "").trim().toLowerCase();
    if (VALID_SUBVIEWS.includes(t)) currentSubView = t;
    const rq = (sp.get("run") || "").trim();
    if (!rq || !DATA.runs.length) return;
    if (rq === "compare" && DATA.runs.length > 1) { currentTab = "compare"; return; }
    const exact = DATA.runs.filter(r => r.job_id === rq || r.title === rq);
    if (exact.length === 1) { currentTab = exact[0].job_id; return; }
    const low = rq.toLowerCase();
    const sub = DATA.runs.filter(r => (r.job_id || "").toLowerCase().includes(low) || (r.title || "").toLowerCase().includes(low));
    if (sub.length === 1) { currentTab = sub[0].job_id; return; }
    if (sub.length > 1) {
      deepLinkNotice = `Deep link ?run=${rq} is ambiguous (${sub.length} runs matched: ${sub.slice(0,4).map(r=>r.job_id).join(", ")}). Showing default run — pass a unique run ID.`;
    } else {
      deepLinkNotice = `Deep link ?run=${rq} matched 0 runs in this scope. Showing default run.`;
    }
  } catch(_e) {}
}
function syncUrlState(){
  try {
    if (!window.history || !window.history.replaceState) return;
    if (window.location.protocol !== "http:" && window.location.protocol !== "https:") return;
    const u = new URL(window.location.href);
    if (currentTab) u.searchParams.set("run", currentTab);
    if (currentSubView && currentTab !== "compare") u.searchParams.set("tab", currentSubView);
    else u.searchParams.delete("tab");
    window.history.replaceState(null, "", u.toString());
  } catch(_e) {}
}
function bindCopyLink(){
  const btn = document.getElementById("copy-link-btn");
  if (!btn) return;
  btn.onclick = () => {
    syncUrlState();
    let targetUrl = window.location.href;
    try {
      const u = new URL(window.location.href);
      if (currentTab) u.searchParams.set("run", currentTab);
      if (currentSubView && currentTab !== "compare") u.searchParams.set("tab", currentSubView);
      targetUrl = u.toString();
    } catch(_e) {}
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(targetUrl).then(() => {
        const old = btn.textContent; btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = old; }, 1400);
      }).catch(() => {});
    }
  };
}
let _TIPS = [];
function addTip(lines){ _TIPS.push(lines); return _TIPS.length - 1; }
function showTip(e, idx){
  const lines = _TIPS[idx];
  if (!lines) { tip.style.display="none"; return; }
  tip.textContent = "";
  lines.forEach(item => {
    const row = document.createElement("div");
    if (typeof item === "string") { row.textContent = item; }
    else {
      if (item.label) {
        const sp = document.createElement("span");
        if (item.color) sp.style.color = item.color;
        if (item.bold) sp.style.fontWeight = "700";
        sp.textContent = item.label;
        row.appendChild(sp);
      }
      if (item.text) {
        const sp2 = document.createElement("span");
        if (item.bold && !item.label) sp2.style.fontWeight = "700";
        sp2.textContent = item.text;
        row.appendChild(sp2);
      }
    }
    tip.appendChild(row);
  });
  tip.style.display="block";
  tip.style.left=Math.min(e.clientX+14,window.innerWidth-315)+"px";
  tip.style.top=Math.min(e.clientY+14,window.innerHeight-160)+"px";
}
function hideTip(){ tip.style.display="none"; }
document.addEventListener("mousemove", e => {
  const el = e.target && e.target.closest ? e.target.closest("[data-tip-idx]") : null;
  if (el) showTip(e, Number(el.getAttribute("data-tip-idx")));
  else hideTip();
});
document.addEventListener("mouseleave", hideTip);

function renderTabs(){
  document.getElementById("header-sub").textContent=`Scope: ${DATA.sweep_name} · Generated: ${DATA.generated_at}`;
  const box=document.getElementById("run-tabs"); box.innerHTML="";
  DATA.runs.forEach(r=>{ const b=document.createElement("button"); b.className="run-tab"+(currentTab===r.job_id?" active":""); b.textContent=r.title; b.onclick=()=>{currentTab=r.job_id;deepLinkNotice="";syncUrlState();render();}; box.appendChild(b); });
  if(DATA.runs.length>1){ const b=document.createElement("button"); b.className="run-tab"+(currentTab==="compare"?" active":""); b.textContent="Side-by-Side Comparison"; b.onclick=()=>{currentTab="compare";deepLinkNotice="";syncUrlState();render();}; box.appendChild(b); }
}

function makeLineChartSVG(seriesList, opts){
  const W=opts.width||620, H=opts.height||250, pad={l:54,r:18,t:18,b:36}, iw=W-pad.l-pad.r, ih=H-pad.t-pad.b;
  let xs=[], ys=[];
  seriesList.forEach(s=>s.pts.forEach(p=>{ if(Number.isFinite(p.x)&&Number.isFinite(p.y)){xs.push(p.x);ys.push(p.y);} }));
  if(opts.yRefs) opts.yRefs.forEach(r=>ys.push(r.y));
  if(!xs.length||!ys.length) return `<div style="padding:24px;color:#64748b;font-size:13px;">No trajectory points logged yet.</div>`;
  let xmin=arrMin(xs), xmax=arrMax(xs); if(xmin===xmax){xmin-=1;xmax+=1;}
  let ymin=opts.ymin!==undefined?opts.ymin:arrMin(ys), ymax=opts.ymax!==undefined?opts.ymax:arrMax(ys);
  if(opts.logY){ ymin=Math.max(0.5,ymin); ymax=Math.max(ymax*1.15,ymin*2); } else { const sp=ymax-ymin||1; if(opts.ymin===undefined) ymin=Math.max(0,ymin-0.05*sp); ymax+=0.08*sp; }
  const sx=x=>pad.l+((x-xmin)/(xmax-xmin))*iw;
  const sy=y=>opts.logY ? pad.t+ih-((Math.log10(Math.max(y,ymin))-Math.log10(ymin))/(Math.log10(ymax)-Math.log10(ymin)))*ih : pad.t+ih-((y-ymin)/(ymax-ymin))*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){
    const f=i/4, v=opts.logY?Math.pow(10,Math.log10(ymin)+f*(Math.log10(ymax)-Math.log10(ymin))):ymin+f*(ymax-ymin), yy=sy(v);
    svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/>`;
    svg+=`<text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${v>=100?Math.round(v):v.toFixed(v<2?2:1)}</text>`;
  }
  for(let i=0;i<=4;i++){ const v=xmin+(i/4)*(xmax-xmin); svg+=`<text x="${sx(v)}" y="${H-12}" text-anchor="middle" font-size="10.5" fill="#64748b">${Math.round(v)}</text>`; }
  svg+=`<text x="${pad.l+iw/2}" y="${H-1}" text-anchor="middle" font-size="10.5" fill="#475569">${esc(opts.xLabel||"")}</text>`;
  (opts.yRefs||[]).forEach(ref=>{ if(ref.y>=ymin&&ref.y<=ymax){ const yy=sy(ref.y); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="${ref.color}" stroke-dasharray="5,4" stroke-width="1.4"/><text x="${W-pad.r-4}" y="${yy-4}" text-anchor="end" font-size="10" font-weight="600" fill="${ref.color}">${esc(ref.label)}</text>`; }});
  seriesList.forEach((s,idx)=>{
    const col=s.color||COLORS[idx%COLORS.length];
    svg+=`<path d="${s.pts.map((p,i)=>`${i===0?"M":"L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="2.1"/>`;
    s.pts.forEach(p=>{ const tid=addTip(p.tipLines||[`${s.name}: (${p.x}, ${fmt(p.y,2)})`]); svg+=`<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.3" fill="${col}" stroke="#fff" data-tip-idx="${tid}" style="cursor:pointer"/>`; });
  });
  return svg+`</svg>`;
}

function makeModelEvolutionSVG(models){
  const valid=models.filter(m=>m.train_wape!==null||m.rolling_wape!==null);
  if(!valid.length) return `<div style="padding:18px;color:#64748b">No model metrics available yet.</div>`;
  const W=720,H=250,pad={l:50,r:20,t:20,b:66},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const vals=[]; valid.forEach(m=>{ if(m.train_wape!=null) vals.push(Math.min(m.train_wape,4)); if(m.rolling_wape!=null) vals.push(Math.min(m.rolling_wape,4)); if(m.persistence_wape!=null) vals.push(m.persistence_wape); });
  const ymax=arrMax(vals,1)*1.12, sy=v=>pad.t+ih-(Math.min(v,ymax)/ymax)*ih, gw=iw/valid.length, bw=Math.min(22,Math.max(8,gw*0.34));
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){ const v=(i/4)*ymax, yy=sy(v); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-6}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${v.toFixed(2)}</text>`; }
  const pers=valid.find(m=>m.persistence_wape!=null)?.persistence_wape;
  if(pers!=null&&pers<=ymax){ const yy=sy(pers); svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.5"/><text x="${W-pad.r-4}" y="${yy-4}" text-anchor="end" font-size="10" font-weight="600" fill="#dc2626">Persistence WAPE = ${pers.toFixed(2)}</text>`; }
  valid.forEach((m,i)=>{
    const cx=pad.l+(i+0.5)*gw;
    if(m.train_wape!=null){ const y=sy(m.train_wape), tid=addTip([{text:String(m.id),bold:true},`Train WAPE: ${fmt(m.train_wape,3)}`]); svg+=`<rect x="${(cx-bw-1.5).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${Math.max(1,pad.t+ih-y).toFixed(1)}" rx="3" fill="#2563eb" data-tip-idx="${tid}" style="cursor:pointer"/>`; }
    if(m.rolling_wape!=null){ const y=sy(m.rolling_wape), tid=addTip([{text:String(m.id),bold:true},`Rolling WAPE: ${fmt(m.rolling_wape,3)}`]); svg+=`<rect x="${(cx+1.5).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${Math.max(1,pad.t+ih-y).toFixed(1)}" rx="3" fill="#0d9488" data-tip-idx="${tid}" style="cursor:pointer"/>`; }
    svg+=`<text x="${cx.toFixed(1)}" y="${H-46}" text-anchor="end" transform="rotate(-30 ${cx.toFixed(1)} ${H-46})" font-size="10.5" fill="${m.winner?'#0f172a':'#475569'}" font-weight="${m.winner?'700':'400'}">${esc(m.id.slice(0,18))}</text>`;
  });
  return svg+`</svg>`;
}

function getSeriesById(run, sid){
  return run?.fit_series?.[sid] || run?.diagnostic_timeseries?.series?.[sid] || null;
}

function lookupObsProvenance(run, series, pt){
  const prov = run?.observation_provenance;
  if (!prov || !series || !pt) return null;
  if (pt.obs_id && prov.observations_by_id && prov.observations_by_id[pt.obs_id]) {
    return prov.observations_by_id[pt.obs_id];
  }
  const fk = `${series.split}|${series.metric}|${series.stratum}|${pt.period}`;
  return prov.observations_by_fit_key?.[fk] || null;
}

function buildCalendarAxis(pts, padL, iw){
  const calPts = (pts || []).filter(p => p && p.is_calendar && p.t_mid != null && Number.isFinite(Number(p.t_mid)));
  const useCal = calPts.length > 0 && calPts.length === (pts || []).length;
  if (!useCal) {
    const n = (pts || []).length;
    const sxIdx = i => padL + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw);
    const step = Math.max(1, Math.ceil(n / 10));
    const ticks = [];
    for (let i = 0; i < n; i++) {
      if (i % step === 0 || i === n - 1) ticks.push({ x: sxIdx(i), lbl: String(pts[i]?.period || "") });
    }
    return { useCal: false, sxPt: (p, i) => sxIdx(i), sxVal: () => padL, ticks };
  }
  const bounds = [];
  calPts.forEach(p => {
    bounds.push(Number(p.t_mid));
    if (p.t_start != null && Number.isFinite(Number(p.t_start))) bounds.push(Number(p.t_start));
    if (p.t_end != null && Number.isFinite(Number(p.t_end))) bounds.push(Number(p.t_end));
  });
  let tMin = arrMin(bounds), tMax = arrMax(bounds);
  if (!(tMax > tMin)) { tMin -= 0.5; tMax += 0.5; }
  const span = tMax - tMin;
  const sxVal = t => padL + ((Number(t) - tMin) / span) * iw;
  const sxPt = (p, i) => sxVal(p?.t_mid != null ? p.t_mid : tMin);
  const nTicks = Math.min(8, Math.max(3, Math.round(iw / 110)));
  const ticks = [];
  for (let k = 0; k <= nTicks; k++) {
    const tv = tMin + (k / nTicks) * span;
    let lbl = "";
    if (span >= 3.5) {
      lbl = String(Math.round(tv));
    } else {
      const yr = Math.floor(tv);
      const t0Ms = Date.UTC(yr, 0, 1), t1Ms = Date.UTC(yr + 1, 0, 1);
      const dt = new Date(t0Ms + Math.round((tv - yr) * (t1Ms - t0Ms)));
      lbl = `${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, "0")}`;
    }
    if (!ticks.length || ticks[ticks.length - 1].lbl !== lbl) {
      ticks.push({ x: sxVal(tv), lbl });
    }
  }
  return { useCal: true, sxPt, sxVal, tMin, tMax, ticks };
}

function makeDigitizedHistSVG(hist){
  if (!hist || !Array.isArray(hist.bin_edges) || !Array.isArray(hist.counts) || hist.bin_edges.length < 2 || !hist.counts.length) return "";
  const edges = hist.bin_edges.map(Number), counts = hist.counts.map(Number);
  const nBins = Math.min(counts.length, edges.length - 1);
  if (nBins <= 0) return "";
  const W = 420, H = 140, pad = { l: 42, r: 14, t: 22, b: 30 }, iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const xMin = edges[0], xMax = edges[nBins], yMax = arrMax(counts, 1) * 1.12;
  const sx = v => pad.l + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * iw;
  const sy = v => pad.t + ih - (Math.max(0, v) / Math.max(yMax, 1e-9)) * ih;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:460px;display:block">`;
  svg += `<text x="${pad.l}" y="14" font-size="10.5" font-weight="700" fill="#5b21b6">Reconstructed from digitized source data (${nBins} bins)</text>`;
  svg += `<line x1="${pad.l}" y1="${pad.t+ih}" x2="${W-pad.r}" y2="${pad.t+ih}" stroke="#cbd5e1"/>`;
  for (let b = 0; b < nBins; b++) {
    const x0 = sx(edges[b]), x1 = sx(edges[b + 1]), y = sy(counts[b]), h = Math.max(1, pad.t + ih - y);
    const tid = addTip([`Bin [${fmtSig(edges[b])}, ${fmtSig(edges[b + 1])}]`, `Count / density: ${fmtSig(counts[b])}`, "Reconstructed from digitized source"]);
    svg += `<rect x="${(x0 + 0.8).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, x1 - x0 - 1.6).toFixed(1)}" height="${h.toFixed(1)}" rx="1.5" fill="rgba(124,58,237,0.62)" stroke="#5b21b6" stroke-width="0.6" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  }
  [0, Math.floor(nBins / 2), nBins].forEach(idx => {
    const v = edges[Math.min(idx, edges.length - 1)];
    svg += `<text x="${sx(v).toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="9" fill="#64748b">${fmtSig(v)}</text>`;
  });
  svg += `<text x="${pad.l-5}" y="${pad.t+8}" text-anchor="end" font-size="9" fill="#64748b">${fmtSig(yMax)}</text>`;
  svg += `<text x="${pad.l-5}" y="${pad.t+ih}" text-anchor="end" font-size="9" fill="#64748b">0</text></svg>`;
  return svg;
}

function makeMiniChartSVG(series){
  const pts=series?.points||[]; if(!pts.length) return "";
  const W=275,H=108,pad={l:34,r:8,t:8,b:20},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const drawPts = sampleIndexedPts(pts, 180);
  const ys=[];
  for(let k=0;k<drawPts.length;k++){
    const p=drawPts[k].p;
    if(p.obs!=null&&!p.is_missing)ys.push(p.obs);
    if(p.stacked!=null)ys.push(p.stacked);
    if(p.ci_low!=null)ys.push(p.ci_low);
    if(p.ci_high!=null)ys.push(p.ci_high);
  }
  const lo0=arrMin(ys,0), hi0=arrMax(ys,1e-6);
  const sp=(hi0-lo0)||Math.max(Math.abs(hi0),1e-6);
  const ymin=lo0<0?(lo0-0.08*sp):0;
  const ymax=hi0+0.08*sp;
  const ax=buildCalendarAxis(pts, pad.l, iw);
  const sx=(p,i)=>ax.sxPt(p,i);
  const sy=v=>pad.t+ih-((v-ymin)/Math.max(ymax-ymin,1e-12))*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block"><line x1="${pad.l}" y1="${pad.t+ih}" x2="${W-pad.r}" y2="${pad.t+ih}" stroke="#e2e8f0"/>`;
  if(ymin<0&&ymax>0){ const y0=sy(0); svg+=`<line x1="${pad.l}" y1="${y0.toFixed(1)}" x2="${W-pad.r}" y2="${y0.toFixed(1)}" stroke="#cbd5e1" stroke-dasharray="3,2"/>`; }
  svg+=`<text x="${pad.l-4}" y="${pad.t+9}" text-anchor="end" font-size="8.5" fill="#64748b">${fmtSig(ymax)}</text><text x="${pad.l-4}" y="${pad.t+ih}" text-anchor="end" font-size="8.5" fill="#64748b">${fmtSig(ymin)}</text>`;
  svg+=`<text x="${pad.l}" y="${H-4}" font-size="8.5" fill="#64748b">${esc(pts[0].period)}</text><text x="${W-pad.r}" y="${H-4}" text-anchor="end" font-size="8.5" fill="#64748b">${esc(pts[pts.length-1].period)}</text>`;
  const ci=drawPts.filter(d=>d.p.ci_low!=null&&d.p.ci_high!=null).map(d=>({x:sx(d.p,d.i),lo:d.p.ci_low,hi:d.p.ci_high}));
  if(ci.length>=2){ svg+=`<path d="${ci.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="rgba(37,99,235,0.16)"/>`; }
  else if(ci.length===1){ const r=ci[0]; svg+=`<line x1="${r.x.toFixed(1)}" y1="${sy(r.lo).toFixed(1)}" x2="${r.x.toFixed(1)}" y2="${sy(r.hi).toFixed(1)}" stroke="#2563eb" stroke-width="4" stroke-opacity="0.35"/>`; }
  const ci50=drawPts.filter(d=>d.p.ci50_low!=null&&d.p.ci50_high!=null).map(d=>({x:sx(d.p,d.i),lo:d.p.ci50_low,hi:d.p.ci50_high}));
  if(ci50.length>=2){ svg+=`<path d="${ci50.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci50.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="rgba(37,99,235,0.28)"/>`; }
  else if(ci50.length===1){ const r=ci50[0]; svg+=`<line x1="${r.x.toFixed(1)}" y1="${sy(r.lo).toFixed(1)}" x2="${r.x.toFixed(1)}" y2="${sy(r.hi).toFixed(1)}" stroke="#2563eb" stroke-width="6" stroke-opacity="0.45"/>`; }
  const st=drawPts.filter(d=>d.p.stacked!=null).map(d=>({x:sx(d.p,d.i),v:d.p.stacked}));
  if(st.length>=2) svg+=`<path d="${st.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.v).toFixed(1)}`).join(" ")}" fill="none" stroke="${series?.is_diagnostic?'#7c3aed':'#2563eb'}" stroke-width="1.8" ${series?.is_diagnostic?'stroke-dasharray="4,2"':''}/>`;
  else if(st.length===1) svg+=`<circle cx="${st[0].x.toFixed(1)}" cy="${sy(st[0].v).toFixed(1)}" r="3.0" fill="#2563eb" stroke="#fff" stroke-width="0.8"/>`;
  // Break observed line across missing gaps (checking intermediate unsampled points too!)
  let obsPath = "", prevIdx = -1, nObsDrawn = 0;
  drawPts.forEach(d => {
    const p = d.p;
    if (p.obs != null && !p.is_missing) {
      const xx = sx(p, d.i), yy = sy(p.obs);
      let bridgedGap = false;
      if (prevIdx >= 0 && d.i > prevIdx + 1) {
        for (let m = prevIdx + 1; m < d.i; m++) {
          if (!pts[m] || pts[m].is_missing || pts[m].obs == null) { bridgedGap = true; break; }
        }
      }
      obsPath += (prevIdx >= 0 && !bridgedGap ? " L" : " M") + `${xx.toFixed(1)},${yy.toFixed(1)}`;
      prevIdx = d.i; nObsDrawn++;
    } else {
      prevIdx = -1;
      const mx = sx(p, d.i);
      svg += `<line x1="${mx.toFixed(1)}" y1="${(pad.t+ih-3).toFixed(1)}" x2="${mx.toFixed(1)}" y2="${(pad.t+ih+2).toFixed(1)}" stroke="#d97706" stroke-width="1.4"/>`;
    }
  });
  if (obsPath && nObsDrawn >= 2) svg += `<path d="${obsPath.trim()}" fill="none" stroke="#0f172a" stroke-width="1.15" stroke-opacity="0.75"/>`;
  drawPts.forEach(d => {
    const p = d.p;
    if (p.obs != null && !p.is_missing) {
      const xx = sx(p, d.i), yy = sy(p.obs), oob = !!p.out_of_band;
      if (ax.useCal && p.t_start != null && p.t_end != null && (p.t_end - p.t_start) > 0.08) {
        svg += `<line x1="${ax.sxVal(p.t_start).toFixed(1)}" y1="${yy.toFixed(1)}" x2="${ax.sxVal(p.t_end).toFixed(1)}" y2="${yy.toFixed(1)}" stroke="#475569" stroke-width="1.5" stroke-opacity="0.45"/>`;
      }
      svg += `<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="${oob?(nObsDrawn>35?2.2:3.1):(nObsDrawn>35?1.5:2.3)}" fill="${oob?'#dc2626':'#0f172a'}" ${oob?'stroke="#fff" stroke-width="0.7"':''}/>`;
    }
  });
  return svg+`</svg>`;
}

function makeFitExplorerSVG(series, opts, run){
  const pts=series?.points||[]; if(!pts.length) return `<div style="padding:24px;color:#64748b">Select a stream to plot.</div>`;
  const W=940,H=320,pad={l:62,r:22,t:20,b:46},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const drawPts = sampleIndexedPts(pts, 800);
  const rawVals=[];
  for(let k=0;k<pts.length;k++){
    const p=pts[k];
    if(opts.showObs&&p.obs!=null&&!p.is_missing) rawVals.push(p.obs);
    if(opts.showStacked){
      if(p.stacked!=null) rawVals.push(p.stacked);
      if(p.ci_low!=null) rawVals.push(p.ci_low);
      if(p.ci_high!=null) rawVals.push(p.ci_high);
    }
    if(opts.showH1){
      if(p.h1!=null) rawVals.push(p.h1);
      if(p.h1_ci_low!=null) rawVals.push(p.h1_ci_low);
      if(p.h1_ci_high!=null) rawVals.push(p.h1_ci_high);
    }
    if(opts.showH2){
      if(p.h2!=null) rawVals.push(p.h2);
      if(p.h2_ci_low!=null) rawVals.push(p.h2_ci_low);
      if(p.h2_ci_high!=null) rawVals.push(p.h2_ci_high);
    }
    if(p.hypotheses && typeof p.hypotheses === "object"){
      Object.entries(p.hypotheses).forEach(([hk, hv]) => {
        if(hk==="h1"||hk==="h2"||!hv) return;
        if(hv.modeled!=null) rawVals.push(hv.modeled);
      });
    }
  }
  if(!rawVals.length) return `<div style="padding:24px;color:#64748b">No finite points.</div>`;
  let ymin, ymax, sy, tickVal;
  if(opts.logY){
    const pos = rawVals.filter(v => v > 0);
    const minPos = pos.length ? arrMin(pos) : 1e-6;
    const maxPos = pos.length ? arrMax(pos) : 1;
    const floorV = Math.max(1e-12, minPos * 0.5);
    ymin = Math.log10(floorV);
    ymax = Math.log10(Math.max(maxPos * 1.25, floorV * 10));
    sy = v => pad.t + ih - ((Math.log10(Math.max(v, floorV)) - ymin) / Math.max(ymax - ymin, 1e-9)) * ih;
    tickVal = f => Math.pow(10, ymin + f * (ymax - ymin));
  } else if(opts.sqrtY){
    const ty = v => Math.sqrt(Math.max(0, v));
    let maxTy = 0;
    for(let k=0;k<rawVals.length;k++){ const tv=ty(rawVals[k]); if(tv>maxTy) maxTy=tv; }
    ymax = maxTy * 1.08 || 1;
    ymin = 0;
    sy = v => pad.t + ih - (ty(v) / ymax) * ih;
    tickVal = f => Math.pow(f * ymax, 2);
  } else {
    const loVal = arrMin(rawVals, 0), hiVal = arrMax(rawVals);
    const sp = (hiVal - loVal) || Math.max(Math.abs(hiVal), 1e-6);
    ymin = loVal < 0 ? loVal - 0.08 * sp : 0;
    ymax = hiVal + 0.08 * sp;
    sy = v => pad.t + ih - ((v - ymin) / Math.max(ymax - ymin, 1e-12)) * ih;
    tickVal = f => ymin + f * (ymax - ymin);
  }
  const ax = buildCalendarAxis(pts, pad.l, iw);
  const sx = (p, i) => ax.sxPt(p, i);
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for(let i=0;i<=4;i++){ const f=i/4, rv=tickVal(f), yy=pad.t+ih-f*ih; svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10.5" fill="#64748b">${fmtSig(rv)}</text>`; }
  if(!opts.logY&&!opts.sqrtY&&ymin<0&&ymax>0){ const y0=sy(0); svg+=`<line x1="${pad.l}" y1="${y0.toFixed(1)}" x2="${W-pad.r}" y2="${y0.toFixed(1)}" stroke="#94a3b8" stroke-dasharray="4,3"/>`; }
  ax.ticks.forEach(t => {
    svg+=`<line x1="${t.x.toFixed(1)}" y1="${pad.t}" x2="${t.x.toFixed(1)}" y2="${pad.t+ih}" stroke="#f1f5f9"/>`;
    svg+=`<text x="${t.x.toFixed(1)}" y="${H-16}" text-anchor="middle" font-size="10.5" fill="#64748b">${esc(t.lbl)}</text>`;
  });
  if(ax.useCal){
    svg+=`<text x="${pad.l}" y="${pad.t-5}" font-size="9.5" fill="#64748b">Shared calendar axis${series?.is_diagnostic?' · Diagnostic prediction (not scored)':''}</text>`;
  }
  if(opts.showStacked){
    const ci=drawPts.filter(d=>d.p.ci_low!=null&&d.p.ci_high!=null).map(d=>({x:sx(d.p,d.i),lo:d.p.ci_low,hi:d.p.ci_high}));
    if(ci.length>=2){ svg+=`<path d="${ci.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="${series?.is_diagnostic?'rgba(124,58,237,0.13)':'rgba(37,99,235,0.14)'}"/>`; }
    else if(ci.length===1){ const r=ci[0]; svg+=`<line x1="${r.x.toFixed(1)}" y1="${sy(r.lo).toFixed(1)}" x2="${r.x.toFixed(1)}" y2="${sy(r.hi).toFixed(1)}" stroke="#2563eb" stroke-width="5" stroke-opacity="0.35"/>`; }
    const ci50=drawPts.filter(d=>d.p.ci50_low!=null&&d.p.ci50_high!=null).map(d=>({x:sx(d.p,d.i),lo:d.p.ci50_low,hi:d.p.ci50_high}));
    if(ci50.length>=2){ svg+=`<path d="${ci50.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${ci50.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="${series?.is_diagnostic?'rgba(124,58,237,0.24)':'rgba(37,99,235,0.28)'}"/>`; }
    else if(ci50.length===1){ const r=ci50[0]; svg+=`<line x1="${r.x.toFixed(1)}" y1="${sy(r.lo).toFixed(1)}" x2="${r.x.toFixed(1)}" y2="${sy(r.hi).toFixed(1)}" stroke="#2563eb" stroke-width="8" stroke-opacity="0.45"/>`; }
  }
  const addHypCI = (loK, hiK, fillCol) => {
    const band = drawPts.filter(d => d.p[loK] != null && d.p[hiK] != null).map(d => ({ x: sx(d.p, d.i), lo: d.p[loK], hi: d.p[hiK] }));
    if (band.length >= 2) {
      svg += `<path d="${band.map((r,k)=>`${k===0?"M":"L"}${r.x.toFixed(1)},${sy(r.hi).toFixed(1)}`).join(" ")} ${band.slice().reverse().map(r=>`L${r.x.toFixed(1)},${sy(r.lo).toFixed(1)}`).join(" ")} Z" fill="${fillCol}"/>`;
    } else if (band.length === 1) {
      svg += `<line x1="${band[0].x.toFixed(1)}" y1="${sy(band[0].lo).toFixed(1)}" x2="${band[0].x.toFixed(1)}" y2="${sy(band[0].hi).toFixed(1)}" stroke="${fillCol}" stroke-width="5"/>`;
    }
  };
  if (opts.showH1) addHypCI("h1_ci_low", "h1_ci_high", "rgba(13,148,136,0.12)");
  if (opts.showH2) addHypCI("h2_ci_low", "h2_ci_high", "rgba(234,88,12,0.12)");

  const addL=(k,c,dash,w)=>{
    if (k === "obs") {
      let path = "", prevIdx = -1, cnt = 0;
      drawPts.forEach(d => {
        if (d.p.obs != null && !d.p.is_missing) {
          let bridgedGap = false;
          if (prevIdx >= 0 && d.i > prevIdx + 1) {
            for (let m = prevIdx + 1; m < d.i; m++) {
              if (!pts[m] || pts[m].is_missing || pts[m].obs == null) { bridgedGap = true; break; }
            }
          }
          path += (prevIdx >= 0 && !bridgedGap ? " L" : " M") + `${sx(d.p,d.i).toFixed(1)},${sy(d.p.obs).toFixed(1)}`;
          prevIdx = d.i; cnt++;
        } else { prevIdx = -1; }
      });
      if (path && cnt >= 2) svg += `<path d="${path.trim()}" fill="none" stroke="${c}" stroke-width="${w}"/>`;
      return;
    }
    const v=drawPts.filter(d=>d.p[k]!=null).map(d=>({x:sx(d.p,d.i),val:d.p[k]}));
    if(v.length>=2) svg+=`<path d="${v.map((r,j)=>`${j===0?"M":"L"}${r.x.toFixed(1)},${sy(r.val).toFixed(1)}`).join(" ")}" fill="none" stroke="${c}" stroke-width="${w}" ${dash?`stroke-dasharray="${dash}"`:""}/>`;
    else if(v.length===1) svg+=`<circle cx="${v[0].x.toFixed(1)}" cy="${sy(v[0].val).toFixed(1)}" r="4.3" fill="${c}" stroke="#fff" stroke-width="1.2"/>`;
  };
  if(opts.showH1) addL("h1","#0d9488","5,3",1.9);
  if(opts.showH2) addL("h2","#ea580c","3,3",1.9);
  // Extra hypotheses beyond H1/H2 (e.g. H3)
  const extraHyps = [...new Set(drawPts.flatMap(d => Object.keys(d.p.hypotheses || {})))].filter(k => k !== "h1" && k !== "h2" && k !== "stacked");
  extraHyps.slice(0, 4).forEach((hk, hi) => {
    const col = COLORS[(hi + 3) % COLORS.length];
    const v = drawPts.filter(d => d.p.hypotheses?.[hk]?.modeled != null).map(d => ({ x: sx(d.p, d.i), val: d.p.hypotheses[hk].modeled }));
    if (v.length >= 2) svg += `<path d="${v.map((r,j)=>`${j===0?"M":"L"}${r.x.toFixed(1)},${sy(r.val).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="1.6" stroke-dasharray="2,3"/>`;
  });
  if(opts.showStacked) addL("stacked", series?.is_diagnostic ? "#7c3aed" : "#2563eb", series?.is_diagnostic ? "6,3" : "", 2.4);
  if(opts.showObs) addL("obs","#0f172a","",1.4);

  const selIdx = (typeof opts.selectedPtIdx === "number" && opts.selectedPtIdx >= 0) ? opts.selectedPtIdx : -1;
  drawPts.forEach(({p,i})=>{
    const oob = !!p.out_of_band;
    const isMiss = !!p.is_missing || p.obs == null;
    const provRec = run ? lookupObsProvenance(run, series, p) : null;
    const xx = sx(p, i);
    const lines=[{text:`Period ${p.period}` + (p.date_start && p.date_end && p.date_start !== p.date_end ? ` (${p.date_start} → ${p.date_end})` : ""),bold:true}];
    if(p.origin || p.horizon) lines.push({label:"Forecast ID: ",text:`${p.origin ? 'origin=' + p.origin : ''}${p.origin && p.horizon ? ' · ' : ''}${p.horizon ? 'horizon=' + p.horizon : ''}`});
    if(isMiss){
      lines.push({label:"Observed: ",color:"#fbbf24",bold:true,text:"MISSING (gap — not reported zero)" + (p.missing_reason ? ` [${p.missing_reason}]` : "")});
    } else {
      const zeroTag = Number(p.obs) === 0 ? " (reported zero)" : "";
      lines.push({label:"Observed: ",color:oob?"#fca5a5":"",text:fmtSig(p.obs)+zeroTag+(oob?" (OUTSIDE 95% CI)":""),bold:true});
    }
    if(p.stacked!=null) lines.push({label:series?.is_diagnostic?"Diagnostic pred: ":"Stacked: ",color:"#93c5fd",bold:true,text:fmtSig(p.stacked)+(p.ci_low!=null&&p.ci_high!=null?` [${fmtSig(p.ci_low)}, ${fmtSig(p.ci_high)}]`:``)});
    if(p.ci50_low!=null&&p.ci50_high!=null) lines.push({label:"50% CI: ",color:"#bfdbfe",text:`[${fmtSig(p.ci50_low)}, ${fmtSig(p.ci50_high)}]`});
    if(p.h1!=null) lines.push({label:"H1: ",color:"#5eead4",text:fmtSig(p.h1)+(p.h1_ci_low!=null&&p.h1_ci_high!=null?` [${fmtSig(p.h1_ci_low)}, ${fmtSig(p.h1_ci_high)}]`:``)});
    if(p.h2!=null) lines.push({label:"H2: ",color:"#fdba74",text:fmtSig(p.h2)+(p.h2_ci_low!=null&&p.h2_ci_high!=null?` [${fmtSig(p.h2_ci_low)}, ${fmtSig(p.h2_ci_high)}]`:``)});
    extraHyps.slice(0, 4).forEach(hk => {
      const hv = p.hypotheses?.[hk];
      if (hv && hv.modeled != null) lines.push({label:`${hk.toUpperCase()}: `,text:fmtSig(hv.modeled)+(hv.ci_low!=null&&hv.ci_high!=null?` [${fmtSig(hv.ci_low)}, ${fmtSig(hv.ci_high)}]`:``)});
    });
    if(p.z_resid!=null) lines.push({label:"Std residual Z: ",text:fmt(p.z_resid,2)});
    if(p.pit!=null) lines.push({label:"PIT: ",text:fmt(p.pit,3)});
    if(p.obs_conflicts?.length) lines.push({label:"Conflict: ",color:"#fca5a5",bold:true,text:`${p.obs_conflicts.length} companion observed mismatch(es)`});
    if(provRec){
      lines.push({label:"Provenance: ",color:provRec.stale?"#fca5a5":"#86efac",text:(provRec.stale?"STALE DIGEST":provRec.provenance_status)+(provRec.is_reconstructed?" · Reconstructed":"")+" (click to inspect)"});
    } else if(!isMiss){
      lines.push({label:"Provenance: ",color:"#cbd5e1",text:"Click point for provenance details"});
    }
    const tid=addTip(lines);

    if(opts.showObs && !isMiss){
      const yy = sy(p.obs);
      if (ax.useCal && p.t_start != null && p.t_end != null && (p.t_end - p.t_start) > 0.04) {
        const x0 = ax.sxVal(p.t_start), x1 = ax.sxVal(p.t_end);
        svg += `<line x1="${x0.toFixed(1)}" y1="${yy.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${yy.toFixed(1)}" stroke="${oob?'#dc2626':'#334155'}" stroke-width="2.2" stroke-opacity="0.45"/>`;
        svg += `<line x1="${x0.toFixed(1)}" y1="${(yy-3).toFixed(1)}" x2="${x0.toFixed(1)}" y2="${(yy+3).toFixed(1)}" stroke="${oob?'#dc2626':'#334155'}" stroke-width="1.3" stroke-opacity="0.55"/>`;
        svg += `<line x1="${x1.toFixed(1)}" y1="${(yy-3).toFixed(1)}" x2="${x1.toFixed(1)}" y2="${(yy+3).toFixed(1)}" stroke="${oob?'#dc2626':'#334155'}" stroke-width="1.3" stroke-opacity="0.55"/>`;
      }
      if (i === selIdx) {
        svg += `<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="8.5" fill="none" stroke="#7c3aed" stroke-width="2.2"/>`;
      } else if (provRec?.stale) {
        svg += `<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="6.8" fill="none" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="2,2"/>`;
      }
      svg+=`<circle cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="${oob?(drawPts.length>40?3.6:5.2):(drawPts.length>40?2.8:4.1)}" fill="${oob?'#dc2626':'#0f172a'}" stroke="#fff" stroke-width="1.2" data-tip-idx="${tid}" data-pt-idx="${i}" style="cursor:pointer"/>`;
    } else if(isMiss){
      // Explicit missing-gap marker on the baseline (distinct from reported zero!)
      const my = pad.t + ih - 5;
      svg += `<polygon points="${xx.toFixed(1)},${(my-4).toFixed(1)} ${(xx+4).toFixed(1)},${my.toFixed(1)} ${xx.toFixed(1)},${(my+4).toFixed(1)} ${(xx-4).toFixed(1)},${my.toFixed(1)}" fill="#fef3c7" stroke="#d97706" stroke-width="1.3" data-tip-idx="${tid}" style="cursor:pointer"/>`;
      if (p.stacked != null && opts.showStacked) {
        svg+=`<circle cx="${xx.toFixed(1)}" cy="${sy(p.stacked).toFixed(1)}" r="3.1" fill="${series?.is_diagnostic?'#7c3aed':'#2563eb'}" stroke="#fff" stroke-width="1" data-tip-idx="${tid}" style="cursor:pointer"/>`;
      }
    } else if(p.stacked!=null){
      svg+=`<circle cx="${xx.toFixed(1)}" cy="${sy(p.stacked).toFixed(1)}" r="${drawPts.length>40?2.8:4.1}" fill="${series?.is_diagnostic?'#7c3aed':'#2563eb'}" stroke="#fff" stroke-width="1.2" data-tip-idx="${tid}" data-pt-idx="${i}" style="cursor:pointer"/>`;
    }
  });
  if(drawPts.length<pts.length){
    svg+=`<text x="${W-pad.r}" y="${pad.t-5}" text-anchor="end" font-size="9.5" fill="#64748b">Rendered ${drawPts.length} of ${pts.length} pts (full-res stats)</text>`;
  }
  return svg+`</svg>`;
}

function makePredVsObsSVG(series, opts){
  const pts=(series?.points||[]).filter(p=>p.obs!=null&&!p.is_missing&&p.stacked!=null);
  if(!pts.length) return `<div style="padding:24px;color:#64748b">No paired observed/modeled points in this stream.</div>`;
  const W=680,H=340,pad={l:64,r:28,t:20,b:46},iw=W-pad.l-pad.r,ih=H-pad.t-pad.b;
  const drawPts = sampleIndexedPts(pts, 800);
  const allV=[];
  for(let k=0;k<pts.length;k++){ const p=pts[k]; allV.push(p.obs,p.stacked); if(p.ci_low!=null) allV.push(p.ci_low); if(p.ci_high!=null) allV.push(p.ci_high); }
  let mapV, ticks, vmin, vmax;
  if(opts.logY){
    const pos=allV.filter(v=>v>0);
    const lo=Math.max(1e-12,(pos.length?arrMin(pos):1e-6)*0.6);
    const hi=Math.max((pos.length?arrMax(pos):1)*1.3,lo*10);
    vmin=Math.log10(lo); vmax=Math.log10(hi);
    mapV=v=>(Math.log10(Math.max(v,lo))-vmin)/Math.max(vmax-vmin,1e-9);
    ticks=[0,0.25,0.5,0.75,1].map(f=>({f,val:Math.pow(10,vmin+f*(vmax-vmin))}));
  } else {
    const lo0=arrMin(allV,0), hi0=arrMax(allV);
    const sp=(hi0-lo0)||Math.max(Math.abs(hi0),1e-6);
    vmin=lo0<0?lo0-0.06*sp:0; vmax=hi0+0.08*sp;
    mapV=v=>(v-vmin)/Math.max(vmax-vmin,1e-12);
    ticks=[0,0.25,0.5,0.75,1].map(f=>({f,val:vmin+f*(vmax-vmin)}));
  }
  const sx=v=>pad.l+mapV(v)*iw, sy=v=>pad.t+ih-mapV(v)*ih;
  let svg=`<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:720px;max-height:${H}px;display:block">`;
  ticks.forEach(t=>{
    const xx=pad.l+t.f*iw, yy=pad.t+ih-t.f*ih;
    svg+=`<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/>`;
    svg+=`<line x1="${xx}" y1="${pad.t}" x2="${xx}" y2="${pad.t+ih}" stroke="#f1f5f9"/>`;
    svg+=`<text x="${pad.l-7}" y="${yy+4}" text-anchor="end" font-size="10" fill="#64748b">${fmtSig(t.val)}</text>`;
    svg+=`<text x="${xx}" y="${pad.t+ih+15}" text-anchor="middle" font-size="10" fill="#64748b">${fmtSig(t.val)}</text>`;
  });
  svg+=`<line x1="${pad.l}" y1="${pad.t+ih}" x2="${W-pad.r}" y2="${pad.t}" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.4"/>`;
  svg+=`<text x="${pad.l+iw/2}" y="${H-6}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">Observed${opts.logY?' (log10)':''}</text>`;
  svg+=`<text x="16" y="${pad.t+ih/2}" text-anchor="middle" transform="rotate(-90 16 ${pad.t+ih/2})" font-size="11" font-weight="600" fill="#334155">Predicted Median &amp; 95% CI</text>`;
  drawPts.forEach(({p})=>{
    const x=sx(p.obs), y=sy(p.stacked), oob=!!p.out_of_band;
    if(p.ci_low!=null&&p.ci_high!=null){
      svg+=`<line x1="${x.toFixed(1)}" y1="${sy(p.ci_low).toFixed(1)}" x2="${x.toFixed(1)}" y2="${sy(p.ci_high).toFixed(1)}" stroke="${oob?'rgba(220,38,38,0.45)':'rgba(37,99,235,0.35)'}" stroke-width="1.6"/>`;
    }
    const tid=addTip([{text:`Period ${p.period}`,bold:true},`Observed: ${fmtSig(p.obs)}`,`Predicted: ${fmtSig(p.stacked)}`+(p.ci_low!=null?` [${fmtSig(p.ci_low)}, ${fmtSig(p.ci_high)}]`:""),oob?{label:"Status: ",color:"#fca5a5",text:"Outside 95% CI",bold:true}:"Inside 95% CI"]);
    svg+=`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${oob?4.8:3.8}" fill="${oob?'#dc2626':'#2563eb'}" stroke="#fff" stroke-width="1.1" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  });
  if(drawPts.length<pts.length){
    svg+=`<text x="${W-pad.r}" y="${pad.t-4}" text-anchor="end" font-size="9.5" fill="#64748b">Rendered ${drawPts.length} of ${pts.length} pts</text>`;
  }
  return svg+`</svg>`;
}

function makeCoverageCalibrationSVG(rows){
  const valid = (rows||[]).filter(r => r.n_cov_eval > 0 && r.ci_cov != null);
  if (!valid.length) return `<div style="padding:20px;color:#64748b;font-size:12.5px">No streams with 95% predictive intervals in this filter.</div>`;
  // Sort flagged streams FIRST so out-of-range coverage is never hidden behind the 24-stream cap
  const sorted = valid.slice().sort((a,b) => (b.cov_flagged?1:0)-(a.cov_flagged?1:0) || (a.ci_cov-b.ci_cov));
  const list = sorted.slice(0, 24);
  const hiddenCnt = Math.max(0, sorted.length - list.length);
  const anyApprox = list.some(r => r.exp_cov_exact === false);
  const rowH = 22, W = 560, pad = {l:195, r:48, t:22, b:38}, H = Math.max(170, pad.t + pad.b + list.length * rowH);
  const iw = W - pad.l - pad.r;
  const sx = p => pad.l + Math.max(0, Math.min(1, p)) * iw;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
  [0, 0.25, 0.5, 0.75, 0.95, 1.0].forEach(p => {
    const xx = sx(p);
    svg += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H-pad.b}" stroke="${p===0.95?'#dc2626':'#e2e8f0'}" ${p===0.95?'stroke-dasharray="4,3" stroke-width="1.5"':''}/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${H-pad.b+14}" text-anchor="middle" font-size="9.5" fill="${p===0.95?'#dc2626':'#64748b'}" font-weight="${p===0.95?'700':'400'}">${Math.round(p*100)}%</text>`;
  });
  svg += `<text x="${sx(0.95).toFixed(1)}" y="${pad.t-6}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#dc2626">Nominal 95%</text>`;
  list.forEach((r, idx) => {
    const cy = pad.t + (idx + 0.5) * rowH;
    const lbl = `${r.metric} [${r.stratum}]`;
    svg += `<text x="${pad.l-8}" y="${cy+3.5}" text-anchor="end" font-size="10" fill="#334155">${esc(lbl.length>29?lbl.slice(0,28)+"…":lbl)}</text>`;
    if (r.exp_cov_low != null && r.exp_cov_high != null) {
      const x0 = sx(r.exp_cov_low), x1 = sx(r.exp_cov_high);
      svg += `<rect x="${x0.toFixed(1)}" y="${(cy-5).toFixed(1)}" width="${Math.max(2, x1-x0).toFixed(1)}" height="10" rx="3" fill="rgba(37,99,235,0.22)" stroke="rgba(37,99,235,0.45)" stroke-width="0.8"/>`;
    }
    const cx = sx(r.ci_cov);
    const flagged = !!r.cov_flagged;
    const bandKind = r.exp_cov_exact === false ? "Normal approx" : "Exact Binomial";
    const tid = addTip([
      {text:`${r.metric} [${r.stratum}] (${r.split})`, bold:true},
      `Observed 95% CI coverage: ${fmtPct(r.ci_cov)} (${r.n_in_band}/${r.n_cov_eval})`,
      r.exp_cov_low!=null ? `${bandKind}(n=${r.n_cov_eval}, 0.95): ${fmtPct(r.exp_cov_low)} – ${fmtPct(r.exp_cov_high)}` : "",
      flagged ? {label:"Flag: ", color:"#fca5a5", text:"Outside independent Binomial 95% range", bold:true} : "Within Binomial sampling expectation"
    ].filter(Boolean));
    svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="${flagged?'#dc2626':'#0f172a'}" stroke="#fff" stroke-width="1" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    svg += `<text x="${W-pad.r+6}" y="${cy+3.5}" font-size="9.5" fill="#64748b">n=${r.n_cov_eval}</text>`;
  });
  const cap = `Empirical 95% CI Coverage (blue = ${anyApprox?"Binomial/normal-approx":"exact Binomial(n, 0.95)"} iid bar${hiddenCnt?` · +${hiddenCnt} more`:""})`;
  svg += `<text x="${pad.l+iw/2}" y="${H-4}" text-anchor="middle" font-size="9.5" fill="#475569">${esc(cap)}</text></svg>`;
  return svg;
}

function makePitOrZHistSVG(run, rows){
  const pits = [], zs = [];
  (rows||[]).forEach(r => {
    const ser = run.fit_series?.[r.id];
    (ser?.points||[]).forEach(p => {
      if (p.pit != null && Number.isFinite(p.pit)) pits.push(Number(p.pit));
      if (p.z_resid != null && Number.isFinite(p.z_resid)) zs.push(Number(p.z_resid));
    });
  });
  const W = 500, H = 250, pad = {l:46, r:18, t:26, b:40}, iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  if (pits.length >= 6) {
    const nBins = 10, counts = new Array(nBins).fill(0);
    pits.forEach(u => { const b = Math.min(nBins - 1, Math.max(0, Math.floor(u * nBins))); counts[b]++; });
    const dens = counts.map(c => (c / pits.length) * nBins);
    const sorted = pits.slice().sort((a,b)=>a-b);
    let ks = 0; sorted.forEach((u,i)=>{ ks = Math.max(ks, Math.abs((i+1)/sorted.length - u), Math.abs(u - i/sorted.length)); });
    const ymax = arrMax(dens, 1.5) * 1.15;
    const bw = iw / nBins, sy = d => pad.t + ih - (d / ymax) * ih;
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
    svg += `<text x="${pad.l}" y="15" font-size="11.5" font-weight="700" fill="#0f172a">Pooled PIT Distribution (n=${pits.length}, KS=${ks.toFixed(3)})</text>`;
    const yUnif = sy(1.0);
    svg += `<line x1="${pad.l}" y1="${yUnif.toFixed(1)}" x2="${W-pad.r}" y2="${yUnif.toFixed(1)}" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.5"/>`;
    counts.forEach((c, b) => {
      const x = pad.l + b * bw + 2, y = sy(dens[b]), h = Math.max(1, pad.t + ih - y);
      const tid = addTip([`PIT bin [${(b/nBins).toFixed(1)}, ${((b+1)/nBins).toFixed(1)}]`, `Count: ${c} / ${pits.length} (density ${dens[b].toFixed(2)})`]);
      svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, bw-4).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="rgba(37,99,235,0.65)" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    });
    [0,0.2,0.4,0.6,0.8,1.0].forEach(u=>{ svg+=`<text x="${(pad.l+u*iw).toFixed(1)}" y="${H-22}" text-anchor="middle" font-size="9.5" fill="#64748b">${u.toFixed(1)}</text>`; });
    svg += `<text x="${pad.l+iw/2}" y="${H-6}" text-anchor="middle" font-size="10" fill="#475569">PIT quantile u (ideal = red uniform line at 1.0)</text></svg>`;
    return svg;
  }
  if (zs.length < 3) return `<div style="padding:20px;color:#64748b;font-size:12.5px">Insufficient points with 95% intervals to compute residual calibration histogram.</div>`;
  const zMin = -4, zMax = 4, nBins = 16, step = (zMax - zMin) / nBins, counts = new Array(nBins).fill(0);
  let in196 = 0;
  zs.forEach(z => {
    if (Math.abs(z) <= 1.96) in196++;
    const zc = Math.max(zMin, Math.min(zMax - 1e-6, z));
    counts[Math.floor((zc - zMin) / step)]++;
  });
  const dens = counts.map(c => c / (zs.length * step));
  const ymax = arrMax(dens, 0.45) * 1.15;
  const sx = z => pad.l + ((z - zMin) / (zMax - zMin)) * iw;
  const sy = d => pad.t + ih - (d / ymax) * ih;
  const bw = iw / nBins;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
  svg += `<text x="${pad.l}" y="15" font-size="11.5" font-weight="700" fill="#0f172a">Standardized Residual Z-Scores (n=${zs.length} · ${(100*in196/zs.length).toFixed(1)}% within ±1.96)</text>`;
  counts.forEach((c, b) => {
    const zMid = zMin + (b + 0.5) * step;
    const oob = Math.abs(zMid) > 1.96;
    const x = pad.l + b * bw + 1.5, y = sy(dens[b]), h = Math.max(0.5, pad.t + ih - y);
    const tid = addTip([`Z bin [${(zMin+b*step).toFixed(1)}, ${(zMin+(b+1)*step).toFixed(1)}]`, `Count: ${c} / ${zs.length}`]);
    svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(3, bw-3).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${oob?'rgba(220,38,38,0.68)':'rgba(37,99,235,0.62)'}" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  });
  // Standard Normal N(0,1) reference curve
  const normPts = [];
  for (let i = 0; i <= 48; i++) {
    const z = zMin + (i / 48) * (zMax - zMin);
    const pdf = Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
    normPts.push(`${i===0?"M":"L"}${sx(z).toFixed(1)},${sy(pdf).toFixed(1)}`);
  }
  svg += `<path d="${normPts.join(" ")}" fill="none" stroke="#dc2626" stroke-dasharray="4,3" stroke-width="1.6"/>`;
  [-4,-2,0,2,4].forEach(z => { svg += `<text x="${sx(z).toFixed(1)}" y="${H-22}" text-anchor="middle" font-size="9.5" fill="#64748b">${z}</text>`; });
  svg += `<text x="${pad.l+iw/2}" y="${H-6}" text-anchor="middle" font-size="10" fill="#475569">One-sided Z = (obs − median) / (half-CI95 / 1.96) · red curve = N(0,1)</text></svg>`;
  return svg;
}

function makeEmpiricalCsvSVG(plotData, xCol, yCol, grpCol){
  if (!plotData || !plotData.values) return "";
  const xv = plotData.values[xCol] || [], yv = plotData.values[yCol] || [], gv = grpCol ? (plotData.values[grpCol] || []) : null;
  const n = Math.min(xv.length, yv.length);
  if (!n) return `<div style="padding:14px;color:#64748b">No data rows to plot.</div>`;
  const groups = new Map();
  let xIsNum = true;
  for (let i = 0; i < n; i++) {
    if (yv[i] == null || !Number.isFinite(Number(yv[i]))) continue;
    const g = gv ? String(gv[i] ?? "all") : "all";
    if (!groups.has(g)) groups.set(g, []);
    const xn = Number(xv[i]);
    if (xv[i] === "" || xv[i] == null || !Number.isFinite(xn)) xIsNum = false;
    groups.get(g).push({ xRaw: String(xv[i] ?? i), xNum: Number.isFinite(xn) ? xn : i, y: Number(yv[i]), i });
  }
  const gEntries = Array.from(groups.entries()).slice(0, 8);
  if (!gEntries.length) return `<div style="padding:14px;color:#64748b">Selected Y column has no finite numeric values.</div>`;
  const W = 860, H = 250, pad = {l:58, r:20, t:16, b:40}, iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const allPts = gEntries.flatMap(([,pts]) => pts);
  const allY = allPts.map(p => p.y);
  let ymin = arrMin(allY, 0), ymax = arrMax(allY);
  const ysp = (ymax - ymin) || 1;
  ymin = ymin < 0 ? ymin - 0.06 * ysp : 0; ymax += 0.08 * ysp;
  const sy = v => pad.t + ih - ((v - ymin) / Math.max(ymax - ymin, 1e-9)) * ih;
  let sx, xTicks = [];
  if (xIsNum) {
    const xs = allPts.map(p => p.xNum);
    let xmin = arrMin(xs), xmax = arrMax(xs);
    if (xmin === xmax) { xmin -= 1; xmax += 1; }
    sx = p => pad.l + ((p.xNum - xmin) / (xmax - xmin)) * iw;
    for (let k = 0; k <= 4; k++) { const v = xmin + (k / 4) * (xmax - xmin); xTicks.push({x: pad.l + (k/4)*iw, lbl: fmtSig(v)}); }
  } else {
    const cats = [...new Set(allPts.map(p => p.xRaw))];
    const cIdx = new Map(cats.map((c,i)=>[c,i]));
    sx = p => pad.l + (cats.length <= 1 ? iw/2 : (cIdx.get(p.xRaw) / (cats.length - 1)) * iw);
    const step = Math.max(1, Math.ceil(cats.length / 8));
    cats.forEach((c,i)=>{ if(i%step===0||i===cats.length-1) xTicks.push({x: pad.l + (cats.length<=1?iw/2:(i/(cats.length-1))*iw), lbl: c.slice(0,14)}); });
  }
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${H}px;display:block">`;
  for (let i = 0; i <= 4; i++) {
    const v = ymin + (i/4)*(ymax-ymin), yy = sy(v);
    svg += `<line x1="${pad.l}" y1="${yy}" x2="${W-pad.r}" y2="${yy}" stroke="#e2e8f0"/><text x="${pad.l-6}" y="${yy+4}" text-anchor="end" font-size="10" fill="#64748b">${fmtSig(v)}</text>`;
  }
  xTicks.forEach(t => { svg += `<text x="${t.x.toFixed(1)}" y="${H-16}" text-anchor="middle" font-size="9.5" fill="#64748b">${esc(t.lbl)}</text>`; });
  svg += `<text x="${pad.l+iw/2}" y="${H-3}" text-anchor="middle" font-size="10" fill="#475569">${esc(xCol)} vs ${esc(yCol)}${grpCol?" (by "+esc(grpCol)+")":""}</text>`;
  gEntries.forEach(([gName, pts], gi) => {
    const col = COLORS[gi % COLORS.length];
    const ord = xIsNum ? pts.slice().sort((a,b)=>a.xNum-b.xNum) : pts;
    if (ord.length >= 2) svg += `<path d="${ord.map((p,k)=>`${k===0?"M":"L"}${sx(p).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ")}" fill="none" stroke="${col}" stroke-width="1.8" stroke-opacity="0.85"/>`;
    ord.forEach(p => {
      const tid = addTip([grpCol ? {text:`${grpCol}: ${gName}`, bold:true} : null, `${xCol}: ${p.xRaw}`, `${yCol}: ${fmtSig(p.y)}`].filter(Boolean));
      svg += `<circle cx="${sx(p).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${ord.length>45?2.2:3.4}" fill="${col}" stroke="#fff" stroke-width="0.8" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    });
  });
  const leg = gEntries.length > 1 ? `<div class="legend" style="margin:4px 0 6px">${gEntries.map(([g],i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(g)}</span>`).join("")}${groups.size>8?`<span class="mini-sub">(+${groups.size-8} more groups)</span>`:""}</div>` : "";
  return leg + svg + `</svg>`;
}

function renderWeightBar(obj, title){
  const e=Object.entries(obj||{}).filter(([,v])=>v!=null); if(!e.length) return "";
  const pal={H1:"#0d9488",H2:"#ea580c",H3:"#7c3aed"};
  return `<div style="margin-bottom:10px"><div style="font-size:12px;font-weight:600;color:#334155">${esc(title)}</div><div class="bar-stack">`+
    e.map(([k,v],i)=>{ const p=Math.max(0,Number(v)*100); return p<0.2?"":`<div class="bar-seg" style="width:${p.toFixed(1)}%;background:${pal[k]||COLORS[i%COLORS.length]}">${esc(k)} ${p.toFixed(1)}%</div>`; }).join("")+`</div></div>`;
}

function renderWapeAuditBanner(run){
  const wa = run?.wape_scoring_audit?.train;
  if (!wa || !wa.n_scored_rows) return "";
  const grpEntries = Object.entries(wa.groups || {});
  const excl = wa.excluded_streams || [];
  const warns = wa.comparability_warnings || [];
  const multi = grpEntries.length > 1;
  const hasNote = multi || excl.length > 0 || warns.length > 0;
  if (!hasNote) return "";
  const pills = grpEntries.map(([gk, gv]) => {
    const wStr = gv.zero_denominator ? "zero-denom (n/a)" : fmt(gv.wape, 3);
    return `<span class="metric-chip"><b>${esc(gk)}</b>: WAPE=${wStr} (n=${gv.n_rows}${gv.units ? ", " + esc(gv.units) : ""})</span>`;
  }).join("");
  const exclHtml = excl.length
    ? `<div style="margin-top:4px;font-size:11.5px;color:#475569"><b>Excluded from pooled WAPE (${excl.length}):</b> ${excl.slice(0, 6).map(e => `<code>${esc(`${e.split||""}|${e.metric||""}|${e.stratum||""}`)}</code> <span class="pill pill-gray">${esc(e.reason)}</span>`).join(" ")}${excl.length > 6 ? ` +${excl.length - 6} more` : ""}</div>`
    : "";
  const warnHtml = warns.length
    ? `<div style="margin-top:4px;font-size:11.5px;color:#92400e"><b>Comparability audit:</b> ${warns.map(w => `<span class="pill pill-warn">${esc(w)}</span>`).join(" ")}</div>`
    : "";
  return `<div class="note-box" style="margin:0 0 10px">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <span><b>Unit-Safe WAPE Scoring Contract (Train):</b> Overall <b>${fmt(wa.overall_wape, 3)}</b> · Gate <b>${fmt(wa.gate_wape, 3)}</b> <span class="pill pill-blue">${esc(wa.aggregation_rule || "observation_weighted_within_group")}</span></span>
      <span class="mini-sub">Population: ${wa.n_scored_rows} scored row(s)${wa.n_excluded_rows ? ` · ${wa.n_excluded_rows} derived/excluded` : ""}</span>
    </div>
    <div class="metric-chips" style="margin:6px 0 2px">${pills}</div>
    ${exclHtml}${warnHtml}
  </div>`;
}

function renderProvenanceInspectorHtml(run, series, pt){
  if (!series || !pt) return "";
  const prov = run?.observation_provenance || {};
  const rec = lookupObsProvenance(run, series, pt);
  const hdrBase = `<b>Observation Provenance Inspector:</b> <code>${esc(series.split)} · ${esc(series.metric)} [${esc(series.stratum)}]</code> · Period <b>${esc(pt.period)}</b>`
    + (pt.date_start && pt.date_end && pt.date_start !== pt.date_end ? ` (${esc(pt.date_start)} → ${esc(pt.date_end)})` : "")
    + (pt.is_missing || pt.obs == null ? ` · <span class="pill pill-warn">MISSING GAP</span>` : ` · obs = <b>${fmtSig(pt.obs)}</b>`);
  if (!rec) {
    const gapMsg = prov.present
      ? "No machine-readable source locator is linked to this observation in <code>output/observation_provenance.json</code>."
      : "Legacy run without <code>output/observation_provenance.json</code> — point-to-source provenance locators were not recorded.";
    return `<div class="prov-box gap">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
        <span>${hdrBase} <span class="pill pill-warn">PROVENANCE GAP</span></span>
        <a href="#" id="fit-prov-close" style="color:#92400e;font-weight:600">Close</a>
      </div>
      <div style="margin-top:5px;color:#92400e">${gapMsg}</div>
    </div>`;
  }
  const stCls = rec.stale ? "stale" : (rec.provenance_status === "verified" ? "" : "gap");
  const stPill = rec.stale
    ? `<span class="pill pill-bad">STALE DIGEST — SOURCE CHANGED</span>`
    : (rec.provenance_status === "verified"
      ? `<span class="pill pill-ok">VERIFIED PROVENANCE</span>`
      : `<span class="pill pill-warn">${esc(rec.provenance_status || "INCOMPLETE")}</span>`);
  const reconPill = rec.is_reconstructed
    ? ` <span class="pill pill-purple">${esc(rec.reconstructed_label || "Reconstructed from digitized source")}</span>`
    : "";
  const tf = rec.transformation || {};
  const tfText = tf.expression || tf.note || "";
  const tfHtml = (tf.op && tf.op !== "direct") || tfText
    ? `<div style="margin-top:5px"><b>Transformation:</b> <span class="pill pill-blue">${esc(tf.op || "derived")}</span> ${esc(tfText)}</div>`
    : "";
  const metaParts = [];
  if (rec.units) metaParts.push(`Units: <b>${esc(rec.units)}</b>`);
  if (rec.denominator) metaParts.push(`Denominator: <b>${esc(rec.denominator)}</b>`);
  if (rec.role) metaParts.push(`Role: <b>${esc(rec.role)}</b>`);
  if (rec.digitization_uncertainty != null) metaParts.push(`Digitization uncertainty: <b>${esc(typeof rec.digitization_uncertainty === "object" ? JSON.stringify(rec.digitization_uncertainty) : String(rec.digitization_uncertainty))}</b>`);
  const refs = rec.source_refs || [];
  const refRows = refs.map(r => {
    const loc = r.locator || {};
    const locParts = [];
    if (loc.table_id) locParts.push(`table=${loc.table_id}`);
    if (loc.row_index != null) locParts.push(`row=${loc.row_index}`);
    if (loc.col_name || loc.column) locParts.push(`col=${loc.col_name || loc.column}`);
    if (loc.figure_id) locParts.push(`fig=${loc.figure_id}`);
    if (loc.panel) locParts.push(`panel=${loc.panel}`);
    if (loc.page != null) locParts.push(`p.${loc.page}`);
    if (Array.isArray(loc.bin_edges)) locParts.push(`bins=[${loc.bin_edges.slice(0, 6).join(", ")}${loc.bin_edges.length > 6 ? ", …" : ""}]`);
    Object.entries(loc).forEach(([k, v]) => {
      if (!["table_id", "row_index", "col_name", "column", "figure_id", "panel", "page", "bin_edges"].includes(k) && v != null && v !== "") {
        locParts.push(`${k}=${typeof v === "object" ? JSON.stringify(v) : v}`);
      }
    });
    const dPill = r.digest_status === "valid"
      ? `<span class="pill pill-ok">valid</span>`
      : (r.digest_status === "stale_digest" || r.digest_status === "source_missing"
        ? `<span class="pill pill-bad">${esc(r.digest_status)}</span>`
        : `<span class="pill pill-warn">${esc(r.digest_status || "unverified")}</span>`);
    return `<tr>
      <td><b><code>${esc(r.filename || r.source_id || "—")}</code></b>${r.source_id ? ` <button class="obs-chip" data-jump-src="${esc(r.source_id)}">Inspect source</button>` : ""}${r.source_url ? `<div><a class="src-link" href="${esc(r.source_url)}" target="_blank" rel="noopener noreferrer">${esc(r.source_url)}</a></div>` : ""}</td>
      <td>${esc(locParts.join(" · ") || "—")}</td>
      <td class="num">${r.raw_value != null ? `<b>${esc(String(r.raw_value))}</b>` : "—"}</td>
      <td>${esc(r.extraction_method || "—")}${r.excerpt ? `<div class="mini-sub">${esc(r.excerpt)}</div>` : ""}</td>
      <td>${dPill}</td>
    </tr>`;
  }).join("");
  return `<div class="prov-box ${stCls}">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <span>${hdrBase} ${stPill}${reconPill}</span>
      <a href="#" id="fit-prov-close" style="color:#475569;font-weight:600">Close</a>
    </div>
    ${metaParts.length ? `<div style="margin-top:4px;color:#334155">${metaParts.join(" · ")}</div>` : ""}
    ${tfHtml}
    ${refs.length ? `<div style="overflow-x:auto;margin-top:7px"><table style="background:#fff">
      <thead><tr><th>Source File / URL</th><th>Locator (Table/Row/Col or Figure/Bin)</th><th class="num">Raw Value</th><th>Extraction &amp; Excerpt</th><th>Digest</th></tr></thead>
      <tbody>${refRows}</tbody>
    </table></div>` : `<div class="mini-sub" style="margin-top:5px">No upstream source references listed.</div>`}
  </div>`;
}

function renderDataView(run){
  const inv = run.data_inventory || { files: [], claim_map: [], stream_accounting: [], role_summary: {}, forensics_md: "" };
  const prov = run.observation_provenance || { present: false, sources: {}, summary: {} };
  const provSources = Object.values(prov.sources || {});
  const provByFile = {};
  provSources.forEach(s => { if (s.filename) provByFile[s.filename] = s; });
  const pSum = prov.summary || {};
  const files = inv.files || [];
  const acct = inv.stream_accounting || [];
  const roleSum = inv.role_summary || {};
  const exts = ["ALL", ...new Set(files.map(f => f.ext.toUpperCase()))];
  const roles = ["ALL", ...new Set(files.map(f => f.model_role || "UNMAPPED"))];
  const nCsv = files.filter(f => f.ext === "csv").length;
  const nPdf = files.filter(f => f.ext === "pdf").length;
  const nXml = files.filter(f => f.ext === "xml").length;
  const nLinked = files.filter(f => f.url).length;
  if (!dvUiByRun[run.job_id]) dvUiByRun[run.job_id] = { ext: "ALL", role: "ALL", q: "", previewFile: "", xCol: "", yCol: "", grpCol: "", focusSourceId: "" };
  const dvState = dvUiByRun[run.job_id];
  if (!exts.includes(dvState.ext)) dvState.ext = "ALL";
  if (!roles.includes(dvState.role)) dvState.role = "ALL";

  const rolePillCls = r => r==="LIKELIHOOD"?"pill-ok":(r==="FORCING"?"pill-blue":(r==="STAGE-1 ANCHOR"||r==="BENCHMARK"?"pill-warn":"pill-gray"));
  const digestPill = st => st === "valid"
    ? `<span class="pill pill-ok">DIGEST VALID</span>`
    : (st === "stale_digest" || st === "source_missing" || st === "invalid_digest"
      ? `<span class="pill pill-bad">${esc(st.toUpperCase().replace(/_/g, " "))}</span>`
      : `<span class="pill pill-gray">${esc(st || "unverified")}</span>`);

  const provSectionHtml = prov.present
    ? `<div class="card">
        <h2>Source-to-Observation Provenance Lineage <span class="pill ${pSum.n_stale_sources ? 'pill-bad' : 'pill-ok'}">${pSum.n_fit_obs_verified || 0}/${pSum.n_fit_obs_total || 0} fit obs verified</span>${pSum.n_stale_sources ? ` <span class="pill pill-bad">${pSum.n_stale_sources} stale source(s)</span>` : ""}${pSum.n_fit_obs_provenance_gap ? ` <span class="pill pill-warn">${pSum.n_fit_obs_provenance_gap} provenance gap(s)</span>` : ""}${pSum.redacted_while_sealed ? ` <span class="pill pill-gray">${pSum.redacted_while_sealed} withheld while sealed</span>` : ""}</h2>
        <p class="desc">Bidirectional audit from each source artifact (and extracted table cells / figure panels / digitized histograms) to every derived or excluded observation. Click any derived observation chip to jump straight to that point on the Calibration Fit Explorer.</p>
        ${provSources.map(s => {
          const isFocus = dvState.focusSourceId && dvState.focusSourceId === s.source_id;
          const derived = (Array.isArray(s.derived_observations) ? s.derived_observations : []).filter(d => d && typeof d === "object");
          const excluded = (Array.isArray(s.excluded_observations) ? s.excluded_observations : []).filter(d => d && typeof d === "object");
          const els = (Array.isArray(s.elements) ? s.elements : []).filter(e => e && typeof e === "object");
          return `<div class="prov-box ${s.digest_status === 'stale_digest' || s.digest_status === 'source_missing' || s.digest_status === 'invalid_digest' ? 'stale' : ''}" id="dv-src-${esc(s.source_id)}" style="${isFocus ? 'box-shadow:0 0 0 2px #7c3aed;' : ''}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
              <span><b>${esc(s.title || s.filename || s.source_id)}</b> ${s.filename ? `<code>${esc(s.filename)}</code>` : ""} ${digestPill(s.digest_status)} <span class="pill pill-gray">${esc(s.extraction_method || "unspecified")}</span>${s.is_reconstructed ? ` <span class="pill pill-purple">${esc(s.reconstructed_label || "Reconstructed from digitized source")}</span>` : ""}</span>
              ${s.source_url ? `<a class="src-link" href="${esc(s.source_url)}" target="_blank" rel="noopener noreferrer">${esc(s.source_url)}</a>` : ""}
            </div>
            ${s.histogram ? `<div style="margin-top:8px">${makeDigitizedHistSVG(s.histogram)}</div>` : ""}
            <div style="margin-top:6px"><b>Derived observations (${derived.length}):</b> ${derived.length ? derived.map(d => `<button class="obs-chip ${d.stale ? 'stale' : ''}" data-jump-obs="${esc(d.fit_key || d.obs_id)}" data-jump-split="${esc(d.split)}" data-jump-metric="${esc(d.metric)}" data-jump-stratum="${esc(d.stratum)}" data-jump-period="${esc(d.period)}" data-jump-obsid="${esc(d.obs_id || "")}">${esc(d.metric)}[${esc(d.stratum)}] @ ${esc(d.period)}${d.value != null ? ` = ${fmtSig(d.value)}` : ""}${d.op && d.op !== "direct" ? ` (${esc(d.op)})` : ""}${d.stale ? " · STALE" : ""}</button>`).join("") : `<span class="mini-sub">None linked</span>`}</div>
            ${excluded.length ? `<div style="margin-top:4px"><b>Excluded observations (${excluded.length}):</b> ${excluded.map(d => `<span class="obs-chip excl">${esc(d.metric)} @ ${esc(d.period)}${d.expression ? ` — ${esc(d.expression)}` : ""}</span>`).join("")}</div>` : ""}
            ${s.exclusion_reason ? `<div style="margin-top:4px;font-size:11.5px;color:#92400e"><b>Exclusion reason:</b> ${esc(s.exclusion_reason)}</div>` : ""}
            ${els.length ? `<details style="margin-top:6px"><summary style="cursor:pointer;font-weight:600;font-size:11.5px;color:#334155">Source elements / cells (${els.length})</summary>
              <div style="overflow-x:auto;margin-top:5px"><table style="background:#fff"><thead><tr><th>Element</th><th>Locator</th><th class="num">Raw Value</th><th>Derived Observations</th></tr></thead><tbody>
                ${els.map(el => `<tr>
                  <td><b>${esc(el.label || el.element_id || "—")}</b></td>
                  <td><code>${esc(el.locator ? JSON.stringify(el.locator) : "—")}</code></td>
                  <td class="num">${el.raw_value != null ? esc(String(el.raw_value)) : "—"}</td>
                  <td>${(Array.isArray(el.derived_observations) ? el.derived_observations : []).filter(d => d && typeof d === "object").map(d => `<button class="obs-chip ${d.stale ? 'stale' : ''}" data-jump-obs="${esc(d.fit_key || d.obs_id)}" data-jump-split="${esc(d.split)}" data-jump-metric="${esc(d.metric)}" data-jump-stratum="${esc(d.stratum)}" data-jump-period="${esc(d.period)}" data-jump-obsid="${esc(d.obs_id || "")}">${esc(d.metric)} @ ${esc(d.period)}${d.value != null ? ` = ${fmtSig(d.value)}` : ""}${d.op && d.op !== "direct" ? ` (${esc(d.op)})` : ""}</button>`).join("") || `<span class="mini-sub">Unused</span>`}</td>
                </tr>`).join("")}
              </tbody></table></div>
            </details>` : ""}
          </div>`;
        }).join("")}
      </div>`
    : `<div class="warn-banner"><b>Legacy Provenance Gap:</b> <code>output/observation_provenance.json</code> is absent for this run (${pSum.n_fit_obs_total || 0} plotted observations have no machine-readable source locator).</div>`;

  const pane = document.getElementById("subview-pane");
  pane.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Total Gathered Files</div><div class="val">${files.length}</div><div class="meta">${nLinked} with direct clickable source URLs</div></div>
      <div class="kpi"><div class="lbl">Extracted CSV Tables</div><div class="val">${nCsv}</div><div class="meta">${files.filter(f=>(f.preview_rows||[]).length).length} inspectable/plottable here</div></div>
      <div class="kpi"><div class="lbl">PDF &amp; Institutional Reports</div><div class="val">${nPdf}</div><div class="meta">Primary reports, bulletins &amp; economic docs</div></div>
      <div class="kpi"><div class="lbl">Observation Provenance</div><div class="val">${prov.present ? `${pSum.n_fit_obs_verified||0}/${pSum.n_fit_obs_total||0}` : "Legacy"}</div><div class="meta">${prov.present ? (pSum.n_stale_sources ? `${pSum.n_stale_sources} stale digest(s)` : `${pSum.n_sources||0} linked source(s)`) : "No provenance graph recorded"}</div></div>
    </div>
    ${provSectionHtml}
    ${acct.length ? `<div class="card">
      <h2>Data → Model Pipeline Accounting <span class="pill pill-blue">${acct.length} mapped evidence streams</span></h2>
      <p class="desc">Explains exactly how the ${files.length} scraped files map into likelihood cells, simulation forcing inputs, Stage-1 trial anchors, held-out external benchmarks, or unused/Stage-2b tables.</p>
      <div class="role-bar">${Object.entries(roleSum).map(([r,c])=>`<span class="pill ${rolePillCls(r)}">${esc(r)}: ${c}</span>`).join("")}</div>
      <details data-det-key="${esc(run.job_id)}:dv-acct" ${openDetailsState[run.job_id+":dv-acct"]!==false?'open':''}>
        <summary style="cursor:pointer;font-weight:600;font-size:12.5px;margin-bottom:8px">Show stream-by-stream accounting table</summary>
        <div class="scroll-tbl" data-scroll-key="dv-acct" style="max-height:290px"><table>
          <thead><tr><th>Role</th><th>Scraped Stream(s)</th><th>Treatment in Model</th></tr></thead>
          <tbody>${acct.map(a=>`<tr><td><span class="pill ${rolePillCls(a.role)}">${esc(a.role_raw||a.role)}</span></td><td><b><code>${esc(a.stream)}</code></b></td><td style="font-size:12px;color:#334155">${esc(a.treatment)}</td></tr>`).join("")}</tbody>
        </table></div>
      </details>
    </div>` : ""}
    <div class="card">
      <h2>Gathered &amp; Extracted Evidence Catalog (with Source Links &amp; Inline CSV Plotter)</h2>
      <p class="desc">Every file recorded in <code>data_collected/manifest.json</code> with its upstream source URL, model role, extracted schema/row count, and provenance.${inv.sealed_redacted ? " <b>Holdout seal active:</b> only explicitly pre-split <code>*_train.csv</code> files show row previews/plots while sealed; full CSV previews &amp; forensics unlock after Stage 2b." : " Click any CSV row to inspect extracted rows and plot its empirical time series."}</p>
      <div class="controls">
        <label>Role: <select id="dv-role">${roles.map(r => `<option value="${esc(r)}" ${r===dvState.role?'selected':''}>${esc(r)}</option>`).join("")}</select></label>
        <label>Type: <select id="dv-ext">${exts.map(e => `<option value="${esc(e)}" ${e===dvState.ext?'selected':''}>${esc(e)}</option>`).join("")}</select></label>
        <label>Search: <input class="search-inp" id="dv-q" value="${esc(dvState.q)}" placeholder="Filter by filename, source, role, column, or URL..." /></label>
        <span id="dv-count" style="color:#64748b;font-size:12px"></span>
      </div>
      <div id="dv-preview"></div>
      <div class="scroll-tbl" data-scroll-key="dv-files" style="max-height:520px" id="dv-table"></div>
    </div>
    ${(inv.claim_map||[]).length ? `<div class="card">
      <h2>Claim-to-Data Evidence Mapping (<code>decision_contract.yaml</code>)</h2>
      <div class="scroll-tbl" data-scroll-key="dv-claims"><table>
        <thead><tr><th>Claim ID</th><th>Type</th><th>Statement</th><th>Mapped Data Files</th><th>References</th></tr></thead>
        <tbody>${inv.claim_map.map(c => `<tr>
          <td><b>${esc(c.claim_id)}</b></td>
          <td><span class="pill pill-blue">${esc(c.claim_type)}</span></td>
          <td style="font-size:12px">${esc(c.statement)}</td>
          <td>${(c.data_files||[]).map(f => `<span class="col-chip">${esc(f)}</span>`).join("") || "—"}</td>
          <td style="font-size:11px;color:#475569">${(c.bib_refs||[]).map(esc).join(", ") || "—"}</td>
        </tr>`).join("")}</tbody>
      </table></div>
    </div>` : ""}
    ${inv.forensics_md ? `<div class="card">
      <h2>Stage 1 Data Forensics Report (<code>data_collected/data_forensics.md</code>)</h2>
      <details data-det-key="${esc(run.job_id)}:dv-for" ${openDetailsState[run.job_id+":dv-for"]?'open':''}><summary style="cursor:pointer;font-weight:600;font-size:13px;margin-bottom:8px">Toggle full forensics notes</summary>
      <pre class="forensics">${esc(inv.forensics_md)}</pre></details>
    </div>` : ""}
  `;
  pane.querySelectorAll("details[data-det-key]").forEach(el => {
    el.addEventListener("toggle", () => { openDetailsState[el.getAttribute("data-det-key")] = el.open; });
  });
  pane.querySelectorAll("[data-jump-obs]").forEach(btn => {
    btn.onclick = () => {
      const sp = btn.getAttribute("data-jump-split") || "";
      const met = btn.getAttribute("data-jump-metric") || "";
      const st = btn.getAttribute("data-jump-stratum") || "all";
      const per = btn.getAttribute("data-jump-period") || "";
      const oid = btn.getAttribute("data-jump-obsid") || "";
      const fitId = `${sp}|${met}|${st}`;
      const diagId = `diag|${sp}|${met}|${st}`;
      const candIds = [];
      if (run.fit_series?.[fitId]) candIds.push(fitId);
      if (run.diagnostic_timeseries?.series?.[diagId]) candIds.push(diagId);
      Object.keys(run.diagnostic_timeseries?.series || {}).forEach(k => {
        if (k.startsWith(diagId + "|") && !candIds.includes(k)) candIds.push(k);
      });
      const findIdx = sid => {
        const pts = getSeriesById(run, sid)?.points || [];
        if (oid) {
          const oi = pts.findIndex(p => p && String(p.obs_id || "") === String(oid));
          if (oi >= 0) return oi;
        }
        return pts.findIndex(p => p && String(p.period) === String(per));
      };
      let targetId = "", pIdx = -1;
      for (const cid of candIds) {
        const idx = findIdx(cid);
        if (idx >= 0) { targetId = cid; pIdx = idx; break; }
      }
      if (!targetId && candIds.length) { targetId = candIds[0]; pIdx = findIdx(targetId); }
      if (targetId) {
        fitUiByRun[run.job_id] = Object.assign(
          { role: "ALL", split: "ALL", metric: "ALL", mode: "ts", showObs: true, showStacked: true, showH1: true, showH2: true, sqrtY: false, logY: false },
          fitUiByRun[run.job_id] || {},
          { role: "ALL", split: "ALL", metric: "ALL", mode: "ts", selectedId: targetId, selectedPtIdx: pIdx }
        );
        currentSubView = "calib";
        syncUrlState();
        renderRun(run);
      }
    };
  });

  function drawTable(){
    const ql = dvState.q.trim().toLowerCase();
    const flt = files.filter(f => {
      if (dvState.ext !== "ALL" && f.ext.toUpperCase() !== dvState.ext) return false;
      if (dvState.role !== "ALL" && (f.model_role || "UNMAPPED") !== dvState.role) return false;
      if (!ql) return true;
      return (f.filename + " " + f.source + " " + (f.model_role||"") + " " + (f.model_treatment||"") + " " + f.description + " " + f.url + " " + (f.cols||[]).join(" ")).toLowerCase().includes(ql);
    });
    document.getElementById("dv-count").textContent = `Showing ${flt.length} of ${files.length} files`;
    const pv = files.find(f => f.filename === dvState.previewFile);
    const pvHost = document.getElementById("dv-preview");
    if (pv && ((pv.preview_rows||[]).length || pv.plot_data)) {
      const pd = pv.plot_data;
      let plotSection = "";
      if (pd && (pd.numeric_cols||[]).length) {
        const allCols = pd.columns || [];
        const numCols = pd.numeric_cols || [];
        const catCols = pd.categorical_cols || [];
        const defaultX = allCols.find(c => /year|period|date|month|week|time/i.test(c)) || allCols[0];
        const defaultY = numCols.find(c => !/year|month|day|id$/i.test(c)) || numCols[0];
        const defaultG = catCols.find(c => /region|stratum|unit|group|subnational|province|district|indicator/i.test(c)) || "";
        if (!allCols.includes(dvState.xCol)) dvState.xCol = defaultX;
        if (!numCols.includes(dvState.yCol)) dvState.yCol = defaultY;
        if (dvState.grpCol && !allCols.includes(dvState.grpCol)) dvState.grpCol = defaultG;
        if (dvState.grpCol === "" && defaultG && dvState._lastPlotFile !== pv.filename) dvState.grpCol = defaultG;
        dvState._lastPlotFile = pv.filename;
        plotSection = `<div style="background:#fff;border:1px solid var(--border);border-radius:8px;padding:10px 12px;margin:8px 0">
          <div class="controls" style="margin-bottom:8px">
            <label>X: <select id="dv-px">${allCols.map(c=>`<option value="${esc(c)}" ${c===dvState.xCol?'selected':''}>${esc(c)}</option>`).join("")}</select></label>
            <label>Y: <select id="dv-py">${numCols.map(c=>`<option value="${esc(c)}" ${c===dvState.yCol?'selected':''}>${esc(c)}</option>`).join("")}</select></label>
            <label>Group: <select id="dv-pg"><option value="">(none)</option>${allCols.map(c=>`<option value="${esc(c)}" ${c===dvState.grpCol?'selected':''}>${esc(c)}</option>`).join("")}</select></label>
            <button class="dl-btn" id="dv-dl-svg">Download SVG</button>
            <span class="mini-sub">Sampled ${pd.n_sampled} of ${pd.n_total} rows</span>
          </div>
          <div class="svg-wrap" id="dv-plot-svg">${makeEmpiricalCsvSVG(pd, dvState.xCol, dvState.yCol, dvState.grpCol)}</div>
        </div>`;
      }
      pvHost.innerHTML = `<div class="note-box" style="margin:0 0 12px">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
          <span><b>CSV Inspector: <code>${esc(pv.filename)}</code></b> (${pv.n_rows} rows) <span class="pill ${rolePillCls(pv.model_role)}">${esc(pv.model_role||"UNMAPPED")}</span></span>
          <a href="#" id="dv-close-pv" style="color:#1e40af;font-weight:600">Close inspector</a>
        </div>
        ${pv.model_treatment ? `<div style="font-size:11.5px;margin-top:4px;color:#1e3a8a"><b>Model treatment:</b> ${esc(pv.model_treatment)}</div>` : ""}
        ${plotSection}
        ${(pv.preview_rows||[]).length ? `<div style="overflow-x:auto;margin-top:6px"><table style="background:#fff">
          <thead><tr>${(pv.cols||[]).slice(0,10).map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead>
          <tbody>${pv.preview_rows.map(r => `<tr>${r.map(v => `<td>${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody>
        </table></div>` : ""}
      </div>`;
      const closeBtn = document.getElementById("dv-close-pv");
      if (closeBtn) closeBtn.onclick = e => { e.preventDefault(); dvState.previewFile = ""; drawTable(); };
      const px = document.getElementById("dv-px"), py = document.getElementById("dv-py"), pg = document.getElementById("dv-pg"), dl = document.getElementById("dv-dl-svg");
      if (px) px.onchange = e => { dvState.xCol = e.target.value; drawTable(); };
      if (py) py.onchange = e => { dvState.yCol = e.target.value; drawTable(); };
      if (pg) pg.onchange = e => { dvState.grpCol = e.target.value; drawTable(); };
      if (dl) dl.onclick = () => downloadSvgFrom("dv-plot-svg", pv.filename.replace(/\.csv$/i,"") + ".svg");
    } else {
      pvHost.innerHTML = "";
    }

    document.getElementById("dv-table").innerHTML = `<table>
      <thead><tr><th>File</th><th>Role / Type</th><th class="num">Size / Rows</th><th>Source &amp; Link</th><th>Description &amp; Extracted Columns</th></tr></thead>
      <tbody>` + flt.map(f => {
        const canOpen = (f.preview_rows||[]).length > 0 || !!f.plot_data;
        const ps = provByFile[f.filename];
        const provTag = ps
          ? ` · <span class="pill ${ps.digest_status==='stale_digest'||ps.digest_status==='source_missing'?'pill-bad':'pill-purple'}">${(ps.derived_observations||[]).length} obs${ps.digest_status==='stale_digest'?' · STALE':''}</span>`
          : "";
        return `<tr class="${canOpen ? 'clickable' : ''} ${f.filename===dvState.previewFile?'selected':''}" data-fn="${esc(f.filename)}">
          <td><b><code>${esc(f.filename)}</code></b><div style="font-size:10.5px;color:#64748b">sha256: ${esc(f.sha256 || "—")}${canOpen ? ' · <span style="color:#2563eb;font-weight:600">click to inspect/plot</span>' : ''}${f.from_wayback ? ' · <span class="pill pill-warn">Wayback</span>' : ''}${provTag}</div></td>
          <td><div><span class="pill ${rolePillCls(f.model_role)}">${esc(f.model_role||"UNMAPPED")}</span></div><div style="margin-top:3px"><span class="pill ${f.ext==='csv'?'pill-ok':(f.ext==='pdf'?'pill-blue':'pill-gray')}">${esc(f.ext.toUpperCase())}</span></div></td>
          <td class="num">${f.size_kb != null ? f.size_kb + " KB" : "—"}${f.n_rows != null ? `<div style="font-size:11px;color:#0f172a"><b>${f.n_rows}</b> rows</div>` : ""}</td>
          <td style="max-width:250px"><div style="font-weight:600;font-size:12px">${esc(f.source || "—")}</div>${f.url ? `<a class="src-link" href="${esc(f.url)}" target="_blank" rel="noopener noreferrer" onclick="event.stopPropagation()">${esc(f.url)}</a>` : `<span style="font-size:11px;color:#94a3b8">No URL recorded</span>`}</td>
          <td><div style="font-size:11.5px;color:#334155">${esc(f.description || "—")}</div>${f.model_treatment ? `<div style="font-size:11px;color:#1e40af;margin-top:2px"><b>Model:</b> ${esc(f.model_treatment)}</div>` : ""}${(f.cols||[]).length ? `<div style="margin-top:3px">${f.cols.slice(0,8).map(c => `<span class="col-chip">${esc(c)}</span>`).join("")}${f.cols.length > 8 ? `<span class="col-chip">+${f.cols.length - 8}</span>` : ""}</div>` : ""}</td>
        </tr>`;
      }).join("") + `</tbody></table>`;
    document.querySelectorAll("#dv-table tr[data-fn]").forEach(tr => {
      tr.onclick = () => {
        const fn = tr.getAttribute("data-fn");
        const hit = files.find(x => x.filename === fn);
        if (hit && ((hit.preview_rows||[]).length || hit.plot_data)) { dvState.previewFile = (dvState.previewFile === fn ? "" : fn); drawTable(); }
      };
    });
  }
  document.getElementById("dv-role").onchange = e => { dvState.role = e.target.value; drawTable(); };
  document.getElementById("dv-ext").onchange = e => { dvState.ext = e.target.value; drawTable(); };
  document.getElementById("dv-q").oninput = e => { dvState.q = e.target.value; drawTable(); };
  drawTable();
}

function makeForestSparkSVG(p, showPrior){
  const W = 210, H = 22, pad = 8, iw = W - 2 * pad;
  const vals = [];
  if (p.post_q025 != null) vals.push(p.post_q025);
  if (p.post_q975 != null) vals.push(p.post_q975);
  if (p.post_median != null) vals.push(p.post_median);
  if (showPrior) {
    if (p.prior_q025 != null) vals.push(p.prior_q025);
    if (p.prior_q975 != null) vals.push(p.prior_q975);
    if (p.lo != null) vals.push(p.lo);
    if (p.hi != null) vals.push(p.hi);
  }
  if (!vals.length) return `<span class="diag-muted">—</span>`;
  let xmin = arrMin(vals), xmax = arrMax(vals);
  if (xmin === xmax) { xmin -= 0.5; xmax += 0.5; }
  const sp = xmax - xmin; xmin -= 0.06 * sp; xmax += 0.06 * sp;
  const sx = v => pad + Math.max(0, Math.min(1, (v - xmin) / (xmax - xmin))) * iw;
  const flagged = !!p.rhat_inf || (p.rhat != null && p.rhat > 1.05) || (p.boundary_mass != null && p.boundary_mass >= 0.10);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="display:block;vertical-align:middle">`;
  svg += `<line x1="${pad}" y1="${H/2}" x2="${W-pad}" y2="${H/2}" stroke="#e2e8f0" stroke-width="1"/>`;
  if (showPrior && p.lo != null) svg += `<line x1="${sx(p.lo).toFixed(1)}" y1="2" x2="${sx(p.lo).toFixed(1)}" y2="${H-2}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="1"/>`;
  if (showPrior && p.hi != null) svg += `<line x1="${sx(p.hi).toFixed(1)}" y1="2" x2="${sx(p.hi).toFixed(1)}" y2="${H-2}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="1"/>`;
  if (showPrior && p.prior_q025 != null && p.prior_q975 != null) {
    const x0 = sx(p.prior_q025), x1 = sx(p.prior_q975);
    svg += `<rect x="${x0.toFixed(1)}" y="6" width="${Math.max(2, x1-x0).toFixed(1)}" height="10" rx="2" fill="rgba(148,163,184,0.32)"/>`;
  }
  if (p.post_q025 != null && p.post_q975 != null) {
    svg += `<line x1="${sx(p.post_q025).toFixed(1)}" y1="${H/2}" x2="${sx(p.post_q975).toFixed(1)}" y2="${H/2}" stroke="${flagged?'#dc2626':'#2563eb'}" stroke-width="3.2" stroke-linecap="round"/>`;
  }
  if (p.post_q25 != null && p.post_q75 != null) {
    svg += `<line x1="${sx(p.post_q25).toFixed(1)}" y1="${H/2}" x2="${sx(p.post_q75).toFixed(1)}" y2="${H/2}" stroke="${flagged?'#991b1b':'#1e3a8a'}" stroke-width="6" stroke-linecap="round"/>`;
  }
  if (p.post_median != null) {
    const tid = addTip([
      {text: p.name, bold:true},
      `Posterior median: ${fmtSig(p.post_median)}` + (p.post_q025!=null ? ` [${fmtSig(p.post_q025)}, ${fmtSig(p.post_q975)}]` : ""),
      p.prior_q025!=null ? `Prior 95%${p.prior_approx?" (approx)":""}: [${fmtSig(p.prior_q025)}, ${fmtSig(p.prior_q975)}]` : "",
      p.variance_contraction!=null ? `Variance contraction: ${(p.variance_contraction*100).toFixed(1)}%` : "",
      p.boundary_mass!=null ? `Boundary mass: ${(p.boundary_mass*100).toFixed(1)}%` : ""
    ].filter(Boolean));
    svg += `<circle cx="${sx(p.post_median).toFixed(1)}" cy="${H/2}" r="4.2" fill="${flagged?'#dc2626':'#0f172a'}" stroke="#fff" stroke-width="1" data-tip-idx="${tid}" style="cursor:pointer"/>`;
  }
  return svg + `</svg>`;
}

function makeCornerPlotSVG(hyp, selParams, opts){
  const draws = hyp?.draws || { n: 0, columns: [], values: {} };
  const k = selParams.length;
  if (!draws.n || k < 2) return `<div style="padding:18px;color:#64748b;font-size:12.5px">Select at least 2 parameters with persisted posterior draws to render the Pair / Corner Plot.</div>`;
  const cell = k <= 4 ? 175 : (k <= 5 ? 148 : 124);
  const gap = 10, padL = 56, padB = 34, padT = 16, padR = 14;
  const W = padL + k * cell + (k - 1) * gap + padR;
  const H = padT + k * cell + (k - 1) * gap + padB;
  const pMetaByName = {};
  (hyp.parameters || []).forEach(p => { pMetaByName[p.name] = p; });
  const idSrc = Array.isArray(draws.group) && draws.group.length === draws.n
    ? { arr: draws.group, lbl: "Group" }
    : (Array.isArray(draws.walker) && draws.walker.length === draws.n
      ? { arr: draws.walker, lbl: "Walker" }
      : (Array.isArray(draws.chain) && draws.chain.length === draws.n ? { arr: draws.chain, lbl: "Chain/Group" } : null));
  const chains = (opts.colorByChain && idSrc) ? idSrc.arr : null;
  const chainLbl = idSrc ? idSrc.lbl : "Chain";
  const uniqChains = chains ? [...new Set(chains)].sort((a,b)=>a-b) : [];

  const ranges = {};
  selParams.forEach(nm => {
    const arr = (draws.values[nm] || []).filter(v => v != null && Number.isFinite(v));
    let lo = arr.length ? arrMin(arr) : 0, hi = arr.length ? arrMax(arr) : 1;
    const pm = pMetaByName[nm];
    if (opts.showPrior && pm) {
      if (pm.prior_q025 != null) lo = Math.min(lo, pm.prior_q025);
      if (pm.prior_q975 != null) hi = Math.max(hi, pm.prior_q975);
      if (pm.lo != null) lo = Math.min(lo, pm.lo);
      if (pm.hi != null) hi = Math.max(hi, pm.hi);
    }
    const sp = (hi - lo) || 1;
    ranges[nm] = [lo - 0.05 * sp, hi + 0.05 * sp];
  });

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${Math.min(W, 980)}px;display:block">`;
  for (let row = 0; row < k; row++) {
    const yName = selParams[row];
    const yArr = draws.values[yName] || [];
    const [ylo, yhi] = ranges[yName];
    const y0 = padT + row * (cell + gap);
    for (let col = 0; col <= row; col++) {
      const xName = selParams[col];
      const xArr = draws.values[xName] || [];
      const [xlo, xhi] = ranges[xName];
      const x0 = padL + col * (cell + gap);
      svg += `<rect x="${x0}" y="${y0}" width="${cell}" height="${cell}" fill="#fcfdff" stroke="#cbd5e1" stroke-width="1"/>`;
      if (row === col) {
        // Diagonal marginal histogram + posterior median + optional prior range bar
        const nBins = 14, bins = new Array(nBins).fill(0);
        const fin = xArr.filter(v => v != null && Number.isFinite(v));
        fin.forEach(v => {
          const b = Math.min(nBins - 1, Math.max(0, Math.floor(((v - xlo) / Math.max(xhi - xlo, 1e-12)) * nBins)));
          bins[b]++;
        });
        const bMax = arrMax(bins, 1);
        const bw = (cell - 8) / nBins;
        const pm = pMetaByName[xName];
        if (opts.showPrior && pm && pm.prior_q025 != null && pm.prior_q975 != null) {
          const px0 = x0 + 4 + Math.max(0, Math.min(1, (pm.prior_q025 - xlo) / (xhi - xlo))) * (cell - 8);
          const px1 = x0 + 4 + Math.max(0, Math.min(1, (pm.prior_q975 - xlo) / (xhi - xlo))) * (cell - 8);
          svg += `<rect x="${px0.toFixed(1)}" y="${y0+4}" width="${Math.max(2, px1-px0).toFixed(1)}" height="7" rx="2" fill="rgba(148,163,184,0.45)"/>`;
        }
        bins.forEach((cnt, b) => {
          const bh = (cnt / bMax) * (cell - 26);
          svg += `<rect x="${(x0+4+b*bw).toFixed(1)}" y="${(y0+cell-4-bh).toFixed(1)}" width="${Math.max(2, bw-1).toFixed(1)}" height="${bh.toFixed(1)}" fill="rgba(37,99,235,0.62)"/>`;
        });
        if (pm && pm.post_median != null) {
          const mx = x0 + 4 + Math.max(0, Math.min(1, (pm.post_median - xlo) / (xhi - xlo))) * (cell - 8);
          svg += `<line x1="${mx.toFixed(1)}" y1="${y0+14}" x2="${mx.toFixed(1)}" y2="${y0+cell-4}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="3,2"/>`;
        }
        svg += `<text x="${x0+cell/2}" y="${y0+15}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">${esc(xName.slice(0,16))}</text>`;
      } else {
        // Lower-triangle scatter + Pearson r badge
        let sxSum = 0, sySum = 0, nPair = 0;
        const pts = [];
        for (let i = 0; i < draws.n; i++) {
          const xv = xArr[i], yv = yArr[i];
          if (xv == null || yv == null || !Number.isFinite(xv) || !Number.isFinite(yv)) continue;
          pts.push({ x: xv, y: yv, c: chains ? chains[i] : 0 });
          sxSum += xv; sySum += yv; nPair++;
        }
        let rVal = null;
        if (nPair >= 6) {
          const mx = sxSum / nPair, my = sySum / nPair;
          let sxx = 0, syy = 0, sxy = 0;
          pts.forEach(pt => { const dx = pt.x - mx, dy = pt.y - my; sxx += dx*dx; syy += dy*dy; sxy += dx*dy; });
          if (sxx > 1e-18 && syy > 1e-18) rVal = sxy / Math.sqrt(sxx * syy);
        }
        pts.forEach(pt => {
          const px = x0 + 5 + Math.max(0, Math.min(1, (pt.x - xlo) / Math.max(xhi - xlo, 1e-12))) * (cell - 10);
          const py = y0 + cell - 5 - Math.max(0, Math.min(1, (pt.y - ylo) / Math.max(yhi - ylo, 1e-12))) * (cell - 10);
          const ci = chains ? uniqChains.indexOf(pt.c) : 0;
          svg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.0" fill="${COLORS[Math.max(0,ci)%COLORS.length]}" fill-opacity="0.52"/>`;
        });
        if (rVal != null && Number.isFinite(rVal)) {
          const absR = Math.abs(rVal);
          const rCol = absR >= 0.85 ? "#dc2626" : (absR >= 0.70 ? "#d97706" : "#64748b");
          const rBg = absR >= 0.85 ? "#fee2e2" : (absR >= 0.70 ? "#fef3c7" : "rgba(241,245,249,0.85)");
          svg += `<rect x="${x0+cell-52}" y="${y0+4}" width="48" height="15" rx="3" fill="${rBg}"/><text x="${x0+cell-28}" y="${y0+14.5}" text-anchor="middle" font-size="9.5" font-weight="${absR>=0.70?'700':'500'}" fill="${rCol}">r=${rVal.toFixed(2)}</text>`;
        }
      }
      if (col === 0 && row > 0) {
        svg += `<text x="${padL-6}" y="${y0+cell/2+3}" text-anchor="end" font-size="9.5" font-weight="600" fill="#334155">${esc(yName.slice(0,10))}</text>`;
      }
      if (row === k - 1) {
        svg += `<text x="${x0+4}" y="${y0+cell+12}" font-size="8.5" fill="#64748b">${fmtSig(xlo)}</text>`;
        svg += `<text x="${x0+cell-4}" y="${y0+cell+12}" text-anchor="end" font-size="8.5" fill="#64748b">${fmtSig(xhi)}</text>`;
        svg += `<text x="${x0+cell/2}" y="${y0+cell+25}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">${esc(xName.slice(0,14))}</text>`;
      }
    }
  }
  svg += `</svg>`;
  const leg = chains ? `<div class="legend" style="margin:4px 0 8px">${uniqChains.slice(0,12).map((c,i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(chainLbl)} ${esc(c)}</span>`).join("")}${uniqChains.length>12?`<span class="mini-sub">(+${uniqChains.length-12} more)</span>`:""}</div>` : "";
  return leg + svg;
}

function renderPosteriorView(run){
  const post = run.posterior || { present: false, hypothesis_order: [], hypotheses: {}, total_flags: 0 };
  const pane = document.getElementById("subview-pane");
  if (!post.present || !(post.hypothesis_order || []).length) {
    pane.innerHTML = `<div class="card"><h2>Posterior Diagnostics &amp; Corner Plot</h2><p class="desc">No posterior parameter summaries or draws recorded yet for this run. Once Stage 2a writes <code>output/posterior_diagnostics.json</code>, <code>output/calibration.json</code>, or <code>output/posterior_draws*.csv</code>, parameter forest plots, convergence metrics, and interactive corner plots appear here automatically.</p></div>`;
    return;
  }
  if (!postUiByRun[run.job_id]) {
    postUiByRun[run.job_id] = { hyp: post.hypothesis_order[0], showPrior: true, colorByChain: true, selectedParams: null, userEdited: false };
  }
  const pui = postUiByRun[run.job_id];
  if (!post.hypotheses[pui.hyp]) { pui.hyp = post.hypothesis_order[0]; pui.selectedParams = null; pui.userEdited = false; }
  const hyp = post.hypotheses[pui.hyp];
  const params = hyp.parameters || [];
  const draws = hyp.draws || { n: 0, columns: [], values: {} };
  const fs = hyp.flags_summary || {};
  const collin = hyp.collinear_pairs || [];
  const chains = hyp.chain_loglik_agreement || [];

  // Default top 5 interesting params for corner plot; auto-reinitializes when draws arrive during live polling
  const availCols = draws.columns || [];
  const needsInit = !Array.isArray(pui.selectedParams)
    || (!pui.userEdited && pui.selectedParams.length === 0 && availCols.length > 0)
    || !pui.selectedParams.every(c => availCols.includes(c));
  if (needsInit) {
    const colSet = new Set();
    collin.slice(0, 3).forEach(cp => { if (availCols.includes(cp.p1)) colSet.add(cp.p1); if (availCols.includes(cp.p2)) colSet.add(cp.p2); });
    const ranked = params.slice().sort((a,b) => {
      const fa = ((a.rhat_inf||(a.rhat||0)>1.05)?4:0) + ((a.boundary_mass||0)>=0.10?2:0) + (colSet.has(a.name)?3:0) + (a.variance_contraction||0);
      const fb = ((b.rhat_inf||(b.rhat||0)>1.05)?4:0) + ((b.boundary_mass||0)>=0.10?2:0) + (colSet.has(b.name)?3:0) + (b.variance_contraction||0);
      return fb - fa;
    }).map(p => p.name).filter(n => availCols.includes(n));
    const initSel = [];
    ranked.forEach(n => { if (initSel.length < 5 && !initSel.includes(n)) initSel.push(n); });
    availCols.forEach(n => { if (initSel.length < 5 && !initSel.includes(n)) initSel.push(n); });
    pui.selectedParams = initSel;
  }

  const isDegen = !!hyp.degenerate;
  const nFlagTot = (fs.n_bad_rhat||0) + (fs.n_low_ess||0) + (fs.n_low_tail_ess||0) + (fs.n_boundary||0) + (fs.n_flagged_chains||0) + (isDegen?1:0);
  const densityKinds = [...new Set(chains.map(c => c.density_kind).filter(Boolean))];
  const densityLbl = densityKinds.includes("surrogate_loglik") ? "Surrogate Log-Likelihood" : "Exact Log-Likelihood";
  const hasChainIds = !!(draws.group || draws.walker || draws.chain);
  pane.innerHTML = `
    ${isDegen ? `<div class="warn-banner" style="background:#fef2f2;border-color:#fca5a5;color:#991b1b"><b>DEGENERATE SAMPLER (${esc(hyp.label)}):</b> ${esc(hyp.stopped_reason || "Sampler returned a degenerate posterior — intervals and convergence metrics are invalid.")}</div>` : ""}
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Hypothesis &amp; Source</div><div class="val" style="font-size:16px">${esc(hyp.label)} ${hyp.stacking_weight!=null?`<span class="pill pill-blue">${fmtPct(hyp.stacking_weight)}</span>`:""}</div><div class="meta">${esc(hyp.source||"")}</div></div>
      <div class="kpi"><div class="lbl">Free Parameters</div><div class="val">${params.length}</div><div class="meta">${fs.n_boundary||0} boundary-crowded (≥10%)</div></div>
      <div class="kpi"><div class="lbl">Convergence Flags</div><div class="val">${isDegen?'<span class="pill pill-bad">DEGENERATE</span>':(nFlagTot===0?'<span class="pill pill-ok">0 flagged</span>':`<span class="pill pill-bad">${nFlagTot} flagged</span>`)}</div><div class="meta">R̂&gt;1.05: ${fs.n_bad_rhat||0} · ESS&lt;200: ${fs.n_low_ess||0} · Tail&lt;100: ${fs.n_low_tail_ess||0}</div></div>
      <div class="kpi"><div class="lbl">Collinear Pairs (|r|≥0.70)</div><div class="val">${collin.length?`<span class="pill pill-warn">${collin.length} pairs</span>`:'<span class="pill pill-ok">0</span>'}</div><div class="meta">Draws persisted: ${draws.n||0}${draws.n_total&&draws.n_total>draws.n?` / ${draws.n_total}`:""}${hasChainIds?' (chain/group IDs)':''}${draws.weighted?' · weighted':''}</div></div>
    </div>
    ${post.hypothesis_order.length > 1 ? `<div class="controls"><b>Hypothesis:</b> <div class="mode-pills" id="post-hyp-pills">${post.hypothesis_order.map(hk=>`<button class="mode-pill ${hk===pui.hyp?'active':''}" data-phyp="${esc(hk)}">${esc(hk)}</button>`).join("")}</div></div>` : ""}
    ${collin.length ? `<div class="card">
      <h2>Strongly Collinear Parameter Pairs (|r| ≥ 0.70) <span class="pill pill-warn">${collin.length}</span></h2>
      <p class="desc">High posterior correlations indicate structural trade-offs (e.g., transmission rate vs. reporting or susceptibility vs. efficacy) that can stall samplers or explain trial-vs-macro tensions.</p>
      <div class="metric-chips">${collin.map(c=>`<span class="metric-chip" style="border-color:${Math.abs(c.r)>=0.85?'#fca5a5':'#fcd34d'};background:${Math.abs(c.r)>=0.85?'#fef2f2':'#fffbeb'}"><code>${esc(c.p1)}</code> ↔ <code>${esc(c.p2)}</code>: <b class="${Math.abs(c.r)>=0.85?'diag-bad':'diag-warn'}">r = ${c.r>=0?'+':''}${fmt(c.r,3)}</b></span>`).join("")}</div>
    </div>` : ""}
    <div class="card">
      <h2>Parameter Forest Plot &amp; Diagnostics <span style="display:inline-flex;gap:8px;align-items:center"><div class="mode-pills"><button class="mode-pill ${!pui.showPrior?'active':''}" id="pf-post">Fit to posterior</button><button class="mode-pill ${pui.showPrior?'active':''}" id="pf-prior">Show prior breadth</button></div></span></h2>
      <p class="desc">Passive diagnostics rule: cells remain muted neutral when healthy or unrecorded (<code>—</code>) and are highlighted <b>only</b> where flagged (red <code>R̂ &gt; 1.05</code> or <code>boundary ≥ 10%</code>; amber <code>ESS &lt; 200</code> or <code>Tail-ESS &lt; 100</code>).</p>
      <div class="scroll-tbl" data-scroll-key="post-params" style="max-height:540px"><table>
        <thead><tr><th>Parameter</th><th>Prior / Posterior 95% CI</th><th class="num">Median [95% CI]</th><th class="num">Contraction</th><th class="num">Boundary</th><th class="num">R̂</th><th class="num">Bulk ESS</th><th class="num">Tail ESS</th><th class="num">MCSE</th></tr></thead>
        <tbody>${params.map(p => {
          const isInfR = !!p.rhat_inf || (p.rhat != null && p.rhat >= 999);
          const rCls = (isInfR || (p.rhat != null && p.rhat > 1.05)) ? "diag-bad" : "diag-muted";
          const rTxt = isInfR ? "∞" : (p.rhat != null ? fmt(p.rhat, 4) : "—");
          const eCls = p.ess == null ? "diag-muted" : (p.ess < 200 ? "diag-warn" : "diag-muted");
          const tCls = p.tail_ess == null ? "diag-muted" : (p.tail_ess < 100 ? "diag-warn" : "diag-muted");
          const bCls = p.boundary_mass == null ? "diag-muted" : (p.boundary_mass >= 0.10 ? "diag-bad" : "diag-muted");
          return `<tr>
            <td><b><code>${esc(p.name)}</code></b>${p.source?`<div style="font-size:10.5px;color:#64748b;max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(p.source)}">${esc(p.source)}</div>`:""}</td>
            <td>${makeForestSparkSVG(p, pui.showPrior)}</td>
            <td class="num"><b>${fmtSig(p.post_median)}</b>${p.post_q025!=null?`<div style="font-size:10.5px;color:#64748b">[${fmtSig(p.post_q025)}, ${fmtSig(p.post_q975)}]</div>`:""}</td>
            <td class="num">${p.variance_contraction!=null?fmtPct(p.variance_contraction):'<span class="diag-muted">—</span>'}</td>
            <td class="num ${bCls}">${p.boundary_mass!=null?fmtPct(p.boundary_mass):"—"}</td>
            <td class="num ${rCls}">${rTxt}</td>
            <td class="num ${eCls}">${p.ess!=null?fmt(p.ess,1):"—"}</td>
            <td class="num ${tCls}">${p.tail_ess!=null?fmt(p.tail_ess,1):"—"}</td>
            <td class="num diag-muted">${p.mcse!=null?fmtSig(p.mcse):"—"}</td>
          </tr>`;
        }).join("")}</tbody>
      </table></div>
    </div>
    ${chains.length ? `<div class="card">
      <h2>Chain Log-Likelihood Agreement <span style="display:inline-flex;gap:6px;align-items:center"><span class="pill pill-gray">${esc(densityLbl)}</span><span class="pill ${fs.n_flagged_chains?'pill-bad':'pill-ok'}">${fs.n_flagged_chains||0} flagged / ${chains.length} chains</span></span></h2>
      <p class="desc">Compares each walker's stationary mean ${esc(densityLbl.toLowerCase())} against the leave-one-out median of other walkers to catch frozen chains, non-finite draws, or trapped local modes.</p>
      <div class="scroll-tbl" data-scroll-key="post-chains" style="max-height:280px"><table>
        <thead><tr><th>Chain / Group</th><th class="num">Draws</th><th class="num">Mean LL ± SD</th><th class="num">Δ vs Others</th><th class="num">Z-Score</th><th>Status</th></tr></thead>
        <tbody>${chains.slice().sort((a,b)=>(b.flagged?1:0)-(a.flagged?1:0)||a.chain-b.chain).map(c=>`<tr style="${c.flagged?'background:#fef2f2':''}">
          <td><b>Chain ${esc(c.chain)}</b> <span class="mini-sub">(group ${esc(c.group)})</span></td>
          <td class="num">${esc(c.n_draws)}${c.n_invalid?` <span class="pill pill-bad">${esc(c.n_invalid)} non-finite</span>`:""}</td>
          <td class="num">${c.mean_ll!=null?fmt(c.mean_ll,2):"—"} ± ${c.sd_ll!=null?fmt(c.sd_ll,2):"—"}</td>
          <td class="num ${c.flagged?'diag-bad':'diag-muted'}">${c.delta_ll!=null?(c.delta_ll>=0?'+':'')+fmt(c.delta_ll,2):"—"}</td>
          <td class="num ${c.flagged?'diag-bad':'diag-muted'}">${c.z_score!=null?fmt(c.z_score,2):"—"}</td>
          <td>${c.frozen?'<span class="pill pill-bad">FROZEN</span>':(c.n_invalid?'<span class="pill pill-bad">NON-FINITE</span>':(c.flagged?'<span class="pill pill-bad">OUTLIER</span>':'<span class="diag-muted">OK</span>'))}</td>
        </tr>`).join("")}</tbody>
      </table></div>
    </div>` : ""}
    <div class="card">
      <h2>Interactive Pair / Corner Plot <span style="display:inline-flex;gap:8px;align-items:center">${draws.n?`<button class="dl-btn" id="corner-dl-svg">Download SVG</button>`:""}</span></h2>
      ${draws.n ? `
        <p class="desc">Select 2–7 parameters to inspect marginal histograms (diagonal) and 2D posterior correlations (lower triangle). Correlation badges highlight <b>only</b> when <code>|r| ≥ 0.70</code>.</p>
        <div class="controls">
          <div class="mode-pills"><button class="mode-pill ${!pui.showPrior?'active':''}" id="cp-post">Fit to posterior</button><button class="mode-pill ${pui.showPrior?'active':''}" id="cp-prior">Show prior breadth</button></div>
          ${hasChainIds ? `<label><input type="checkbox" id="cp-chain" ${pui.colorByChain?'checked':''}/> Color by chain/group</label>` : `<span class="mini-sub">Single-sample draws (no chain/group IDs persisted)</span>`}
          <span class="mini-sub">Showing ${pui.selectedParams.length} / ${availCols.length} params · ${draws.n} thinned draws</span>
        </div>
        <div class="param-chips" id="cp-params">${availCols.map(c=>{ const chk=pui.selectedParams.includes(c); return `<label class="param-chip ${chk?'checked':''}"><input type="checkbox" data-cp-param="${esc(c)}" ${chk?'checked':''}/> ${esc(c)}</label>`; }).join("")}</div>
        <div class="svg-wrap" id="corner-svg">${makeCornerPlotSVG(hyp, pui.selectedParams, pui)}</div>
      ` : `<p class="desc">No draw sample persisted for this hypothesis — pair/corner plot unavailable (pass <code>diagnostics_out_path="output/posterior_diagnostics.json"</code> on full-train fits or save <code>output/posterior_draws*.csv</code> to enable).</p>`}
    </div>
  `;

  pane.querySelectorAll("[data-phyp]").forEach(b => { b.onclick = () => { pui.hyp = b.getAttribute("data-phyp"); pui.selectedParams = null; pui.userEdited = false; renderPosteriorView(run); }; });
  const pfPost = document.getElementById("pf-post"), pfPrior = document.getElementById("pf-prior");
  if (pfPost) pfPost.onclick = () => { pui.showPrior = false; renderPosteriorView(run); };
  if (pfPrior) pfPrior.onclick = () => { pui.showPrior = true; renderPosteriorView(run); };
  const cpPost = document.getElementById("cp-post"), cpPrior = document.getElementById("cp-prior"), cpChain = document.getElementById("cp-chain"), cpDl = document.getElementById("corner-dl-svg");
  if (cpPost) cpPost.onclick = () => { pui.showPrior = false; renderPosteriorView(run); };
  if (cpPrior) cpPrior.onclick = () => { pui.showPrior = true; renderPosteriorView(run); };
  if (cpChain) cpChain.onchange = e => { pui.colorByChain = e.target.checked; renderPosteriorView(run); };
  if (cpDl) cpDl.onclick = () => downloadSvgFrom("corner-svg", `${run.job_id}_${pui.hyp}_corner.svg`);
  pane.querySelectorAll("[data-cp-param]").forEach(inp => {
    inp.onchange = () => {
      pui.userEdited = true;
      const nm = inp.getAttribute("data-cp-param");
      if (inp.checked) {
        if (!pui.selectedParams.includes(nm)) {
          if (pui.selectedParams.length >= 7) { inp.checked = false; return; }
          pui.selectedParams.push(nm);
        }
      } else {
        pui.selectedParams = pui.selectedParams.filter(x => x !== nm);
      }
      renderPosteriorView(run);
    };
  });
}

function renderModelView(run){
  const ms = run.model_sources || { present: false, files: [], excluded_while_sealed: 0 };
  const files = ms.files || [];
  const pane = document.getElementById("subview-pane");
  if (!ms.present || !files.length) {
    pane.innerHTML = `<div class="card"><h2>Model &amp; Contract Source</h2><p class="desc">No model or contract files available in this workspace yet.</p></div>`;
    return;
  }
  if (!modelUiByRun[run.job_id]) modelUiByRun[run.job_id] = { path: files[0].path };
  const mui = modelUiByRun[run.job_id];
  if (!files.some(f => f.path === mui.path)) mui.path = files[0].path;
  const active = files.find(f => f.path === mui.path) || files[0];
  const lines = String(active.content || "").split("\n");
  pane.innerHTML = `<div class="card">
    <h2>Model &amp; Contract Source <span style="display:inline-flex;gap:8px;align-items:center"><span class="pill pill-gray">${files.length} files</span>${ms.excluded_while_sealed?`<span class="pill pill-blue">${ms.excluded_while_sealed} Stage-2b+ script(s) hidden while sealed</span>`:""}<button class="dl-btn" id="model-copy-btn">Copy Source</button></span></h2>
    <p class="desc">Read-only, secret-scrubbed view of contracts and <code>model/*.py</code> sources (${active.n_lines} lines · ${active.size_kb} KB${active.truncated?' · truncated at 20 KiB':''}).</p>
    <div class="file-pills">${files.map(f=>`<button class="file-pill ${f.path===active.path?'active':''}" data-mfile="${esc(f.path)}">${esc(f.path)}</button>`).join("")}</div>
    <div class="code-shell" data-scroll-key="model-src"><table class="code-tbl"><tbody>${lines.map((ln,i)=>`<tr><td class="code-ln">${i+1}</td><td>${esc(ln)}</td></tr>`).join("")}</tbody></table></div>
  </div>`;
  pane.querySelectorAll("[data-mfile]").forEach(b => { b.onclick = () => { mui.path = b.getAttribute("data-mfile"); renderModelView(run); }; });
  const cpBtn = document.getElementById("model-copy-btn");
  if (cpBtn) cpBtn.onclick = () => {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(active.content || "").then(() => {
        const old = cpBtn.textContent; cpBtn.textContent = "Copied!";
        setTimeout(() => { cpBtn.textContent = old; }, 1400);
      }).catch(() => {});
    }
  };
}

function makeScenarioBarSVG(rows, metric){
  if (!rows.length) return `<div style="padding:16px;color:#64748b">No scenarios for this filter.</div>`;
  const rowH = 30, W = 780, pad = {l:210, r:90, t:18, b:32}, H = Math.max(140, pad.t + pad.b + rows.length * rowH);
  const iw = W - pad.l - pad.r;
  const allV = [0];
  rows.forEach(r => { allV.push(r.point); if (r.ci_low != null) allV.push(r.ci_low); if (r.ci_high != null) allV.push(r.ci_high); });
  let vmin = arrMin(allV), vmax = arrMax(allV);
  const sp = (vmax - vmin) || 1;
  vmin = vmin < 0 ? vmin - 0.14 * sp : 0; vmax += 0.14 * sp;
  const sx = v => pad.l + ((v - vmin) / Math.max(vmax - vmin, 1e-9)) * iw;
  const x0 = sx(0);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block">`;
  for (let i = 0; i <= 4; i++) {
    const v = vmin + (i/4)*(vmax-vmin), xx = sx(v);
    svg += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H-pad.b}" stroke="#e2e8f0"/><text x="${xx.toFixed(1)}" y="${H-12}" text-anchor="middle" font-size="9.5" fill="#64748b">${fmtSig(v)}</text>`;
  }
  svg += `<line x1="${x0.toFixed(1)}" y1="${pad.t}" x2="${x0.toFixed(1)}" y2="${H-pad.b}" stroke="#64748b" stroke-width="1.2"/>`;
  rows.forEach((r, idx) => {
    const cy = pad.t + (idx + 0.5) * rowH;
    const xp = sx(r.point), bx = Math.min(x0, xp), bw = Math.max(2, Math.abs(xp - x0));
    const col = COLORS[idx % COLORS.length];
    const tid = addTip([{text:`${r.scenario} · ${metric}`, bold:true}, `Point: ${fmtSig(r.point)}`, r.ci_low!=null?`95% CI: [${fmtSig(r.ci_low)}, ${fmtSig(r.ci_high)}]`:"", r.perspective?`Perspective: ${r.perspective}`:""].filter(Boolean));
    svg += `<text x="${pad.l-8}" y="${cy+4}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">${esc(r.scenario.slice(0,28))}</text>`;
    svg += `<rect x="${bx.toFixed(1)}" y="${(cy-8).toFixed(1)}" width="${bw.toFixed(1)}" height="16" rx="3" fill="${col}" fill-opacity="0.72" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    if (r.ci_low != null && r.ci_high != null) {
      const xl = sx(r.ci_low), xh = sx(r.ci_high);
      svg += `<line x1="${xl.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${xh.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="#0f172a" stroke-width="1.6"/>`;
      svg += `<line x1="${xl.toFixed(1)}" y1="${(cy-4).toFixed(1)}" x2="${xl.toFixed(1)}" y2="${(cy+4).toFixed(1)}" stroke="#0f172a" stroke-width="1.4"/>`;
      svg += `<line x1="${xh.toFixed(1)}" y1="${(cy-4).toFixed(1)}" x2="${xh.toFixed(1)}" y2="${(cy+4).toFixed(1)}" stroke="#0f172a" stroke-width="1.4"/>`;
    }
    const rightEdge = Math.max(xp, r.ci_high != null ? sx(r.ci_high) : xp);
    const leftEdge = Math.min(xp, r.ci_low != null ? sx(r.ci_low) : xp);
    if (r.point < 0 && leftEdge > pad.l + 44) {
      svg += `<text x="${(leftEdge - 6).toFixed(1)}" y="${cy+4}" text-anchor="end" font-size="10" font-weight="600" fill="#0f172a">${fmtSig(r.point)}</text>`;
    } else {
      svg += `<text x="${(rightEdge + 6).toFixed(1)}" y="${cy+4}" font-size="10" font-weight="600" fill="#0f172a">${fmtSig(r.point)}</text>`;
    }
  });
  return svg + `</svg>`;
}

function renderPolicyView(run){
  const pol = run.policy || { present: false, redacted_while_sealed: true };
  const pane = document.getElementById("subview-pane");
  if (pol.redacted_while_sealed) {
    pane.innerHTML = `<div class="card"><h2>Policy Quantities, Scenarios &amp; Publication Brief <span class="pill pill-blue">SEALED</span></h2><div class="note-box"><b>Holdout seal active:</b> Policy scenarios (<code>scenarios.csv</code>), decision answer (<code>answer.json</code>), PSA sensitivity, and publication brief are strictly withheld while the holdout seal is active. They appear automatically once Stage 2b unlocks and completes.</div></div>`;
    return;
  }
  if (!pol.present) {
    pane.innerHTML = `<div class="card"><h2>Policy Quantities, Scenarios &amp; Publication Brief</h2><p class="desc">No Stage-2b policy outputs (<code>answer.json</code>, <code>scenarios.csv</code>, <code>publication_brief.md</code>) written yet.</p></div>`;
    return;
  }
  const ans = pol.answer || {}, sc = pol.scenarios || { rows: [], metrics: [], perspectives: [] }, sens = pol.sensitivity || {};
  if (!policyUiByRun[run.job_id]) policyUiByRun[run.job_id] = { metric: sc.metrics[0] || "", perspective: sc.perspectives[0] || "ALL" };
  const pui = policyUiByRun[run.job_id];
  if (sc.metrics.length && !sc.metrics.includes(pui.metric)) pui.metric = sc.metrics[0];
  if (pui.perspective !== "ALL" && !sc.perspectives.includes(pui.perspective)) pui.perspective = sc.perspectives[0] || "ALL";
  const fltSc = (sc.rows || []).filter(r => (!pui.metric || r.metric === pui.metric) && (pui.perspective === "ALL" || r.perspective === pui.perspective));

  pane.innerHTML = `
    <div class="card">
      <h2>Recommended Policy &amp; Decision Summary (<code>output/answer.json</code>)</h2>
      <div class="kpi-grid" style="margin-top:8px">
        <div class="kpi"><div class="lbl">Recommended Strategy</div><div class="val" style="font-size:16px">${esc(ans.recommended_strategy || ans.headline_recommendation || "—")}</div><div class="meta">${esc(ans.recommended_strategy_description || "")}</div></div>
        <div class="kpi"><div class="lbl">Decision Readiness</div><div class="val" style="font-size:16px">${esc(ans.decision_readiness || ans.status || ans.verdict || "—")}</div><div class="meta">${Object.entries(ans.stacking_weights||{}).map(([k,v])=>`${esc(k)} ${fmtPct(v)}`).join(" / ")}</div></div>
        ${Object.entries(ans.scalars||{}).slice(0,4).map(([k,v])=>`<div class="kpi"><div class="lbl">${esc(k)}</div><div class="val">${typeof v==="number"?fmtSig(v):esc(v)}</div></div>`).join("")}
      </div>
      ${(ans.caveats||[]).length ? `<div class="note-box"><b>Key Caveats:</b><ul style="margin:4px 0 0;padding-left:18px">${ans.caveats.map(c=>`<li>${esc(c)}</li>`).join("")}</ul></div>` : ""}
    </div>
    ${(sc.rows||[]).length ? `<div class="card">
      <h2>Scenario Comparison Explorer (<code>output/scenarios.csv</code>) <button class="dl-btn" id="pol-dl-svg">Download SVG</button></h2>
      <div class="controls">
        <label>Metric: <select id="pol-met">${sc.metrics.map(m=>`<option value="${esc(m)}" ${m===pui.metric?'selected':''}>${esc(m)}</option>`).join("")}</select></label>
        <label>Perspective: <select id="pol-pers"><option value="ALL" ${pui.perspective==='ALL'?'selected':''}>ALL</option>${sc.perspectives.map(p=>`<option value="${esc(p)}" ${p===pui.perspective?'selected':''}>${esc(p)}</option>`).join("")}</select></label>
        <span class="mini-sub">${fltSc.length} rows shown</span>
      </div>
      <div class="svg-wrap" id="pol-bar-svg">${makeScenarioBarSVG(fltSc, pui.metric)}</div>
      <div class="scroll-tbl" data-scroll-key="pol-scens" style="margin-top:10px;max-height:320px"><table>
        <thead><tr><th>Scenario</th><th>Metric</th><th>Perspective</th><th class="num">Point</th><th class="num">95% CI</th><th>Horizon / Units</th></tr></thead>
        <tbody>${fltSc.map(r=>`<tr><td><b>${esc(r.scenario)}</b></td><td>${esc(r.metric)}</td><td><span class="pill pill-gray">${esc(r.perspective)}</span></td><td class="num"><b>${fmtSig(r.point)}</b></td><td class="num">${r.ci_low!=null?`[${fmtSig(r.ci_low)}, ${fmtSig(r.ci_high)}]`:'—'}</td><td style="font-size:11.5px;color:#64748b">${esc([r.horizon,r.units].filter(Boolean).join(" · ")||"—")}</td></tr>`).join("")}</tbody>
      </table></div>
    </div>` : ""}
    ${Object.keys(sens).length ? `<div class="card">
      <h2>Probabilistic Sensitivity Analysis (<code>output/sensitivity.json</code>)</h2>
      <div class="metric-chips">${Object.entries(sens.psa_design||{}).map(([k,v])=>`<span class="metric-chip"><span style="color:#64748b">${esc(k)}:</span> <b>${esc(v)}</b></span>`).join("")}${Object.entries(sens).filter(([k])=>k!=="psa_design").map(([k,v])=>`<span class="metric-chip"><span style="color:#64748b">${esc(k)}:</span> <b>${esc(v)}</b></span>`).join("")}</div>
    </div>` : ""}
    ${pol.brief_md ? `<div class="card">
      <h2>Publication Brief (<code>output/publication_brief.md</code>${pol.brief_truncated?' · truncated at 24 KiB':''})</h2>
      <details data-det-key="${esc(run.job_id)}:pol-brief" ${openDetailsState[run.job_id+":pol-brief"]?'open':''}><summary style="cursor:pointer;font-weight:600;font-size:13px;margin-bottom:8px">Toggle publication brief</summary>
      <pre class="forensics">${esc(pol.brief_md)}</pre></details>
    </div>` : ""}
  `;
  pane.querySelectorAll("details[data-det-key]").forEach(el => {
    el.addEventListener("toggle", () => { openDetailsState[el.getAttribute("data-det-key")] = el.open; });
  });
  const pm = document.getElementById("pol-met"), pp = document.getElementById("pol-pers"), pdl = document.getElementById("pol-dl-svg");
  if (pm) pm.onchange = e => { pui.metric = e.target.value; renderPolicyView(run); };
  if (pp) pp.onchange = e => { pui.perspective = e.target.value; renderPolicyView(run); };
  if (pdl) pdl.onclick = () => downloadSvgFrom("pol-bar-svg", `${run.job_id}_scenarios.svg`);
}

function renderVerifyBlock(title, v, detKey){
  if(!v || !v.present){
    if(v && v.redacted_while_sealed) return `<div class="note-box"><b>${esc(title)}:</b> Withheld while holdout seal is active.</div>`;
    return `<div style="color:#64748b;font-size:12.5px;padding:6px 0">${esc(title)}: not generated yet.</div>`;
  }
  const nHardTot = v.n_hard_failures_total != null ? v.n_hard_failures_total : (v.hard_failures||[]).length;
  const nWarnTot = v.n_warnings_total != null ? v.n_warnings_total : (v.warnings||[]).length;
  const okPill = v.ok === true ? '<span class="pill pill-ok">PASS</span>' : (v.ok === false ? `<span class="pill pill-bad">FAIL (${nHardTot} hard)</span>` : '<span class="pill pill-gray">UNKNOWN</span>');
  const whPill = v.withheld_while_sealed ? ` <span class="pill pill-blue">${v.withheld_while_sealed} holdout note(s) withheld while sealed</span>` : "";
  const codes = (v.hard_codes||[]).map(c => `<span class="pill pill-bad" style="margin-right:4px">${esc(c)}</span>`).join("");
  const km = Object.entries(v.key_metrics||{});
  const kmHtml = km.length ? `<div class="metric-chips">${km.map(([k,val]) => `<span class="metric-chip"><span style="color:#64748b">${esc(k)}:</span> <b>${esc(val===null?"—":String(val))}</b></span>`).join("")}</div>` : "";
  const hfHtml = (v.hard_failures||[]).length ? `<ul class="fail-list">${v.hard_failures.map(f => `<li>${esc(f)}</li>`).join("")}</ul>` : `<div style="font-size:12px;color:#166534;margin-top:6px">Zero hard failures.</div>`;
  const isOpen = !!openDetailsState[detKey];
  const wHtml = (v.warnings||[]).length ? `<details data-det-key="${esc(detKey)}" ${isOpen?'open':''} style="margin-top:8px"><summary style="cursor:pointer;font-size:12px;font-weight:600;color:#92400e">Warnings (${nWarnTot})</summary><ul class="warn-list">${v.warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul></details>` : "";
  return `<div style="margin-bottom:12px"><div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px"><b>${esc(title)}</b> ${okPill}${whPill} ${codes}</div>${kmHtml}${hfHtml}${wHtml}</div>`;
}

function renderDebugView(run){
  const dbg = run.debug || {};
  const act = dbg.live_activity || {};
  const hb = act.heartbeat || null;
  const sum = dbg.summary || {};
  const pg = dbg.policy_gate || {};
  const piv = dbg.pivotal_targets || [];
  const crits = dbg.critic_findings || [];
  const decs = dbg.repair_decisions || [];
  const tiers = dbg.claim_tier_counts || {};
  const tierTxt = Object.entries(tiers).map(([k,v]) => `${k}: ${v}`).join(" · ") || "—";
  const pivPass = sum.n_pivotal_pass != null ? sum.n_pivotal_pass : piv.filter(p => p.passed === true).length;
  const pivBadgeCls = sum.n_pivotal_miss ? 'pill-bad' : (piv.length && pivPass === piv.length ? 'pill-ok' : (piv.length ? 'pill-warn' : 'pill-gray'));

  const hbVal = hb ? `${esc(hb.tool_name)} (${fmtAge(hb.elapsed_s)})` : (run.vm_state === "running" ? "Active (no tool heartbeat)" : "Idle / finished");
  const hbPill = hb ? (hb.active ? '<span class="pill pill-ok">LIVE</span>' : (hb.stale ? '<span class="pill pill-warn">STALE</span>' : '<span class="pill pill-gray">LAST</span>')) : '';
  const pgLabel = pg.present ? (pg.policy_admitted ? '<span class="pill pill-ok">ADMITTED</span>' : `<span class="pill pill-bad">BLOCKED</span>`) : '<span class="pill pill-gray">PENDING</span>';
  const vOkPill = sum.verifier_ok === true ? '<span class="pill pill-ok">PASS</span>' : (sum.verifier_ok === false ? `<span class="pill pill-bad">${sum.n_hard_failures||0} HARD</span>` : '<span class="pill pill-gray">PENDING</span>');
  const tailNotice = act.tail_truncated ? ' <span class="pill pill-warn">Compressed log exceeded tail scan cap</span>' : '';

  const pane = document.getElementById("subview-pane");
  pane.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Active Stage Log</div><div class="val" style="font-size:14.5px;word-break:break-all">${esc(act.active_log || run.active_stage || "—")}</div><div class="meta">Updated ${act.log_age_s != null ? fmtAge(act.log_age_s) + " ago" : "—"}</div></div>
      <div class="kpi"><div class="lbl">Tool Heartbeat</div><div class="val" style="font-size:15px">${hbVal} ${hbPill}</div><div class="meta">${hb && hb.age_s != null ? "Log age: " + fmtAge(hb.age_s) : "State: " + esc(run.vm_state)}</div></div>
      <div class="kpi"><div class="lbl">Verifier Gates</div><div class="val" style="font-size:16px">${vOkPill} <span class="pill pill-warn">${sum.n_warnings||0} warn</span></div><div class="meta">Pivotal: ${pivPass}/${piv.length} pass (${sum.n_pivotal_miss||0} miss) · Rollbacks: ${sum.n_rollbacks||0}</div></div>
      <div class="kpi"><div class="lbl">Policy Gate &amp; Claim Tiers</div><div class="val" style="font-size:15px">${pgLabel}</div><div class="meta">${esc(pg.policy_gate_reason || tierTxt)}</div></div>
    </div>

    <div class="card">
      <h2>Verifier Gates &amp; Blockers <span class="pill pill-blue">${esc(sum.verifier_stage || "cal")}</span></h2>
      ${renderVerifyBlock("Pre-Holdout Calibration Verifier (v3_verify_cal_report.json)", dbg.verify_cal, run.job_id + ":vcal")}
      ${(dbg.verify_full && (dbg.verify_full.present || dbg.verify_full.redacted_while_sealed)) ? `<hr style="border:none;border-top:1px solid var(--border);margin:12px 0"/>` + renderVerifyBlock("Post-Unlock Full Verifier (v3_verify_report.json)", dbg.verify_full, run.job_id + ":vfull") : ""}
    </div>

    <div class="card">
      <h2>Pivotal Target Checks <span class="pill ${pivBadgeCls}">${pivPass}/${piv.length} pass${sum.n_pivotal_unknown ? ' · ' + sum.n_pivotal_unknown + ' n/a' : ''}</span></h2>
      <p class="desc">Contractual pivotal calibration anchors from verifier metrics and <code>output/pivotal_target_checks.json</code>. Missed targets appear first.</p>
      ${piv.length ? `<div class="scroll-tbl" data-scroll-key="dbg-piv"><table>
        <thead><tr><th>Status</th><th>Target ID</th><th class="num">Observed</th><th class="num">Modeled (95% CI)</th><th class="num">Abs Err / Tol</th><th>CI Covers</th><th>Affected Claims</th></tr></thead>
        <tbody>${piv.map(p => `<tr>
          <td>${p.passed === true ? '<span class="pill pill-ok">PASS</span>' : (p.passed === false ? '<span class="pill pill-bad">MISS</span>' : '<span class="pill pill-gray">N/A</span>')}</td>
          <td><b><code>${esc(p.target_id)}</code></b>${p.units ? `<div style="font-size:10.5px;color:#64748b">${esc(p.units)}</div>` : ""}</td>
          <td class="num"><b>${fmt(p.observed, 3)}</b></td>
          <td class="num">${fmt(p.modeled, 3)}${p.ci_low!=null&&p.ci_high!=null?`<div style="font-size:10.5px;color:#64748b">[${fmt(p.ci_low,3)}, ${fmt(p.ci_high,3)}]</div>`:""}</td>
          <td class="num"><b>${fmt(p.abs_error, 3)}</b> / ${fmt(p.max_abs_error, 3)}</td>
          <td>${p.ci_covers_anchor === true ? '<span class="pill pill-ok">YES</span>' : (p.ci_covers_anchor === false ? '<span class="pill pill-bad">NO</span>' : '—')}</td>
          <td>${(p.claims||[]).map(c => `<span class="col-chip">${esc(c)}</span>`).join("") || "—"}</td>
        </tr>`).join("")}</tbody>
      </table></div>` : `<div style="color:#64748b;font-size:12.5px">No pivotal target checks written yet.</div>`}
    </div>

    <div class="grid-2">
      <div class="card" style="margin-bottom:0">
        <h2>Critic HIGH Findings <span class="pill ${sum.n_critic_high ? 'pill-warn' : 'pill-ok'}">${sum.n_critic_high||crits.length}</span></h2>
        <p class="desc">Pre-policy visual/mechanistic critics, open claim-review findings${run.seal_status==='unlocked'||run.seal_status==='not_configured'||run.seal_status==='literature_only'?', and cross-model critique':''}.</p>
        ${crits.length ? `<div class="scroll-tbl" data-scroll-key="dbg-crit"><table>
          <thead><tr><th>Source</th><th>Impact / Axis</th><th>Summary &amp; Affected Claims</th></tr></thead>
          <tbody>${crits.map(c => `<tr>
            <td><b>${esc(c.source)}</b><div><span class="pill pill-bad">${esc(c.severity)}</span> ${c.id ? `<span class="col-chip">${esc(c.id)}</span>` : ""}</div></td>
            <td style="font-size:11.5px">${esc(c.decision_impact || c.verdict || "—")}${c.axis ? `<div style="color:#64748b">${esc(c.axis)}</div>` : ""}</td>
            <td style="font-size:12px">${esc(c.summary)}${(c.affected_claims||[]).length ? `<div style="margin-top:3px">${c.affected_claims.map(x => `<span class="col-chip">${esc(x)}</span>`).join("")}</div>` : ""}</td>
          </tr>`).join("")}</tbody>
        </table></div>` : `<div style="color:#64748b;font-size:12.5px">No HIGH critic findings logged yet.</div>`}
      </div>
      <div class="card" style="margin-bottom:0">
        <h2>Gate &amp; Repair Decisions <span class="pill pill-blue">${decs.length}</span></h2>
        <p class="desc">Host orchestrator keep/rollback/gate trail from <code>decision_trace.jsonl(.gz)</code> (claim tiers: ${esc(tierTxt)}).</p>
        ${decs.length ? `<div class="scroll-tbl" data-scroll-key="dbg-dec"><table>
          <thead><tr><th>Gate</th><th>Decision</th><th>Reason &amp; Delta</th><th class="num">Elapsed / Cost</th></tr></thead>
          <tbody>${decs.slice().reverse().map(d => {
            const decLow = String(d.decision||"").toLowerCase();
            const dCls = decLow.includes("keep") || decLow.includes("admit") || decLow.includes("pass") ? "pill-ok" : (decLow.includes("rollback") || decLow.includes("block") || decLow.includes("fail") ? "pill-bad" : "pill-warn");
            return `<tr>
              <td><b><code>${esc(d.gate)}</code></b><div style="font-size:10.5px;color:#64748b">${esc(d.ts)}</div></td>
              <td><span class="pill ${dCls}">${esc(d.decision)}</span></td>
              <td style="font-size:11.5px"><b>${esc(d.reason)}</b>${d.detail ? `<div style="color:#475569">${esc(d.detail)}</div>` : ""}</td>
              <td class="num" style="white-space:nowrap">${d.elapsed_s != null ? (d.elapsed_s/3600).toFixed(2)+"h" : "—"}${d.total_cost_usd != null ? `<div style="font-size:10.5px;color:#64748b">$${fmt(d.total_cost_usd,2)}</div>` : ""}</td>
            </tr>`;
          }).join("")}</tbody>
        </table></div>` : `<div style="color:#64748b;font-size:12.5px">No orchestrator gate decisions recorded yet.</div>`}
      </div>
    </div>

    <div class="card">
      <h2>Live Activity Tail <span class="pill pill-gray">${(act.recent_events||[]).length} recent events</span>${tailNotice}</h2>
      <p class="desc">Last ${(act.recent_events||[]).length} non-heartbeat events from <code>${esc(act.active_log || "active log")}</code> (tail-bounded read; secrets redacted).</p>
      ${(act.recent_events||[]).length ? `<div class="console-tail" id="dbg-console" data-scroll-key="dbg-console">${act.recent_events.map(ev => `<div class="ev-row"><span class="ev-tag ${esc(ev.kind)}">${esc(ev.kind)}</span><span>${esc(ev.text)}</span></div>`).join("")}</div>` : `<div style="color:#64748b;font-size:12.5px">${act.tail_truncated ? "Compressed log exceeded tail scan cap; inspect raw log on disk." : "No stage log events available yet."}</div>`}
    </div>`;
  pane.querySelectorAll("details[data-det-key]").forEach(el => {
    el.addEventListener("toggle", () => { openDetailsState[el.getAttribute("data-det-key")] = el.open; });
  });
}

function makePriorTensionSVG(params){
  const arr = Array.isArray(params) ? params : [];
  const valid = arr.filter(p => p && typeof p === "object" && typeof p.z_shift === "number" && Number.isFinite(p.z_shift));
  if (!valid.length) return `<div style="padding:18px;color:#64748b;font-size:12.5px">No prior-vs-posterior z-shift values available yet.</div>`;
  const rows = valid.slice(0, 20);
  const W = 820, rowH = 26, pad = { l: 210, r: 74, t: 24, b: 30 };
  const H = Math.max(120, pad.t + pad.b + rows.length * rowH);
  const iw = W - pad.l - pad.r;
  const maxVal = Math.max(3.2, arrMax(rows.map(r => Math.min(r.z_shift, 12)), 3.2) * 1.12);
  const sx = v => pad.l + (Math.min(Math.max(0, Number(v)), maxVal) / maxVal) * iw;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:${Math.min(560, H)}px;display:block">`;
  for (let i = 0; i <= 4; i++) {
    const tv = (i / 4) * maxVal, xx = sx(tv);
    svg += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H-pad.b}" stroke="#e2e8f0"/>`;
    svg += `<text x="${xx.toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="10" fill="#64748b">${tv.toFixed(1)}</text>`;
  }
  const refs = [{ z: 1.5, col: "#d97706", lbl: "z=1.5 shift" }, { z: 2.5, col: "#dc2626", lbl: "z=2.5 tension" }];
  refs.forEach(rf => {
    if (rf.z <= maxVal) {
      const rx = sx(rf.z);
      svg += `<line x1="${rx.toFixed(1)}" y1="${pad.t}" x2="${rx.toFixed(1)}" y2="${H-pad.b}" stroke="${rf.col}" stroke-dasharray="5,4" stroke-width="1.5"/>`;
      svg += `<text x="${rx.toFixed(1)}" y="${pad.t-6}" text-anchor="middle" font-size="10" font-weight="700" fill="${rf.col}">${esc(rf.lbl)}</text>`;
    }
  });
  rows.forEach((p, idx) => {
    const cy = pad.t + idx * rowH + rowH / 2;
    const z = p.z_shift;
    const clipped = z > maxVal;
    const col = p.prior_posterior_tension || z > 2.5 ? "#dc2626" : (z > 1.5 ? "#d97706" : "#2563eb");
    const bw = Math.max(2, sx(z) - pad.l);
    const nm = String(p.name ?? "param");
    const lbl = p.hypothesis ? `${nm} [${p.hypothesis}]` : nm;
    const tipLines = [
      { text: lbl, bold: true },
      `|z_shift|: ${fmt(z, 3)}${clipped ? " (bar clipped)" : ""}`,
      typeof p.outside_prior_95_frac === "number" ? `Outside prior 95% CI: ${fmtPct(p.outside_prior_95_frac)}` : "",
      Array.isArray(p.prior_95ci) && p.prior_95ci.length === 2 ? `Prior 95% CI: [${fmtSig(p.prior_95ci[0])}, ${fmtSig(p.prior_95ci[1])}]` : "",
      Array.isArray(p.post_95ci) && p.post_95ci.length === 2 ? `Post 95% CI: [${fmtSig(p.post_95ci[0])}, ${fmtSig(p.post_95ci[1])}]` : "",
      typeof p.sd_contraction === "number" ? `SD contraction: ${fmtPct(p.sd_contraction)}` : "",
      `Classification: ${String(p.identifiability || "unknown")}`,
    ].filter(Boolean);
    const tid = addTip(tipLines);
    const valTxt = z >= 99 ? "&gt;99" : esc(fmt(z, 2)) + (clipped ? "&#x2192;" : "");
    svg += `<text x="${pad.l-8}" y="${cy+4}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">${esc(lbl.slice(0, 30))}</text>`;
    svg += `<rect x="${pad.l}" y="${(cy-8).toFixed(1)}" width="${bw.toFixed(1)}" height="16" rx="3" fill="${col}" fill-opacity="0.82" data-tip-idx="${tid}" style="cursor:pointer"/>`;
    svg += `<text x="${(pad.l + bw + 6).toFixed(1)}" y="${cy+4}" font-size="10.5" font-weight="700" fill="${col}">${valTxt}</text>`;
  });
  svg += `<text x="${pad.l + iw/2}" y="${H-1}" text-anchor="middle" font-size="10.5" fill="#475569">Prior-to-Posterior Location Shift |z_shift| = |post_mean - prior_mean| / prior_sd</text>`;
  return svg + `</svg>`;
}

function renderRigorView(run){
  const rig = (run && typeof run.scientific_rigor === "object" && run.scientific_rigor) ? run.scientific_rigor : {};
  const isSealed = rig.allow_holdout !== true || rig.unlocked_sections_redacted !== false;
  const sum = rig.summary || {};
  const bi = rig.burnin || {};
  const dt = rig.dt_halving || {};
  const pt = rig.prior_tension || {};
  const ptParams = Array.isArray(pt.parameters) ? pt.parameters.filter(p => p && typeof p === "object") : [];
  const po = rig.parameter_ordering || {};
  const sw = rig.contracted_sweeps || {};
  const prov = isSealed ? null : rig.provenance;
  const hd = isSealed ? null : rig.holdout_decomposition;
  const vg = isSealed ? null : rig.validation_guard;
  const pane = document.getElementById("subview-pane");

  const stPill = st => {
    if (st === "pass" || st === "clean") return '<span class="pill pill-ok">PASS</span>';
    if (st === "exempt") return '<span class="pill pill-warn">EXEMPT</span>';
    if (st === "unverified") return '<span class="pill pill-warn">UNVERIFIED</span>';
    if (st === "falsified") return '<span class="pill pill-bad">FALSIFIED</span>';
    if (st === "fail" || st === "violation" || st === "error") return '<span class="pill pill-bad">FAIL</span>';
    if (st === "sealed") return '<span class="pill pill-blue">SEALED</span>';
    return '<span class="pill pill-gray">N/A</span>';
  };
  const tensPill = (sum.n_tension_high || 0) > 0
    ? `<span class="pill pill-bad">${sum.n_tension_high} HIGH</span>`
    : ((sum.n_tension_moderate || 0) > 0 ? `<span class="pill pill-warn">${sum.n_tension_moderate} MOD</span>` : (pt.present ? '<span class="pill pill-ok">ALIGNED</span>' : '<span class="pill pill-gray">N/A</span>'));

  const kpi6Status = isSealed
    ? "sealed"
    : (sum.validation_guard_status === "violation" || sum.validation_guard_status === "error"
      ? sum.validation_guard_status
      : (sum.holdout_decomp_status && sum.holdout_decomp_status !== "missing" ? sum.holdout_decomp_status : sum.validation_guard_status));

  const unlockedHtml = isSealed
    ? `<div class="card">
         <h2>4. Post-Unlock Provenance, Holdout Decomposition &amp; Validation Guard <span class="pill pill-blue">SEALED</span></h2>
         <div class="note-box"><b>Holdout seal active:</b> Fixed-parameter provenance (<code>output/model_spec.yaml</code>), program-conditioned holdout error decomposition (<code>output/holdout_eval.json</code>), zero-refit <code>post_hoc_achievability</code>, and failed-validation headline ICER checks (<code>publication_brief.md</code>) are strictly withheld until Stage 2b unlock.</div>
       </div>`
    : `<div class="card">
         <h2>4. Fixed-vs-Calibrated Provenance &amp; Base Topology Rationale <span class="pill ${prov && prov.present ? 'pill-ok' : 'pill-gray'}">${prov ? (prov.n_fixed || 0) + ' fixed' : 'N/A'}</span></h2>
         <p class="desc">Explicit fixed structural constants and model-topology justification extracted from <code>output/model_spec.yaml</code>.</p>
         ${prov && prov.base_topology_rationale ? `<div class="note-box" style="margin-top:0;margin-bottom:12px"><b>Base Topology Rationale:</b> ${esc(prov.base_topology_rationale)}</div>` : `<div style="color:#64748b;font-size:12.5px;margin-bottom:10px">No <code>base_topology_rationale</code> recorded in <code>model_spec.yaml</code>.</div>`}
         ${prov && Array.isArray(prov.fixed_parameters) && prov.fixed_parameters.length ? `<div class="scroll-tbl" data-scroll-key="rig-fixed"><table>
           <thead><tr><th>Fixed Parameter</th><th class="num">Value</th><th>Source</th><th>Rationale</th></tr></thead>
           <tbody>${prov.fixed_parameters.map(f => `<tr><td><b><code>${esc(f.name)}</code></b></td><td class="num">${f.value != null ? esc(String(f.value)) : "—"}</td><td style="font-size:11.5px">${esc(f.source || "—")}</td><td style="font-size:11.5px;color:#334155">${esc(f.rationale || "—")}</td></tr>`).join("")}</tbody>
         </table></div>` : `<div style="color:#64748b;font-size:12.5px">No <code>fixed_parameters</code> table recorded yet.</div>`}
       </div>
       <div class="grid-2">
         <div class="card" style="margin-bottom:0">
           <h2>5A. Program-Conditioned Holdout Error Decomposition ${stPill(sum.holdout_decomp_status)}</h2>
           <p class="desc">Separates exogenous programmatic shift error from underlying structural dynamics error (<code>output/holdout_eval.json</code>) plus zero-refit <code>post_hoc_achievability</code>.</p>
           ${hd && hd.present ? `
             <div class="metric-chips">
               ${hd.mode ? `<span class="metric-chip"><span style="color:#64748b">Mode:</span> <b>${esc(hd.mode)}</b></span>` : ""}
               <span class="metric-chip"><span style="color:#64748b">Programmatic Shift Err:</span> <b>${hd.programmatic_shift_error != null ? fmt(hd.programmatic_shift_error, 4) : "—"}</b></span>
               <span class="metric-chip"><span style="color:#64748b">Structural Dynamics Err:</span> <b>${hd.structural_dynamics_error != null ? fmt(hd.structural_dynamics_error, 4) : "—"}</b></span>
               ${hd.structure_falsified != null ? `<span class="metric-chip"><span style="color:#64748b">Structure Falsified:</span> <b class="${hd.structure_falsified ? 'diag-bad' : ''}">${hd.structure_falsified ? 'YES' : 'NO'}</b></span>` : ""}
             </div>
             ${hd.programmatic_shift_error_detail ? `<div style="font-size:12px;color:#475569;margin-bottom:6px"><b>Programmatic note:</b> ${esc(hd.programmatic_shift_error_detail)}</div>` : ""}
             ${hd.interpretation ? `<div class="note-box" style="margin-top:6px">${esc(hd.interpretation)}</div>` : ""}
             ${Array.isArray(hd.post_hoc_achievability_summary) && hd.post_hoc_achievability_summary.length ? `<div style="margin-top:10px"><div style="font-size:12px;font-weight:700;margin-bottom:4px">Zero-Refit <code>post_hoc_achievability</code> Diagnostic</div><div class="scroll-tbl" data-scroll-key="rig-pha" style="max-height:220px"><table><thead><tr><th>Field</th><th>Value</th></tr></thead><tbody>${hd.post_hoc_achievability_summary.map(r => `<tr><td><code>${esc(r.key)}</code></td><td style="font-size:11.5px;word-break:break-word">${esc(r.value)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}
           ` : `<div style="color:#64748b;font-size:12.5px">No post-unlock holdout decomposition recorded yet.</div>`}
         </div>
         <div class="card" style="margin-bottom:0">
           <h2>5B. Claim-Tiering &amp; Failed-Validation ICER Guard ${stPill(sum.validation_guard_status)}</h2>
           <p class="desc">Enforces honest withholding and suppression of headline modeled ICER tables when external validity fails (<code>claim_review.json</code> &amp; <code>publication_brief.md</code>).</p>
           ${vg && vg.present ? `
             <div class="metric-chips">
               <span class="metric-chip"><span style="color:#64748b">Study Admission:</span> <b>${esc(vg.study_admission || "—")}</b></span>
               <span class="metric-chip"><span style="color:#64748b">Claims Withheld:</span> <b>${vg.all_policy_claims_withheld === true ? "YES" : (vg.all_policy_claims_withheld === false ? "NO" : "—")}</b></span>
               <span class="metric-chip"><span style="color:#64748b">Headline ICER Guard:</span> ${vg.headline_icer_clean === true ? '<span class="pill pill-ok">CLEAN</span>' : (vg.headline_icer_clean === false ? '<span class="pill pill-bad">VIOLATION</span>' : '<span class="pill pill-gray">N/A</span>')}</span>
               <span class="metric-chip"><span style="color:#64748b">Withheld-Claim Guard:</span> ${vg.withheld_breach_clean === true ? '<span class="pill pill-ok">CLEAN</span>' : (vg.withheld_breach_clean === false ? '<span class="pill pill-bad">BREACH</span>' : '<span class="pill pill-gray">N/A</span>')}</span>
             </div>
             ${Array.isArray(vg.honesty_issues) && vg.honesty_issues.length ? `<ul class="fail-list">${vg.honesty_issues.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : (vg.headline_icer_clean === true ? `<div style="font-size:12px;color:#166534;margin-top:8px">Zero publication-brief honesty or headline-ICER violations detected.</div>` : `<div style="font-size:12px;color:#64748b;margin-top:8px">Publication brief not present yet — honesty check pending.</div>`)}
           ` : `<div style="color:#64748b;font-size:12.5px">No post-unlock claim review or publication brief generated yet.</div>`}
         </div>
       </div>`;

  pane.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Burn-In Equilibrium</div><div class="val" style="font-size:16px">${stPill(sum.burnin_status)}</div><div class="meta">Max drift: ${bi.max_rel_drift != null ? fmtPct(bi.max_rel_drift) : "—"}${bi.cycle_averaged ? " · cycle-avg" : ""}</div></div>
      <div class="kpi"><div class="lbl">dt-Halving Invariance</div><div class="val" style="font-size:16px">${stPill(sum.dt_halving_status)}</div><div class="meta">Max rel diff: ${dt.max_rel_diff != null ? fmtPct(dt.max_rel_diff) : "—"}</div></div>
      <div class="kpi"><div class="lbl">Prior-Posterior Tension</div><div class="val" style="font-size:16px">${tensPill}</div><div class="meta">Max |z|: ${pt.max_z_shift != null ? fmt(pt.max_z_shift, 2) : "—"} · ${pt.n_total || 0} params</div></div>
      <div class="kpi"><div class="lbl">Physical Ordering</div><div class="val" style="font-size:16px">${stPill(sum.ordering_status)}</div><div class="meta">${po.n_constraints || 0} constraint(s)${po.n_violated ? " · " + po.n_violated + " violated" : ""}</div></div>
      <div class="kpi"><div class="lbl">Contracted Sweeps</div><div class="val" style="font-size:16px">${stPill(sum.sweeps_status)}</div><div class="meta">${(sw.declared || []).length} declared${(sw.zero_variance_hits || []).length ? " · " + sw.zero_variance_hits.length + " zero-var" : ""}</div></div>
      <div class="kpi"><div class="lbl">Holdout &amp; ICER Guard</div><div class="val" style="font-size:16px">${stPill(kpi6Status)}</div><div class="meta">${isSealed ? "Hidden while sealed" : "Unlocked audit active"}</div></div>
    </div>

    <div class="grid-2">
      <div class="card" style="margin-bottom:0">
        <h2>1A. Burn-In Equilibrium &amp; Stationarity ${stPill(sum.burnin_status)}</h2>
        <p class="desc">End-of-burn-in equilibrium audit at production timestep <code>dt</code> (supports cycle-averaged periodic limit cycles).</p>
        ${bi.present ? `
          <div class="metric-chips">
            <span class="metric-chip"><span style="color:#64748b">Max Drift:</span> <b>${bi.max_rel_drift != null ? fmtPct(bi.max_rel_drift) : "—"}</b> (tol ${fmtPct(bi.tol != null ? bi.tol : 0.05)})</span>
            <span class="metric-chip"><span style="color:#64748b">dt Match:</span> <b>${bi.dt_matches_prod === true ? "YES" : (bi.dt_matches_prod === false ? "NO" : "—")}</b></span>
            ${bi.dt_prod != null ? `<span class="metric-chip"><span style="color:#64748b">dt_prod:</span> <b>${fmtSig(bi.dt_prod)}</b></span>` : ""}
            ${bi.cycle_averaged ? `<span class="metric-chip"><span class="pill pill-blue">Cycle-Averaged</span></span>` : ""}
          </div>
          ${bi.non_stationary_justified ? `<div class="warn-banner" style="margin-bottom:10px"><b>Non-Stationary Baseline Exempted:</b> ${esc(bi.non_stationary_justification)}</div>` : ""}
          ${Array.isArray(bi.audit_issues) && bi.audit_issues.length ? `<ul class="fail-list" style="margin-bottom:8px">${bi.audit_issues.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
          ${bi.note ? `<div style="font-size:12px;color:#475569;margin-bottom:8px">${esc(bi.note)}</div>` : ""}
          ${Array.isArray(bi.per_metric) && bi.per_metric.length ? `<div class="scroll-tbl" data-scroll-key="rig-bi"><table>
            <thead><tr><th>Metric</th><th class="num">Rel Drift</th><th class="num">Start → End</th><th>Mode</th><th>Status</th></tr></thead>
            <tbody>${bi.per_metric.map(m => `<tr>
              <td><b>${esc(m.metric)}</b>${m.hypothesis ? ` <span class="pill pill-gray">${esc(m.hypothesis)}</span>` : ""}</td>
              <td class="num"><b>${m.rel_drift != null ? fmtPct(m.rel_drift) : "—"}</b>${m.raw_rel_drift != null && m.cycle_averaged ? `<div style="font-size:10.5px;color:#64748b">raw ${fmtPct(m.raw_rel_drift)}</div>` : ""}</td>
              <td class="num" style="font-size:11.5px">${fmtSig(m.start)} → ${fmtSig(m.end)}</td>
              <td>${m.cycle_averaged ? `<span class="pill pill-blue">${esc(m.n_cycles || "?")}x ${m.cycle_period_years != null ? esc(m.cycle_period_years) + "y" : "cycle"}</span>` : '<span class="pill pill-gray">pointwise</span>'}</td>
              <td>${m.passed === true ? '<span class="pill pill-ok">PASS</span>' : (m.passed === false ? '<span class="pill pill-bad">FAIL</span>' : '—')}</td>
            </tr>`).join("")}</tbody>
          </table></div>` : ""}
        ` : `<div style="color:#64748b;font-size:12.5px">No <code>burnin_equilibrium</code> block found in <code>calibration.json</code>.</div>`}
      </div>
      <div class="card" style="margin-bottom:0">
        <h2>1B. Timestep-Halving Invariance (<code>dt</code> vs <code>dt/2</code>) ${stPill(sum.dt_halving_status)}</h2>
        <p class="desc">Numerical convergence check comparing production timestep against half-step integration.</p>
        ${dt.present ? `
          <div class="metric-chips">
            <span class="metric-chip"><span style="color:#64748b">Max Rel Diff:</span> <b>${dt.max_rel_diff != null ? fmtPct(dt.max_rel_diff) : "—"}</b></span>
            ${dt.dt_base != null ? `<span class="metric-chip"><span style="color:#64748b">dt_base:</span> <b>${fmtSig(dt.dt_base)}</b></span>` : ""}
            ${dt.dt_half != null ? `<span class="metric-chip"><span style="color:#64748b">dt_half:</span> <b>${fmtSig(dt.dt_half)}</b></span>` : ""}
            ${dt.rtol != null ? `<span class="metric-chip"><span style="color:#64748b">rtol:</span> <b>${fmtPct(dt.rtol)}</b></span>` : ""}
          </div>
          ${Array.isArray(dt.audit_issues) && dt.audit_issues.length ? `<ul class="fail-list" style="margin-bottom:8px">${dt.audit_issues.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
          ${Array.isArray(dt.per_metric) && dt.per_metric.length ? `<div class="scroll-tbl" data-scroll-key="rig-dt"><table>
            <thead><tr><th>Metric</th><th class="num">Base (dt)</th><th class="num">Half (dt/2)</th><th class="num">Rel Diff</th><th>Status</th></tr></thead>
            <tbody>${dt.per_metric.map(m => `<tr>
              <td><b>${esc(m.metric)}</b></td>
              <td class="num">${fmtSig(m.base)}</td>
              <td class="num">${fmtSig(m.half)}</td>
              <td class="num"><b>${m.rel_diff != null ? fmtPct(m.rel_diff) : "—"}</b></td>
              <td>${m.passed === true ? '<span class="pill pill-ok">PASS</span>' : (m.passed === false ? '<span class="pill pill-bad">FAIL</span>' : '—')}</td>
            </tr>`).join("")}</tbody>
          </table></div>` : ""}
        ` : `<div style="color:#64748b;font-size:12.5px">No <code>numerical_integrity</code> dt-halving audit recorded yet.</div>`}
      </div>
    </div>

    <div class="card">
      <h2>2. Prior-vs-Posterior Location Tension (<code>|z_shift|</code> &amp; Outside-Prior-95% Mass) <span style="display:inline-flex;gap:8px;align-items:center">${tensPill}${ptParams.length ? '<button class="dl-btn" id="rig-dl-tension">Download SVG</button>' : ''}</span></h2>
      <p class="desc">Distinguishes genuinely data-informed location shifts from prior-dominated parameters; flags <code>|z_shift| &gt; 2.5</code> or <code>&gt;50%</code> posterior mass outside the prior 95% interval.</p>
      <div class="svg-wrap" id="rig-tension-svg">${makePriorTensionSVG(ptParams)}</div>
      ${ptParams.length ? `<div class="scroll-tbl" data-scroll-key="rig-tens" style="margin-top:12px"><table>
        <thead><tr><th>Parameter</th><th>Prior 95% CI</th><th>Post Median [95% CI]</th><th class="num">|z_shift|</th><th class="num">Out Prior 95%</th><th class="num">SD Contr.</th><th>Status</th></tr></thead>
        <tbody>${ptParams.map(p => `<tr>
          <td><b><code>${esc(String(p.name ?? "param"))}</code></b>${p.hypothesis ? ` <span class="pill pill-gray">${esc(p.hypothesis)}</span>` : ""}${p.source ? `<div style="font-size:10.5px;color:#64748b">${esc(p.source)}</div>` : ""}</td>
          <td style="font-size:11.5px">${Array.isArray(p.prior_95ci) && p.prior_95ci.length === 2 ? `[${fmtSig(p.prior_95ci[0])}, ${fmtSig(p.prior_95ci[1])}]` : "—"}</td>
          <td style="font-size:11.5px"><b>${fmtSig(p.post_median)}</b>${Array.isArray(p.post_95ci) && p.post_95ci.length === 2 ? ` [${fmtSig(p.post_95ci[0])}, ${fmtSig(p.post_95ci[1])}]` : ""}</td>
          <td class="num ${p.prior_posterior_tension ? 'diag-bad' : (typeof p.z_shift === 'number' && p.z_shift > 1.5 ? 'diag-warn' : '')}">${typeof p.z_shift === 'number' && Number.isFinite(p.z_shift) ? fmt(p.z_shift, 2) : "—"}</td>
          <td class="num ${typeof p.outside_prior_95_frac === 'number' && p.outside_prior_95_frac > 0.5 ? 'diag-bad' : ''}">${typeof p.outside_prior_95_frac === 'number' ? fmtPct(p.outside_prior_95_frac) : "—"}</td>
          <td class="num">${typeof p.sd_contraction === 'number' ? fmtPct(p.sd_contraction) : "—"}</td>
          <td>${p.prior_posterior_tension ? '<span class="pill pill-bad">TENSION</span>' : '<span class="pill pill-gray">' + esc(p.identifiability || "unknown") + '</span>'}${p.mislabeled_prior_dominated ? ' <span class="pill pill-warn">MISLABELED PD</span>' : ''}</td>
        </tr>`).join("")}</tbody>
      </table></div>` : ""}
    </div>

    <div class="grid-2">
      <div class="card" style="margin-bottom:0">
        <h2>3A. Physical &amp; Biological Parameter Ordering ${stPill(sum.ordering_status)}</h2>
        <p class="desc">Declarative inequality constraints verified across frozen posterior draws and medians.</p>
        ${Array.isArray(po.declared_constraints) && po.declared_constraints.length ? `<div style="margin-bottom:8px;font-size:12px"><b>Contract-declared:</b> ${po.declared_constraints.map(c => `<span class="col-chip">${esc(c)}</span>`).join(" ")}</div>` : ""}
        ${Array.isArray(po.verifier_violations) && po.verifier_violations.length ? `<ul class="fail-list" style="margin-bottom:8px">${po.verifier_violations.map(v => `<li>${esc(v)}</li>`).join("")}</ul>` : ""}
        ${Array.isArray(po.missing_parameters) && po.missing_parameters.length ? `<div class="warn-banner" style="margin-bottom:8px">Missing parameter(s): ${po.missing_parameters.map(x => `<code>${esc(x)}</code>`).join(", ")}</div>` : ""}
        ${Array.isArray(po.constraints) && po.constraints.length ? `<div class="scroll-tbl" data-scroll-key="rig-ord"><table>
          <thead><tr><th>Constraint</th><th class="num">Violations</th><th class="num">Min Margin</th><th>Status</th></tr></thead>
          <tbody>${po.constraints.map(c => `<tr>
            <td><b><code>${esc(c.constraint)}</code></b>${c.hypothesis ? ` <span class="pill pill-gray">${esc(c.hypothesis)}</span>` : ""}</td>
            <td class="num ${c.passed === false ? 'diag-bad' : ''}">${c.violation_count != null ? c.violation_count : "—"}${c.violation_frac != null ? ` (${fmtPct(c.violation_frac)})` : ""}</td>
            <td class="num">${fmtSig(c.min_margin)}</td>
            <td>${c.passed === true ? '<span class="pill pill-ok">PASS</span>' : (c.passed === false ? '<span class="pill pill-bad">FAIL</span>' : '—')}</td>
          </tr>`).join("")}</tbody>
        </table></div>` : (!(Array.isArray(po.declared_constraints) && po.declared_constraints.length) ? `<div style="color:#64748b;font-size:12.5px">No physical ordering constraints declared or logged.</div>` : "")}
      </div>
      <div class="card" style="margin-bottom:0">
        <h2>3B. Contracted Uncertainty Sweeps &amp; Variance Audit ${stPill(sum.sweeps_status)}</h2>
        <p class="desc">Ensures contract-declared sensitivity/PSA sweeps retain nonzero draw variance (zero silent pinning).</p>
        ${Array.isArray(sw.zero_variance_hits) && sw.zero_variance_hits.length ? `<ul class="fail-list" style="margin-bottom:8px">${sw.zero_variance_hits.map(v => `<li>${esc(v)}</li>`).join("")}</ul>` : ""}
        ${Array.isArray(sw.declared) && sw.declared.length ? `<div class="scroll-tbl" data-scroll-key="rig-sw"><table>
          <thead><tr><th>Parameter</th><th class="num">Declared Range</th><th>Source</th></tr></thead>
          <tbody>${sw.declared.map(s => `<tr><td><b><code>${esc(s.name)}</code></b></td><td class="num">${s.low != null && s.high != null ? `[${fmtSig(s.low)}, ${fmtSig(s.high)}]` : "non-degenerate"}</td><td style="font-size:11.5px;color:#64748b">${esc(s.source)}</td></tr>`).join("")}</tbody>
        </table></div>` : `<div style="color:#64748b;font-size:12.5px">No contracted uncertainty sweeps declared in contract YAML.</div>`}
        ${(Array.isArray(sw.stage1_contracted) && sw.stage1_contracted.length) || (Array.isArray(sw.stage1_uncontracted) && sw.stage1_uncontracted.length) ? `<div style="margin-top:10px;font-size:12px"><b>Stage-1 Trial Anchoring:</b> ${(sw.stage1_contracted || []).map(x => `<span class="pill pill-ok" style="margin:2px">${esc(x)} (contracted)</span>`).join("")} ${(sw.stage1_uncontracted || []).map(x => `<span class="pill pill-warn" style="margin:2px">${esc(x)} (uncontracted)</span>`).join("")}</div>` : ""}
      </div>
    </div>
    ${unlockedHtml}
  `;
  const dlBtn = document.getElementById("rig-dl-tension");
  if (dlBtn) dlBtn.onclick = () => downloadSvgFrom("rig-tension-svg", `${run.job_id || "run"}_prior_tension.svg`);
}

function renderRun(run){
  _TIPS = [];
  const ens=run.ensemble_stacking||{}, essOv=run.ess_summary?.overall, rhatOv=run.rhat_summary?.overall;
  const ensTxt=Object.entries(ens.weights||{}).map(([k,v])=>`${k} ${(Number(v)*100).toFixed(0)}%`).join(" / ")||"Pending";
  const dsum = run.debug?.summary || {};
  const nBlk = (dsum.n_hard_failures || 0) + (dsum.n_pivotal_miss || 0);
  const dbgBadge = nBlk > 0
    ? ` <span class="pill pill-bad">${dsum.n_hard_failures||0} hard${dsum.n_pivotal_miss ? ' · ' + dsum.n_pivotal_miss + ' miss' : ''}</span>`
    : (dsum.verifier_ok === true ? ' <span class="pill pill-ok">PASS</span>' : (run.vm_state === "running" ? ' <span class="pill pill-warn">LIVE</span>' : ''));
  const postMeta = run.posterior || {};
  const postBadge = postMeta.total_flags > 0 ? ` <span class="pill pill-warn">${postMeta.total_flags} flag</span>` : (postMeta.present ? ` <span class="pill pill-gray">${(postMeta.hypothesis_order||[]).length}H</span>` : "");
  const rigMeta = run.scientific_rigor || {};
  const rigHard = rigMeta.summary?.n_hard_issues || 0;
  const rigWarn = rigMeta.summary?.n_warnings || 0;
  const rigBadge = rigHard > 0
    ? ` <span class="pill pill-bad">${rigHard} fail${rigWarn ? ' · ' + rigWarn + 'w' : ''}</span>`
    : (rigWarn > 0 ? ` <span class="pill pill-warn">${rigWarn} warn</span>` : (rigMeta.present ? ' <span class="pill pill-ok">PASS</span>' : ''));
  const modelCnt = (run.model_sources?.files || []).length;
  const polMeta = run.policy || {};
  const polBadge = polMeta.redacted_while_sealed ? ' <span class="pill pill-blue">SEALED</span>' : (polMeta.present ? ' <span class="pill pill-ok">READY</span>' : '');
  const noticeHtml = deepLinkNotice ? `<div class="warn-banner">${esc(deepLinkNotice)}</div>` : "";
  document.getElementById("app").innerHTML=`${noticeHtml}
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Stage &amp; State</div><div class="val" style="font-size:15px">${esc(run.active_stage)}</div><div class="meta">${esc(run.vm_state)} · ${esc(run.last_sync_local)}</div></div>
      <div class="kpi"><div class="lbl">Elapsed &amp; Cost</div><div class="val">${run.elapsed_hours!=null?run.elapsed_hours+"h":"—"}</div><div class="meta">${run.vm_cost_usd!=null?`VM $${fmt(run.vm_cost_usd,2)} · `:""}LLM $${fmt(run.llm_cost_usd,2)}</div></div>
      <div class="kpi"><div class="lbl">Posterior ESS</div><div class="val">${fmt(essOv,1)} ${essOv!=null?(essOv>=200?'<span class="pill pill-ok">PASS</span>':'<span class="pill pill-warn">LOW</span>'):""}</div><div class="meta">H1: ${fmt(run.ess_summary?.H1,1)} · H2: ${fmt(run.ess_summary?.H2,1)}</div></div>
      <div class="kpi"><div class="lbl">Max R-hat &amp; Dim</div><div class="val">${fmt(rhatOv,4)}</div><div class="meta">${Object.entries(run.param_counts||{}).map(([k,v])=>esc(k)+":"+esc(v)+"D").join(" · ")||"—"}</div></div>
      <div class="kpi"><div class="lbl">Ensemble Split</div><div class="val" style="font-size:16px">${esc(ensTxt)}</div><div class="meta">${esc(ens.ensemble_mode)} · ${esc(ens.stacking_reliability)}</div></div>
      <div class="kpi"><div class="lbl">Holdout Seal</div><div class="val" style="font-size:16px">${esc(run.seal_status)} <span class="pill pill-blue">looks=${run.holdout_looks}</span></div><div class="meta">Holdout &amp; policy hidden while sealed</div></div>
    </div>
    <div class="subtabs">
      <button class="subtab ${currentSubView==='calib'?'active':''}" id="btn-sv-calib">Calibration &amp; Fit</button>
      <button class="subtab ${currentSubView==='posterior'?'active':''}" id="btn-sv-posterior">Posterior &amp; Corner${postBadge}</button>
      <button class="subtab ${currentSubView==='rigor'?'active':''}" id="btn-sv-rigor">Scientific Rigor${rigBadge}</button>
      <button class="subtab ${currentSubView==='data'?'active':''}" id="btn-sv-data">Data View (${run.manifest_file_count||0})</button>
      <button class="subtab ${currentSubView==='model'?'active':''}" id="btn-sv-model">Model Source (${modelCnt})</button>
      <button class="subtab ${currentSubView==='policy'?'active':''}" id="btn-sv-policy">Policy &amp; Brief${polBadge}</button>
      <button class="subtab ${currentSubView==='debug'?'active':''}" id="btn-sv-debug">Live Debug &amp; Blockers${dbgBadge}</button>
    </div>
    <div id="subview-pane"></div>`;
  const bindSv = (id, key) => { const el = document.getElementById(id); if (el) el.onclick = () => { currentSubView = key; syncUrlState(); renderRun(run); }; };
  bindSv("btn-sv-calib", "calib");
  bindSv("btn-sv-posterior", "posterior");
  bindSv("btn-sv-rigor", "rigor");
  bindSv("btn-sv-data", "data");
  bindSv("btn-sv-model", "model");
  bindSv("btn-sv-policy", "policy");
  bindSv("btn-sv-debug", "debug");
  if (currentSubView === "posterior") { renderPosteriorView(run); return; }
  if (currentSubView === "rigor") { renderRigorView(run); return; }
  if (currentSubView === "data") { renderDataView(run); return; }
  if (currentSubView === "model") { renderModelView(run); return; }
  if (currentSubView === "policy") { renderPolicyView(run); return; }
  if (currentSubView === "debug") { renderDebugView(run); return; }
  document.getElementById("subview-pane").innerHTML=`
    <div class="card">
      <h2>1. Fitting Progression Over Time <span class="pill pill-blue">${run.stages.length} stages · ${run.traces.length} SMC/AMIS trajectories</span></h2>
      <div id="stage-timeline"></div>
      <div class="grid-2" style="margin-top:12px;margin-bottom:0">
        <div><div style="font-size:13px;font-weight:700">Tempered SMC (β: 0 → 1 vs Evaluations)</div><div class="legend" id="smc-legend"></div><div class="svg-wrap" id="smc-chart"></div></div>
        <div><div style="font-size:13px;font-weight:700">AMIS ESS Trajectory (Log Scale)</div><div class="legend" id="amis-legend"></div><div class="svg-wrap" id="amis-chart"></div></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card" style="margin-bottom:0"><h2>2A. Data-Stream Likelihood Weighting</h2><div id="lik-weight-bar"></div><div id="lik-weight-table"></div></div>
      <div class="card" style="margin-bottom:0"><h2>2B. Final Model Ensemble Weighting</h2><div id="ens-weight-bars"></div><div id="ens-weight-meta"></div></div>
    </div>
    <div class="card">
      <h2>3. Model Evolution (Prototypes → Full Hypotheses → Stacked Ensemble)</h2>
      <div class="legend"><span class="legend-item"><span class="swatch" style="background:#2563eb"></span>Train WAPE</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>Rolling WAPE</span><span class="legend-item"><span class="swatch" style="background:#dc2626"></span>Persistence Baseline</span></div>
      <div class="svg-wrap" id="model-evol-chart"></div><div class="scroll-tbl" data-scroll-key="evol-tbl" style="margin-top:12px" id="model-evol-table"></div>
    </div>
    <div class="grid-2">
      <div class="card" style="margin-bottom:0"><h2>4A. Collected vs. Fitted Data Audit <span class="pill pill-gray">${run.manifest_file_count||0} manifest files</span></h2><div id="data-audit-table"></div></div>
      <div class="card" style="margin-bottom:0"><h2>4B. Benchmarks, Stage-1 Anchors &amp; Pivotal Targets</h2><div class="scroll-tbl" data-scroll-key="bm-tbl" id="benchmark-table"></div></div>
    </div>
    <div class="card">
      <h2>4C. Hardest-to-Fit Data &amp; Cross-Stream Tension Ranking <span class="pill pill-warn">Data Regularity &amp; Transferability</span></h2>
      <p class="desc">Ranks fitted streams and external benchmarks from highest discrepancy / failed replay to lowest to highlight potential data-reliability issues, model misspecification, or geographic-transferability tensions.</p>
      <div class="scroll-tbl" data-scroll-key="tens-tbl" id="tension-table"></div>
    </div>
    <div class="card">
      <h2>5. All Fitted &amp; Diagnostic Data Streams — Multi-Panel Overview &amp; Calibration Microscope <span style="display:inline-flex;gap:8px;align-items:center"><div class="mode-pills" id="fit-mode-pills"></div><button class="dl-btn" id="fit-dl-svg">Download SVG</button></span></h2>
      <div id="fit-wape-audit"></div>
      <div class="controls" id="fit-role-bar" style="margin-bottom:10px"></div>
      <div class="small-grid" id="small-multiples"></div>
      <div class="controls" id="fit-controls"></div>
      <div id="fit-stream-meta"></div>
      <div class="legend" id="fit-legend"></div>
      <div class="svg-wrap" id="fit-chart"></div>
      <div id="fit-prov-inspector"></div>
      <div class="scroll-tbl" data-scroll-key="fit-tbl" style="margin-top:12px" id="fit-table"></div>
    </div>`;

  const maxSec=arrMax(run.stages.map(s=>s.seconds||0),60);
  document.getElementById("stage-timeline").innerHTML=run.stages.map(s=>`<div class="stage-bar-row"><div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(s.stage)}">${esc(s.stage)}</div><div class="stage-track"><div class="stage-fill" style="width:${Math.max(2,Math.min(100,((s.seconds||0)/maxSec)*100)).toFixed(1)}%;background:${s.active?'#d97706':(s.stage.includes('lab')?'#7c3aed':'#2563eb')}"></div></div><div class="num" style="color:#475569">${((s.seconds||0)/60).toFixed(1)}m · ${s.cost_usd!=null?'$'+s.cost_usd.toFixed(2):'live'}</div></div>`).join("");

  const smcR=run.traces.filter(t=>t.kind==="smc").slice(-6), amisR=run.traces.filter(t=>t.kind==="amis").slice(-8);
  document.getElementById("smc-legend").innerHTML=smcR.map((t,i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(t.label)}</span>`).join("");
  document.getElementById("smc-chart").innerHTML=makeLineChartSVG(smcR.map((t,i)=>({name:t.label,color:COLORS[i%COLORS.length],pts:t.points.map(p=>({x:p.evals,y:p.beta,tipLines:[{text:String(t.label),bold:true},`Temp ${p.temp}: β=${p.beta.toFixed(4)}`,`Acc=${(p.acc*100).toFixed(1)}% · evals=${p.evals}`]}))})),{xLabel:"SMC Evals",ymin:0,ymax:1.05,yRefs:[{y:1,label:"β=1.0",color:"#16a34a"}]});
  document.getElementById("amis-legend").innerHTML=amisR.map((t,i)=>`<span class="legend-item"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${esc(t.label)}</span>`).join("");
  document.getElementById("amis-chart").innerHTML=makeLineChartSVG(amisR.map((t,i)=>({name:t.label,color:COLORS[i%COLORS.length],pts:t.points.map(p=>({x:p.step,y:Math.max(0.8,p.ess),tipLines:[{text:String(t.label),bold:true},`Step ${p.step}: ESS=${p.ess.toFixed(1)}`]}))})),{xLabel:"AMIS Step",logY:true,ymin:0.8,yRefs:[{y:200,label:"ESS=200 gate",color:"#dc2626"},{y:1000,label:"ESS=1000 target",color:"#16a34a"}]});

  const lw=run.likelihood_weights||[];
  if(lw.length){
    document.getElementById("lik-weight-bar").innerHTML=`<div class="bar-stack">`+lw.map((s,i)=>`<div class="bar-seg" style="width:${Math.max(4,s.share_pct)}%;background:${COLORS[i%COLORS.length]}">${s.share_pct>=10?s.share_pct+"%":""}</div>`).join("")+`</div>`;
    document.getElementById("lik-weight-table").innerHTML=`<table><thead><tr><th>Stream</th><th class="num">n_obs</th><th>Transform</th><th class="num">n_eff</th><th class="num">Share</th></tr></thead><tbody>`+lw.map((s,i)=>`<tr><td><span class="swatch" style="background:${COLORS[i%COLORS.length]};margin-right:6px"></span><b>${esc(s.stream)}</b><div style="font-size:11px;color:#64748b">${esc(s.note)}</div></td><td class="num">${s.n_obs}</td><td>${esc(s.transform)}${s.obs_sd!=null?`<div style="font-size:11px;color:#64748b">sd=${s.obs_sd}</div>`:""}</td><td class="num"><b>${s.n_eff_units}</b></td><td class="num"><b>${s.share_pct}%</b></td></tr>`).join("")+`</tbody></table>`;
  }
  document.getElementById("ens-weight-bars").innerHTML=renderWeightBar(ens.weights,"Final Stacking Weights")+renderWeightBar(ens.regularized_weights,"Regularized Weights")+renderWeightBar(ens.pseudo_bma_weights,"Pseudo-BMA Weights");
  const mlpd=ens.member_lpd||{}, bpr=ens.benchmark_pass_rates||{};
  document.getElementById("ens-weight-meta").innerHTML=`<table><thead><tr><th>Member</th><th class="num">Weight</th><th class="num">LPD</th><th class="num">Bench Pass</th></tr></thead><tbody>`+
    Object.keys(ens.weights||mlpd||{}).map(h=>`<tr><td><b>${esc(h)}</b></td><td class="num"><b>${fmtPct(ens.weights?.[h])}</b></td><td class="num">${fmt(mlpd[h],2)}</td><td class="num">${bpr[h]!=null?fmtPct(bpr[h]):"—"}</td></tr>`).join("")+
    `<tr style="background:#f8fafc"><td><b>Stacked</b></td><td class="num">eff_N=${fmt(ens.effective_n_models,2)}</td><td class="num"><b>${fmt(ens.stacked_lpd,2)}</b></td><td class="num">${esc(ens.stacking_reliability)}</td></tr></tbody></table>`+
    (ens.method?`<div class="note-box"><b>Method:</b> ${esc(ens.method)}</div>`:"");

  document.getElementById("model-evol-chart").innerHTML=makeModelEvolutionSVG(run.models);
  document.getElementById("model-evol-table").innerHTML=`<table><thead><tr><th>Model</th><th>Phase</th><th class="num">Train WAPE</th><th class="num">Roll WAPE</th><th class="num">R²</th><th class="num">ESS</th><th class="num">R-hat</th><th class="num">LPD</th><th>Notes</th></tr></thead><tbody>`+
    run.models.map(m=>`<tr style="${m.winner?'background:#eff6ff':''}"><td><b>${esc(m.id)}</b></td><td>${esc(m.phase)}</td><td class="num">${fmt(m.train_wape,3)}</td><td class="num">${fmt(m.rolling_wape,3)}</td><td class="num">${fmt(m.train_r2,3)}</td><td class="num">${fmt(m.ess,1)}</td><td class="num">${fmt(m.rhat,4)}</td><td class="num">${fmt(m.member_lpd,2)}</td><td style="font-size:11.5px">${esc(m.desc)}${(m.failures||[]).map(f=>` <span class="pill pill-warn">${esc(f)}</span>`).join("")}</td></tr>`).join("")+`</tbody></table>`;

  const sp=st=>st==="COLLECTED"?`<span class="pill pill-blue">COLLECTED</span>`:(st==="NONE_COLLECTED"?`<span class="pill pill-warn">NONE</span>`:`<span class="pill pill-gray">${esc(st)}</span>`);
  document.getElementById("data-audit-table").innerHTML=(run.data_audit||[]).length?`<table><thead><tr><th>Category</th><th class="num">Files</th><th>Status</th><th>Details</th></tr></thead><tbody>`+run.data_audit.map(a=>`<tr><td><b>${esc(a.category)}</b></td><td class="num">${a.n_files}</td><td>${sp(a.status)}</td><td style="font-size:11.5px;color:#334155">${esc(a.detail)}</td></tr>`).join("")+`</tbody></table>`:`<div style="color:#64748b">No manifest files found.</div>`;
  document.getElementById("benchmark-table").innerHTML=(run.benchmarks||[]).length?`<table><thead><tr><th>Benchmark / Target</th><th>Role</th><th class="num">Obs</th><th class="num">Stacked</th><th class="num">H1</th><th class="num">H2</th></tr></thead><tbody>`+run.benchmarks.map(b=>`<tr><td><b>${esc(b.label)}</b></td><td><span class="pill ${b.role==='pivotal_target'?'pill-blue':(b.role==='stage1_anchor'?'pill-warn':'pill-gray')}">${esc(b.role||"bench")}</span></td><td class="num"><b>${fmtSig(b.observed)}</b></td><td class="num">${fmtSig(b.stacked_modeled)}</td><td class="num">${fmtSig(b.h1_modeled)} ${b.h1_pass===true?'<span class="pill pill-ok">PASS</span>':(b.h1_pass===false?'<span class="pill pill-bad">FAIL</span>':'')}</td><td class="num">${fmtSig(b.h2_modeled)} ${b.h2_pass===true?'<span class="pill pill-ok">PASS</span>':(b.h2_pass===false?'<span class="pill pill-bad">FAIL</span>':'')}</td></tr>`).join("")+`</tbody></table>`:`<div style="padding:14px;color:#64748b">No benchmark replays logged.</div>`;
  document.getElementById("tension-table").innerHTML=(run.tensions||[]).length?`<table><thead><tr><th>Tension</th><th>Item</th><th>Provenance</th><th>Discrepancy</th><th>Diagnostic</th></tr></thead><tbody>`+run.tensions.map(t=>`<tr><td><span class="pill ${t.severity==='HIGH'?'pill-bad':(t.severity==='MED'?'pill-warn':'pill-ok')}">${esc(t.severity)}</span></td><td><b>${esc(t.item)}</b><div style="font-size:10.5px;color:#64748b">${esc(t.kind)}</div></td><td><span class="pill pill-blue">${esc(t.provenance)}</span></td><td><b>${esc(t.metric_str)}</b></td><td style="font-size:11.5px;color:#334155">${esc(t.note)}</td></tr>`).join("")+`</tbody></table>`:`<div style="padding:14px;color:#64748b">No tension diagnostics computed yet.</div>`;

  const fitSummary = run.fit_summary || [];
  const diagSummary = run.diagnostic_timeseries?.summary || [];
  const summary = [...fitSummary, ...diagSummary];
  const splits=["ALL",...new Set(summary.map(r=>r.split))], metrics=["ALL",...new Set(summary.map(r=>r.metric))];
  const roleOrder = { likelihood_cell: 0, aggregate_train: 1, holdout: 2, rolling: 3, pivotal: 4, diagnostic_timeseries: 5, other: 6 };
  const roleLabels = { ALL: "All Streams", likelihood_cell: "Likelihood / Subnational Cells", aggregate_train: "Aggregate / Train", rolling: "Rolling-Origin", holdout: "Holdout", pivotal: "Pivotal Targets", diagnostic_timeseries: "Diagnostic Time Series (not scored)", other: "Other" };
  const presentRoles = ["ALL", ...[...new Set(summary.map(r => r.role_group || "other"))].sort((a,b)=>(roleOrder[a]??9)-(roleOrder[b]??9))];
  const gridOrder = summary.slice().sort((a,b) => ((roleOrder[a.role_group]??9)-(roleOrder[b.role_group]??9)) || a.id.localeCompare(b.id));
  if (!fitUiByRun[run.job_id]) {
    fitUiByRun[run.job_id] = {role:"ALL",split:"ALL",metric:"ALL",mode:"ts",selectedId:gridOrder[0]?.id||summary[0]?.id||"",selectedPtIdx:-1,showObs:true,showStacked:true,showH1:true,showH2:true,sqrtY:false,logY:false};
  }
  const ui = fitUiByRun[run.job_id];
  if (!presentRoles.includes(ui.role)) ui.role = "ALL";
  if (!splits.includes(ui.split)) ui.split = "ALL";
  if (!metrics.includes(ui.metric)) ui.metric = "ALL";
  if (!["ts","pvo","cal"].includes(ui.mode)) ui.mode = "ts";
  if (!ui.selectedId || !summary.some(r=>r.id===ui.selectedId)) ui.selectedId = gridOrder[0]?.id||summary[0]?.id||"";

  const wapeAuditHost = document.getElementById("fit-wape-audit");
  if (wapeAuditHost) wapeAuditHost.innerHTML = renderWapeAuditBanner(run);

  function drawFit(){
    const modeDefs = [["ts","Time series"],["pvo","Pred vs Obs"],["cal","Calibration"]];
    document.getElementById("fit-mode-pills").innerHTML = modeDefs.map(([k,lbl]) => `<button class="mode-pill ${ui.mode===k?'active':''}" data-fmode="${k}">${lbl}</button>`).join("");
    document.querySelectorAll("#fit-mode-pills [data-fmode]").forEach(b => { b.onclick = () => { ui.mode = b.getAttribute("data-fmode"); drawFit(); }; });

    document.getElementById("fit-role-bar").innerHTML = `<b>View Group:</b> <div class="mode-pills">${presentRoles.map(rg => {
      const cnt = rg === "ALL" ? summary.length : summary.filter(r => (r.role_group||"other") === rg).length;
      return `<button class="mode-pill ${ui.role===rg?'active':''}" data-frole="${esc(rg)}">${esc(roleLabels[rg]||rg)} (${cnt})</button>`;
    }).join("")}</div>`;
    document.querySelectorAll("#fit-role-bar [data-frole]").forEach(b => { b.onclick = () => { ui.role = b.getAttribute("data-frole"); ui.selectedPtIdx = -1; drawFit(); }; });

    const flt=gridOrder.filter(r=>(ui.role==="ALL"||(r.role_group||"other")===ui.role)&&(ui.split==="ALL"||r.split===ui.split)&&(ui.metric==="ALL"||r.metric===ui.metric));
    if(flt.length&&!flt.some(r=>r.id===ui.selectedId)) { ui.selectedId=flt[0].id; ui.selectedPtIdx=-1; }
    document.getElementById("small-multiples").innerHTML=flt.slice(0,24).map(r=>`<div class="mini-card ${r.id===ui.selectedId?'selected':''}" data-mini="${esc(r.id)}"><div class="mini-hdr"><span>${esc(r.metric)} [${esc(r.stratum)}]${r.is_diagnostic?' <span class="pill pill-purple" style="font-size:9.5px;padding:1px 5px">Diag</span>':''}</span><span class="mini-sub">${esc(r.split)} · n=${r.n_obs}</span></div>${makeMiniChartSVG(getSeriesById(run, r.id))}<div class="mini-sub" style="display:flex;justify-content:space-between"><span>WAPE: <b>${fmt(r.wape_stacked,2)}</b></span><span>95% CI: <b class="${r.cov_flagged?'diag-bad':''}">${r.ci_cov!=null?fmtPct(r.ci_cov):"—"}</b>${r.n_out_of_band?` <span style="color:#dc2626">(${r.n_out_of_band} out)</span>`:""}</span></div></div>`).join("");
    document.querySelectorAll("#small-multiples [data-mini]").forEach(el=>{el.onclick=()=>{ui.selectedId=el.getAttribute("data-mini");ui.selectedPtIdx=-1;drawFit();};});

    document.getElementById("fit-controls").innerHTML=`
      <label>Split: <select id="s-sp">${splits.map(s=>`<option value="${esc(s)}" ${s===ui.split?'selected':''}>${esc(s)}</option>`).join("")}</select></label>
      <label>Metric: <select id="s-me">${metrics.map(m=>`<option value="${esc(m)}" ${m===ui.metric?'selected':''}>${esc(m)}</option>`).join("")}</select></label>
      <label>Stream: <select id="s-st">${flt.map(r=>`<option value="${esc(r.id)}" ${r.id===ui.selectedId?'selected':''}>${r.is_diagnostic?'[Diag] ':''}${esc(r.split)} · ${esc(r.metric)} [${esc(r.stratum)}] (n=${r.n_obs})</option>`).join("")}</select></label>
      ${ui.mode==="ts" ? `
        <label><input type="checkbox" id="c-ob" ${ui.showObs?'checked':''}/> Obs</label>
        <label><input type="checkbox" id="c-st" ${ui.showStacked?'checked':''}/> Stacked+CI</label>
        <label><input type="checkbox" id="c-h1" ${ui.showH1?'checked':''}/> H1</label>
        <label><input type="checkbox" id="c-h2" ${ui.showH2?'checked':''}/> H2</label>
        <label><input type="checkbox" id="c-sq" ${ui.sqrtY?'checked':''}/> √Y</label>
        <label><input type="checkbox" id="c-lg" ${ui.logY?'checked':''}/> Log Y</label>
      ` : (ui.mode==="pvo" ? `<label><input type="checkbox" id="c-lg" ${ui.logY?'checked':''}/> Log axes</label>` : `<span class="mini-sub">Pooled across ${flt.filter(r=>!r.is_diagnostic).length} fitted stream(s)</span>`)}`;
    document.getElementById("s-sp").onchange=e=>{ui.split=e.target.value;ui.selectedPtIdx=-1;drawFit();};
    document.getElementById("s-me").onchange=e=>{ui.metric=e.target.value;ui.selectedPtIdx=-1;drawFit();};
    document.getElementById("s-st").onchange=e=>{ui.selectedId=e.target.value;ui.selectedPtIdx=-1;drawFit();};
    const bindChk = (id, key, fn) => { const el = document.getElementById(id); if (el) el.onchange = e => { ui[key] = e.target.checked; if (fn) fn(e.target.checked); drawFit(); }; };
    bindChk("c-ob", "showObs");
    bindChk("c-st", "showStacked");
    bindChk("c-h1", "showH1");
    bindChk("c-h2", "showH2");
    bindChk("c-sq", "sqrtY", v => { if (v) ui.logY = false; });
    bindChk("c-lg", "logY", v => { if (v) ui.sqrtY = false; });

    const fitDlBtn = document.getElementById("fit-dl-svg");
    if (fitDlBtn) {
      fitDlBtn.style.display = (ui.mode === "cal" || !flt.length) ? "none" : "inline-block";
      fitDlBtn.onclick = () => downloadSvgFrom("fit-chart", `${run.job_id}_${ui.mode}_${(ui.selectedId||"fit").replace(/[^a-zA-Z0-9_-]+/g,"_")}.svg`);
    }

    const fitLeg = document.getElementById("fit-legend");
    const fitChart = document.getElementById("fit-chart");
    const fitMeta = document.getElementById("fit-stream-meta");
    const fitProv = document.getElementById("fit-prov-inspector");
    if (!flt.length) {
      ui.selectedId = "";
      fitLeg.innerHTML = "";
      if (fitMeta) fitMeta.innerHTML = "";
      if (fitProv) fitProv.innerHTML = "";
      fitChart.innerHTML = `<div style="padding:24px;color:#64748b;font-size:13px">No streams match the active filter combination (group=${esc(ui.role)}, split=${esc(ui.split)}, metric=${esc(ui.metric)}).</div>`;
      document.getElementById("fit-table").innerHTML = "";
      return;
    }

    const activeSer = getSeriesById(run, ui.selectedId);
    if (fitMeta && activeSer) {
      const roleBadge = (activeSer.is_diagnostic || activeSer.entered_objective === false)
        ? `<span class="pill pill-purple">Diagnostic Prediction (not scored)</span>`
        : `<span class="pill pill-ok">Fitted Target</span>`;
      const resBadge = `<span class="pill pill-gray">Cadence: ${esc(activeSer.source_cadence || "recorded_only")} → ${esc(activeSer.exported_resolution || "recorded_only")}</span>`;
      const unitBadge = activeSer.units ? `<span class="pill pill-blue">Units: ${esc(activeSer.units)}</span>` : "";
      const missBadge = (activeSer.n_missing_gaps || activeSer.n_reported_zeros)
        ? `<span class="pill pill-gray">Gaps: ${activeSer.n_missing_gaps || 0} · Reported zeros: ${activeSer.n_reported_zeros || 0}</span>`
        : "";
      const legBadge = activeSer.legacy_recorded_resolution_only
        ? `<span class="pill pill-warn">Recorded resolution only (legacy)</span>`
        : "";
      const aggTxt = activeSer.aggregation_note ? `<div class="mini-sub" style="margin-top:4px"><b>Aggregation / transform:</b> ${esc(activeSer.aggregation_note)}</div>` : "";
      const warnTxt = (activeSer.join_warnings || []).length
        ? `<div class="warn-banner" style="margin:6px 0 4px;padding:7px 10px"><b>Join / Model Warnings:</b> ${(activeSer.join_warnings || []).map(w => esc(w)).join(" · ")}</div>`
        : "";
      fitMeta.innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px">${roleBadge}${resBadge}${unitBadge}${missBadge}${legBadge}<span class="mini-sub">Click any observed point to inspect its source provenance</span></div>${aggTxt}${warnTxt}`;
    }

    if (ui.mode === "ts") {
      fitLeg.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#0f172a"></span>Observed (in 95% CI)</span><span class="legend-item"><span class="swatch" style="background:#dc2626"></span>Outside 95% CI</span><span class="legend-item"><span class="swatch" style="background:#fef3c7;border:1px solid #d97706"></span>Missing Gap</span><span class="legend-item"><span class="swatch" style="background:${activeSer?.is_diagnostic?'#7c3aed':'#2563eb'}"></span>${activeSer?.is_diagnostic?'Diagnostic Pred':'Stacked'} + 95% CI${activeSer?.has_ci50?' (inner 50% CI)':''}</span><span class="legend-item"><span class="swatch" style="background:#0d9488"></span>H1</span><span class="legend-item"><span class="swatch" style="background:#ea580c"></span>H2</span>`;
      fitChart.innerHTML = makeFitExplorerSVG(activeSer, ui, run);
      fitChart.querySelectorAll("[data-pt-idx]").forEach(el => {
        el.onclick = () => {
          const idx = Number(el.getAttribute("data-pt-idx"));
          if (Number.isFinite(idx)) {
            ui.selectedPtIdx = (ui.selectedPtIdx === idx ? -1 : idx);
            drawFit();
          }
        };
      });
      if (fitProv) {
        const selPt = (activeSer && ui.selectedPtIdx >= 0 && ui.selectedPtIdx < (activeSer.points || []).length) ? activeSer.points[ui.selectedPtIdx] : null;
        fitProv.innerHTML = selPt ? renderProvenanceInspectorHtml(run, activeSer, selPt) : "";
        const closeP = document.getElementById("fit-prov-close");
        if (closeP) closeP.onclick = e => { e.preventDefault(); ui.selectedPtIdx = -1; drawFit(); };
        fitProv.querySelectorAll("[data-jump-src]").forEach(btn => {
          btn.onclick = () => {
            const sid = btn.getAttribute("data-jump-src") || "";
            dvUiByRun[run.job_id] = Object.assign({ ext: "ALL", role: "ALL", q: "", previewFile: "", xCol: "", yCol: "", grpCol: "" }, dvUiByRun[run.job_id] || {}, { focusSourceId: sid });
            currentSubView = "data";
            syncUrlState();
            renderRun(run);
          };
        });
      }
    } else if (ui.mode === "pvo") {
      if (fitProv) fitProv.innerHTML = "";
      fitLeg.innerHTML = `<span class="legend-item"><span class="swatch" style="background:#2563eb"></span>Inside 95% CI</span><span class="legend-item"><span class="swatch" style="background:#dc2626"></span>Outside 95% CI</span><span class="legend-item"><span class="swatch" style="background:#94a3b8"></span>1:1 Identity</span>`;
      fitChart.innerHTML = makePredVsObsSVG(activeSer, ui);
    } else {
      if (fitProv) fitProv.innerHTML = "";
      const scoredFlt = flt.filter(r => !r.is_diagnostic);
      fitLeg.innerHTML = `<span class="mini-sub"><b>Calibration Microscope:</b> Wide blue bars reflect short streams (small n) under independent Binomial(n, 0.95) draws (fitted targets only; diagnostic predictions excluded). Flagged streams sort first.</span>`;
      fitChart.innerHTML = `<div class="grid-2" style="margin-bottom:0">
        <div><div style="display:flex;justify-content:flex-end;margin-bottom:4px"><button class="dl-btn" id="fit-dl-cov">Download Coverage SVG</button></div><div id="fit-cal-cov">${makeCoverageCalibrationSVG(scoredFlt)}</div></div>
        <div><div style="display:flex;justify-content:flex-end;margin-bottom:4px"><button class="dl-btn" id="fit-dl-pit">Download PIT/Z SVG</button></div><div id="fit-cal-pit">${makePitOrZHistSVG(run, scoredFlt)}</div></div>
      </div>`;
      const bCov = document.getElementById("fit-dl-cov"), bPit = document.getElementById("fit-dl-pit");
      if (bCov) bCov.onclick = () => downloadSvgFrom("fit-cal-cov", `${run.job_id}_coverage_calibration.svg`);
      if (bPit) bPit.onclick = () => downloadSvgFrom("fit-cal-pit", `${run.job_id}_pit_z_calibration.svg`);
    }

    document.getElementById("fit-table").innerHTML=`<table><thead><tr><th>Role / Split</th><th>Metric</th><th>Stratum</th><th>Cadence</th><th class="num">n (Gaps)</th><th class="num">Obs Mean</th><th class="num">Stacked WAPE</th><th class="num">H1 WAPE</th><th class="num">H2 WAPE</th><th class="num">95% CI (Out)</th><th class="num">Bias</th></tr></thead><tbody>`+
      flt.map(r=>`<tr class="clickable ${r.id===ui.selectedId?'selected':''}" data-sid="${esc(r.id)}"><td><span class="pill ${r.is_diagnostic?'pill-purple':'pill-blue'}">${r.is_diagnostic?'diag: ':''}${esc(r.split)}</span></td><td><b>${esc(r.metric)}</b>${(r.join_warnings||[]).length?` <span class="pill pill-warn" title="${esc(r.join_warnings.join('; '))}">!</span>`:""}</td><td>${esc(r.stratum)}</td><td style="font-size:11px;color:#475569">${esc(r.exported_resolution||"—")}</td><td class="num">${r.n_obs}${r.n_missing_gaps?` <span class="diag-warn">(${r.n_missing_gaps})</span>`:""}</td><td class="num">${fmtSig(r.obs_mean)}</td><td class="num"><b>${fmt(r.wape_stacked,3)}</b></td><td class="num">${fmt(r.wape_h1,3)}</td><td class="num">${fmt(r.wape_h2,3)}</td><td class="num ${r.cov_flagged?'diag-bad':''}">${r.ci_cov!=null?fmtPct(r.ci_cov):"—"}${r.n_out_of_band?` <span class="diag-bad">(${r.n_out_of_band})</span>`:""}</td><td class="num">${fmtSig(r.bias)}</td></tr>`).join("")+`</tbody></table>`;
    document.querySelectorAll("#fit-table [data-sid]").forEach(tr=>{tr.onclick=()=>{ui.selectedId=tr.getAttribute("data-sid");ui.selectedPtIdx=-1;drawFit();};});
  }
  drawFit();
}

function renderCompare(){
  document.getElementById("app").innerHTML=`<div class="card"><h2>Side-by-Side Run Comparison</h2><p class="desc">Click any run row to inspect its calibration trajectories, data view, and live debug blockers.</p><div class="scroll-tbl" style="max-height:none"><table><thead><tr><th>Run</th><th>State</th><th>Active Stage</th><th>Verifier &amp; Pivotal</th><th class="num">ESS (H1/H2)</th><th class="num">Max R-hat</th><th class="num">Train / Roll WAPE</th><th>Ensemble Split</th><th class="num">Elapsed / LLM Cost</th></tr></thead><tbody>`+
    DATA.runs.map(r=>{
      const ds = r.debug?.summary || {};
      const stLow = String(r.vm_state||"").toLowerCase();
      const stCls = stLow === "running" ? "pill-warn" : (stLow.includes("block") || stLow.includes("fail") ? "pill-bad" : "pill-ok");
      const vBadge = ds.verifier_ok === true
        ? '<span class="pill pill-ok">PASS</span>'
        : (ds.verifier_ok === false
          ? `<span class="pill pill-bad">${ds.n_hard_failures||0} hard</span> <span class="pill pill-warn">${ds.n_warnings||0}w</span>`
          : '<span class="pill pill-gray">Pending</span>');
      const pivPass = ds.n_pivotal_pass != null ? ds.n_pivotal_pass : (ds.n_pivotal_total ? Math.max(0, ds.n_pivotal_total - (ds.n_pivotal_miss||0) - (ds.n_pivotal_unknown||0)) : 0);
      const pivTag = ds.n_pivotal_total ? `<div style="font-size:10.5px;color:${ds.n_pivotal_miss?'#991b1b':(pivPass===ds.n_pivotal_total?'#166534':'#92400e')};margin-top:2px">Pivotal: ${pivPass}/${ds.n_pivotal_total}</div>` : "";
      const rs = r.scientific_rigor?.summary || {};
      const rHard = rs.n_hard_issues || 0, rWarn = rs.n_warnings || 0;
      const rigTag = r.scientific_rigor?.present ? `<div style="font-size:10.5px;color:${rHard?'#991b1b':(rWarn?'#92400e':'#166534')};margin-top:2px">Rigor: ${rHard?rHard+' fail':(rWarn?rWarn+' warn':'PASS')}</div>` : "";
      const tw = r.wape_summary?.train, rw = r.wape_summary?.rolling;
      return `<tr class="clickable" data-cmp-job="${esc(r.job_id)}">
        <td><b>${esc(r.title)}</b><div style="font-size:10.5px;color:#64748b">${esc(r.last_sync_local)}</div></td>
        <td><span class="pill ${stCls}">${esc(r.vm_state)}</span></td>
        <td><span class="pill pill-blue">${esc(r.active_stage)}</span></td>
        <td>${vBadge}${pivTag}${rigTag}</td>
        <td class="num"><b>${fmt(r.ess_summary?.H1,1)}</b> / ${fmt(r.ess_summary?.H2,1)}</td>
        <td class="num">${fmt(r.rhat_summary?.overall,4)}</td>
        <td class="num"><b>${fmt(tw,3)}</b> / ${fmt(rw,3)}</td>
        <td><b>${Object.entries(r.ensemble_stacking?.weights||{}).map(([k,v])=>`${esc(k)}: ${(Number(v)*100).toFixed(1)}%`).join(" / ")||"—"}</b></td>
        <td class="num">${r.elapsed_hours!=null?r.elapsed_hours+"h":"—"}<div style="font-size:10.5px;color:#64748b">${r.llm_cost_usd!=null?"$"+fmt(r.llm_cost_usd,2):"—"}</div></td>
      </tr>`;
    }).join("")+`</tbody></table></div></div>`;
  document.querySelectorAll("[data-cmp-job]").forEach(tr => {
    tr.onclick = () => { currentTab = tr.getAttribute("data-cmp-job"); deepLinkNotice = ""; syncUrlState(); render(); };
  });
}

function newestSyncAgeLabel(){
  const epochs = (DATA.runs || []).map(r => r.last_sync_epoch).filter(v => typeof v === "number" && Number.isFinite(v));
  if (!epochs.length) return "";
  const ageSec = Math.max(0, Date.now() / 1000 - arrMax(epochs));
  return ` · data ${fmtAge(ageSec)} ago`;
}

function updateLiveBar(){
  if (!LIVE_MODE) return;
  const bar = document.getElementById("live-bar");
  bar.classList.add("visible");
  const dot = document.getElementById("live-dot");
  const lbl = document.getElementById("live-label");
  const tgl = document.getElementById("live-toggle");
  const upd = document.getElementById("live-updated");
  const sel = document.getElementById("live-interval");
  if (sel) {
    if (!Array.from(sel.options).some(o => Number(o.value) === POLL_MS)) {
      const opt = document.createElement("option");
      opt.value = String(POLL_MS);
      opt.textContent = Math.round(POLL_MS / 1000) + "s";
      sel.appendChild(opt);
    }
    sel.value = String(POLL_MS);
  }
  dot.className = "live-dot" + (liveLastErr ? " err" : (livePaused ? " paused" : ""));
  lbl.textContent = liveLastErr ? (livePaused ? "PAUSED" : "RETRYING") : (livePaused ? "PAUSED" : "LIVE");
  tgl.textContent = livePaused ? "Resume" : "Pause";
  upd.textContent = liveLastErr
    ? (livePaused ? "Disconnected (paused)" : liveLastErr)
    : ((liveLastOkAt ? `Polled ${liveLastOkAt}` : `Every ${Math.round(POLL_MS/1000)}s`) + newestSyncAgeLabel());
}

function captureInnerScrolls(){
  const saved = {};
  document.querySelectorAll("[data-scroll-key]").forEach(el => {
    const k = el.getAttribute("data-scroll-key");
    const atBottom = (el.scrollHeight - el.clientHeight - el.scrollTop) < 12;
    saved[k] = { top: el.scrollTop, atBottom };
  });
  return saved;
}

function restoreInnerScrolls(saved){
  document.querySelectorAll("[data-scroll-key]").forEach(el => {
    const k = el.getAttribute("data-scroll-key");
    const rec = saved[k];
    if (!rec) return;
    if (k === "dbg-console" && rec.atBottom) el.scrollTop = el.scrollHeight;
    else el.scrollTop = rec.top;
  });
}

async function refreshLive(force){
  if (!LIVE_MODE) return;
  if (liveInFlight) {
    if (force) livePendingForce = true;
    return;
  }
  if (!force && (livePaused || document.hidden)) {
    scheduleLivePoll();
    return;
  }
  liveInFlight = true;
  const startedPaused = livePaused;
  const ctrl = (typeof AbortController !== "undefined") ? new AbortController() : null;
  liveAbort = ctrl;
  const tmoId = ctrl ? setTimeout(() => { try { ctrl.abort(); } catch(_e){} }, 15000) : null;
  try {
    const fetchOpts = { cache: "no-store" };
    if (ctrl) fetchOpts.signal = ctrl.signal;
    const resp = await fetch(force ? "/api/data?force=1" : "/api/data", fetchOpts);
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    const fresh = await resp.json();
    if (!fresh || !Array.isArray(fresh.runs)) throw new Error("Invalid payload");
    if (!force && !startedPaused && livePaused) return;
    const scrollY = window.scrollY;
    const innerScrolls = captureInnerScrolls();
    const ae = document.activeElement;
    const keepInput = ae && ae.id === "dv-q" ? { start: ae.selectionStart, end: ae.selectionEnd } : null;
    Object.assign(DATA, fresh);
    if (!DATA.runs.length) {
      currentTab = "";
    } else if (currentTab === "compare" && DATA.runs.length <= 1) {
      currentTab = DATA.runs[0].job_id;
    } else if (currentTab !== "compare" && !DATA.runs.some(r => r.job_id === currentTab)) {
      currentTab = DATA.runs[0].job_id;
    }
    liveLastErr = "";
    liveLastOkAt = new Date().toLocaleTimeString();
    render();
    restoreInnerScrolls(innerScrolls);
    window.scrollTo(0, scrollY);
    if (keepInput) {
      const inp = document.getElementById("dv-q");
      if (inp) {
        try { inp.focus({ preventScroll: true }); } catch(_e) { inp.focus(); }
        try { inp.setSelectionRange(keepInput.start, keepInput.end); } catch(_e){}
      }
    }
  } catch (err) {
    if (!(err && err.name === "AbortError" && livePaused)) {
      liveLastErr = "Disconnected — retrying";
    }
  } finally {
    if (tmoId) clearTimeout(tmoId);
    if (liveAbort === ctrl) liveAbort = null;
    liveInFlight = false;
    updateLiveBar();
    if (livePendingForce) {
      livePendingForce = false;
      refreshLive(true);
    } else {
      scheduleLivePoll();
    }
  }
}

function scheduleLivePoll(){
  if (!LIVE_MODE) return;
  if (liveTimer) { clearTimeout(liveTimer); liveTimer = null; }
  if (!livePaused && !document.hidden) {
    liveTimer = setTimeout(() => refreshLive(false), POLL_MS);
  }
}

function initLiveMode(){
  if (!LIVE_MODE) return;
  const tgl = document.getElementById("live-toggle");
  const ref = document.getElementById("live-refresh");
  const sel = document.getElementById("live-interval");
  if (tgl) tgl.onclick = () => {
    livePaused = !livePaused;
    if (livePaused && liveAbort) { try { liveAbort.abort(); } catch(_e){} }
    updateLiveBar();
    scheduleLivePoll();
  };
  if (ref) ref.onclick = () => { refreshLive(true); };
  if (sel) sel.onchange = e => { POLL_MS = Math.max(2000, Number(e.target.value) || 15000); updateLiveBar(); scheduleLivePoll(); };
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !livePaused) refreshLive(false);
    else scheduleLivePoll();
  });
  liveLastOkAt = new Date().toLocaleTimeString();
  updateLiveBar();
  scheduleLivePoll();
}

function render(){
  renderTabs();
  if (!DATA.runs.length) {
    document.getElementById("app").innerHTML='<div class="card"><h2>Waiting for runs...</h2><p class="desc">No workspaces discovered yet under the watched path.</p></div>';
    return;
  }
  if (currentTab === "compare" && DATA.runs.length > 1) {
    renderCompare();
    return;
  }
  const r = DATA.runs.find(x => x.job_id === currentTab) || DATA.runs[0];
  currentTab = r.job_id;
  renderRun(r);
}
resolveInitialDeepLink();
bindCopyLink();
render();
initLiveMode();"""
