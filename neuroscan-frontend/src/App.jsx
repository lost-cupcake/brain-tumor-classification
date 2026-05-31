import React, { useState, useRef, useCallback, useEffect } from "react";

const API_URL = "http://127.0.0.1:8000/predict";

const META = {
  glioma:     { color: "#ff5a6e", glow: "rgba(255,90,110,.45)", desc: "Tumor arising from glial cells" },
  meningioma: { color: "#ffb84d", glow: "rgba(255,184,77,.45)", desc: "Tumor of the meninges" },
  notumor:    { color: "#3ddc97", glow: "rgba(61,220,151,.45)", desc: "No tumor detected" },
  pituitary:  { color: "#b78cff", glow: "rgba(183,140,255,.45)", desc: "Tumor of the pituitary gland" },
};

function CountUp({ end, dur = 1100, decimals = 1, suffix = "" }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    let raf, start;
    const tick = (t) => {
      if (!start) start = t;
      const p = Math.min((t - start) / dur, 1);
      const e = 1 - Math.pow(1 - p, 3);
      setV(end * e);
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [end, dur]);
  return <>{v.toFixed(decimals)}{suffix}</>;
}

export default function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [fileName, setFileName] = useState("");
  const inputRef = useRef(null);

  const upload = useCallback(async (file) => {
    if (!file) return;
    setError(null); setLoading(true); setResult(null); setFileName(file.name);
    try {
      const fd = new FormData(); fd.append("file", file);
      const res = await fetch(API_URL, { method: "POST", body: fd });
      if (!res.ok) throw new Error(`${res.status}`);
      await new Promise((r) => setTimeout(r, 600));
      setResult(await res.json());
    } catch (e) {
      setError("Could not reach the model server. Is the FastAPI backend running on port 8000?");
    } finally { setLoading(false); }
  }, []);

  const onDrop = (e) => {
    e.preventDefault(); setDragging(false);
    if (e.dataTransfer.files?.[0]) upload(e.dataTransfer.files[0]);
  };

  const meta = result ? META[result.prediction_key] : null;

  return (
    <div style={S.shell}>
      <style>{CSS}</style>
      <div style={S.aurora} className="aurora" />
      <div style={S.grid} />

      <div style={S.page}>
        <header style={S.header} className="rise">
          <div style={S.brand}>
            <div style={S.logo} className="logoPulse">
              <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#0b1220" strokeWidth="2">
                <path d="M9 3a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 1 5 3 3 0 0 0 4 2 3 3 0 0 0 2 0M15 3a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-1 5 3 3 0 0 1-4 2 3 3 0 0 1-2 0M12 3v18" />
              </svg>
            </div>
            <div>
              <h1 style={S.title}>Neuro<span style={{ color: "#3ddc97" }}>Scan</span></h1>
              <p style={S.sub}>Brain Tumor MRI Classification &middot; ResNet18 + Grad-CAM</p>
            </div>
          </div>
          <div style={S.stats}>
            <div style={S.stat}><div style={S.statV}><CountUp end={95.75} suffix="%" decimals={2} /></div><div style={S.statL}>Test Accuracy</div></div>
            <div style={S.statDiv} />
            <div style={S.stat}><div style={S.statV}><CountUp end={0.99} decimals={2} /></div><div style={S.statL}>ROC-AUC</div></div>
            <div style={S.statDiv} />
            <div style={S.stat}><div style={S.statV}>4</div><div style={S.statL}>Classes</div></div>
          </div>
        </header>

        <main style={S.main}>
          <section
            style={{ ...S.drop, ...(dragging ? S.dropOn : {}) }}
            className="rise d1 dropHover"
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            onClick={() => inputRef.current?.click()}
          >
            <div className="scan" style={S.scan} />
            <input ref={inputRef} type="file" accept="image/*" hidden onChange={(e) => upload(e.target.files?.[0])} />
            <div style={S.dropIcon} className="float">
              <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#3ddc97" strokeWidth="1.7">
                <path d="M12 16V4M12 4l-4 4M12 4l4 4M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
              </svg>
            </div>
            <p style={S.dropText}>{fileName || "Drop an MRI scan here, or click to browse"}</p>
            <p style={S.dropHint}>JPG or PNG &middot; axial brain MRI</p>
          </section>

          {loading && (
            <div style={S.loading} className="rise">
              <div style={S.scanner}>
                <div className="ring r1" style={{ ...S.ring, borderTopColor: "#3ddc97" }} />
                <div className="ring r2" style={{ ...S.ring, inset: 12, borderTopColor: "#b78cff" }} />
                <div className="ring r3" style={{ ...S.ring, inset: 24, borderTopColor: "#ffb84d" }} />
                <div style={S.scannerCore} className="corePulse" />
              </div>
              <p style={S.loadingText}>Analyzing neural patterns&hellip;</p>
            </div>
          )}

          {error && <div style={S.error} className="rise">{error}</div>}

          {result && meta && (
            <section style={S.results}>
              <div style={{ ...S.verdict, boxShadow: `0 0 60px ${meta.glow}, 0 10px 40px rgba(0,0,0,.4)`, borderColor: meta.color }} className="pop">
                <div style={{ ...S.verdictGlow, background: `radial-gradient(circle at 80% 50%, ${meta.glow}, transparent 70%)` }} />
                <div style={{ position: "relative" }}>
                  <p style={S.vLabel}>Prediction</p>
                  <h2 style={{ ...S.vClass, color: meta.color, textShadow: `0 0 30px ${meta.glow}` }}>{result.prediction}</h2>
                  <p style={S.vDesc}>{meta.desc}</p>
                </div>
                <Ring pct={result.confidence * 100} color={meta.color} glow={meta.glow} />
              </div>

              <div style={S.imgGrid}>
                <figure style={S.fig} className="rise d1">
                  <figcaption style={S.cap}><span style={{ ...S.dot, background: "#3ddc97", boxShadow: "0 0 8px #3ddc97" }} />INPUT MRI</figcaption>
                  <div style={S.imgWrap}><img src={result.input_image} alt="input" style={S.img} /></div>
                </figure>
                <figure style={S.fig} className="rise d2">
                  <figcaption style={S.cap}><span style={{ ...S.dot, background: "#ff5a6e", boxShadow: "0 0 8px #ff5a6e" }} />GRAD-CAM &middot; ATTENTION</figcaption>
                  <div style={S.imgWrap}><img src={result.gradcam_image} alt="gradcam" style={S.img} /></div>
                </figure>
              </div>

              <div style={S.probs} className="rise d3">
                <p style={S.probsTitle}>Class Probabilities</p>
                {[...result.probabilities].sort((a, b) => b.value - a.value).map((p, i) => (
                  <div key={p.key} style={S.pRow}>
                    <span style={S.pName}>{p.label}</span>
                    <div style={S.pBg}>
                      <div style={{ ...S.pFill, width: `${p.value * 100}%`, background: META[p.key].color,
                        boxShadow: `0 0 12px ${META[p.key].glow}`, transitionDelay: `${i * 0.1}s` }} />
                    </div>
                    <span style={{ ...S.pPct, color: META[p.key].color }}>{(p.value * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </section>
          )}
        </main>

        <footer style={S.footer}>For educational and research purposes only. Not a medical device; not for clinical diagnosis.</footer>
      </div>
    </div>
  );
}

function Ring({ pct, color, glow }) {
  const r = 38, c = 2 * Math.PI * r;
  const [off, setOff] = useState(c);
  useEffect(() => {
    const t = setTimeout(() => setOff(c - (pct / 100) * c), 100);
    return () => clearTimeout(t);
  }, [pct, c]);
  return (
    <svg width="108" height="108" viewBox="0 0 108 108" style={{ flexShrink: 0 }}>
      <circle cx="54" cy="54" r={r} fill="none" stroke="rgba(255,255,255,.08)" strokeWidth="8" />
      <circle cx="54" cy="54" r={r} fill="none" stroke={color} strokeWidth="8"
        strokeDasharray={c} strokeDashoffset={off} strokeLinecap="round" transform="rotate(-90 54 54)"
        style={{ transition: "stroke-dashoffset 1.3s cubic-bezier(.4,0,.2,1)", filter: `drop-shadow(0 0 6px ${glow})` }} />
      <text x="54" y="52" textAnchor="middle" fontSize="22" fontWeight="700" fill="#fff">
        <tspan>{pct.toFixed(0)}</tspan><tspan fontSize="13">%</tspan>
      </text>
      <text x="54" y="68" textAnchor="middle" fontSize="9" fill="rgba(255,255,255,.4)" letterSpacing="1.5">CONFIDENCE</text>
    </svg>
  );
}

const CSS = `
  @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&family=Inter:wght@400;500;600&display=swap');
  * { box-sizing: border-box; margin: 0; }
  body { background: #070b14; }
  .rise { animation: rise .7s cubic-bezier(.2,.7,.2,1) both; }
  .d1{animation-delay:.1s}.d2{animation-delay:.2s}.d3{animation-delay:.3s}
  @keyframes rise { from { opacity:0; transform: translateY(20px) } to { opacity:1; transform:none } }
  .pop { animation: pop .6s cubic-bezier(.34,1.56,.64,1) both; }
  @keyframes pop { from { opacity:0; transform: scale(.94) } to { opacity:1; transform: scale(1) } }
  .aurora { animation: drift 18s ease-in-out infinite alternate; }
  @keyframes drift { 0%{transform:translate(0,0) scale(1)} 100%{transform:translate(-4%,3%) scale(1.1)} }
  .scan { animation: scan 2s ease-in-out infinite; }
  @keyframes scan { 0%{top:6%;opacity:0}10%{opacity:1}50%{top:90%;opacity:1}60%{opacity:0}100%{top:6%;opacity:0} }
  .float { animation: float 3s ease-in-out infinite; }
  @keyframes float { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-6px)} }
  .logoPulse { animation: lpulse 2.5s ease-in-out infinite; }
  @keyframes lpulse { 0%,100%{box-shadow:0 0 24px rgba(61,220,151,.4)} 50%{box-shadow:0 0 40px rgba(61,220,151,.7)} }
  .ring { animation: spin 1.2s linear infinite; }
  .r2 { animation-duration: 1.6s; animation-direction: reverse; }
  .r3 { animation-duration: 2s; }
  @keyframes spin { to { transform: rotate(360deg) } }
  .corePulse { animation: core 1.2s ease-in-out infinite; }
  @keyframes core { 0%,100%{transform:scale(.8);opacity:.6} 50%{transform:scale(1.1);opacity:1} }
  .dropHover:hover { transform: translateY(-3px); border-color: rgba(61,220,151,.5); }
`;

const DISPLAY = "'Sora', system-ui, sans-serif";
const BODY = "'Inter', system-ui, sans-serif";

const S = {
  shell: { position: "relative", minHeight: "100vh", fontFamily: BODY, color: "#e8edf4", overflow: "hidden", background: "#070b14" },
  aurora: { position: "fixed", inset: "-20%", zIndex: 0,
    background: "radial-gradient(600px 400px at 20% 10%, rgba(61,220,151,.18), transparent 60%)," +
                "radial-gradient(700px 500px at 90% 20%, rgba(183,140,255,.16), transparent 60%)," +
                "radial-gradient(600px 500px at 50% 100%, rgba(56,138,221,.14), transparent 60%)" },
  grid: { position: "fixed", inset: 0, zIndex: 0, opacity: .4,
    backgroundImage: "linear-gradient(rgba(255,255,255,.025) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.025) 1px,transparent 1px)",
    backgroundSize: "44px 44px" },
  page: { position: "relative", zIndex: 1, maxWidth: 960, margin: "0 auto", padding: "0 24px" },
  header: { display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 20,
    padding: "20px 26px", marginTop: 30,
    background: "rgba(255,255,255,.04)", backdropFilter: "blur(16px)",
    border: "1px solid rgba(255,255,255,.08)", borderRadius: 22 },
  brand: { display: "flex", alignItems: "center", gap: 16 },
  logo: { width: 52, height: 52, borderRadius: 15, background: "linear-gradient(135deg,#3ddc97,#2bb3d4)", display: "grid", placeItems: "center" },
  title: { fontFamily: DISPLAY, fontSize: 27, fontWeight: 800, letterSpacing: "-0.02em" },
  sub: { color: "#7e8a9a", fontSize: 12.5, marginTop: 2 },
  stats: { display: "flex", alignItems: "center", gap: 18 },
  stat: { textAlign: "right" },
  statV: { fontFamily: DISPLAY, fontSize: 20, fontWeight: 700, color: "#3ddc97" },
  statL: { fontSize: 10, color: "#7e8a9a", textTransform: "uppercase", letterSpacing: "0.08em", marginTop: 2 },
  statDiv: { width: 1, height: 34, background: "rgba(255,255,255,.1)" },
  main: { padding: "32px 0" },
  drop: { position: "relative", overflow: "hidden", border: "2px dashed rgba(255,255,255,.14)", borderRadius: 24,
    padding: "52px 24px", textAlign: "center", cursor: "pointer",
    background: "rgba(255,255,255,.03)", backdropFilter: "blur(10px)", transition: "all .25s cubic-bezier(.2,.7,.2,1)" },
  dropOn: { borderColor: "#3ddc97", background: "rgba(61,220,151,.08)", transform: "scale(1.01)" },
  scan: { position: "absolute", left: "8%", right: "8%", height: 2, top: "6%",
    background: "linear-gradient(90deg,transparent,#3ddc97,transparent)", boxShadow: "0 0 12px #3ddc97" },
  dropIcon: { width: 70, height: 70, borderRadius: 20, background: "rgba(61,220,151,.1)",
    border: "1px solid rgba(61,220,151,.2)", margin: "0 auto 16px", display: "grid", placeItems: "center" },
  dropText: { fontSize: 16, fontWeight: 500, color: "#e8edf4" },
  dropHint: { fontSize: 12.5, color: "#6b7689", marginTop: 5 },
  loading: { textAlign: "center", padding: "48px 0" },
  scanner: { position: "relative", width: 90, height: 90, margin: "0 auto 18px" },
  ring: { position: "absolute", inset: 0, borderRadius: "50%", border: "3px solid transparent" },
  scannerCore: { position: "absolute", inset: "38%", borderRadius: "50%", background: "#3ddc97", boxShadow: "0 0 20px #3ddc97" },
  loadingText: { color: "#7e8a9a", fontSize: 14, letterSpacing: "0.02em" },
  error: { background: "rgba(255,90,110,.12)", color: "#ff8a98", padding: 16, borderRadius: 14,
    marginTop: 20, fontSize: 14, border: "1px solid rgba(255,90,110,.25)" },
  results: { marginTop: 28, display: "flex", flexDirection: "column", gap: 20 },
  verdict: { position: "relative", overflow: "hidden", display: "flex", justifyContent: "space-between",
    alignItems: "center", gap: 16, borderRadius: 22, padding: "28px 34px",
    background: "rgba(255,255,255,.04)", backdropFilter: "blur(16px)", border: "1px solid" },
  verdictGlow: { position: "absolute", inset: 0, opacity: .5 },
  vLabel: { fontSize: 11, textTransform: "uppercase", letterSpacing: "0.12em", color: "#7e8a9a" },
  vClass: { fontFamily: DISPLAY, fontSize: 34, fontWeight: 800, margin: "6px 0" },
  vDesc: { fontSize: 13.5, color: "#9aa5b4" },
  imgGrid: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 },
  fig: { background: "rgba(255,255,255,.04)", borderRadius: 20, padding: 15,
    border: "1px solid rgba(255,255,255,.08)", backdropFilter: "blur(12px)" },
  cap: { display: "flex", alignItems: "center", gap: 8, fontSize: 10.5, letterSpacing: "0.1em",
    color: "#7e8a9a", marginBottom: 12, fontWeight: 600 },
  dot: { width: 7, height: 7, borderRadius: "50%", display: "inline-block" },
  imgWrap: { borderRadius: 14, overflow: "hidden", border: "1px solid rgba(255,255,255,.06)" },
  img: { width: "100%", display: "block" },
  probs: { background: "rgba(255,255,255,.04)", borderRadius: 20, padding: "24px 30px",
    border: "1px solid rgba(255,255,255,.08)", backdropFilter: "blur(12px)" },
  probsTitle: { fontFamily: DISPLAY, fontSize: 18, fontWeight: 600, marginBottom: 18 },
  pRow: { display: "flex", alignItems: "center", gap: 14, marginBottom: 14 },
  pName: { width: 130, fontSize: 13.5, color: "#c2cad6" },
  pBg: { flex: 1, height: 10, background: "rgba(255,255,255,.06)", borderRadius: 6, overflow: "hidden" },
  pFill: { height: "100%", borderRadius: 6, transition: "width 1.1s cubic-bezier(.4,0,.2,1)" },
  pPct: { width: 52, textAlign: "right", fontSize: 13, fontWeight: 700 },
  footer: { textAlign: "center", color: "#5b6678", fontSize: 12, padding: "28px 0 40px" },
};