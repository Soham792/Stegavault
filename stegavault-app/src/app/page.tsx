'use client';

import Image from 'next/image';
import { useState, useRef, ReactNode } from 'react';

type AnalysisDetector = {
  name: string;
  triggered: boolean;
  confidence: number;
  value: number | null;
};

type AnalysisResponse = {
  verdict?: string;
  confidence?: number;
  estimated_payload_bytes?: number | null;
  detectors?: AnalysisDetector[];
  error?: string;
};

type PreviewPaneProps = {
  src: string;
  alt: string;
  label: string;
};

function PreviewPane({ src, alt, label }: PreviewPaneProps) {
  if (!src) {
    return null;
  }

  return (
    <div className="preview show">
      <span className="preview-lbl">{label}</span>
      <div className="preview-media">
        <Image
          src={src}
          alt={alt}
          fill
          unoptimized
          sizes="(max-width: 640px) 100vw, 50vw"
          style={{ objectFit: 'cover' }}
        />
      </div>
    </div>
  );
}

export default function Home() {
  const [activeTab, setActiveTab] = useState('home');

  // Embed State
  const [carrierFile, setCarrierFile] = useState<File | null>(null);
  const [carrierPreview, setCarrierPreview] = useState('');
  const [payloadFile, setPayloadFile] = useState<File | null>(null);
  const [eMethod, setEMethod] = useState('adaptive_lsb');
  const [eLevel, setELevel] = useState('medium');
  const [ePw, setEPw] = useState('');
  const [eLog, setELog] = useState<{id: number, msg: string, cls: string}[]>([]);
  const logIdRef = useRef(0);
  const [eMetrics, setEMetrics] = useState<ReactNode>(null);
  const [eProgPct, setEProgPct] = useState('0%');
  const [eProgStage, setEProgStage] = useState('Ready');
  const [eOutShow, setEOutShow] = useState(false);
  const [eDlFile, setEDlFile] = useState<{url: string, name: string} | null>(null);

  // Extract State
  const [stegoFile, setStegoFile] = useState<File | null>(null);
  const [stegoPreview, setStegoPreview] = useState('');
  const [xMethod, setXMethod] = useState('adaptive_lsb');
  const [xLevel, setXLevel] = useState('medium');
  const [xPw, setXPw] = useState('');
  const [xLog, setXLog] = useState<{id: number, msg: string, cls: string}[]>([]);
  const [xOutShow, setXOutShow] = useState(false);
  const [xDlFile, setXDlFile] = useState<{url: string, name: string} | null>(null);

  // Analyse State
  const [analyseFile, setAnalyseFile] = useState<File | null>(null);
  const [analysePreview, setAnalysePreview] = useState('');
  const [aVerdict, setAVerdict] = useState<ReactNode>('Load an image and run analysis.');
  const [aDetectors, setADetectors] = useState<ReactNode>(null);
  const [aMetrics, setAMetrics] = useState<ReactNode>(null);

  function fmtB(n: number) {
    if(n<1024)return n+' B';
    if(n<1048576)return(n/1024).toFixed(1)+' KB';
    return(n/1048576).toFixed(2)+' MB';
  }

  const capEst = (() => {
    if (!carrierFile) {
      return 'Load a carrier image first.';
    }

    const fracs: Record<string, Record<string, number>> = {
      adaptive_lsb: { low: .8, medium: .5, high: .2 },
      hill_cost: { low: .3, medium: .15, high: .05 },
      pvd_plus: { low: .7, medium: .4, high: .15 },
      dct_jsteg: { low: .6, medium: .35, high: .15 },
      dwt_subband: { low: .55, medium: .3, high: .1 },
      spread_spectrum: { low: .015, medium: .007, high: .003 },
      video_lsb: { low: 1.5, medium: 0.7, high: 0.2 },
      motion_vector: { low: 0.05, medium: 0.02, high: 0.01 },
      hill_stc: { low: 0.4, medium: 0.2, high: 0.08 },
      tcp_isn: { low: 1.0, medium: 0.5, high: 0.2 },
      h264_nal: { low: 1.0, medium: 0.5, high: 0.2 }
    };
    const px = Math.max(65536, carrierFile.size * 3.5);
    const frac = fracs[eMethod]?.[eLevel] ?? 0.25;
    const safe = Math.max(0, Math.floor(px * frac / 8) - 48);
    const fits = payloadFile && payloadFile.size <= safe;
    return `Safe capacity: **${fmtB(safe)}**` + (payloadFile ? ` | Payload: ${fmtB(payloadFile.size)} | ${fits ? 'Fits' : 'Too large'}` : '');
  })();

  const addELog = (msg: string, cls: string = 'ok') => {
    const id = logIdRef.current++;
    setELog(p => [...p, { id, msg, cls }]);
  };
  const addXLog = (msg: string, cls: string = 'ok') => {
    const id = logIdRef.current++;
    setXLog(p => [...p, { id, msg, cls }]);
  };

  const ts = () => new Date().toLocaleTimeString('en', { hour12: false });

  const loadCarrier = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setCarrierFile(f);
    setCarrierPreview(URL.createObjectURL(f));
    addELog(`Loaded carrier: ${f.name} (${fmtB(f.size)})`);
  };

  const loadPayload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setPayloadFile(f);
    addELog(`Loaded payload: ${f.name} (${fmtB(f.size)})`);
  };

  const loadStego = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setStegoFile(f);
    setStegoPreview(URL.createObjectURL(f));
    addXLog(`Loaded stego: ${f.name}`);
  };

  const loadAnalyse = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setAnalyseFile(f);
    setAnalysePreview(URL.createObjectURL(f));
  };
  const doEmbed = async () => {
    if (!carrierFile) { alert('Load a carrier image first.'); return; }
    if (!payloadFile) { alert('Load a payload file first.'); return; }
    
    setEOutShow(true);
    setEDlFile(null);
    addELog(`Embedding via ${eMethod} [${eLevel}]${ePw ? ' (encrypted)' : ''}...`, 'dim');
    setEProgStage('Processing via Python Engine...');
    setEProgPct('50%');

    const formData = new FormData();
    formData.append('carrier', carrierFile);
    formData.append('payload', payloadFile);
    formData.append('method', eMethod);
    formData.append('level', eLevel);
    formData.append('password', ePw);

    try {
      const res = await fetch('/api/embed', { method: 'POST', body: formData });
      if (!res.ok) {
        const data = await res.json() as { error?: string };
        addELog(`[ERROR] ${data.error}`, 'err');
      } else {
        const outBase64 = res.headers.get('X-Stega-Output');
        if (outBase64) {
          const logs = atob(outBase64).split('\n');
          logs.forEach(l => { if(l) addELog(l, 'dim') });
        }
        
        const blob = await res.blob();
        const url = window.URL.createObjectURL(blob);
        setEDlFile({ url, name: `stego_${carrierFile.name}` });

        setEMetrics(
          <>
            <div className="metric"><span className="metric-v">{fmtB(payloadFile.size)}</span><span className="metric-l">PAYLOAD</span></div>
            <div className="metric"><span className="metric-v">{eMethod.split('_')[0].toUpperCase()}</span><span className="metric-l">METHOD</span></div>
            <div className="metric"><span className="metric-v">OK</span><span className="metric-l">STATUS</span></div>
          </>
        );

        setEProgStage('Complete');
        setEProgPct('100%');
        addELog(`OK: Successfully embedded via ${eMethod}`, 'ok');
      }
    } catch (e: unknown) {
      const message = e instanceof Error ? e.message : String(e);
      addELog(`Network Error: ${message}`, 'err');
    }
  };

  const doExtract = async () => {
    if (!stegoFile) { alert('Load a stego image first.'); return; }
    setXOutShow(true);
    addXLog('Running extraction via Python Engine...', 'dim');

    const formData = new FormData();
    formData.append('stego', stegoFile);
    formData.append('method', xMethod);
    formData.append('level', xLevel);
    formData.append('password', xPw);

    try {
      const res = await fetch('/api/extract', { method: 'POST', body: formData });
      if (!res.ok) {
        const data = await res.json() as { error?: string };
        addXLog(`[ERROR] ${data.error}`, 'err');
      } else {
        const outBase64 = res.headers.get('X-Stega-Output');
        if (outBase64) {
          const logs = atob(outBase64).split('\n');
          logs.forEach(l => { if(l) addXLog(l, 'dim') });
        }
        
        const detectedExt = res.headers.get('X-Detected-Extension') ?? '';
        const blob = await res.blob();
        const url = window.URL.createObjectURL(blob);
        setXDlFile({ url, name: `recovered_payload${detectedExt}` });
        addXLog(`OK: Data extracted → recovered_payload${detectedExt}`, 'ok');
      }
    } catch (e: unknown) {
      const message = e instanceof Error ? e.message : String(e);
      addXLog(`Network Error: ${message}`, 'err');
    }
  };



  const doAnalyse = async () => {
    if (!analyseFile) { alert('Load an image first.'); return; }
    setAVerdict(<span style={{ color: 'var(--dim)' }}>Running detectors...</span>);
    setADetectors(null);
    setAMetrics(null);

    const formData = new FormData();
    formData.append('image', analyseFile);

    try {
      const res = await fetch('/api/analyse', { method: 'POST', body: formData });
      const data = await res.json() as AnalysisResponse;

      if (!res.ok) {
        setAVerdict(<span style={{ color: 'var(--danger)' }}>{data.error}</span>);
        return;
      }

      const dets: AnalysisDetector[] = Array.isArray(data.detectors) ? data.detectors : [];
      const trig = dets.filter((d: AnalysisDetector) => d.triggered).length;
      const conf = typeof data.confidence === 'number' ? data.confidence : 0;
      const vt = data.verdict ?? 'UNKNOWN';
      const vc = vt === 'STEGO_DETECTED' ? 'v-det' : vt === 'SUSPICIOUS' ? 'v-susp' : 'v-clean';
      const payloadEstimate = typeof data.estimated_payload_bytes === 'number'
        ? fmtB(data.estimated_payload_bytes)
        : 'n/a';

      setAVerdict(
        <>
          <div className={`vb ${vc}`}>{vt}</div>
          <div style={{fontSize:'.78rem', color:'var(--dim)'}}>Confidence: {(conf*100).toFixed(1)}% | {trig}/{dets.length} triggered</div>
          <div style={{fontSize:'.72rem', color:'var(--dim)', marginTop:'.25rem'}}>{analyseFile.name} | {fmtB(analyseFile.size)}</div>
        </>
      );

      setADetectors(
        dets.map((d: AnalysisDetector, i: number) => {
          const detConf = typeof d.confidence === 'number' ? d.confidence : 0;
          const detValue = typeof d.value === 'number' ? d.value.toFixed(4) : 'n/a';
          return (
            <div key={i} className="det-row">
              <div className={`det-name${d.triggered ? ' hot' : ''}`}>{d.name}</div>
              <div className="det-bar"><div className="det-fill" style={{width: `${Math.round(detConf*100)}%`, background: d.triggered ? 'var(--danger)' : 'var(--accent2)'}}></div></div>
              <div className="det-val" style={{color: d.triggered ? 'var(--danger)' : 'var(--accent2)', fontFamily:'var(--mono)'}}>{detValue}</div>
            </div>
          );
        })
      );

      setAMetrics(
        <>
          <div className="metric"><span className="metric-v" style={{color: conf>.5?'var(--danger)':'var(--accent2)'}}>{(conf*100).toFixed(0)}%</span><span className="metric-l">CONFIDENCE</span></div>
          <div className="metric"><span className="metric-v">{trig}/{dets.length}</span><span className="metric-l">TRIGGERS</span></div>
          <div className="metric"><span className="metric-v">{payloadEstimate}</span><span className="metric-l">PAYLOAD EST.</span></div>
        </>
      );
      return;
    } catch (e: unknown) {
      const message = e instanceof Error ? e.message : String(e);
      setAVerdict(<span style={{ color: 'var(--danger)' }}>Analysis failed: {message}</span>);
      return;
    }

  };

  const METHODS = [
    {id:'adaptive_lsb',name:'Adaptive Multi-Bit LSB',carriers:'PNG, BMP, TIFF',phase:'Phase 1',desc:'Haar-wavelet texture routing. Embeds 1-4 bits per pixel channel based on local complexity score. Smooth regions use 1 bit; high-frequency areas use up to 4 bits. Maximizes capacity while minimizing perceptual distortion.'},
    {id:'pvd_plus',name:'PVD-Plus Edge-Adaptive',carriers:'PNG, BMP, TIFF',phase:'Phase 1',desc:'Pixel Value Differencing with Sobel edge detection. Unified range table for deterministic embed/extract. +30-40% capacity over standard PVD. Resistant to RS analysis.'},
    {id:'hill_cost',name:'HILL Cost Function',carriers:'PNG, BMP, TIFF',phase:'Phase 1',desc:'High-pass, Low-pass, Low-pass cost model. Pure PRNG pixel selection (password-seeded, content-independent). Best-in-class resistance to SRM and CNN steganalyzers. Only open-source tool with this.'},
    {id:'matrix_f5',name:'Matrix F5 Hamming',carriers:'PNG, BMP, TIFF',phase:'Phase 6',desc:'Embeds 3 bits per 7-pixel codeword (Hamming matrix encoding). At most 1 pixel LSB changed per codeword - 3x fewer changes than plain LSB.'},
    {id:'dct_jsteg',name:'DCT JSteg Perceptual',carriers:'PNG, BMP, JPEG',phase:'Phase 2',desc:'DCT block-energy guided pixel-LSB selection. Watson perceptual masking for mid-frequency preference. Password-seeded PRNG over stable block-energy ranked positions.'},
    {id:'dwt_subband',name:'DWT Subband CDF 9/7',carriers:'PNG, BMP, TIFF',phase:'Phase 2',desc:'2-level CDF 9/7 (bior4.4) DWT. Full PRNG permutation over HxW pixel space with quadrant-based collision prevention. Natural JPEG resilience via DCT/DWT basis mismatch.'},
    {id:'spread_spectrum',name:'Spread Spectrum BPSK',carriers:'PNG, BMP, TIFF',phase:'Phase 2',desc:'XOR-based BPSK: pixel_lsb = chip_bit XOR payload_bit. Majority-vote extraction. Each bit spread over N pixels. Maximum steganalysis resistance.'},
    {id:'jpeg_robust',name:'JPEG-Robust DCT',carriers:'PNG, BMP, JPEG',phase:'Phase 6',desc:'Embeds bits into JPEG-quantisation-aligned DCT mid-frequency coefficients that survive social-media JPEG compression using repetition codes.'},
    {id:'lsb_audio',name:'LSB Audio PCM',carriers:'WAV',phase:'Phase 2',desc:'Password-seeded random sample selection in 16-bit PCM audio. Inaudible: 1-LSB change is -96 dB below signal.'},
    {id:'phase_coding',name:'Phase Coding FFT',carriers:'WAV',phase:'Phase 2',desc:'Encodes bits in the initial FFT phase of audio segments. Inter-segment phase differences preserved for perceptual transparency.'},
    {id:'echo_hiding',name:'Echo Hiding Cepstrum',carriers:'WAV',phase:'Phase 6',desc:'Embeds bits by introducing an imperceptible echo at one of two delays. Exploits forward auditory masking for imperceptibility.'},
    {id:'linguistic',name:'Linguistic Whitespace',carriers:'TXT, MD',phase:'Phase 7',desc:'Hides data using trailing spaces and tabs (whitespace steganography) without altering semantic string content.'},
    {id:'pdf_meta',name:'PDF Metadata',carriers:'PDF',phase:'Phase 7',desc:'Embeds data safely past the logical End-Of-File (EOF) marker in PDFs without corrupting rendering trees.'},
    {id:'html_semantic',name:'HTML Semantic',carriers:'HTML',phase:'Phase 7',desc:'Hides data securely within dynamically structured HTML comment schemas.'},
    {id:'video_lsb',name:'Video LSB (Spatial)',carriers:'MP4, AVI, MKV',phase:'Phase 7',desc:'Lossless spatial steganography. Embeds bits into pixel LSBs across frames using a custom SVID_LSB container to prevent codec loss. Password-seeded PRNG permutation.'},
    {id:'motion_vector',name:'Motion Vector Parity',carriers:'MP4, AVI, MKV',phase:'Phase 7',desc:'MV parity modulation (Cheng et al. 2012). Modulates motion vector parity (dx+dy mod 2) with minimum-distortion pixel shifts. Robust against spatial analysis.'},
    {id:'hill_stc',name:'HILL + STC (Min-Distortion)',carriers:'PNG, BMP, TIFF',phase:'Phase 8',desc:'Syndrome-Trellis Coding over HILL cost map for near-theoretical minimum distortion. Gold standard in modern steganography.'},
    {id:'tcp_isn',name:'TCP ISN Covert Channel',carriers:'PCAP',phase:'Phase 8',desc:'Hides data in TCP Initial Sequence Numbers (ISNs) of network packets. AES-256 encrypted and keystream-XORed for maximum entropy.'},
    {id:'h264_nal',name:'H.264 NAL SEI',carriers:'H264, MP4',phase:'Phase 8',desc:'Injects SEI user_data_unregistered units into H.264 bitstream. Survive remuxing while staying fully playable in VLC/Chrome.'},
  ];

  return (
    <>
      <nav id="nav">
        {['home', 'embed', 'extract', 'analyse', 'methods', 'docs'].map(t => (
          <button key={t} className={activeTab === t ? 'active' : ''} onClick={() => setActiveTab(t)}>
            {t.toUpperCase()}
          </button>
        ))}
      </nav>

      {/* HOME */}
      <main className={activeTab === 'home' ? 'active' : ''}>
        <div className="hero">
          <div className="hero-grid"></div>
          <div className="hero-inner">
            <div className="hero-tag">RESEARCH-GRADE STEGANOGRAPHY</div>
            <h1>Hide data.<br/><em>Detect</em> the hidden.<br/>Stay invisible.</h1>
            <p className="sub">StegaVault unifies state-of-the-art embedding (Adaptive LSB, HILL cost function, DCT, DWT, Spread Spectrum) and detection (Chi-Square, RS Analysis, SPAM) under one interface. Now fully backed by the active Python Engine.</p>
            <div className="cta">
              <button className="btn btn-a" onClick={() => setActiveTab('embed')}>START EMBEDDING -&gt;</button>
              <button className="btn btn-b" onClick={() => setActiveTab('analyse')}>ANALYSE A FILE</button>
              <button className="btn btn-b" onClick={() => setActiveTab('methods')}>VIEW METHODS</button>
            </div>
            <div className="stats">
              <div className="stat"><span className="stat-n">19</span><span className="stat-l">EMBED METHODS</span></div>
              <div className="stat"><span className="stat-n">4</span><span className="stat-l">DETECTORS</span></div>
              <div className="stat"><span className="stat-n">1</span><span className="stat-l">FULL ENGINE</span></div>
            </div>
          </div>
        </div>
      </main>

      {/* EMBED */}
      <main className={activeTab === 'embed' ? 'active' : ''}>
        <div className="wrap">
        <div className="g2">
          <div>
            <div className="card">
              <div className="card-t">Carrier Media</div>
              <div className={`dz ${carrierFile ? 'has' : ''}`} onClick={() => document.getElementById('e-car')?.click()}>
                <input id="e-car" type="file" accept="image/png,image/bmp,image/tiff,image/jpeg,audio/wav,application/pdf,text/html,text/markdown,text/plain,video/mp4,video/x-matroska,video/x-msvideo" onChange={loadCarrier} />
                <div className="dz-icon">IMG</div>
                <div className="dz-txt">Drop Media / Document / Video or <span>click to browse</span></div>
              </div>
              {carrierFile?.type.startsWith('image/') ? (
                <PreviewPane src={carrierPreview} alt="Carrier preview" label="COVER" />
              ) : null}
            </div>
            <div className="card">
              <div className="card-t">Payload File</div>
              <div className={`dz ${payloadFile ? 'has' : ''}`} onClick={() => document.getElementById('e-pay')?.click()}>
                <input id="e-pay" type="file" onChange={loadPayload} />
                <div className="dz-icon">FILE</div>
                <div className="dz-txt">Drop any file or <span>click to browse</span></div>
              </div>
              <div style={{display: payloadFile ? 'block':'none', fontSize: '.75rem', color: 'var(--accent2)', marginTop: '.5rem'}}>
                {payloadFile?.name} | {payloadFile ? fmtB(payloadFile.size) : ''}
              </div>
            </div>
          </div>
          <div>
            <div className="card">
              <div className="card-t">Embedding Options</div>
              <div className="field">
                <label>METHOD</label>
                <select value={eMethod} onChange={e => setEMethod(e.target.value)}>
                  <optgroup label="Spatial">
                    <option value="adaptive_lsb">adaptive_lsb - Adaptive Multi-Bit LSB</option>
                    <option value="hill_cost">hill_cost - HILL Cost Function</option>
                    <option value="pvd_plus">pvd_plus - PVD-Plus Edge-Adaptive</option>
                    <option value="matrix_f5">matrix_f5 - Matrix F5 Hamming</option>
                    <option value="hill_stc">hill_stc - HILL + STC (Min-Distortion)</option>
                  </optgroup>
                  <optgroup label="Frequency">
                    <option value="dct_jsteg">dct_jsteg - DCT JSteg Perceptual</option>
                    <option value="dwt_subband">dwt_subband - DWT Subband CDF 9/7</option>
                    <option value="spread_spectrum">spread_spectrum - Spread Spectrum BPSK</option>
                    <option value="jpeg_robust">jpeg_robust - JPEG-Robust Repetition</option>
                  </optgroup>
                  <optgroup label="Audio">
                    <option value="lsb_audio">lsb_audio - LSB Audio PCM</option>
                    <option value="phase_coding">phase_coding - Phase Coding FFT</option>
                    <option value="echo_hiding">echo_hiding - Echo Hiding Cepstrum</option>
                  </optgroup>
                  <optgroup label="Document">
                    <option value="linguistic">linguistic - Linguistic Whitespace</option>
                    <option value="pdf_meta">pdf_meta - PDF Metadata EOF</option>
                    <option value="html_semantic">html_semantic - HTML Semantic Comments</option>
                    <option value="tcp_isn">tcp_isn - TCP ISN Network Channel</option>
                  </optgroup>
                  <optgroup label="Video">
                    <option value="video_lsb">video_lsb - Video LSB (Spatial)</option>
                    <option value="motion_vector">motion_vector - Motion Vector Parity</option>
                    <option value="h264_nal">h264_nal - H.264 NAL SEI (Playable)</option>
                  </optgroup>
                </select>
                {METHODS.find(m => m.id === eMethod) && (
                  <div style={{fontSize: '.78rem', color: 'var(--text)', marginTop: '.5rem', padding: '.75rem', background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 'var(--r)'}}>
                    <div style={{color: 'var(--accent)', fontWeight: 600, marginBottom: '.25rem'}}>{METHODS.find(m => m.id === eMethod)?.name}</div>
                    <div style={{lineHeight: 1.4}}>{METHODS.find(m => m.id === eMethod)?.desc}</div>
                    <div style={{color: 'var(--dim)', marginTop:'.4rem', fontSize: '.7rem'}}>Supported: {METHODS.find(m => m.id === eMethod)?.carriers}</div>
                  </div>
                )}
              </div>
              <div className="field">
                <label>SECURITY LEVEL</label>
                <select value={eLevel} onChange={e => setELevel(e.target.value)}>
                  <option value="medium">medium - balanced capacity + imperceptibility</option>
                  <option value="low">low - maximum capacity</option>
                  <option value="high">high - minimum detectability</option>
                </select>
              </div>
              <div className="field">
                <label>PASSWORD (AES-256-GCM + Argon2id KDF)</label>
                <input type="password" value={ePw} onChange={e => setEPw(e.target.value)} placeholder="Leave blank for no encryption" />
              </div>
              <div className="field">
                <label>CAPACITY ESTIMATE</label>
                <div dangerouslySetInnerHTML={{__html: capEst}} style={{fontSize: '.78rem', color: 'var(--dim)', padding: '.5rem', background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 'var(--r)'}}></div>
              </div>
              <button className="btn btn-c" onClick={doEmbed}>EMBED PAYLOAD -&gt;</button>
            </div>
            
            <div className="card" style={{display: eOutShow ? 'block' : 'none'}}>
              <div className="card-t">Result</div>
              <div className="metrics">{eMetrics}</div>
              <div className="prog">
                <div className="prog-lbl"><span>{eProgStage}</span><span>{eProgPct}</span></div>
                <div className="prog-bg"><div className="prog-fill" style={{width: eProgPct}}></div></div>
              </div>
              {eDlFile && (
                 <button className="btn btn-a" style={{width:'100%', marginTop:'.8rem'}} onClick={() => {
                   const a = document.createElement('a'); a.href = eDlFile.url; a.download = eDlFile.name; a.click();
                 }}>DOWNLOAD STEGO OUTPUT</button>
              )}
            </div>
          </div>
        </div>
        <div className="log">
          {eLog.map(l => (
            <div key={l.id} className={`log-e ${l.cls}`}><span className="log-t">{ts()}</span>{l.msg}</div>
          ))}
        </div>
        </div>
      </main>

      {/* EXTRACT */}
      <main className={activeTab === 'extract' ? 'active' : ''}>
        <div className="wrap">
        <div className="g2">
          <div>
            <div className="card">
              <div className="card-t">Stego Target</div>
              <div className={`dz ${stegoFile ? 'has' : ''}`} onClick={() => document.getElementById('x-car')?.click()}>
                <input id="x-car" type="file" onChange={loadStego} />
                <div className="dz-icon">STG</div>
                <div className="dz-txt">Drop stego file or <span>click to browse</span></div>
              </div>
              {stegoFile?.type.startsWith('image/') ? (
                <PreviewPane src={stegoPreview} alt="Stego preview" label="STEGO" />
              ) : null}
            </div>
          </div>
          <div>
            <div className="card">
              <div className="card-t">Extraction Options</div>
              <div className="field">
                <label>METHOD (must match embedding)</label>
                <select value={xMethod} onChange={e => setXMethod(e.target.value)}>
                  <optgroup label="Spatial">
                    <option value="adaptive_lsb">adaptive_lsb</option>
                    <option value="hill_cost">hill_cost</option>
                    <option value="pvd_plus">pvd_plus</option>
                    <option value="matrix_f5">matrix_f5</option>
                    <option value="hill_stc">hill_stc</option>
                  </optgroup>
                  <optgroup label="Frequency">
                    <option value="dct_jsteg">dct_jsteg</option>
                    <option value="dwt_subband">dwt_subband</option>
                    <option value="spread_spectrum">spread_spectrum</option>
                    <option value="jpeg_robust">jpeg_robust</option>
                  </optgroup>
                  <optgroup label="Audio">
                     <option value="lsb_audio">lsb_audio</option>
                     <option value="phase_coding">phase_coding</option>
                     <option value="echo_hiding">echo_hiding</option>
                  </optgroup>
                  <optgroup label="Document / Video">
                    <option value="linguistic">linguistic</option>
                    <option value="pdf_meta">pdf_meta</option>
                    <option value="html_semantic">html_semantic</option>
                    <option value="tcp_isn">tcp_isn</option>
                    <option value="video_lsb">video_lsb</option>
                    <option value="motion_vector">motion_vector</option>
                    <option value="h264_nal">h264_nal</option>
                  </optgroup>
                </select>
                {METHODS.find(m => m.id === xMethod) && (
                  <div style={{fontSize: '.78rem', color: 'var(--text)', marginTop: '.5rem', padding: '.75rem', background: 'var(--bg2)', border: '1px solid var(--border)', borderRadius: 'var(--r)'}}>
                    <div style={{color: 'var(--accent)', fontWeight: 600, marginBottom: '.25rem'}}>{METHODS.find(m => m.id === xMethod)?.name}</div>
                    <div style={{lineHeight: 1.4}}>{METHODS.find(m => m.id === xMethod)?.desc}</div>
                    <div style={{color: 'var(--dim)', marginTop:'.4rem', fontSize: '.7rem'}}>Supported: {METHODS.find(m => m.id === xMethod)?.carriers}</div>
                  </div>
                )}
              </div>
              <div className="field">
                <label>SECURITY LEVEL</label>
                <select value={xLevel} onChange={e => setXLevel(e.target.value)}>
                  <option value="low">low</option>
                  <option value="medium">medium</option>
                  <option value="high">high</option>
                </select>
              </div>
              <div className="field">
                <label>PASSWORD</label>
                <input type="password" value={xPw} onChange={e => setXPw(e.target.value)} placeholder="Leave blank if not encrypted" />
              </div>
              <button className="btn btn-c" onClick={doExtract}>EXTRACT PAYLOAD -&gt;</button>
            </div>
            <div className="card" style={{display: xOutShow ? 'block' : 'none'}}>
              <div className="card-t">Recovered Payload</div>
              {xDlFile && (
                <button className="btn btn-a" style={{width:'100%'}} onClick={() => {
                  const a = document.createElement('a'); a.href = xDlFile.url; a.download = xDlFile.name; a.click();
                }}>DOWNLOAD RECOVERED FILE</button>
              )}
            </div>
          </div>
        </div>
        <div className="log">
          {xLog.map(l => (
            <div key={l.id} className={`log-e ${l.cls}`}><span className="log-t">{ts()}</span>{l.msg}</div>
          ))}
        </div>
        </div>
      </main>

      {/* ANALYSE */}
      <main className={activeTab === 'analyse' ? 'active' : ''}>
        <div className="wrap">
        <div className="g2">
          <div>
            <div className="card">
              <div className="card-t">Suspect Image</div>
              <div className={`dz ${analyseFile ? 'has' : ''}`} onClick={() => document.getElementById('a-car')?.click()}>
                <input id="a-car" type="file" accept="image/*" onChange={loadAnalyse} />
                <div className="dz-icon">SCAN</div>
                <div className="dz-txt">Drop image to analyse or <span>click to browse</span></div>
              </div>
              <PreviewPane src={analysePreview} alt="Analysis target preview" label="TARGET" />
            </div>
            <button className="btn btn-c" onClick={doAnalyse}>RUN STEGANALYSIS -&gt;</button>
          </div>
          <div>
            <div className="card">
              <div className="card-t">Steganalysis Report</div>
              <div style={{textAlign:'center', padding:'2rem 0', color:'var(--dim)'}}>{aVerdict}</div>
              <div>{aDetectors}</div>
              <div className="metrics" style={{marginTop:'.8rem'}}>{aMetrics}</div>
            </div>
          </div>
        </div>
        </div>
      </main>

      {/* METHODS */}
      <main className={activeTab === 'methods' ? 'active' : ''}>
        <div className="wrap">
          <div style={{marginBottom:'1.5rem'}}>
            <div style={{fontFamily:'var(--sans)', fontSize:'1.3rem', fontWeight:800, color:'#fff', marginBottom:'.4rem'}}>Registered Methods</div>
            <div style={{fontSize:'.78rem', color:'var(--dim)'}}>All implement BaseMethod and are auto-discovered at startup. Phase 1 = spatial, Phase 2 = frequency/audio, Phase 6/7 = Advanced.</div>
          </div>
          <div className="mg">
            {METHODS.map(m => (
              <div key={m.id} className="mc">
                <div className="mc-id">{m.id}</div>
                <div className="mc-name">{m.name}</div>
                <div className="mc-desc">{m.desc}</div>
                <div className="mc-tags">
                  {m.carriers.split(',').map(c => <span key={c} className="tag">{c.trim()}</span>)}
                  <span className="tag" style={{color:'var(--accent)', borderColor:'var(--accent)'}}>{m.phase}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </main>

      {/* DOCS */}
      <main className={activeTab === 'docs' ? 'active' : ''}>
        <div className="wrap" style={{maxWidth:'760px'}}>
          <div style={{fontFamily:'var(--sans)', fontSize:'1.3rem', fontWeight:800, color:'#fff', marginBottom:'2rem'}}>Documentation</div>

          <div className="card"><div className="card-t">Quick Start (CLI)</div>
          <div className="code">
          # Windows setup (run once)<br/>
          setup_windows.bat<br/><br/>
          # Activate environment<br/>
          .venv\Scripts\activate<br/><br/>
          # Embed<br/>
          stegavault embed --carrier photo.png --payload secret.pdf --method hill_cost<br/><br/>
          # Extract<br/>
          stegavault extract --stego photo_stego.png --output recovered.pdf
          </div></div>

          <div className="card"><div className="card-t">Architecture</div>
          <div style={{fontSize:'.82rem', lineHeight:1.9, color:'var(--text)'}}>
            <p style={{marginBottom:'.8rem'}}><strong style={{color:'var(--accent)'}}>StegaCore</strong> - Central engine. Handles AES-256-GCM encryption with Argon2id KDF, length headers, method dispatch, PSNR/SSIM metrics.</p>
            <p style={{marginBottom:'.8rem'}}><strong style={{color:'var(--accent)'}}>Next.js Bridge</strong> - React frontend executing the actual python core locally.</p>
            <p style={{marginBottom:'.8rem'}}><strong style={{color:'var(--accent)'}}>AI Backend</strong> - Pluggable chain: Ollama (local, deepseek-r1:7b) -&gt; Groq API (free) -&gt; Gemini Flash (free) -&gt; rule-based.</p>
          </div></div>
        </div>
      </main>

      <footer>
        <div>StegaVault v1.0.0 | Full-Stack Python Engine Integration</div>
        <div>GitHub | No data leaves your device | No server | No telemetry</div>
      </footer>
    </>
  );
}
