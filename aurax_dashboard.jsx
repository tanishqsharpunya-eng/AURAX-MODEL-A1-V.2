import { useState, useEffect, useRef } from "react";

const PRESETS = {
  nano:   { n_layer: 6,  n_head: 6,  n_embd: 384,  ctx: 512,  ffn: 4 },
  small:  { n_layer: 12, n_head: 8,  n_embd: 512,  ctx: 1024, ffn: 4 },
  medium: { n_layer: 24, n_head: 16, n_embd: 1024, ctx: 2048, ffn: 4 },
  large:  { n_layer: 24, n_head: 16, n_embd: 2048, ctx: 2048, ffn: 4 },
  xl:     { n_layer: 32, n_head: 32, n_embd: 4096, ctx: 4096, ffn: 4 },
};

const VOCAB_SIZE = 50272;

function calcParams(cfg) {
  const embed = VOCAB_SIZE * cfg.n_embd;
  const attn  = cfg.n_layer * (4 * cfg.n_embd * cfg.n_embd);
  const ffn   = cfg.n_layer * (3 * cfg.n_embd * cfg.n_embd * cfg.ffn);
  const total = embed + attn + ffn;
  return total;
}

function fmtParams(n) {
  if (n >= 1e12) return `${(n/1e12).toFixed(2)}T`;
  if (n >= 1e9)  return `${(n/1e9).toFixed(2)}B`;
  return `${(n/1e6).toFixed(0)}M`;
}

function fmtNum(n) {
  if (n >= 1e9) return `${(n/1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n/1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n/1e3).toFixed(1)}K`;
  return `${n}`;
}

function paramCategory(total) {
  if (total >= 6e9)  return { label: "XL Scale", color: "#7F77DD", bg: "#EEEDFE" };
  if (total >= 1e9)  return { label: "1B+ Scale", color: "#0F6E56", bg: "#E1F5EE" };
  if (total >= 300e6) return { label: "Large", color: "#185FA5", bg: "#E6F1FB" };
  if (total >= 80e6) return { label: "Medium", color: "#BA7517", bg: "#FAEEDA" };
  return { label: "Small / Nano", color: "#888780", bg: "#F1EFE8" };
}

function BarChart({ data, maxVal }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      {data.map(d => (
        <div key={d.label} style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{ width: 70, fontSize: 11, color: "var(--color-text-secondary)", textAlign: "right", flexShrink: 0 }}>{d.label}</div>
          <div style={{ flex: 1, background: "var(--color-background-secondary)", borderRadius: 4, height: 18, overflow: "hidden" }}>
            <div style={{
              height: "100%",
              width: `${Math.max(2, (d.val / maxVal) * 100)}%`,
              background: d.color,
              borderRadius: 4,
              transition: "width 0.4s ease",
            }} />
          </div>
          <div style={{ width: 52, fontSize: 11, fontWeight: 500, color: "var(--color-text-primary)", flexShrink: 0 }}>{fmtParams(d.val)}</div>
        </div>
      ))}
    </div>
  );
}

function MetricCard({ label, value, sub, accent }) {
  return (
    <div style={{
      background: "var(--color-background-secondary)",
      borderRadius: "var(--border-radius-md)",
      padding: "14px 16px",
      display: "flex", flexDirection: "column", gap: 4,
    }}>
      <div style={{ fontSize: 11, color: "var(--color-text-secondary)", textTransform: "uppercase", letterSpacing: "0.06em" }}>{label}</div>
      <div style={{ fontSize: 22, fontWeight: 500, color: accent || "var(--color-text-primary)", lineHeight: 1.2 }}>{value}</div>
      {sub && <div style={{ fontSize: 12, color: "var(--color-text-tertiary)" }}>{sub}</div>}
    </div>
  );
}

function TabBtn({ active, onClick, children }) {
  return (
    <button onClick={onClick} style={{
      padding: "6px 14px",
      fontSize: 13,
      fontWeight: active ? 500 : 400,
      border: "0.5px solid " + (active ? "var(--color-border-primary)" : "transparent"),
      borderRadius: "var(--border-radius-md)",
      background: active ? "var(--color-background-primary)" : "transparent",
      color: active ? "var(--color-text-primary)" : "var(--color-text-secondary)",
      cursor: "pointer",
      transition: "all 0.15s",
    }}>
      {children}
    </button>
  );
}

function Slider({ label, value, min, max, step = 1, onChange, format }) {
  return (
    <div style={{ marginBottom: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6, fontSize: 13 }}>
        <span style={{ color: "var(--color-text-secondary)" }}>{label}</span>
        <span style={{ fontWeight: 500, fontFamily: "var(--font-mono)", fontSize: 12 }}>
          {format ? format(value) : value}
        </span>
      </div>
      <input
        type="range" min={min} max={max} step={step} value={value}
        onChange={e => onChange(Number(e.target.value))}
        style={{ width: "100%" }}
      />
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: "var(--color-text-tertiary)", marginTop: 2 }}>
        <span>{format ? format(min) : min}</span><span>{format ? format(max) : max}</span>
      </div>
    </div>
  );
}

function CommandBlock({ cmd }) {
  const [copied, setCopied] = useState(false);
  return (
    <div style={{
      background: "var(--color-background-secondary)",
      border: "0.5px solid var(--color-border-tertiary)",
      borderRadius: "var(--border-radius-md)",
      padding: "10px 14px",
      fontFamily: "var(--font-mono)",
      fontSize: 12,
      color: "var(--color-text-primary)",
      position: "relative",
      overflowX: "auto",
      whiteSpace: "pre",
    }}>
      {cmd}
      <button
        onClick={() => { navigator.clipboard?.writeText(cmd); setCopied(true); setTimeout(() => setCopied(false), 1500); }}
        style={{
          position: "absolute", top: 8, right: 8,
          background: "var(--color-background-primary)",
          border: "0.5px solid var(--color-border-secondary)",
          borderRadius: 6, padding: "3px 8px",
          fontSize: 11, cursor: "pointer",
          color: copied ? "var(--color-text-success)" : "var(--color-text-secondary)",
        }}
      >
        {copied ? "✓ copied" : "copy"}
      </button>
    </div>
  );
}

export default function AURAXDashboard() {
  const [activeTab, setActiveTab] = useState("arch");
  const [preset, setPreset] = useState("large");
  const [cfg, setCfg] = useState({ ...PRESETS.large });
  const [ftMode, setFtMode] = useState("sft");
  const [loraRank, setLoraRank] = useState(8);
  const [loraAlpha, setLoraAlpha] = useState(16);
  const [freezeLayers, setFreezeLayers] = useState(0);
  const [ftLr, setFtLr] = useState(2e-5);
  const [ftIters, setFtIters] = useState(5000);
  const [trainLr, setTrainLr] = useState(3e-4);
  const [trainIters, setTrainIters] = useState(100000);
  const [batchSize, setBatchSize] = useState(4);

  const total = calcParams(cfg);
  const cat   = paramCategory(total);

  const loraParams = ftMode === "lora"
    ? cfg.n_layer * 2 * (cfg.n_embd * loraRank * 2)
    : null;

  const breakdown = [
    { label: "Embedding", val: VOCAB_SIZE * cfg.n_embd, color: "#7F77DD" },
    { label: "Attention",  val: cfg.n_layer * 4 * cfg.n_embd * cfg.n_embd, color: "#1D9E75" },
    { label: "FFN",        val: cfg.n_layer * 3 * cfg.n_embd * cfg.n_embd * cfg.ffn, color: "#378ADD" },
  ];
  const maxBreakdown = Math.max(...breakdown.map(d => d.val));

  function applyPreset(p) {
    setPreset(p);
    setCfg({ ...PRESETS[p] });
  }

  function buildTrainCmd() {
    const flag = preset !== "large"
      ? `--preset ${preset}`
      : `--n_layer ${cfg.n_layer} --n_head ${cfg.n_head} --n_embd ${cfg.n_embd}`;
    return `python aurax_a1.py ${flag} \\\n  --batch_size ${batchSize} \\\n  --max_iters ${trainIters} \\\n  --lr ${trainLr} \\\n  --dtype bfloat16`;
  }

  function buildFtCmd() {
    const base = `python aurax_a1.py --finetune \\\n  --checkpoint checkpoints/best_model.pt \\\n  --ft_data data/finetune.jsonl \\\n  --ft_lr ${ftLr} \\\n  --ft_iters ${ftIters}`;
    if (ftMode === "lora")
      return base + ` \\\n  --lora \\\n  --lora_rank ${loraRank} \\\n  --lora_alpha ${loraAlpha}`;
    if (freezeLayers > 0)
      return base + ` \\\n  --freeze_layers ${freezeLayers}`;
    return base;
  }

  return (
    <div style={{ padding: "1.5rem 0", fontFamily: "var(--font-sans)" }}>
      <h2 className="sr-only">AURAX-A1 Model Dashboard — parameter calculator, architecture explorer, and training command builder</h2>

      {/* Header */}
      <div style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 6 }}>
          <div style={{
            padding: "3px 10px", borderRadius: "var(--border-radius-md)",
            background: cat.bg, color: cat.color,
            fontSize: 12, fontWeight: 500,
          }}>{cat.label}</div>
          <div style={{
            padding: "3px 10px", borderRadius: "var(--border-radius-md)",
            background: "var(--color-background-secondary)",
            color: "var(--color-text-secondary)", fontSize: 12,
          }}>v2.0 — SwiGLU + LoRA + SFT</div>
        </div>
        <div style={{ fontSize: 28, fontWeight: 500, color: "var(--color-text-primary)", lineHeight: 1.2 }}>
          AURAX-A1 &nbsp;
          <span style={{ color: cat.color }}>{fmtParams(total)}</span>
          {" "}parameters
        </div>
        <div style={{ fontSize: 14, color: "var(--color-text-secondary)", marginTop: 4 }}>
          GPT-style decoder · RoPE · Flash Attention · GQA · SwiGLU FFN
        </div>
      </div>

      {/* Tabs */}
      <div style={{
        display: "flex", gap: 4, marginBottom: "1.25rem",
        background: "var(--color-background-secondary)",
        padding: 4, borderRadius: "var(--border-radius-md)",
        width: "fit-content",
      }}>
        {[
          { id: "arch",  label: "Architecture" },
          { id: "train", label: "Pre-training" },
          { id: "ft",    label: "Fine-tuning" },
          { id: "info",  label: "What's new" },
        ].map(t => (
          <TabBtn key={t.id} active={activeTab === t.id} onClick={() => setActiveTab(t.id)}>
            {t.label}
          </TabBtn>
        ))}
      </div>

      {/* Architecture Tab */}
      {activeTab === "arch" && (
        <div>
          {/* Preset selector */}
          <div style={{ marginBottom: "1.25rem" }}>
            <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginBottom: 8, textTransform: "uppercase", letterSpacing: "0.06em" }}>Model preset</div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {Object.keys(PRESETS).map(p => {
                const pParams = calcParams(PRESETS[p]);
                const pCat    = paramCategory(pParams);
                return (
                  <button key={p} onClick={() => applyPreset(p)} style={{
                    padding: "8px 16px",
                    border: preset === p ? `2px solid ${pCat.color}` : "0.5px solid var(--color-border-tertiary)",
                    borderRadius: "var(--border-radius-md)",
                    background: preset === p ? pCat.bg : "var(--color-background-primary)",
                    color: preset === p ? pCat.color : "var(--color-text-secondary)",
                    cursor: "pointer", fontSize: 13, fontWeight: preset === p ? 500 : 400,
                    transition: "all 0.15s",
                  }}>
                    <div style={{ fontWeight: 500, textTransform: "uppercase", fontSize: 11 }}>{p}</div>
                    <div style={{ fontSize: 11, marginTop: 2 }}>{fmtParams(pParams)}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Custom sliders */}
          <div style={{
            background: "var(--color-background-primary)",
            border: "0.5px solid var(--color-border-tertiary)",
            borderRadius: "var(--border-radius-lg)",
            padding: "1rem 1.25rem",
            marginBottom: "1.25rem",
          }}>
            <div style={{ fontSize: 13, fontWeight: 500, marginBottom: "1rem" }}>Custom configuration</div>
            <Slider label="Transformer layers" value={cfg.n_layer} min={4} max={48} step={2}
              onChange={v => { setPreset("custom"); setCfg(c => ({...c, n_layer: v})); }} />
            <Slider label="Attention heads" value={cfg.n_head} min={4} max={64} step={4}
              onChange={v => { setPreset("custom"); setCfg(c => ({...c, n_head: v, n_embd: Math.max(c.n_embd, v*64)})); }} />
            <Slider label="Embedding dimension" value={cfg.n_embd} min={128} max={8192} step={128}
              onChange={v => { setPreset("custom"); setCfg(c => ({...c, n_embd: v})); }} />
            <Slider label="Context length" value={cfg.ctx} min={256} max={8192} step={256}
              format={v => `${fmtNum(v)} tokens`}
              onChange={v => { setPreset("custom"); setCfg(c => ({...c, ctx: v})); }} />
          </div>

          {/* Metric cards */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))", gap: 10, marginBottom: "1.25rem" }}>
            <MetricCard label="Total params" value={fmtParams(total)} accent={cat.color} />
            <MetricCard label="Layers" value={cfg.n_layer} />
            <MetricCard label="Heads" value={cfg.n_head} />
            <MetricCard label="Dim" value={cfg.n_embd} />
            <MetricCard label="Context" value={fmtNum(cfg.ctx)} sub="tokens" />
            <MetricCard label="Head dim" value={Math.floor(cfg.n_embd / cfg.n_head)} />
          </div>

          {/* Breakdown */}
          <div style={{
            background: "var(--color-background-primary)",
            border: "0.5px solid var(--color-border-tertiary)",
            borderRadius: "var(--border-radius-lg)",
            padding: "1rem 1.25rem",
          }}>
            <div style={{ fontSize: 13, fontWeight: 500, marginBottom: "0.75rem" }}>Parameter breakdown</div>
            <BarChart data={breakdown} maxVal={maxBreakdown} />
            <div style={{ marginTop: "0.75rem", padding: "10px", background: "var(--color-background-secondary)", borderRadius: "var(--border-radius-md)", fontSize: 12, color: "var(--color-text-secondary)" }}>
              Vocab {VOCAB_SIZE.toLocaleString()} · FFN mult {cfg.ffn}x · Weight tying saves ~{fmtParams(VOCAB_SIZE * cfg.n_embd)} params
            </div>
          </div>
        </div>
      )}

      {/* Pre-training Tab */}
      {activeTab === "train" && (
        <div>
          <div style={{
            background: "var(--color-background-primary)",
            border: "0.5px solid var(--color-border-tertiary)",
            borderRadius: "var(--border-radius-lg)",
            padding: "1rem 1.25rem",
            marginBottom: "1.25rem",
          }}>
            <div style={{ fontSize: 13, fontWeight: 500, marginBottom: "1rem" }}>Training hyperparameters</div>
            <Slider label="Batch size" value={batchSize} min={1} max={32} step={1}
              onChange={setBatchSize} />
            <Slider label="Learning rate" value={Math.round(trainLr * 1e5)} min={1} max={100} step={1}
              format={v => `${(v/1e5).toFixed(5)}`}
              onChange={v => setTrainLr(v / 1e5)} />
            <Slider label="Max iterations" value={trainIters} min={1000} max={500000} step={1000}
              format={v => `${fmtNum(v)}`}
              onChange={setTrainIters} />
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: "1.25rem" }}>
            <MetricCard label="Effective batch" value={batchSize * 8} sub="×8 grad accum" />
            <MetricCard label="Total tokens" value={fmtNum(trainIters * batchSize * 8 * cfg.ctx)} />
          </div>

          <div style={{
            background: "var(--color-background-primary)",
            border: "0.5px solid var(--color-border-tertiary)",
            borderRadius: "var(--border-radius-lg)",
            padding: "1rem 1.25rem",
          }}>
            <div style={{ fontSize: 13, fontWeight: 500, marginBottom: "0.75rem" }}>Generated command</div>
            <CommandBlock cmd={buildTrainCmd()} />
            <div style={{ marginTop: 10, fontSize: 12, color: "var(--color-text-secondary)" }}>
              Put your training text in <code style={{ fontFamily: "var(--font-mono)" }}>data/train.txt</code>. Checkpoints saved to <code style={{ fontFamily: "var(--font-mono)" }}>checkpoints/</code>
            </div>
          </div>

          <div style={{
            marginTop: "1rem",
            background: "var(--color-background-secondary)",
            borderRadius: "var(--border-radius-md)",
            padding: "1rem",
          }}>
            <div style={{ fontSize: 13, fontWeight: 500, marginBottom: 8 }}>LR schedule — cosine decay + warmup</div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {[
                { phase: "Warmup", iters: "0 → 2000", lr: `0 → ${trainLr.toExponential(0)}`, color: "#1D9E75" },
                { phase: "Cosine decay", iters: `2000 → ${fmtNum(trainIters)}`, lr: `${trainLr.toExponential(0)} → ${(trainLr/10).toExponential(0)}`, color: "#378ADD" },
              ].map(row => (
                <div key={row.phase} style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 12 }}>
                  <div style={{ width: 8, height: 8, borderRadius: "50%", background: row.color, flexShrink: 0 }} />
                  <span style={{ fontWeight: 500, width: 110 }}>{row.phase}</span>
                  <span style={{ color: "var(--color-text-secondary)", flex: 1 }}>Steps {row.iters}</span>
                  <code style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>{row.lr}</code>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Fine-tuning Tab */}
      {activeTab === "ft" && (
        <div>
          {/* Mode selector */}
          <div style={{ marginBottom: "1.25rem" }}>
            <div style={{ fontSize: 12, color: "var(--color-text-secondary)", marginBottom: 8, textTransform: "uppercase", letterSpacing: "0.06em" }}>Fine-tuning mode</div>
            <div style={{ display: "flex", gap: 8 }}>
              {[
                { id: "sft",  label: "Full SFT", desc: "Sab params train" },
                { id: "lora", label: "LoRA", desc: "Memory efficient" },
              ].map(m => (
                <button key={m.id} onClick={() => setFtMode(m.id)} style={{
                  padding: "10px 18px",
                  border: ftMode === m.id ? "2px solid #7F77DD" : "0.5px solid var(--color-border-tertiary)",
                  borderRadius: "var(--border-radius-md)",
                  background: ftMode === m.id ? "#EEEDFE" : "var(--color-background-primary)",
                  color: ftMode === m.id ? "#534AB7" : "var(--color-text-secondary)",
                  cursor: "pointer", textAlign: "left",
                }}>
                  <div style={{ fontWeight: 500, fontSize: 13 }}>{m.label}</div>
                  <div style={{ fontSize: 11, marginTop: 2 }}>{m.desc}</div>
                </button>
              ))}
            </div>
          </div>

          <div style={{
            background: "var(--color-background-primary)",
            border: "0.5px solid var(--color-border-tertiary)",
            borderRadius: "var(--border-radius-lg)",
            padding: "1rem 1.25rem",
            marginBottom: "1.25rem",
          }}>
            <div style={{ fontSize: 13, fontWeight: 500, marginBottom: "1rem" }}>
              {ftMode === "lora" ? "LoRA settings" : "SFT settings"}
            </div>

            {ftMode === "lora" && <>
              <Slider label="LoRA rank" value={loraRank} min={4} max={128} step={4}
                onChange={setLoraRank} />
              <Slider label="LoRA alpha" value={loraAlpha} min={4} max={128} step={4}
                onChange={setLoraAlpha} />
            </>}

            {ftMode === "sft" && (
              <Slider label="Freeze first N layers" value={freezeLayers} min={0} max={cfg.n_layer - 1}
                onChange={setFreezeLayers} />
            )}

            <Slider label="Fine-tune LR" value={Math.round(ftLr * 1e6)} min={1} max={100} step={1}
              format={v => `${(v/1e6).toFixed(6)}`}
              onChange={v => setFtLr(v / 1e6)} />
            <Slider label="Fine-tune iterations" value={ftIters} min={500} max={50000} step={500}
              format={v => fmtNum(v)}
              onChange={setFtIters} />
          </div>

          {/* Trainable param estimate */}
          {ftMode === "lora" && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginBottom: "1.25rem" }}>
              <MetricCard label="Total params" value={fmtParams(total)} />
              <MetricCard label="LoRA params" value={fmtParams(loraParams)} accent="#534AB7" />
              <MetricCard
                label="Trainable %"
                value={`${((loraParams / total) * 100).toFixed(1)}%`}
                accent="#0F6E56"
                sub={`rank=${loraRank}, α=${loraAlpha}`}
              />
            </div>
          )}

          {ftMode === "sft" && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: "1.25rem" }}>
              <MetricCard label="Frozen layers" value={freezeLayers} sub={`of ${cfg.n_layer} total`} />
              <MetricCard label="Trainable layers" value={cfg.n_layer - freezeLayers} accent="#0F6E56" />
            </div>
          )}

          <div style={{
            background: "var(--color-background-primary)",
            border: "0.5px solid var(--color-border-tertiary)",
            borderRadius: "var(--border-radius-lg)",
            padding: "1rem 1.25rem",
            marginBottom: "1rem",
          }}>
            <div style={{ fontSize: 13, fontWeight: 500, marginBottom: "0.75rem" }}>Generated command</div>
            <CommandBlock cmd={buildFtCmd()} />
          </div>

          <div style={{
            background: "var(--color-background-secondary)",
            borderRadius: "var(--border-radius-md)",
            padding: "1rem",
            fontSize: 12,
            color: "var(--color-text-secondary)",
          }}>
            <div style={{ fontWeight: 500, fontSize: 13, marginBottom: 6, color: "var(--color-text-primary)" }}>JSONL data format</div>
            <code style={{ fontFamily: "var(--font-mono)", display: "block", lineHeight: 1.7 }}>
              {`{"prompt": "What is AI?", "response": "AI is..."}\n{"prompt": "Write a poem", "response": "..."}`}
            </code>
            <div style={{ marginTop: 8 }}>Loss sirf response tokens pe compute hoti hai (prompt ignore).</div>
          </div>
        </div>
      )}

      {/* What's new Tab */}
      {activeTab === "info" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {[
            {
              icon: "ti-bolt",
              title: "SwiGLU FFN (upgraded from GELU)",
              desc: "LLaMA / Mistral / Gemma-style gated FFN. SiLU(gate) × up → down projection. Better gradient flow and performance.",
              color: "#BA7517", bg: "#FAEEDA",
            },
            {
              icon: "ti-adjustments",
              title: "LoRA fine-tuning",
              desc: "Low-Rank Adaptation — sirf q_proj aur v_proj mein low-rank matrices add hoti hain. 99%+ params freeze rahte hain. VRAM bahut kam lagti hai.",
              color: "#534AB7", bg: "#EEEDFE",
            },
            {
              icon: "ti-message-chatbot",
              title: "Instruction / SFT fine-tuning",
              desc: "JSONL format mein prompt-response pairs se fine-tune karo. Loss sirf response pe, prompt masked. Chat model banao.",
              color: "#0F6E56", bg: "#E1F5EE",
            },
            {
              icon: "ti-layers-intersect",
              title: "Layer freezing",
              desc: "Fine-tuning mein embedding aur pehle N layers freeze kar sakte ho. Partial fine-tune for domain adaptation.",
              color: "#185FA5", bg: "#E6F1FB",
            },
            {
              icon: "ti-device-analytics",
              title: "Perplexity evaluation",
              desc: "Fine-tuning mein val set pe perplexity compute hoti hai. Best checkpoint perplexity ke basis pe save hota hai.",
              color: "#3B6D11", bg: "#EAF3DE",
            },
            {
              icon: "ti-stack",
              title: "Model size presets",
              desc: "Nano (~30M) · Small (~85M) · Medium (~350M) · Large (~1.2B) · XL (~6.7B) — ek flag se architecture set karo.",
              color: "#888780", bg: "#F1EFE8",
            },
          ].map(item => (
            <div key={item.title} style={{
              background: "var(--color-background-primary)",
              border: "0.5px solid var(--color-border-tertiary)",
              borderRadius: "var(--border-radius-lg)",
              padding: "14px 16px",
              display: "flex", gap: 14,
            }}>
              <div style={{
                width: 36, height: 36, borderRadius: "var(--border-radius-md)",
                background: item.bg, color: item.color,
                display: "flex", alignItems: "center", justifyContent: "center",
                flexShrink: 0,
              }}>
                <i className={`ti ${item.icon}`} style={{ fontSize: 18 }} aria-hidden="true" />
              </div>
              <div>
                <div style={{ fontWeight: 500, fontSize: 14, marginBottom: 4 }}>{item.title}</div>
                <div style={{ fontSize: 13, color: "var(--color-text-secondary)", lineHeight: 1.6 }}>{item.desc}</div>
              </div>
            </div>
          ))}

          <div style={{
            background: "var(--color-background-secondary)",
            borderRadius: "var(--border-radius-md)",
            padding: "1rem",
            fontSize: 12,
            color: "var(--color-text-secondary)",
          }}>
            <span style={{ fontWeight: 500, color: "var(--color-text-primary)" }}>Architecture stays the same</span> — sab existing checkpoints compatible hain. SwiGLU update backward-compatible nahi hai; fresh train karo ya purana GELU code use karo.
          </div>
        </div>
      )}
    </div>
  );
}
