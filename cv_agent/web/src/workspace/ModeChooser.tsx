type Props = { onChoose: (mode: "analysis" | "annotation") => void };

export default function ModeChooser({ onChoose }: Props) {
  return <main className="mode-page"><div className="mode-shell">
    <div className="mode-brand"><span className="dot" /> ENDO CANAL</div>
    <p className="mode-eyebrow">X-RAY WORKSPACE</p><h1>How would you like to work?</h1>
    <p className="mode-intro">Choose a workspace for the selected tooth. You can switch modes later.</p>
    <div className="mode-grid">
      <button className="mode-card" onClick={() => onChoose("analysis")}>
        <span className="mode-icon" aria-hidden="true">⌁</span><span className="mode-card-title">Analysis mode <b>→</b></span><span>Review a selected tooth with the canal analysis agent, evidence and findings.</span><small>AGENT-ASSISTED REVIEW</small>
      </button>
      <button className="mode-card" onClick={() => onChoose("annotation")}>
        <span className="mode-icon" aria-hidden="true">✎</span><span className="mode-card-title">Annotation mode <b>→</b></span><span>Trace canals, mark root types and use image annotation tools.</span><small>CLINICIAN WORKSPACE</small>
      </button>
    </div><p className="mode-foot">Local case history stays available in both workspaces.</p>
  </div></main>;
}
