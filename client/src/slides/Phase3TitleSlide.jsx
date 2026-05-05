export default function Phase3TitleSlide() {
  return (
    <div className="flex items-center justify-center h-full px-8">
      <div className="text-center max-w-4xl">
        <div className="fade-up opacity-0 stagger-1">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-accent/10 border border-accent/20 mb-8">
            <span className="w-2 h-2 rounded-full bg-accent animate-pulse" />
            <span className="text-xs font-mono text-accent tracking-wider uppercase">Phase 3 — Temporal Modeling</span>
          </div>
        </div>

        <h1 className="text-5xl md:text-6xl lg:text-7xl font-bold mb-6 fade-up opacity-0 stagger-2 leading-tight">
          <span className="gradient-text">GRU & Horizon Ensembling</span>
          <br />
          <span className="text-text-primary text-3xl md:text-4xl">Capturing Sequential Dynamics</span>
        </h1>

        <p className="text-lg md:text-xl text-text-secondary max-w-2xl mx-auto mb-12 fade-up opacity-0 stagger-3">
          Modeling temporal dependencies using Gated Recurrent Units and strategically ensembling models based on prediction horizons.
        </p>

        <div className="flex flex-wrap justify-center gap-4 fade-up opacity-0 stagger-4">
          {['GRU', 'Time-Series Modeling', 'LightGBM Ensembling', 'Horizon-Specific Prediction'].map((tag) => (
            <span key={tag} className="px-4 py-2 rounded-lg bg-surface-lighter border border-border text-sm text-text-secondary font-mono">
              {tag}
            </span>
          ))}
        </div>

        <div className="mt-16 fade-up opacity-0 stagger-5">
          <div className="inline-flex items-center gap-6 text-sm text-text-muted">
            <div className="flex items-center gap-2">
              <div className="w-8 h-8 rounded-full bg-primary/20 flex items-center justify-center">
                <svg className="w-4 h-4 text-primary-light" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
              </div>
              <span>Temporal Dynamics</span>
            </div>
            <div className="w-px h-4 bg-border" />
            <span className="font-mono text-xs">Phase - 3</span>
            <div className="w-px h-4 bg-border" />
            <span className="font-mono text-xs">GRU & Ensembling</span>
          </div>
        </div>
      </div>
    </div>
  )
}
