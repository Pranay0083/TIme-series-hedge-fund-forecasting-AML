export default function WhyGRUSlide() {
  return (
    <div className="flex items-center justify-center h-full px-8">
      <div className="max-w-6xl w-full">
        <div className="fade-up opacity-0 stagger-1 mb-2">
          <span className="text-xs font-mono text-accent tracking-wider uppercase">Phase 3 / Model Selection</span>
        </div>
        <h2 className="text-4xl md:text-5xl font-bold mb-8 fade-up opacity-0 stagger-1">
          <span className="gradient-text">Data-Driven Decision: Why GRU?</span>
        </h2>
        
        <p className="text-lg text-text-secondary mb-8 fade-up opacity-0 stagger-2 max-w-4xl">
          Moving from tabular models to temporal models required evaluating our data constraints against available sequence architectures. Here is how we arrived at our choice.
        </p>

        <div className="grid md:grid-cols-2 gap-6 mb-8">
          {/* Data Profile */}
          <div className="glass-card p-6 border-primary/30 fade-up opacity-0 stagger-3">
             <h3 className="text-sm font-semibold text-text-primary uppercase tracking-wider mb-4 flex items-center gap-2">
                <div className="w-4 h-0.5 bg-primary" />
                Our Data Constraints
             </h3>
             <ul className="space-y-3 text-sm text-text-secondary">
               <li className="flex gap-2">
                 <span className="text-primary-light">▹</span>
                 <span><b>Structure:</b> Financial entities (identified by 'code') observed across multiple, irregularly noisy timesteps.</span>
               </li>
               <li className="flex gap-2">
                 <span className="text-primary-light">▹</span>
                 <span><b>Heterogeneity:</b> Wide mix of critical engineered features (spreads, z-scores) alongside raw sequential data.</span>
               </li>
               <li className="flex gap-2">
                 <span className="text-primary-light">▹</span>
                 <span><b>Hardware Limits:</b> Must fit and train efficiently within a standard T4 GPU memory budget while maximizing throughput.</span>
               </li>
             </ul>
          </div>

          {/* Architecture Options */}
          <div className="glass-card p-6 border-success/30 fade-up opacity-0 stagger-4">
             <h3 className="text-sm font-semibold text-text-primary uppercase tracking-wider mb-4 flex items-center gap-2">
                <div className="w-4 h-0.5 bg-success" />
                Evaluated Architectures
             </h3>
             <div className="space-y-4">
                <div className="bg-surface-lighter rounded p-3 border border-border">
                  <div className="flex justify-between items-center mb-1">
                    <span className="font-bold text-text-primary">LSTM (Long Short-Term Memory)</span>
                    <span className="text-[10px] uppercase font-mono px-2 py-0.5 rounded bg-danger/20 text-danger">Rejected</span>
                  </div>
                  <p className="text-xs text-text-secondary">Has a separate cell state and more gates (forget, input, output). More parameters mean higher risk of overfitting on our noisy financial sequences, and higher memory overhead.</p>
                </div>
                <div className="bg-surface-lighter rounded p-3 border border-border border-l-2 border-l-success">
                  <div className="flex justify-between items-center mb-1">
                    <span className="font-bold text-success">GRU (Gated Recurrent Unit)</span>
                    <span className="text-[10px] uppercase font-mono px-2 py-0.5 rounded bg-success/20 text-success">Selected</span>
                  </div>
                  <p className="text-xs text-text-secondary">Combines forget and input gates into a single update gate. Fewer parameters make it computationally efficient and less prone to overfitting, fitting perfectly in our T4 budget.</p>
                </div>
             </div>
          </div>
        </div>
        
        <div className="fade-up opacity-0 stagger-5">
          <div className="glass p-5 rounded-xl border border-border border-l-4 border-l-accent flex items-start gap-4">
             <div className="mt-1">
               <svg className="w-6 h-6 text-accent" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                 <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
               </svg>
             </div>
             <div>
               <h4 className="font-semibold text-text-primary">Final Verdict</h4>
               <p className="text-sm text-text-secondary mt-1">
                 We selected a <strong>lightweight 2-layer GRU</strong>. It provides sufficient capacity to learn entity-specific temporal trajectories without the memory bloat and overfitting dangers of deeper or more complex LSTM networks.
               </p>
             </div>
          </div>
        </div>

      </div>
    </div>
  )
}
