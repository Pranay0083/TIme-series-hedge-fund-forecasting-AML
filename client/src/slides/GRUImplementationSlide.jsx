export default function GRUImplementationSlide() {
  return (
    <div className="flex items-center justify-center h-full px-8">
      <div className="max-w-6xl w-full">
        <div className="fade-up opacity-0 stagger-1 mb-2">
          <span className="text-xs font-mono text-accent tracking-wider uppercase">Phase 3 / Implementation Details</span>
        </div>
        <h2 className="text-4xl md:text-5xl font-bold mb-8 fade-up opacity-0 stagger-1">
          <span className="gradient-text">How We Built the GRU</span>
        </h2>
        
        <div className="grid lg:grid-cols-2 gap-8">
          <div className="space-y-6 fade-up opacity-0 stagger-2">
            <p className="text-text-secondary text-lg">
              Our implementation uses a custom architecture designed to process temporal data while retaining the immediate impact of strong engineered features.
            </p>
            
            <div className="space-y-4">
              {[
                {
                  step: '1. Input Projection Block',
                  desc: 'Heterogeneous input features are projected via Linear+LayerNorm+SiLU layers. Decision: This stabilizes GRU gradients across highly varying financial metrics.',
                  icon: 'M3 4a1 1 0 011-1h16a1 1 0 011 1v2.586a1 1 0 01-.293.707l-6.414 6.414a1 1 0 00-.293.707V17l-4 4v-6.586a1 1 0 00-.293-.707L3.293 7.293A1 1 0 013 6.586V4z'
                },
                {
                  step: '2. 2-Layer GRU Encoder',
                  desc: 'Processes per-entity time-ordered feature sequences. Decision: Kept to 2 layers to stay within our T4 memory budget while capturing sufficient temporal depth.',
                  icon: 'M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15'
                },
                {
                  step: '3. Critical Feature Bypass',
                  desc: 'The GRU\'s final hidden state is concatenated directly with the current timestep\'s critical features (spreads, z-scores). Decision: Prevents the GRU from bottlenecking or "forgetting" immediate, high-signal current-state indicators.',
                  icon: 'M8 7h12m0 0l-4-4m4 4l-4 4m0 6H4m0 0l4 4m-4-4l4-4'
                },
                {
                  step: '4. Residual MLP Head',
                  desc: 'The concatenated vector flows through a 3-layer MLP. Decision: Provides a final non-linear transformation space to weigh historical context against immediate signals.',
                  icon: 'M13 10V3L4 14h7v7l9-11h-7z'
                }
              ].map((item, i) => (
                <div key={i} className="glass-card p-4 flex gap-4 items-start border border-border/50 hover:border-primary/30 transition-all duration-300">
                  <div className="w-10 h-10 rounded-lg bg-primary/20 flex items-center justify-center shrink-0 mt-1">
                    <svg className="w-5 h-5 text-primary-light" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d={item.icon} />
                    </svg>
                  </div>
                  <div>
                    <h3 className="font-semibold text-text-primary mb-1">{item.step}</h3>
                    <p className="text-sm text-text-secondary leading-relaxed">{item.desc}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
          
          <div className="fade-up opacity-0 stagger-3 flex flex-col justify-center">
            <div className="glass p-6 rounded-2xl border border-border/50 relative overflow-hidden group">
               <div className="absolute inset-0 bg-gradient-to-br from-primary/5 to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-500"></div>
               
               <h3 className="text-center text-sm font-mono text-text-muted mb-6 uppercase tracking-wider">Architecture Flow</h3>
               
               <div className="flex flex-col items-center justify-center space-y-4">
                 
                 <div className="flex w-full justify-between gap-4">
                    <div className="flex-1 flex flex-col items-center">
                       <div className="text-[10px] font-mono text-text-muted mb-1 text-center">Historical Sequence</div>
                       <div className="w-full h-12 bg-surface border border-border rounded flex items-center justify-center text-xs">x_seq [T steps]</div>
                       <div className="w-px h-6 bg-border"></div>
                       <div className="w-full h-10 bg-primary/10 border border-primary/30 rounded flex items-center justify-center text-xs text-primary-light">Proj. Block</div>
                       <div className="w-px h-6 bg-border"></div>
                       <div className="w-full h-16 bg-primary/20 border border-primary/40 rounded flex items-center justify-center font-bold text-sm text-primary-light shadow-[0_0_15px_rgba(99,102,241,0.1)]">GRU (2 Layers)</div>
                    </div>

                    <div className="flex-1 flex flex-col items-center justify-end pb-8 relative">
                       <div className="text-[10px] font-mono text-text-muted mb-1 text-center">Current Timestep</div>
                       <div className="w-full h-12 bg-surface border border-border rounded flex items-center justify-center text-xs border-dashed border-2">x_critical (Spreads)</div>
                       <div className="absolute bottom-0 w-px h-[100px] bg-border/50 border-dashed border-l-2 left-1/2 -translate-x-1/2"></div>
                    </div>
                 </div>

                 <div className="flex gap-4 items-center">
                    <svg className="w-4 h-4 text-text-muted" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 14l-7 7m0 0l-7-7m7 7V3" />
                    </svg>
                    <div className="text-xs font-mono text-text-muted">Concat</div>
                    <svg className="w-4 h-4 text-text-muted" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 14l-7 7m0 0l-7-7m7 7V3" />
                    </svg>
                 </div>

                 <div className="w-3/4 h-12 bg-accent/20 border border-accent/40 rounded flex items-center justify-center text-xs font-bold text-accent">Combined Vector</div>
                 
                 <div className="w-px h-4 bg-border"></div>
                 
                 <div className="w-1/2 h-10 bg-surface-lighter border border-success/30 rounded flex items-center justify-center text-xs text-success-light shadow-inner">MLP Head</div>

                 <div className="w-px h-4 bg-border"></div>

                 <div className="w-1/3 h-8 bg-success/20 border border-success rounded-full flex items-center justify-center text-xs font-bold text-success shadow-[0_0_10px_rgba(34,197,94,0.3)]">Prediction</div>
               </div>
               
               <div className="mt-6 p-3 bg-surface rounded-lg border border-border text-[11px] text-text-muted text-center italic relative z-10 leading-relaxed">
                 Bypassing the GRU with critical engineered features ensures the model doesn't dilute strong immediate signals with historical sequence noise.
               </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
