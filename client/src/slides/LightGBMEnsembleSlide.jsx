export default function LightGBMEnsembleSlide() {
  return (
    <div className="flex items-center justify-center h-full px-8">
      <div className="max-w-5xl w-full">
        <div className="fade-up opacity-0 stagger-1 mb-2">
          <span className="text-xs font-mono text-accent tracking-wider uppercase">Phase 3 / Multi-Horizon Strategy</span>
        </div>
        <h2 className="text-4xl md:text-5xl font-bold mb-8 fade-up opacity-0 stagger-1">
          <span className="gradient-text">Hybrid Model Strategy</span>
        </h2>
        
        <p className="text-lg text-text-secondary mb-10 fade-up opacity-0 stagger-2 max-w-3xl">
          Different time horizons exhibit different characteristics. Short-term predictions benefit from sequential modeling, while longer horizons rely more on fundamental feature interactions. We optimized our model choice per horizon.
        </p>

        <div className="grid md:grid-cols-2 gap-8 mb-12">
          {/* GRU for Short Horizon */}
          <div className="glass-card p-6 border-primary/30 fade-up opacity-0 stagger-3 relative overflow-hidden group hover:-translate-y-1 transition-all duration-300">
            <div className="absolute -right-10 -top-10 w-32 h-32 bg-primary/10 rounded-full blur-2xl group-hover:bg-primary/20 transition-all"></div>
            
            <div className="flex items-center gap-4 mb-4 relative z-10">
              <div className="w-12 h-12 rounded-xl bg-primary/20 flex items-center justify-center">
                <svg className="w-6 h-6 text-primary-light" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
                </svg>
              </div>
              <div>
                <h3 className="text-xl font-bold text-text-primary">GRU</h3>
                <span className="text-sm font-mono text-primary-light">Short-Term Predictions</span>
              </div>
            </div>
            
            <div className="bg-surface-lighter rounded-lg p-3 mb-4 border border-border inline-flex items-center gap-3 relative z-10">
               <span className="text-sm text-text-muted">Target Horizons:</span>
               <span className="px-3 py-1 bg-primary/20 text-primary-light font-mono text-sm rounded">Horizon 1</span>
               <span className="px-3 py-1 bg-primary/20 text-primary-light font-mono text-sm rounded">Horizon 3</span>
            </div>
            
            <p className="text-sm text-text-secondary leading-relaxed relative z-10">
              For immediate futures (1 and 3 periods ahead), sequential market memory is crucial. GRUs excel here by capturing recent price actions, momentum shifts, and short-lived temporal dependencies.
            </p>
          </div>

          {/* LightGBM for Long Horizon */}
          <div className="glass-card p-6 border-success/30 fade-up opacity-0 stagger-4 relative overflow-hidden group hover:-translate-y-1 transition-all duration-300">
            <div className="absolute -right-10 -top-10 w-32 h-32 bg-success/10 rounded-full blur-2xl group-hover:bg-success/20 transition-all"></div>
            
            <div className="flex items-center gap-4 mb-4 relative z-10">
              <div className="w-12 h-12 rounded-xl bg-success/20 flex items-center justify-center">
                <svg className="w-6 h-6 text-success" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 7v10c0 2.21 3.582 4 8 4s8-1.79 8-4V7M4 7c0 2.21 3.582 4 8 4s8-1.79 8-4M4 7c0-2.21 3.582-4 8-4s8 1.79 8 4m0 5c0 2.21-3.582 4-8 4s-8-1.79-8-4" />
                </svg>
              </div>
              <div>
                <h3 className="text-xl font-bold text-text-primary">LightGBM</h3>
                <span className="text-sm font-mono text-success">Long-Term Predictions</span>
              </div>
            </div>
            
            <div className="bg-surface-lighter rounded-lg p-3 mb-4 border border-border inline-flex items-center gap-3 relative z-10">
               <span className="text-sm text-text-muted">Target Horizons:</span>
               <span className="px-3 py-1 bg-success/20 text-success font-mono text-sm rounded">Horizon 10</span>
               <span className="px-3 py-1 bg-success/20 text-success font-mono text-sm rounded">Horizon 25</span>
            </div>
            
            <p className="text-sm text-text-secondary leading-relaxed relative z-10">
              For extended futures (10 and 25 periods ahead), LightGBM was already giving very good accuracy by capturing fundamental tabular feature interactions. We decided to retain it specifically for these longer horizons.
            </p>
          </div>
        </div>
        
        {/* Ensembling Flow & Results */}
        <div className="grid md:grid-cols-5 gap-6 fade-up opacity-0 stagger-5">
           <div className="md:col-span-3">
             <h3 className="text-sm font-semibold text-text-primary uppercase tracking-wider mb-4 flex items-center gap-2">
                <div className="w-4 h-0.5 bg-accent" />
                Final Ensembled Pipeline
             </h3>
             <div className="glass p-4 rounded-xl border border-border flex items-center justify-between overflow-x-auto h-32">
                <div className="flex flex-col items-center shrink-0">
                   <div className="text-xs font-mono text-text-muted mb-2">Input</div>
                   <div className="w-14 h-10 bg-surface rounded border border-border flex items-center justify-center text-[10px]">Features</div>
                </div>
                
                <div className="flex items-center text-text-muted px-2 shrink-0">
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14 5l7 7m0 0l-7 7m7-7H3" />
                  </svg>
                </div>

                <div className="flex flex-col gap-2 shrink-0">
                   <div className="px-3 py-1.5 bg-primary/10 border border-primary/30 rounded text-[10px] text-primary-light font-mono flex justify-between w-40 gap-2">
                     <span className="font-bold">GRU</span> <span>h = 1, 3</span>
                   </div>
                   <div className="px-3 py-1.5 bg-success/10 border border-success/30 rounded text-[10px] text-success font-mono flex justify-between w-40 gap-2">
                     <span className="font-bold">LightGBM</span> <span>h = 10, 25</span>
                   </div>
                </div>
                
                <div className="flex items-center text-text-muted px-2 shrink-0">
                  <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14 5l7 7m0 0l-7 7m7-7H3" />
                  </svg>
                </div>

                <div className="flex flex-col items-center shrink-0">
                   <div className="text-xs font-mono text-text-muted mb-2">Output</div>
                   <div className="w-20 h-10 bg-accent/20 border border-accent/40 rounded flex items-center justify-center text-[10px] text-accent font-bold text-center leading-tight shadow-[0_0_15px_rgba(236,72,153,0.2)]">Hybrid<br/>Ensemble</div>
                </div>
             </div>
           </div>

           <div className="md:col-span-2">
             <h3 className="text-sm font-semibold text-text-primary uppercase tracking-wider mb-4 flex items-center gap-2">
                <div className="w-4 h-0.5 bg-danger" />
                Performance Boost
             </h3>
             <div className="glass p-5 rounded-xl border border-danger/30 h-32 flex flex-col justify-center">
                <div className="flex justify-between items-end mb-3">
                   <div className="text-sm text-text-secondary">Normal GRU (All Horizons)</div>
                   <div className="text-xl font-mono text-text-muted">0.16</div>
                </div>
                <div className="w-full h-px bg-border mb-3" />
                <div className="flex justify-between items-end">
                   <div className="text-sm font-bold text-danger-light">Hybrid Ensemble</div>
                   <div className="text-2xl font-mono font-bold text-danger shadow-[0_0_10px_rgba(239,68,68,0.2)]">0.18</div>
                </div>
             </div>
           </div>
        </div>

      </div>
    </div>
  )
}
