import { useState } from 'react';
import { UploadForm } from './components/UploadForm';
import { ResultsDashboard } from './components/ResultsDashboard';
import { ModelMetricsPage } from './components/ModelMetricsPage';
import type { ApiResponse } from './types';
function App() {
  const [result, setResult] = useState<ApiResponse | null>(null);
  const [xrayUrl, setXrayUrl] = useState<string | null>(null);
  const [ctUrl, setCtUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [currentView, setCurrentView] = useState<'diagnostics' | 'analytics'>('diagnostics');

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-white/80 backdrop-blur-md sticky top-0 z-50 border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-6 py-4 min-h-[4rem] flex justify-center items-center text-center w-full">
          <h1 className="text-xl sm:text-2xl font-bold text-blue-900 leading-snug">
            Automatic Detection of Viral Pneumonia via Advanced Deep Learning Networks with Multi-Modality Images
          </h1>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-12 w-full flex-1 flex flex-col items-center">
        <div className="flex bg-slate-200/80 p-1.5 rounded-2xl mb-10 w-full max-w-md mx-auto shadow-inner">
          <button
            onClick={() => setCurrentView('diagnostics')}
            className={`flex-1 py-3 text-sm font-bold rounded-xl transition-all duration-300 ${currentView === 'diagnostics' ? 'bg-white text-blue-700 shadow-md transform scale-[1.02]' : 'text-slate-500 hover:text-slate-800 hover:bg-white/50'}`}
          >
            Diagnostic Tools
          </button>
          <button
            onClick={() => setCurrentView('analytics')}
            className={`flex-1 py-3 text-sm font-bold rounded-xl transition-all duration-300 ${currentView === 'analytics' ? 'bg-white text-blue-700 shadow-md transform scale-[1.02]' : 'text-slate-500 hover:text-slate-800 hover:bg-white/50'}`}
          >
            Model Analytics
          </button>
        </div>

        {currentView === 'diagnostics' ? (
          <>
            <div className="text-center max-w-2xl mb-12">
              <h2 className="text-4xl font-extrabold text-slate-900 mb-4 tracking-tight">
                AI-Powered Pneumonia Detection
              </h2>
              <p className="text-lg text-slate-600">
                Upload chest X-ray or CT scans for instant, highly accurate diagnostic support powered by our ensemble of deep learning models.
              </p>
            </div>

            <div className="w-full flex justify-center">
              {!result && !loading && (
                <UploadForm setLoading={setLoading} setResult={setResult} setXrayUrl={setXrayUrl} setCtUrl={setCtUrl} />
              )}

              {result && !loading && (
                <ResultsDashboard
                  data={result}
                  xrayUrl={xrayUrl}
                  ctUrl={ctUrl}
                  onReset={() => {
                    setResult(null);
                    setXrayUrl(null);
                    setCtUrl(null);
                  }}
                />
              )}

              {loading && (
                <div className="mt-8 flex flex-col items-center justify-center gap-6 min-h-[300px]">
                  <div className="w-16 h-16 border-4 border-slate-200 border-t-blue-600 rounded-full animate-spin"></div>
                  <div className="text-center">
                    <span className="font-semibold text-xl text-slate-800 block mb-1">Analyzing Scan...</span>
                    <span className="text-slate-500">Running through ResNet, DenseNet, and EfficientNet ensemble</span>
                  </div>
                </div>
              )}
            </div>
          </>
        ) : (
          <ModelMetricsPage data={result} />
        )}
      </main>

      <footer className="py-8 text-center text-sm text-slate-400 border-t border-slate-200 mt-auto">
        <p>For diagnostic support purposes only. Not a substitute for professional medical advice.</p>
      </footer>
    </div>
  );
}

export default App;
