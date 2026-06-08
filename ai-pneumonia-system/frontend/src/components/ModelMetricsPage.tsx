import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar } from 'recharts';

import type { ApiResponse } from '../types';

const modelData = [
  { name: 'ResNet50', accuracy: 95.6, precision: 93.9, recall: 94.7, f1: 94.3 },
  { name: 'DenseNet121', accuracy: 97.2, precision: 95.8, recall: 96.5, f1: 96.1 },
  { name: 'EfficientNetB4', accuracy: 96.4, precision: 94.8, recall: 95.6, f1: 95.2 },
];
export function ModelMetricsPage({ data }: { data: ApiResponse | null }) {
  if (!data) {
    return (
      <div className="w-full text-center py-20 animate-in fade-in">
        <h2 className="text-2xl font-bold text-slate-700 mb-2">No Analysis Data Yet</h2>
        <p className="text-slate-500 max-w-md mx-auto">Upload a Chest X-Ray and CT Scan in the Diagnostic Tools tab to view the real-time AI model metrics and see which model performed best on your specific scan.</p>
      </div>
    );
  }

  const { patient_record } = data;
  const preds = patient_record.Predictions;

  const uploadData = [
    { name: 'ResNet50', confidence: preds.resnet.confidence },
    { name: 'DenseNet121', confidence: preds.densenet.confidence },
    { name: 'EfficientNetB4', confidence: preds.efficientnet.confidence },
  ];
  const bestModelName = patient_record.BestModel;
  const bestModelConfidence = uploadData.find(d => d.name === bestModelName)?.confidence || 0;

  return (
    <div className="w-full animate-in fade-in slide-in-from-bottom-4 duration-700 space-y-8">

      {/* Dynamic Best Model Banner */}
      <div className="bg-gradient-to-br from-indigo-900 via-blue-900 to-slate-900 rounded-3xl p-8 sm:p-10 shadow-xl border border-blue-800/50 relative overflow-hidden">
        
        <div className="relative z-10 flex flex-col md:flex-row gap-8 items-start md:items-center">
          <div className="flex-1">
            <span className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/20 text-blue-300 font-bold text-sm uppercase tracking-wider mb-4 border border-blue-400/30">
              Top Performer Analyzed
            </span>
            <h2 className="text-4xl sm:text-5xl font-extrabold text-white mb-4 tracking-tight">
              {bestModelName}
            </h2>
            <p className="text-blue-100/80 text-lg leading-relaxed max-w-xl mb-6">
              Based on the uploaded image analysis, {bestModelName} generated the most confident prediction ({bestModelConfidence.toFixed(2)}%) and was selected as the dominant diagnostic result.
            </p>

            <div className="flex flex-wrap gap-4">
              <div className="bg-white/10 backdrop-blur-sm rounded-xl px-5 py-4 border border-white/10 text-center">
                <p className="text-blue-200 text-sm font-semibold mb-1 uppercase tracking-wider">Prediction Confidence</p>
                <p className="text-3xl font-black text-white">{bestModelConfidence.toFixed(2)}%</p>
              </div>
            </div>
          </div>
        </div>
      </div>



      {/* Static Analysis Metrics Sections */}
      <div className="grid lg:grid-cols-2 gap-8 pt-6 border-t border-slate-200/60 mt-8">
        {/* Bar Chart Representation for Static Data */}
        <div className="bg-white p-6 rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] border border-slate-100 flex flex-col">
          <h3 className="text-xl font-bold text-slate-800 mb-6 flex items-center gap-2">
            Overall Model Performance Benchmark
          </h3>
          <div className="flex-1 min-h-[350px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelData} margin={{ top: 20, right: 30, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fill: '#64748b', fontWeight: 600 }} axisLine={false} tickLine={false} />
                <YAxis domain={[90, 100]} tick={{ fill: '#64748b' }} axisLine={false} tickLine={false} tickFormatter={(value) => `${value}%`} />
                <Tooltip
                  cursor={{ fill: '#f1f5f9' }}
                  contentStyle={{ borderRadius: '12px', border: 'none', boxShadow: '0 10px 15px -3px rgb(0 0 0 / 0.1)' }}
                />
                <Legend wrapperStyle={{ paddingTop: '20px' }} />
                <Bar dataKey="accuracy" name="Accuracy" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="precision" name="Precision" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="recall" name="Recall" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1" name="F1-Score" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Radar Chart Representation for Static Data */}
        <div className="bg-white p-6 rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] border border-slate-100 flex flex-col">
          <h3 className="text-xl font-bold text-slate-800 mb-2 flex items-center gap-2">
            Metrics Visualization
          </h3>
          <p className="text-sm text-slate-500 mb-6">Radar visualization showing the dimensional balance of each model across all general evaluation metrics.</p>
          <div className="flex-1 min-h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart cx="50%" cy="50%" outerRadius="70%" data={[
                { subject: 'Accuracy', ResNet50: 95.6, DenseNet121: 97.2, EfficientNetB4: 96.4, fullMark: 100 },
                { subject: 'Precision', ResNet50: 93.9, DenseNet121: 95.8, EfficientNetB4: 94.8, fullMark: 100 },
                { subject: 'Recall', ResNet50: 94.7, DenseNet121: 96.5, EfficientNetB4: 95.6, fullMark: 100 },
                { subject: 'F1-Score', ResNet50: 94.3, DenseNet121: 96.1, EfficientNetB4: 95.2, fullMark: 100 },
              ]}>
                <PolarGrid stroke="#e2e8f0" />
                <PolarAngleAxis dataKey="subject" tick={{ fill: '#475569', fontSize: 12, fontWeight: 600 }} />
                <PolarRadiusAxis angle={30} domain={[90, 100]} tick={false} axisLine={false} />
                <Tooltip />
                <Legend />
                <Radar name="ResNet50" dataKey="ResNet50" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.2} />
                <Radar name="DenseNet121" dataKey="DenseNet121" stroke="#8b5cf6" fill="#8b5cf6" fillOpacity={0.4} />
                <Radar name="EfficientNetB4" dataKey="EfficientNetB4" stroke="#10b981" fill="#10b981" fillOpacity={0.2} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
