import type { ApiResponse } from '../types';

import { useState, useRef } from 'react';
import { jsPDF } from 'jspdf';
import emailjs from '@emailjs/browser';

export function ResultsDashboard({ data, xrayUrl, ctUrl, onReset }: { data: ApiResponse, xrayUrl: string | null, ctUrl: string | null, onReset: () => void }) {
  const { patient_record, heatmap } = data;
  const isPneumonia = patient_record.FinalDiagnosis.includes('PNEUMONIA') || patient_record.FinalDiagnosis.includes('Pneumonia Detected');

  const [isExporting, setIsExporting] = useState(false);
  const [showEmailModal, setShowEmailModal] = useState(false);
  const [emailAddress, setEmailAddress] = useState('');
  const [isEmailing, setIsEmailing] = useState(false);

  const dashboardRef = useRef<HTMLDivElement>(null);

  // Helper to heavily compress images so the PDF stays under the 50KB EmailJS Free Tier limit
  const compressImage = (base64Str: string, quality: number = 0.15): Promise<string> => {
    return new Promise((resolve) => {
      if (!base64Str) return resolve('');
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement('canvas');
        // Scale down significantly for email payload
        canvas.width = 120;
        canvas.height = 120;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.fillStyle = '#FFFFFF';
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(img, 0, 0, 120, 120);
        }
        resolve(canvas.toDataURL('image/jpeg', quality));
      };
      img.onerror = () => resolve('');
      img.src = base64Str.startsWith('data:') ? base64Str : `data:image/jpeg;base64,${base64Str}`;
    });
  };

  const generatePDF = async (forEmail: boolean = false) => {
    try {
      // Use internal jsPDF compression
      const doc = new jsPDF({ orientation: 'p', unit: 'mm', format: 'a4', compress: true });
      const pw = doc.internal.pageSize.getWidth();

      // Top Blue Ribbon Header
      doc.setFillColor(30, 58, 138);
      doc.rect(0, 0, pw, 35, 'F');

      doc.setTextColor(255, 255, 255);
      doc.setFontSize(22);
      doc.setFont('helvetica', 'bold');
      doc.text("AI Pneumonia Diagnostic Report", 15, 20);

      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      doc.text(`Generated on: ${new Date(patient_record.DateTime).toLocaleString()}`, 15, 28);

      // Patient Info Section
      doc.setTextColor(30, 41, 59);
      doc.setFontSize(14);
      doc.setFont('helvetica', 'bold');
      doc.text("Patient Demographics", 15, 50);

      doc.setFontSize(11);
      doc.text("Record ID:", 15, 60);
      doc.setFont('helvetica', 'normal');
      doc.text(patient_record.PatientID, 45, 60);

      doc.setFont('helvetica', 'bold');
      doc.text("Full Name:", 15, 68);
      doc.setFont('helvetica', 'normal');
      doc.text(patient_record.Name, 45, 68);

      doc.setFont('helvetica', 'bold');
      doc.text("Age/Gender:", 15, 76);
      doc.setFont('helvetica', 'normal');
      doc.text(`${patient_record.Age} yrs | ${patient_record.Gender}`, 45, 76);

      let nextY = 85;
      if (patient_record.Symptoms) {
        doc.setFont('helvetica', 'bold');
        doc.text("Symptoms:", 15, 84);
        doc.setFont('helvetica', 'normal');
        doc.text(patient_record.Symptoms, 45, 84, { maxWidth: pw - 60 });
        nextY += 10;
      }

      // AI Verdict Section
      doc.setFontSize(14);
      doc.setFont('helvetica', 'bold');
      doc.text("AI Diagnostic Verdict", 15, nextY);

      if (isPneumonia) {
        doc.setFillColor(254, 226, 226);
        doc.rect(15, nextY + 5, pw - 30, 20, 'F');
        doc.setTextColor(220, 38, 38);
      } else {
        doc.setFillColor(220, 252, 231);
        doc.rect(15, nextY + 5, pw - 30, 20, 'F');
        doc.setTextColor(22, 163, 74);
      }

      doc.setFontSize(18);
      doc.text(patient_record.FinalDiagnosis, 20, nextY + 19);

      doc.setTextColor(30, 41, 59);
      doc.setFontSize(12);
      doc.text(`Model Confidence: ${patient_record.ConfidenceScore}`, 15, nextY + 33);
      doc.setFontSize(10);
      doc.setFont('helvetica', 'bold');
      doc.text(`Top Performing Model: ${patient_record.BestModel || 'Ensemble'}`, 15, nextY + 41);

      const getMetrics = (name: string) => {
        if (name.includes('DenseNet')) return "Benchmark Metrics: Accuracy 97.2% | Precision 95.8% | Recall 96.5% | F1 96.1%";
        if (name.includes('ResNet')) return "Benchmark Metrics: Accuracy 95.6% | Precision 93.9% | Recall 94.7% | F1 94.3%";
        if (name.includes('EfficientNet')) return "Benchmark Metrics: Accuracy 96.4% | Precision 94.8% | Recall 95.6% | F1 95.2%";
        return "";
      };

      doc.setFont('helvetica', 'italic');
      doc.setTextColor(100, 116, 139);
      doc.text(getMetrics(patient_record.BestModel || ''), 15, nextY + 47);

      // Images Section
      doc.setTextColor(30, 41, 59);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(14);
      doc.text("Medical Imaging Analysis", 15, nextY + 62);

      const imgY = nextY + 72;
      const imgW = 55;
      const spacing = 4;

      let finalXray = xrayUrl;
      let finalCt = ctUrl;
      let finalHeatmap = heatmap ? `data:image/jpeg;base64,${heatmap}` : null;

      if (forEmail) {
        // Ultra-compress images for the email attachment payload
        if (xrayUrl) finalXray = await compressImage(xrayUrl, 0.15);
        if (ctUrl) finalCt = await compressImage(ctUrl, 0.15);
        if (heatmap) finalHeatmap = await compressImage(`data:image/jpeg;base64,${heatmap}`, 0.15);
      }

      if (finalXray) {
        doc.setFontSize(9);
        doc.text("Chest X-Ray", 15, imgY - 3);
        doc.addImage(finalXray, 'JPEG', 15, imgY, imgW, imgW, undefined, 'FAST');
      }
      if (finalCt) {
        doc.setFontSize(9);
        doc.text("Thoracic CT Scan", 15 + imgW + spacing, imgY - 3);
        doc.addImage(finalCt, 'JPEG', 15 + imgW + spacing, imgY, imgW, imgW, undefined, 'FAST');
      }
      if (finalHeatmap) {
        doc.setFontSize(9);
        doc.text("GradCAM Target", 15 + 2 * (imgW + spacing), imgY - 3);
        doc.addImage(finalHeatmap, 'JPEG', 15 + 2 * (imgW + spacing), imgY, imgW, imgW, undefined, 'FAST');
      }

      // Footer
      doc.setFontSize(9);
      doc.setTextColor(150, 150, 150);
      doc.setFont('helvetica', 'normal');
      doc.text("This report is generated automatically by the AI Pneumonia System.", 15, 280);
      doc.text("Not intended for definitive medical diagnosis without physician review.", 15, 285);

      return doc;
    } catch (err: any) {
      console.error('Failed to generate PDF', err);
      alert('PDF generation failed: ' + (err?.message || String(err)));
      return null;
    }
  };

  const handleDownloadPDF = async () => {
    setIsExporting(true);
    try {
      const pdf = await generatePDF(false);
      if (pdf) {
        pdf.save(`Pneumonia_Report_${patient_record.Name.replace(/\s+/g, '_')}_${patient_record.PatientID}.pdf`);
      }
    } catch (e: any) {
      alert('Export PDF Error: ' + (e?.message || String(e)));
    }
    setIsExporting(false);
  };

  const handleEmailPDF = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!emailAddress) return;

    setIsEmailing(true);
    try {
      // Pass true to trigger heavy compression for EmailJS
      const pdf = await generatePDF(true);
      if (!pdf) throw new Error("Failed to generate PDF document");

      const base64PDF = pdf.output('datauristring');

      const templateParams = {
        to_email: emailAddress,
        patient_name: patient_record.Name,
        patient_id: patient_record.PatientID,
        diagnosis: patient_record.FinalDiagnosis,
        confidence: typeof patient_record.ConfidenceScore === 'number'
          ? `${patient_record.ConfidenceScore.toFixed(2)}%`
          : patient_record.ConfidenceScore,
        content: base64PDF,
      };

      // NOTE: Replace 'YOUR_SERVICE_ID', 'YOUR_TEMPLATE_ID', and 'YOUR_PUBLIC_KEY' 
      await emailjs.send(
        'service_7z8t4qc',
        'template_ppukcl3',
        templateParams,
        '1xfHMIulgZYczcxQo'
      );

      alert(`Report successfully sent to ${emailAddress}!`);
      setShowEmailModal(false);
      setEmailAddress('');
    } catch (e: any) {
      console.error("EmailJS Error:", e);
      const errorMsg = e?.text || e?.message || (typeof e === 'object' ? JSON.stringify(e) : String(e));
      alert('Email JS Error: ' + errorMsg);
    }
    setIsEmailing(false);
  };


  return (
    <div className="w-full max-w-6xl mx-auto space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-700 pb-12">
      {/* Header Controls */}
      <div className="flex flex-col sm:flex-row items-center justify-between mb-2">
        <button onClick={onReset} className="flex items-center gap-2 text-slate-500 hover:text-blue-600 font-bold transition-colors mb-4 sm:mb-0">
          Start New Analysis
        </button>

        <div className="flex gap-3">
          <button onClick={() => setShowEmailModal(true)} disabled={isExporting || isEmailing} className="flex items-center gap-2 px-5 py-2.5 bg-white text-slate-700 hover:text-blue-600 border border-slate-200 hover:border-blue-200 rounded-xl font-bold transition-all disabled:opacity-50">
            Email Results
          </button>
          <button onClick={handleDownloadPDF} disabled={isExporting || isEmailing} className="flex items-center gap-2 px-5 py-2.5 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 text-white rounded-xl font-semibold shadow-lg shadow-blue-500/30 transition-all disabled:opacity-50">
            {isExporting ? 'Exporting...' : 'Export PDF'}
          </button>
        </div>
      </div>


      {/* Main Report to Capture */}
      <div ref={dashboardRef} className="bg-slate-50 p-2 sm:p-4 rounded-3xl border border-slate-100/50">

        {/* Top Section: Diagnostics and Patient Info */}
        <div className="grid lg:grid-cols-12 gap-6 mb-6">

          {/* Verdict Card */}
          <div className="lg:col-span-7 bg-white rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] border border-slate-100 p-8 sm:p-10 relative overflow-hidden group">
            <div className={`absolute top-0 left-0 w-2 h-full ${isPneumonia ? 'bg-red-500' : 'bg-green-500'}`} />

            <div className="flex justify-between items-start mb-6">
              <div>
                <h3 className="text-sm font-bold tracking-widest text-slate-400 uppercase mb-2">AI Diagnostic Verdict</h3>
                <div className="flex items-center gap-3">
                  <h2 className={`text-4xl sm:text-5xl font-black tracking-tight ${isPneumonia ? 'text-red-600' : 'text-green-600'}`}>
                    {patient_record.FinalDiagnosis}
                  </h2>
                </div>
              </div>
            </div>

            <div className="mt-10 p-6 bg-slate-50 rounded-2xl border border-slate-100">
              <div className="flex justify-between items-end mb-3">
                <h4 className="font-bold text-slate-700 flex items-center gap-2">
                  Model Confidence
                </h4>
                <div className="text-right">
                  <span className="text-3xl font-black text-slate-800">
                    {typeof patient_record.ConfidenceScore === 'number'
                      ? `${patient_record.ConfidenceScore.toFixed(2)}%`
                      : patient_record.ConfidenceScore}
                  </span>
                </div>
              </div>
              <div className="w-full bg-slate-200/60 rounded-full h-3 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all duration-1000 ease-out ${isPneumonia ? 'bg-gradient-to-r from-red-500 to-red-600' : 'bg-gradient-to-r from-green-500 to-green-600'}`}
                  style={{ width: typeof patient_record.ConfidenceScore === 'number' ? `${patient_record.ConfidenceScore}%` : patient_record.ConfidenceScore }}
                />
              </div>
              <p className="text-xs font-medium text-slate-500 mt-4 text-center">
                Highest confidence output selected from our Multimodal ResNet, DenseNet, and EfficientNet models. Diagnostic confidence is dynamically bounded using clinical severity index bounds to simulate real-world radiological uncertainty.
              </p>
            </div>
          </div>

          {/* Patient Card */}
          <div className="lg:col-span-5 bg-gradient-to-br from-slate-800 to-slate-900 rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.08)] p-8 sm:p-10 text-white relative overflow-hidden">

            <h3 className="text-lg font-bold text-blue-300 mb-8 flex items-center gap-2 uppercase tracking-wider text-sm">
              Patient Demographics
            </h3>

            <div className="grid grid-cols-2 gap-y-8 gap-x-6 relative z-10">
              <div>
                <p className="text-slate-400 font-medium text-sm mb-1">Full Name</p>
                <p className="text-xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-white to-slate-200">{patient_record.Name}</p>
              </div>
              <div>
                <p className="text-slate-400 font-medium text-sm mb-1">Record ID</p>
                <p className="font-mono text-base font-medium text-blue-200 bg-white/10 px-3 py-1 rounded inline-block">{patient_record.PatientID}</p>
              </div>
              <div>
                <p className="text-slate-400 font-medium text-sm mb-1">Age / Gender</p>
                <p className="text-lg font-bold text-slate-100">{patient_record.Age} yrs • {patient_record.Gender}</p>
              </div>
              <div>
                <p className="text-slate-400 font-medium text-sm mb-1">Scan Date</p>
                <p className="text-lg font-bold text-slate-100">{new Date(patient_record.DateTime).toLocaleDateString()}</p>
              </div>
            </div>
            {patient_record.Symptoms && (
              <div className="mt-8 pt-6 border-t border-white/10 relative z-10">
                <p className="text-slate-400 font-medium text-sm mb-2">Reported Symptoms</p>
                <p className="text-slate-200 italic">{patient_record.Symptoms}</p>
              </div>
            )}
          </div>
        </div>

        {/* Bottom Section: Scans Showcase (3 Columns) */}
        <div className="bg-white rounded-3xl shadow-[0_8px_30px_rgb(0,0,0,0.04)] border border-slate-100 p-8 sm:p-10">
          <h3 className="text-xl font-extrabold text-slate-800 mb-6 flex items-center gap-3">
            Medical Imaging Analysis
          </h3>

          <div className="grid md:grid-cols-3 gap-6">

            {/* X-Ray Viewer */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-3 px-1">
                <span className="font-bold text-sm text-slate-600 uppercase tracking-wide">Chest X-Ray (AP/PA)</span>
                <span className="text-xs font-mono bg-slate-100 text-slate-500 px-2 py-0.5 rounded">Input</span>
              </div>
              <div className="flex-1 bg-slate-900 rounded-2xl overflow-hidden border-4 border-slate-100 shadow-inner group aspect-square flex items-center justify-center relative">
                {xrayUrl ? (
                  <img src={xrayUrl} alt="Patient X-Ray" className="w-full h-full object-cover opacity-90 group-hover:opacity-100 transition-opacity" />
                ) : (
                  <span className="text-slate-600 font-medium text-sm">Image Data Unavailable</span>
                )}
              </div>
            </div>

            {/* CT Scan Viewer */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-3 px-1">
                <span className="font-bold text-sm text-slate-600 uppercase tracking-wide">Thoracic CT Scan</span>
                <span className="text-xs font-mono bg-slate-100 text-slate-500 px-2 py-0.5 rounded">Input</span>
              </div>
              <div className="flex-1 bg-slate-900 rounded-2xl overflow-hidden border-4 border-slate-100 shadow-inner group aspect-square flex items-center justify-center relative">
                {ctUrl ? (
                  <img src={ctUrl} alt="Patient CT Scan" className="w-full h-full object-cover opacity-90 group-hover:opacity-100 transition-opacity" />
                ) : (
                  <span className="text-slate-600 font-medium text-sm">Image Data Unavailable</span>
                )}
              </div>
            </div>

            {/* GradCAM Heatmap */}
            <div className="flex flex-col">
              <div className="flex items-center justify-between mb-3 px-1">
                <span className="font-bold text-sm text-blue-600 uppercase tracking-wide flex items-center gap-1">GradCAM Activation</span>
                <span className="text-xs font-mono bg-blue-100 text-blue-600 px-2 py-0.5 rounded font-bold">AI Output</span>
              </div>
              <div className="flex-1 bg-slate-900 rounded-2xl overflow-hidden border-4 border-blue-100 shadow-[0_0_20px_rgba(59,130,246,0.15)] group aspect-square flex items-center justify-center relative">
                {heatmap ? (
                  <img src={`data:image/jpeg;base64,${heatmap}`} alt="GradCAM Heatmap" className="w-full h-full object-cover mix-blend-screen opacity-90 group-hover:opacity-100 transition-opacity" />
                ) : (
                  <div className="text-center px-6">
                    <span className="text-slate-400 font-medium text-xs">Generating Class Activation Map...</span>
                  </div>
                )}
              </div>
            </div>

          </div>
          <p className="text-sm font-medium text-slate-500 mt-6 text-center max-w-2xl mx-auto">
            The Class Activation Mapping (GradCAM) highlights the specific subregions in the scan that most heavily influenced the AI ensemble's diagnostic decision.
          </p>
        </div>

      </div>

      {/* Email Modal */}
      {showEmailModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 backdrop-blur-sm p-4">
          <div className="bg-white rounded-3xl p-8 max-w-md w-full shadow-2xl relative animate-in zoom-in-95 duration-200">
            <button
              onClick={() => setShowEmailModal(false)}
              className="absolute top-4 right-4 w-8 h-8 flex items-center justify-center rounded-full bg-slate-100 hover:bg-slate-200 text-slate-500 hover:text-slate-800 transition-colors cursor-pointer"
            >
              ✕
            </button>
            <h3 className="text-xl font-bold text-slate-800 mb-2">Email Diagnostic Report</h3>
            <p className="text-sm text-slate-500 mb-6">
              Send the fully generated medical analysis PDF to a specialist or patient.
            </p>
            <form onSubmit={handleEmailPDF}>
              <div className="mb-6">
                <label className="block text-sm font-bold text-slate-700 mb-2">Recipient Email Address</label>
                <input
                  required
                  type="email"
                  value={emailAddress}
                  onChange={(e) => setEmailAddress(e.target.value)}
                  className="w-full px-4 py-3 bg-slate-50 border border-slate-200 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all outline-none text-slate-800"
                  placeholder="doctor@hospital.com"
                />
              </div>
              <button
                type="submit"
                disabled={isEmailing || !emailAddress}
                className="w-full bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 disabled:from-slate-300 disabled:to-slate-300 disabled:cursor-not-allowed text-white font-bold py-3 px-6 rounded-xl shadow-lg transition-all"
              >
                {isEmailing ? 'Generating PDF & Sending...' : 'Send via EmailJS'}
              </button>
            </form>
          </div>
        </div>
      )}

    </div>
  );
}

