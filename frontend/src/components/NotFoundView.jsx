import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';

export function NotFoundView() {
  return (
    <div className="min-h-[calc(100vh-4rem)] max-w-5xl mx-auto py-20 px-6 select-none font-sans flex flex-col justify-center">
      <div className="space-y-6">
        <div className="flex items-center space-x-2 text-xs font-mono text-[#6B675F] uppercase tracking-widest">
          <span className="w-2 h-2 rounded-full bg-[#FF4A1C]" />
          <span>404 // Route not found</span>
        </div>

        <h1 className="font-display font-black text-4xl sm:text-6xl text-[#0E0E10] tracking-tight">
          Page not found.
        </h1>

        <p className="font-sans text-lg text-[#6B675F] max-w-md leading-relaxed">
          The requested route does not exist in the SIGNAL archive or the thread has been removed.
        </p>

        <div className="pt-4">
          <Link
            to="/"
            className="inline-flex items-center space-x-2 text-base font-medium text-[#0E0E10] underline underline-offset-4 hover:text-[#FF4A1C] transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Return to Ask</span>
          </Link>
        </div>
      </div>
    </div>
  );
}
