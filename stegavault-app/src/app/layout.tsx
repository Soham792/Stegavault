import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'StegaVault | Research Steganography',
  description: 'Full-stack interface for the StegaCore Python Engine',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        <header>
          <div className="logo"><div className="logo-dot"></div>STEGA<span style={{color:'#fff'}}>VAULT</span></div>
          <div className="badge">v1.0.0 | NEXT.JS BRIDGE | FULL PY-ENGINE</div>
        </header>
        {children}
      </body>
    </html>
  );
}
