import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'IoT IDS Dashboard',
  description: 'Intrusion Detection System Monitoring Dashboard',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="bg-ids-bg text-white min-h-screen">{children}</body>
    </html>
  );
}
