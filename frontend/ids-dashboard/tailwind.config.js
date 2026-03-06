/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    './src/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        'ids-bg': '#0f172a',
        'ids-surface': '#1e293b',
        'ids-border': '#334155',
        'ids-critical': '#ef4444',
        'ids-high': '#f97316',
        'ids-medium': '#eab308',
        'ids-low': '#22c55e',
      },
    },
  },
  plugins: [],
};
